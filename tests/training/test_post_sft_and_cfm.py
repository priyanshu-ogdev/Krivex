"""Comprehensive tests for Stage 1 PII masks/Haar/Replay, Stage 2 NFT/DPO, and Stage 3 CFM."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from krivex_training.polish.cfm_loss import (
    consistency_distillation_loss,
    consistency_flow_step,
    ict_adaptive_huber_c,
    meanflow_average_velocity_loss,
)
from krivex_training.polish.dora_sota import (
    compute_masked_flow_matching_loss,
    encode_vae_latents_qwen_or_standard,
    infer_lora_config_from_checkpoint,
    latent_focal_frequency_loss,
    latent_haar_frequency_loss,
    pii_detections_to_latent_mask,
    resolve_lora_target_modules,
    sample_shifted_logit_normal,
)
from krivex_training.polish.dpo_loss import (
    apply_exponential_dpo_shift,
    flow_matching_dpo_loss,
)
from krivex_training.polish.post_sft_algs import (
    diffusion_nft_loss,
    pref_grpo_group_optimality,
    select_best_worst_pair,
)
from krivex_training.polish.precompute_qwen_shards import (
    _try_load_s08_latent,
    build_general_replay_records,
)
from krivex_training.polish.train_cfm_distill import (
    _build_discrete_schedule,
    parse_args_with_config,
)
from krivex_training.polish.train_dpo import (
    build_parser as build_dpo_parser,
)
from krivex_training.polish.train_dpo import (
    extract_prompt_embeds,
)
from krivex_training.polish.train_post_sft import (
    RolloutBucketSampler,
    RolloutShardDataset,
    collate_rollout_batch,
)
from krivex_training.polish.verifiable_rewards import VerifiableRewardEngine
from PIL import Image, ImageDraw, ImageFilter
from safetensors.torch import save_file
from torch import nn


def test_latent_haar_frequency_loss_odd_shapes_and_privacy_mask_isolation() -> None:
    torch.manual_seed(11)
    # Latent dims for 1504x672 UI bucket: 94x42 -> odd at level 2 (47x21)
    clean = torch.randn((2, 64, 1, 94, 42), dtype=torch.float32)
    noise = torch.randn_like(clean)
    sigmas = torch.tensor([0.25, 0.45], dtype=torch.float32)
    noisy = (1.0 - sigmas.view(2, 1, 1, 1, 1)) * clean + sigmas.view(2, 1, 1, 1, 1) * noise

    exact_v = (noise - clean).clone()
    zero_loss = latent_haar_frequency_loss(exact_v, clean, noisy, sigmas, sigma_cutoff=0.65, levels=2)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-6)

    # Corrupt a blurred oval box [10:30, 8:24] inside spatial_mask == 0, keep rest clean
    mask = torch.ones((2, 1, 1, 94, 42), dtype=torch.float32)
    mask[:, :, :, 10:30, 8:24] = 0.0

    # Create leaf parameter perturbation only inside masked region via additive leaf delta
    delta = torch.zeros_like(exact_v, requires_grad=True)
    masked_delta = torch.zeros_like(exact_v)
    masked_delta[:, :, :, 12:28, 10:22] = 2.0
    v_test = exact_v + delta * mask + masked_delta
    haar_val = latent_haar_frequency_loss(
        v_test, clean, noisy, sigmas, sigma_cutoff=0.65, levels=2, spatial_mask=mask
    )
    assert float(haar_val.item()) == pytest.approx(0.0, abs=1e-4)

    fm_val = compute_masked_flow_matching_loss(
        exact_v + delta + masked_delta,
        exact_v,
        torch.ones((2, 1, 1, 1, 1)),
        spatial_mask=mask,
    )
    fm_val.backward()
    assert delta.grad is not None
    assert float(delta.grad[:, :, :, 12:28, 10:22].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)


def test_pii_detections_to_latent_mask_4coord_legacy_and_crop_bounds() -> None:
    # Sharp face image except blurry center box at [200, 150, 320, 270]
    img = Image.new("RGB", (1000, 1000), (200, 180, 170))
    draw = ImageDraw.Draw(img)
    for x in range(0, 1000, 16):
        draw.line([(x, 0), (x, 1000)], fill=(40, 40, 40), width=2)
    # Overpaint blurry patch at 200..300
    draw.rectangle([200, 150, 300, 250], fill=(160, 130, 120))
    img = img.filter(ImageFilter.BoxBlur(0))

    m4 = pii_detections_to_latent_mask(
        (1000, 1000),
        ["face_detected_at_200_150_300_250"],
        bucket_hw=(1024, 1024),
        vae_scale=16,
    )
    assert m4 is not None
    assert m4.shape == (1, 64, 64)
    assert m4.dtype == torch.uint8
    assert int(m4[0, 16, 16].item()) == 0
    assert int(m4[0, 60, 60].item()) == 1

    # Legacy 2-coord marker works cleanly
    m2 = pii_detections_to_latent_mask(
        (1000, 1000),
        ["face_detected_at_200_150"],
        bucket_hw=(1024, 1024),
        vae_scale=16,
        target_image=img,
    )
    assert m2 is not None
    assert int(m2[0, 12, 12].item()) == 0

    # Far off-crop PII detection on extreme portrait cropped to square landscape returns None (0 bytes overhead)
    m_out = pii_detections_to_latent_mask(
        (800, 2400),
        ["face_detected_at_100_20_300_120"],
        bucket_hw=(768, 1376),
        center_crop=True,
        vae_scale=16,
    )
    assert m_out is None


def test_general_replay_curation_canny_wireframe_and_train_only(tmp_path: Path) -> None:
    pref_dir = tmp_path / "preference_pairs"
    p_dir = pref_dir / "pickapic_v2"
    p_dir.mkdir(parents=True)

    # 1. Valid crisp portrait record
    win_img = p_dir / "win_face.png"
    im = Image.new("RGB", (512, 512), (235, 220, 200))
    d = ImageDraw.Draw(im)
    d.ellipse([156, 120, 356, 360], outline=(40, 30, 25), width=6)
    d.rectangle([80, 390, 432, 460], fill=(30, 80, 180))
    im.save(win_img)
    (p_dir / "pair_001.json").write_text(
        json.dumps(
            {
                "pair_id": "pick_001",
                "prompt": "editorial portrait of a woman in warm studio lighting",
                "preferred": "a",
                "image_a": "win_face.png",
                "image_b": "win_face.png",
                "dedup_status": "unique",
                "safety_tier": "safe",
                "pii_scrubbed": True,
                "text_pii_scrubbed": True,
            }
        ),
        encoding="utf-8",
    )

    # 2. Rejected unsafe record must never enter replay
    (p_dir / "pair_002_bad.json").write_text(
        json.dumps(
            {
                "pair_id": "pick_002",
                "prompt": "unsafe portrait",
                "preferred": "a",
                "image_a": "win_face.png",
                "dedup_status": "unique",
                "safety_tier": "nsfw",
                "pii_scrubbed": True,
                "text_pii_scrubbed": True,
            }
        ),
        encoding="utf-8",
    )

    records = build_general_replay_records(pref_dir, tmp_path / "cache", max_records=4)
    assert len(records) == 1
    rec = records[0]
    assert rec["split"] == "train"
    assert rec["pair_id"] == "replay_pick_001"
    wire_p = Path(rec["condition_image"])
    assert wire_p.is_file()
    # Wireframe must be predominantly white background with dark crisp edges
    w_im = Image.open(wire_p).convert("L")
    hist = w_im.histogram()
    assert hist[255] > hist[32] > 0


def test_diffusion_nft_loss_and_pref_grpo_optimality() -> None:
    # Pref-GRPO monotonicity & constant-score tie handling
    scores = [0.2, 0.5, 0.85, 0.95]
    opt = pref_grpo_group_optimality(scores, temperature=0.25)
    assert opt.shape == (4,)
    assert torch.all(torch.diff(opt) > 0)
    ties = pref_grpo_group_optimality([0.5, 0.5, 0.5, 0.5])
    assert torch.allclose(ties, torch.full((4,), 0.5))

    wi, li, margin = select_best_worst_pair(scores)
    assert wi == 3 and li == 0 and margin == pytest.approx(0.75)

    # DiffusionNFT gradient isolation: old_v receives ZERO grad; policy_v receives non-zero grad; masked pixels stay 0
    torch.manual_seed(5)
    old_v = torch.randn((2, 64, 1, 16, 16), requires_grad=True)
    pol_v = torch.randn((2, 64, 1, 16, 16), requires_grad=True)
    tgt_v = torch.randn((2, 64, 1, 16, 16))
    r = torch.tensor([0.9, 0.1])
    sp_mask = torch.ones((2, 1, 16, 16))
    sp_mask[:, :, 4:8, 4:8] = 0.0

    out = diffusion_nft_loss(
        pol_v,
        old_v,
        tgt_v,
        r,
        beta=1.0,
        anchor_weight=0.1,
        anchor_mask=torch.tensor([1.0, 0.0]),
        spatial_mask=sp_mask,
    )
    out.loss.backward()
    assert old_v.grad is None
    assert pol_v.grad is not None
    assert float(pol_v.grad.abs().sum().item()) > 0.0
    assert float(pol_v.grad[:, :, :, 4:8, 4:8].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)


def test_single_transformer_adapter_toggling_and_target_resolution() -> None:
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    class _MockQwenMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(16, 32, bias=False), nn.GELU(), nn.Linear(32, 16, bias=False))

    class _MockQwenBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(16, 16, bias=False)
            self.to_k = nn.Linear(16, 16, bias=False)
            self.img_mlp = _MockQwenMLP()

    model = _MockQwenBlock()
    model.requires_grad_(False)
    resolved = resolve_lora_target_modules(
        model,
        ["to_q", "to_k", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"],
    )
    assert "to_q" in resolved
    assert "img_mlp.net.2" in resolved

    cfg = LoraConfig(r=4, lora_alpha=2, target_modules=resolved, use_dora=True, use_rslora=True)
    peft_m = get_peft_model(model, cfg, adapter_name="sft_ref")
    peft_m.add_adapter("policy", cfg)
    peft_m.set_adapter("policy")
    for n, p in peft_m.named_parameters():
        p.requires_grad_(".policy." in n or n.endswith(".policy.weight"))

    trainable = [n for n, p in peft_m.named_parameters() if p.requires_grad]
    frozen_ref = [n for n, p in peft_m.named_parameters() if ".sft_ref." in n and p.requires_grad]
    assert len(trainable) > 0
    assert len(frozen_ref) == 0

    sd = get_peft_model_state_dict(peft_m, adapter_name="policy")
    assert len(sd) > 0
    set_peft_model_state_dict(peft_m, sd, adapter_name="sft_ref")


def test_verifiable_reward_engine_deterministic_discrimination() -> None:
    cond = Image.new("RGB", (256, 256), (255, 255, 255))
    d_cond = ImageDraw.Draw(cond)
    d_cond.rectangle([20, 20, 236, 100], outline=(30, 30, 30), width=3)
    d_cond.rectangle([20, 120, 236, 220], outline=(30, 30, 30), width=3)

    sharp = Image.new("RGB", (256, 256), (245, 247, 250))
    d_s = ImageDraw.Draw(sharp)
    d_s.rectangle([20, 20, 236, 100], fill=(20, 90, 220), outline=(10, 40, 120), width=2)
    d_s.rectangle([20, 120, 236, 220], fill=(255, 255, 255), outline=(180, 190, 205), width=2)

    blurry = Image.new("RGB", (256, 256), (130, 130, 130)).filter(ImageFilter.GaussianBlur(8))

    def _fake_ocr(arr) -> list[tuple[str, float]]:
        # High contrast sharp top box returns exact UI text; blurry canvas returns noise
        if float(arr.std()) > 30.0:
            return [("Sign In", 0.96), ("Create Account", 0.92)]
        return [("~~?", 0.12)]

    engine = VerifiableRewardEngine(ocr_fn=_fake_ocr, auto_init_ocr=False)
    regions = [{"bbox": [20 / 256, 20 / 256, 216 / 256, 80 / 256]}, {"bbox": [20 / 256, 120 / 256, 216 / 256, 100 / 256]}]
    r_good = engine.score(
        sharp,
        cond_image=cond,
        target_image=sharp,
        expected_texts=["Sign In", "Create Account"],
        expected_regions=regions,
    )
    r_bad = engine.score(
        blurry,
        cond_image=cond,
        target_image=sharp,
        expected_texts=["Sign In", "Create Account"],
        expected_regions=regions,
    )
    assert r_good.total_reward > r_bad.total_reward + 0.25
    assert r_good.ocr_score > r_bad.ocr_score
    assert r_good.sharpness_score > r_bad.sharpness_score


def test_rollout_datasets_and_qwen21_dpo_fixes(tmp_path: Path) -> None:
    r_dir = tmp_path / "rollouts"
    (r_dir / "shards").mkdir(parents=True)
    prompt_shard = tmp_path / "prompt.safetensors"
    save_file(
        {
            "condition_latent": torch.randn((64, 1, 8, 8), dtype=torch.bfloat16),
            "target_latent": torch.randn((64, 1, 8, 8), dtype=torch.bfloat16),
            "prompt_embeds": torch.randn((40, 16), dtype=torch.bfloat16),
            "image_pad_mask": torch.zeros((40,), dtype=torch.bool),
            "loss_weight_mask": torch.ones((1, 8, 8), dtype=torch.uint8),
        },
        str(prompt_shard),
    )
    for k, score in enumerate([0.92, 0.35]):
        save_file(
            {"target_latent": torch.randn((64, 1, 8, 8), dtype=torch.bfloat16)},
            str(r_dir / "shards" / f"rk_{k}.safetensors"),
        )
    (r_dir / "rollout_index.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "group_key": "g0",
                        "pair_id": "p0",
                        "bucket_h": 128,
                        "bucket_w": 128,
                        "prompt_shard_abs": str(prompt_shard),
                        "rollout_shard": "shards/rk_0.safetensors",
                        "optimality_r": 0.9,
                        "raw_reward": 0.92,
                        "is_anchor": False,
                    },
                    {
                        "group_key": "g0",
                        "pair_id": "p0",
                        "bucket_h": 128,
                        "bucket_w": 128,
                        "prompt_shard_abs": str(prompt_shard),
                        "rollout_shard": "shards/rk_1.safetensors",
                        "optimality_r": 0.1,
                        "raw_reward": 0.35,
                        "is_anchor": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    ds_nft = RolloutShardDataset(r_dir, mode="nft")
    sampler = RolloutBucketSampler(ds_nft, batch_size=2)
    batch_indices = next(iter(sampler))
    batch_nft = collate_rollout_batch([ds_nft[i] for i in batch_indices], mode="nft")
    assert batch_nft["target_latents"].shape == (2, 64, 1, 8, 8)
    assert batch_nft["loss_weight_mask"] is not None

    ds_dpo = RolloutShardDataset(r_dir, mode="dpo_rollout")
    assert len(ds_dpo) == 1
    batch_dpo = collate_rollout_batch([ds_dpo[0]], mode="dpo_rollout")
    assert batch_dpo["chosen_latents"].shape == (1, 64, 1, 8, 8)
    assert batch_dpo["margins"][0].item() == pytest.approx(0.57)

    # Verify DPO prompt signature compatibility (QwenImage21Pipeline does NOT take do_classifier_free_guidance)
    class _QwenLikePipe:
        def encode_prompt(self, prompt, device=None):
            return torch.ones((len(prompt), 12, 8)), torch.ones((len(prompt), 12), dtype=torch.bool)

    embeds = extract_prompt_embeds(_QwenLikePipe(), ["a dashboard"], torch.device("cpu"))
    assert len(embeds) == 1 and embeds[0].shape == (1, 12, 8)

    dpo_args = build_dpo_parser().parse_args(["--preference-db", "x.db", "--output-dir", "out", "--use-rslora"])
    assert dpo_args.share_ref_transformer is True
    assert dpo_args.use_rslora is True

    # Verify 5D QwenImage21 VAE per-channel latents_mean / latents_std normalization
    class _FakeQwenVae(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dtype = torch.float32
            self.encoder = SimpleNamespace(conv_in=SimpleNamespace(in_channels=4))
            self.config = SimpleNamespace(
                in_channels=4,
                z_dim=4,
                latents_mean=[1.0, 2.0, 3.0, 4.0],
                latents_std=[0.5, 0.5, 0.5, 0.5],
            )

        def encode(self, px):
            assert px.ndim == 5 and px.shape[1] == 4 and px.shape[2] == 1
            raw = torch.zeros((px.shape[0], 4, 1, 4, 4), dtype=torch.float32)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: raw, mode=lambda: raw))

    lat = encode_vae_latents_qwen_or_standard(_FakeQwenVae(), torch.zeros((1, 3, 64, 64)))
    assert lat.shape == (1, 4, 1, 4, 4)
    assert torch.allclose(lat[:, 0], torch.full((1, 1, 4, 4), -2.0))


def test_cfm_distill_config_masked_loss_and_checkpoint_receipt(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    args = parse_args_with_config(
        ["--config", str(repo_root / "training" / "configs" / "cfm_distill_qwen_image21.yaml")]
    )
    assert args.rank == 32
    assert args.lora_alpha == 16
    assert args.use_dora is True
    assert len(_build_discrete_schedule(args.teacher_num_steps)) == args.teacher_num_steps + 1

    clean = torch.randn((2, 16, 1, 8, 8))
    noise = torch.randn_like(clean)
    s_mask = torch.ones((2, 1, 1, 8, 8))
    s_mask[:, :, :, 2:6, 2:6] = 0.0
    delta = torch.zeros_like(clean, requires_grad=True)

    cfm_out = consistency_distillation_loss(
        student_net=lambda x, t: clean + delta,
        target_net=lambda x, t: clean,
        teacher_v_fn=lambda x, t: noise - clean,
        clean_latent=clean,
        noise=noise,
        t_next=0.5,
        t_curr=0.25,
        spatial_mask=s_mask,
    )
    cfm_out.loss.backward()
    assert delta.grad is not None
    assert float(delta.grad[:, :, :, 2:6, 2:6].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)
    assert float(delta.grad[:, :, :, 0:2, 0:2].abs().sum().item()) > 0.0

    # Verify compare_cfm_steps.py reads real checkpoint metadata cleanly
    sys.path.insert(0, str(repo_root / "scripts" / "training"))
    from compare_cfm_steps import generate_cfm_distillation_receipt

    fake_ckpt = tmp_path / "cfm_ckpt"
    fake_ckpt.mkdir()
    save_file({"w": torch.ones((2, 2))}, str(fake_ckpt / "pytorch_lora_weights.safetensors"))
    receipt_p = tmp_path / "receipt.json"
    receipt = generate_cfm_distillation_receipt(
        config_path=repo_root / "training" / "configs" / "cfm_distill_qwen_image21.yaml",
        output_dir=fake_ckpt,
        receipt_path=receipt_p,
        checkpoint_dir=fake_ckpt,
    )
    assert receipt["verdict"]["artifact_verified"] is True
    assert receipt["checkpoint_verification"]["safetensors_files"] == ["pytorch_lora_weights.safetensors"]


def test_focal_frequency_loss_minimal_edit_schedule_and_meanflow_upgrades() -> None:
    torch.manual_seed(17)
    clean = torch.randn((2, 16, 1, 16, 16), dtype=torch.float32)
    noise = torch.randn_like(clean)
    sigmas = torch.tensor([0.2, 0.35], dtype=torch.float32)
    noisy = (1.0 - sigmas.view(2, 1, 1, 1, 1)) * clean + sigmas.view(2, 1, 1, 1, 1) * noise
    exact_v = noise - clean

    assert float(latent_focal_frequency_loss(exact_v, clean, noisy, sigmas).item()) == pytest.approx(0.0, abs=1e-6)

    mask = torch.ones((2, 1, 1, 16, 16), dtype=torch.float32)
    mask[:, :, :, 4:10, 4:10] = 0.0
    delta = torch.zeros_like(exact_v, requires_grad=True)
    perturbed = exact_v + delta
    ffl = latent_focal_frequency_loss(perturbed, clean, noisy, sigmas, spatial_mask=mask)
    assert float(ffl.item()) >= 0.0

    # Partial minimal-edit horizon sampling stays cleanly in minimal_edit_range when prob=1.0
    u_min = sample_shifted_logit_normal(
        64, image_seq_len=1024, minimal_edit_prob=1.0, minimal_edit_range=(0.05, 0.40)
    )
    assert torch.all((u_min >= 0.05) & (u_min <= 0.40))

    # DiffusionNFT KL trust region + FFL terms populate cleanly
    old_v = exact_v.clone()
    pol_v = (exact_v + 0.25).requires_grad_(True)
    nft_out = diffusion_nft_loss(
        pol_v,
        old_v,
        exact_v,
        torch.tensor([0.9, 0.1]),
        noisy_latent=noisy,
        clean_latent=clean,
        sigmas=sigmas,
        kl_weight=0.05,
        ffl_weight=0.05,
        spatial_mask=mask,
    )
    assert nft_out.kl_term is not None and float(nft_out.kl_term.item()) > 0.0
    assert nft_out.ffl_term is not None and float(nft_out.ffl_term.item()) > 0.0
    nft_out.loss.backward()
    assert pol_v.grad is not None
    assert float(pol_v.grad[:, :, :, 4:10, 4:10].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)

    # iCT adaptive c, RF-Solver 2nd-order Midpoint step, and MeanFlow identity loss
    assert ict_adaptive_huber_c((2, 64, 1, 32, 32), mean_reduction=True) == pytest.approx(0.00054)
    assert ict_adaptive_huber_c((2, 4, 4, 4), mean_reduction=False) == pytest.approx(0.00054 * 8.0)

    x_step = consistency_flow_step(
        clean, t_next=0.8, t_curr=0.4, teacher_v=torch.ones_like(clean), solver="midpoint", teacher_v_mid=torch.full_like(clean, 2.0)
    )
    assert torch.allclose(x_step, clean - 0.8 * torch.ones_like(clean))

    v_inst = torch.ones_like(clean)
    du_dt = torch.full_like(clean, 0.5)
    target_u = v_inst - (0.8 - 0.2) * du_dt
    assert float(meanflow_average_velocity_loss(target_u, v_inst, du_dt, r=0.2, t=0.8).item()) == pytest.approx(0.0, abs=1e-6)


def test_audit_fixes_lora_inference_dpo_mask_s08_guard_and_euler_cfm(tmp_path: Path) -> None:
    # 1. Dynamic LoRA/DoRA rank/alpha/use_dora/use_rslora inference from Stage 1 checkpoints
    ckpt_dora = tmp_path / "stage1_dora_r128"
    ckpt_dora.mkdir()
    save_file(
        {
            "transformer.attn.to_q.lora_A.weight": torch.zeros((128, 3072)),
            "transformer.attn.to_q.lora_B.weight": torch.zeros((3072, 128)),
            "transformer.attn.to_q.lora_magnitude_vector": torch.ones((3072,)),
        },
        str(ckpt_dora / "pytorch_lora_weights.safetensors"),
    )
    (ckpt_dora / "manifest.json").write_text(
        json.dumps({"rank": 128, "lora_alpha": 24, "use_dora": True}), encoding="utf-8"
    )
    r, a, dora, rslora, st = infer_lora_config_from_checkpoint(ckpt_dora, fallback_rank=64, fallback_alpha=32)
    assert (r, a, dora, rslora) == (128, 24, True, True)
    assert "attn.to_q.lora_A.weight" in st

    # Non-DoRA adapter without manifest falls back cleanly to tensor rank & use_dora=False
    ckpt_lora = tmp_path / "stage1_plain_lora_r32"
    ckpt_lora.mkdir()
    save_file(
        {"transformer.attn.to_v.lora_A.weight": torch.zeros((32, 256))},
        str(ckpt_lora / "pytorch_lora_weights.safetensors"),
    )
    (ckpt_lora / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 16, "use_dora": False, "use_rslora": False}), encoding="utf-8"
    )
    r2, a2, dora2, rslora2, _ = infer_lora_config_from_checkpoint(ckpt_lora, fallback_use_dora=True, fallback_use_rslora=True)
    assert (r2, a2, dora2, rslora2) == (32, 16, False, False)

    # 2. apply_exponential_dpo_shift accepts both int seq_len and 5D latent Tensor, matching Qwen sequence packing
    u_in = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    latent_5d = torch.zeros((3, 64, 1, 64, 64), dtype=torch.float32)  # (64*64)//4 == 1024 tokens
    assert torch.allclose(apply_exponential_dpo_shift(u_in, 1024), apply_exponential_dpo_shift(u_in, latent_5d))

    # flow_matching_dpo_loss isolates gradients cleanly away from masked PII regions
    mask = torch.ones((2, 1, 8, 8), dtype=torch.float32)
    mask[:, :, 2:6, 2:6] = 0.0
    p_c = torch.randn((2, 16, 1, 8, 8), requires_grad=True)
    p_r = torch.randn((2, 16, 1, 8, 8), requires_grad=True)
    ref_t = torch.zeros_like(p_c)
    dpo_out = flow_matching_dpo_loss(
        p_c, p_r, ref_t, ref_t, ref_t, ref_t, beta=10.0, fm_anchor_weight=0.05, spatial_mask=mask
    )
    dpo_out.loss.backward()
    assert p_c.grad is not None and p_r.grad is not None
    assert float(p_c.grad[:, :, :, 2:6, 2:6].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)
    assert float(p_r.grad[:, :, :, 2:6, 2:6].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)

    # 3. _try_load_s08_latent rejects unnormalized Stage 8 caches and accepts tagged caches
    s08_dir = tmp_path / "s08_latents"
    s08_dir.mkdir()
    lat_t = torch.zeros((1, 64, 1, 8, 8), dtype=torch.bfloat16)
    lat_c = torch.zeros((1, 64, 1, 8, 8), dtype=torch.bfloat16)
    save_file(
        {"target_latent": lat_t, "condition_latent": lat_c},
        str(s08_dir / "rec_unnorm.safetensors"),
        metadata={"bucket_height": "128", "bucket_width": "128"},
    )
    assert _try_load_s08_latent(s08_dir, "rec_unnorm", 128, 128) is None
    save_file(
        {"target_latent": lat_t, "condition_latent": lat_c},
        str(s08_dir / "rec_norm.safetensors"),
        metadata={"bucket_height": "128", "bucket_width": "128", "latent_normalized": "true"},
    )
    loaded = _try_load_s08_latent(s08_dir, "rec_norm", 128, 128)
    assert loaded is not None and loaded[0].shape == (64, 1, 8, 8)

    # 4. Euler Flow CFM parameterization gives zero loss at exact ground-truth OT velocity
    torch.manual_seed(23)
    c_lat = torch.randn((2, 16, 1, 8, 8))
    n_lat = torch.randn_like(c_lat)
    exact_v = n_lat - c_lat
    euler_out = consistency_distillation_loss(
        student_net=lambda x, t: x - t.to(x.dtype) * exact_v,
        target_net=lambda x, t: x - t.to(x.dtype) * exact_v,
        teacher_v_fn=lambda x, t: exact_v,
        clean_latent=c_lat,
        noise=n_lat,
        t_next=0.75,
        t_curr=0.25,
        euler_flow_parameterization=True,
    )
    assert float(euler_out.loss.item()) == pytest.approx(0.0, abs=1e-6)


def test_rslora_manifest_roundtrip_exif_prompt_cfm_shift_and_sft_base_gate(tmp_path: Path) -> None:
    from krivex_training.polish.dpo_dataset import _constraint_style_prompt
    from krivex_training.polish.precompute_qwen_shards import (
        _synthesize_canny_wireframe,
    )
    from krivex_training.polish.qwen_manifest import (
        BASE_REVISION,
        build_manifest,
        validate_manifest,
    )
    from krivex_training.polish.train_sft_dora import evaluate_base_regression_gate
    from PIL import Image

    # 1. use_rslora survives build_manifest -> validate_manifest -> infer_lora_config_from_checkpoint
    manifest = build_manifest(
        adapter_path=str(tmp_path / "stage1"),
        base_revision=BASE_REVISION,
        dataset_manifest_sha256="d" * 64,
        split_counts={"train": 100, "validation": 10},
        lora_target_modules=["to_q"],
        rank=128,
        lora_alpha=24,
        use_dora=True,
        use_rslora=True,
    )
    assert validate_manifest(manifest)["use_rslora"] is True

    ckpt_rs = tmp_path / "stage1_rslora"
    ckpt_rs.mkdir()
    save_file({"transformer.attn.to_q.lora_A.weight": torch.zeros((128, 64))}, str(ckpt_rs / "pytorch_lora_weights.safetensors"))
    (ckpt_rs / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _, a_rs, _, rslora_flag, _ = infer_lora_config_from_checkpoint(ckpt_rs, fallback_use_rslora=False)
    assert (a_rs, rslora_flag) == (24, True)

    manifest_no_rs = {**manifest, "use_rslora": False}
    (ckpt_rs / "manifest.json").write_text(json.dumps(manifest_no_rs), encoding="utf-8")
    _, _, _, rslora_false, _ = infer_lora_config_from_checkpoint(ckpt_rs, fallback_use_rslora=True)
    assert rslora_false is False

    # 2. _synthesize_canny_wireframe applies EXIF Orientation=6 rotation before edge detection
    raw_im = Image.new("RGB", (400, 600), (245, 245, 245))
    exif = raw_im.getexif()
    exif[274] = 6  # Rotate 90 CW -> visual 600x400
    src_img = tmp_path / "exif_portrait.jpg"
    dst_wf = tmp_path / "exif_wf.png"
    raw_im.save(src_img, exif=exif)
    assert _synthesize_canny_wireframe(src_img, dst_wf) is True
    with Image.open(dst_wf) as wf_out:
        assert wf_out.size == (600, 400)

    # 3. _constraint_style_prompt preserves full normalized multi-component prompts without [:80] cutoff
    long_prompt = (
        "Dark mode SaaS analytics dashboard with left sidebar navigation, "
        "four KPI metric cards along the top row, time-series revenue chart, "
        "and crisp typography inside primary export CTA button"
    )
    assert len(long_prompt) > 120
    pair_obj = type("P", (), {"prompt": long_prompt, "style": None, "tag": None})()
    anchored = _constraint_style_prompt(pair_obj)
    assert "primary export CTA button" in anchored

    # 4. Shifted CFM discrete schedule stays bounded and non-uniformly emphasizes mid/high-noise MMDiT steps
    lin = _build_discrete_schedule(16)
    sh = _build_discrete_schedule(16, shift_mu=0.8)
    assert sh[0] == 0.0 and sh[-1] == 1.0 and len(sh) == 17
    assert all(sh[i] < sh[i + 1] for i in range(len(sh) - 1))
    assert sh[8] > lin[8]

    # 5. SFT anti-degradation gate detects improvement vs regression relative to zero-shot base
    ok_gate = evaluate_base_regression_gate(0.4200, 0.3650)
    assert ok_gate["improved_over_base"] is True and ok_gate["delta_vs_base_fm"] < 0.0
    bad_gate = evaluate_base_regression_gate(0.4200, 0.4550)
    assert bad_gate["improved_over_base"] is False and bad_gate["delta_vs_base_fm"] > 0.0


def test_stage8_sweet_spot_bucket_parity_peft_config_save_and_cfm_discovery(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from data_forge.stages.s08_encoding import _QWEN_ASPECT_BUCKETS, _pick_qwen_bucket
    from krivex_training.polish.dora_sota import save_peft_adapter_config_if_missing
    from krivex_training.polish.qwen_buckets import SWEET_SPOT_UI_BUCKETS, pick_bucket
    from krivex_training.polish.train_cfm_distill import (
        _DEFAULT_TEACHER_LORA_CANDIDATES,
    )

    # 1. Stage 8 encoding buckets & selection match training SWEET_SPOT_UI_BUCKETS 1:1
    assert _QWEN_ASPECT_BUCKETS == SWEET_SPOT_UI_BUCKETS
    for h, w in [(2400, 1080), (2160, 3840), (2600, 1000), (1754, 1240), (900, 1440)]:
        assert _pick_qwen_bucket(h, w) == pick_bucket(h, w, SWEET_SPOT_UI_BUCKETS)

    # 2. Shared helper writes PEFT adapter_config.json when absent and preserves existing files
    fake_unwrapped = SimpleNamespace(
        peft_config={
            "default": SimpleNamespace(
                r=128,
                lora_alpha=24,
                use_dora=True,
                use_rslora=True,
                target_modules={"to_q", "to_v"},
            )
        }
    )
    out_p = save_peft_adapter_config_if_missing(tmp_path, fake_unwrapped, adapter_name="default")
    assert out_p is not None and out_p.is_file()
    saved_cfg = json.loads(out_p.read_text(encoding="utf-8"))
    assert (saved_cfg["r"], saved_cfg["lora_alpha"], saved_cfg["use_dora"], saved_cfg["use_rslora"]) == (128, 24, True, True)

    # 3. Stage 3 auto-discovery prioritizes real Stage 2 output dirs before Stage 1
    assert "./checkpoints/polish_qwen_image21_nft/final" in _DEFAULT_TEACHER_LORA_CANDIDATES
    assert "./checkpoints/polish_qwen_image21_dpo/final" in _DEFAULT_TEACHER_LORA_CANDIDATES
    assert _DEFAULT_TEACHER_LORA_CANDIDATES.index("./checkpoints/polish_qwen_image21_nft/final") < _DEFAULT_TEACHER_LORA_CANDIDATES.index("./checkpoints/qwen_image21_lora/final")


def test_precompute_relocated_manifest_fallback_and_cfm_probe_shapes(tmp_path: Path) -> None:
    from krivex_training.polish.precompute_qwen_shards import (
        _load_receipt_and_db_annotations,
    )
    from krivex_training.polish.train_cfm_distill import _build_cfm_img_shapes_and_mask

    ds_dir = tmp_path / "relocated_pairs"
    ds_dir.mkdir(parents=True)
    # Receipt points to an unreachable mount path, while local dataset_dir/manifest.jsonl exists
    (ds_dir / "dataset_receipt.json").write_text(
        json.dumps({"manifest_path": "/unmounted/old/box/manifest.jsonl"}),
        encoding="utf-8",
    )
    (ds_dir / "manifest.jsonl").write_text(
        json.dumps(
            {
                "record_id": "rec-reloc-1",
                "pii_detections": ["face_detected_at_10_10_50_50"],
                "expected_texts": ["Pay Now"],
                "expected_regions": [{"bbox": [0.1, 0.2, 0.3, 0.1], "coord_format": "xywh"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ann = _load_receipt_and_db_annotations(ds_dir)
    assert "rec-reloc-1" in ann
    assert ann["rec-reloc-1"]["pii_detections"] == ["face_detected_at_10_10_50_50"]
    assert ann["rec-reloc-1"]["expected_texts"] == ["Pay Now"]

    # CFM shapes & mask helper matches Qwen-Image-2.1 2-image packed topology (lh=64, lw=64 -> 1024 slots)
    cond_slots = 1024
    ipm = torch.ones((2, cond_slots), dtype=torch.bool)
    shapes, img_mask = _build_cfm_img_shapes_and_mask(64, 64, ipm)
    assert shapes == [[(1, 64, 64), (1, 64, 64)], [(1, 64, 64), (1, 64, 64)]]
    assert tuple(img_mask.shape) == (2, 2048)


def test_load_lora_adapter_into_transformer_and_lazy_s08_vae_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from krivex_training.polish.dora_sota import load_lora_adapter_into_transformer
    from krivex_training.polish.precompute_qwen_shards import run_precompute

    # 1. Explicit PEFT adapter load preserves use_dora=True and use_rslora=True on matching Linear modules
    from peft import inject_adapter_in_model

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(16, 16)
            self.to_v = nn.Linear(16, 16)

    class _ToyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block0 = _ToyBlock()

        def add_adapter(self, adapter_config, adapter_name: str = "default") -> None:
            inject_adapter_in_model(adapter_config, self, adapter_name=adapter_name)

        def set_adapter(self, adapter_name: str) -> None:
            for mod in self.modules():
                if hasattr(mod, "set_adapter") and mod is not self:
                    mod.set_adapter(adapter_name)

    toy = _ToyTransformer()
    ckpt_dir = tmp_path / "dora_rslora_ckpt"
    ckpt_dir.mkdir()
    save_file(
        {
            "transformer.block0.to_q.lora_A.weight": torch.ones((4, 16)) * 0.25,
            "transformer.block0.to_q.lora_B.weight": torch.ones((16, 4)) * 0.5,
            "transformer.block0.to_q.lora_magnitude_vector": torch.full((16,), 2.0),
        },
        str(ckpt_dir / "pytorch_lora_weights.safetensors"),
    )
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8, "use_dora": True, "use_rslora": True}), encoding="utf-8"
    )
    r, a, dora, rslora = load_lora_adapter_into_transformer(toy, ckpt_dir, adapter_name="default")
    assert (r, a, dora, rslora) == (4, 8, True, True)
    assert toy.peft_config["default"].use_dora is True
    assert toy.peft_config["default"].use_rslora is True
    assert float(toy.block0.to_q.lora_magnitude_vector["default"].weight.mean().item()) == pytest.approx(2.0)

    # 2. run_precompute skips AutoencoderKLQwenImage21 instantiation when 100% of latents hit reuse_s08_latents_dir
    ds_dir = tmp_path / "qwen_pairs"
    (ds_dir / "train").mkdir(parents=True)
    cond_img = ds_dir / "train" / "condition_rec1.png"
    tgt_img = ds_dir / "train" / "target_rec1.png"
    Image.new("RGB", (512, 512), (240, 240, 240)).save(cond_img)
    Image.new("RGB", (512, 512), (20, 40, 80)).save(tgt_img)
    (ds_dir / "train" / "metadata.jsonl").write_text(
        json.dumps(
            {
                "pair_id": "rec1",
                "split": "train",
                "source_dataset": "crello",
                "caption": "Dark pricing card UI",
                "condition_image": "condition_rec1.png",
                "image": "target_rec1.png",
                "condition_sha256": "c1",
                "target_sha256": "t1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    reuse_dir = tmp_path / "s08_latents"
    reuse_dir.mkdir()
    save_file(
        {
            "target_latent": torch.zeros((1, 64, 1, 64, 64), dtype=torch.bfloat16),
            "condition_latent": torch.ones((1, 64, 1, 64, 64), dtype=torch.bfloat16),
        },
        str(reuse_dir / "rec1.safetensors"),
        metadata={"bucket_height": "1024", "bucket_width": "1024", "latent_normalized": "true"},
    )

    fake_diff = tmp_path / "diffusers"
    trainer_rel = fake_diff / "examples" / "dreambooth" / "train_dreambooth_lora_qwenimage21_img2img.py"
    trainer_rel.parent.mkdir(parents=True)
    trainer_rel.write_text("# QwenImage21Pipeline cond_image_column image_column --use_dora use_dora\n")

    import krivex_training.polish.precompute_qwen_shards as precompute_mod

    monkeypatch.setattr(precompute_mod, "_ensure_diffusers_on_path", lambda *_a, **_kw: None)

    class _FailIfCalledVae:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise AssertionError("VAE must not be loaded when all records hit reuse_s08_latents_dir")

    class _FakeTextPipeline:
        prompt_template_ti2i = "{}"
        _drop_idx = 0
        _img_token_id = 99
        processor = object()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class _FakeQwenVL:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def requires_grad_(self, *_a, **_kw):
            return self

        def eval(self):
            return self

        def to(self, *_a, **_kw):
            return self

    diffusers_stub = SimpleNamespace(
        AutoencoderKLQwenImage21=_FailIfCalledVae,
        QwenImage21Pipeline=_FakeTextPipeline,
    )
    transformers_stub = SimpleNamespace(Qwen3VLForConditionalGeneration=_FakeQwenVL)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers_stub)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    # Minimal mock prompt encoder producing exact 1024-slot mask for 1024x1024 bucket
    monkeypatch.setattr(
        precompute_mod,
        "encode_paired_prompts_batch",
        lambda **_kw: [(torch.zeros((1040, 8), dtype=torch.bfloat16), torch.cat([torch.ones(1024, dtype=torch.bool), torch.zeros(16, dtype=torch.bool)]), 1024, 1040)],
    )

    cache_out = run_precompute(
        dataset_dir=ds_dir,
        cache_dir=tmp_path / "out_cache",
        diffusers_dir=fake_diff,
        reuse_s08_latents_dir=reuse_dir,
        buckets=[(1024, 1024)],
    )
    idx_data = json.loads(cache_out.read_text(encoding="utf-8"))
    assert len(idx_data["items"]) == 1
    assert (cache_out.parent / idx_data["items"][0]["shard_rel"]).is_file()


def test_verifiable_rewards_dark_wireframe_polarity_and_reordered_ocr(tmp_path: Path) -> None:
    from krivex_training.polish.verifiable_rewards import (
        score_layout_and_wireframe_adherence,
        score_ocr_exactness,
    )

    # 1. Dark-mode wireframe (#0F172A bg + bright card outline) vs flat dark render vs aligned card render
    cond_dark = Image.new("RGB", (256, 256), (15, 23, 42))
    draw_c = ImageDraw.Draw(cond_dark)
    draw_c.rectangle((32, 32, 224, 160), outline=(226, 232, 240), width=3)

    flat_render = Image.new("RGB", (256, 256), (15, 23, 42))
    aligned_render = Image.new("RGB", (256, 256), (18, 24, 38))
    draw_r = ImageDraw.Draw(aligned_render)
    draw_r.rectangle((32, 32, 224, 160), fill=(30, 41, 59), outline=(255, 255, 255), width=2)

    _, flat_align = score_layout_and_wireframe_adherence(flat_render, cond_image=cond_dark)
    _, aligned_align = score_layout_and_wireframe_adherence(aligned_render, cond_image=cond_dark)
    assert aligned_align > 0.70 and flat_align < 0.05

    # 2. Order-invariant OCR matching does not collapse when RapidOCR scans boxes in permuted order
    dummy_img = Image.new("RGB", (64, 64), (255, 255, 255))
    score_reordered = score_ocr_exactness(
        dummy_img,
        expected_texts=["Sign In", "Email Address", "Password"],
        ocr_fn=lambda _arr: [("Password", 0.99), ("Sign In", 0.98), ("Email Address", 0.97)],
    )
    assert score_reordered >= 0.70

    # 3. run_evaluation resolves validation/{condition,target}_<id>.png from prepare_qwen_pairs manifest copies
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "eval"))
    from run_evaluation import load_heldout_manifest_records

    pairs_dir = tmp_path / "polish_qwen_image21_pairs"
    (pairs_dir / "validation").mkdir(parents=True)
    Image.new("RGB", (64, 64), (240, 240, 240)).save(pairs_dir / "validation" / "condition_val1.png")
    Image.new("RGB", (64, 64), (20, 40, 60)).save(pairs_dir / "validation" / "target_val1.png")
    m_path = pairs_dir / "manifest.jsonl"
    m_path.write_text(
        json.dumps(
            {
                "record_id": "val1",
                "split": "validation",
                "condition_image": "conditions/val1.png",
                "target_image": "targets/val1.png",
                "caption": "Billing summary card",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_heldout_manifest_records(m_path, limit=10)
    assert len(loaded["wireframes"]) == 1
    assert loaded["wireframes"][0].name == "condition_val1.png"
    assert loaded["targets"][0].name == "target_val1.png"



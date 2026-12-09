"""Comprehensive unit tests for Linux-native SOTA SFT DoRA modules and contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from krivex_training.polish.dora_sota import (
    CpuEmaShadow,
    apply_exponential_flow_shift,
    apply_post_encoding_text_dropout,
    build_loraplus_dora_param_groups,
    compute_dynamic_flow_shift_mu,
    latent_sobel_edge_loss,
    sample_shifted_logit_normal,
)
from krivex_training.polish.precompute_qwen_shards import (
    _extract_user_text_span,
    build_cache_index,
    compute_sample_cache_key,
    load_manifest_records,
)
from krivex_training.polish.qwen_buckets import (
    SWEET_SPOT_UI_BUCKETS,
    format_buckets_string,
    parse_buckets_string,
    pick_bucket,
    resize_and_crop_pair,
)
from krivex_training.polish.qwen_trainer_contract import (
    MODEL_ID,
    MODEL_REVISION,
    build_accelerate_command,
    prepare_trainer_config,
)
from krivex_training.polish.train_preflight import preflight
from krivex_training.polish.train_sft_dora import (
    BucketShardSampler,
    PrecomputedShardDataset,
    build_parser,
    collate_shard_batch,
)
from PIL import Image
from safetensors.torch import save_file
from torch import nn


def _valid_base_config(tmp_path: Path, **overrides) -> dict:
    ds_dir = tmp_path / "polish_pairs"
    cache_dir = tmp_path / "qwen_cache"
    cfg = {
        "trainer_backend": "krivex_sft_dora",
        "diffusers_dir": str(tmp_path / "diffusers"),
        "pretrained_model_name_or_path": MODEL_ID,
        "pretrained_model_revision": MODEL_REVISION,
        "dataset_name": str(ds_dir),
        "cache_dir": str(cache_dir),
        "instance_prompt": "a polished production UI screen",
        "cond_image_column": "condition_image",
        "image_column": "image",
        "caption_column": "caption",
        "output_dir": str(tmp_path / "ckpt"),
        "resolution": 1024,
        "use_aspect_ratio_buckets": True,
        "aspect_ratio_buckets": format_buckets_string(SWEET_SPOT_UI_BUCKETS),
        "center_crop": True,
        "random_flip": False,
        "train_batch_size": 16,
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": True,
        "use_flex_attention": True,
        "compile_blocks": True,
        "compile_mode": "default",
        "pad_prompt_multiple": 64,
        "dataloader_num_workers": 4,
        "rank": 128,
        "lora_alpha": 24,
        "use_dora": True,
        "use_rslora": True,
        "lora_dropout": 0.0,
        "lora_layers": "to_q,to_k,to_v,to_out.0",
        "learning_rate": 8e-5,
        "loraplus_lr_ratio": 4.0,
        "magnitude_lr_scale": 1.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_weight_decay": 0.01,
        "magnitude_weight_decay": 0.0,
        "adam_epsilon": 1e-8,
        "max_grad_norm": 1.0,
        "lr_scheduler": "cosine",
        "lr_warmup_steps": 200,
        "max_train_steps": 2800,
        "mixed_precision": "bf16",
        "allow_tf32": True,
        "cache_latents": True,
        "caption_dropout": 0.1,
        "weighting_scheme": "logit_normal",
        "logit_mean": 0.0,
        "logit_std": 1.0,
        "dynamic_flow_shift": True,
        "edge_loss_weight": 0.05,
        "edge_loss_sigma_cutoff": 0.55,
        "ema_decay": 0.999,
        "ema_warmup_steps": 500,
        "eval_every_steps": 250,
        "val_batches": 24,
        "checkpointing_steps": 500,
        "checkpoints_total_limit": 6,
        "pipeline_class": "QwenImage21Pipeline",
        "conditioning_contract": "image_conditioned_edit",
        "base_weights_frozen": True,
    }
    cfg.update(overrides)
    return cfg


def test_sweet_spot_ui_buckets_geometry_and_roundtrip() -> None:
    assert len(SWEET_SPOT_UI_BUCKETS) == 12
    assert len(set(SWEET_SPOT_UI_BUCKETS)) == 12
    for bh, bw in SWEET_SPOT_UI_BUCKETS:
        assert bh > 0 and bw > 0
        assert bh % 32 == 0 and bw % 32 == 0
        assert 1_000_000 <= bh * bw <= 1_100_000

    encoded = format_buckets_string(SWEET_SPOT_UI_BUCKETS)
    assert parse_buckets_string(encoded) == list(SWEET_SPOT_UI_BUCKETS)

    with pytest.raises(ValueError, match="multiples of 32"):
        parse_buckets_string("1000,1024")
    with pytest.raises(ValueError, match="height,width"):
        parse_buckets_string("1024")


def test_pick_bucket_and_deterministic_center_crop() -> None:
    buckets = list(SWEET_SPOT_UI_BUCKETS)
    assert pick_bucket(1080, 1920, buckets) == (768, 1376)
    assert pick_bucket(1920, 1080, buckets) == (1376, 768)
    assert pick_bucket(1024, 1024, buckets) == (1024, 1024)
    assert pick_bucket(2400, 1080, buckets) == (1504, 672)

    tgt = Image.new("RGBA", (1920, 1080), (10, 20, 30, 255))
    cond = Image.new("RGBA", (1920, 1080), (255, 255, 255, 255))
    # Put an asymmetric red marker on the left side to assert no horizontal flip occurs
    for y in range(200, 300):
        for x in range(300, 400):
            tgt.putpixel((x, y), (240, 10, 10, 255))

    fit_tgt_1, fit_cond_1 = resize_and_crop_pair(tgt, cond, (768, 1376), center_crop=True)
    fit_tgt_2, fit_cond_2 = resize_and_crop_pair(tgt, cond, (768, 1376), center_crop=True)
    assert fit_tgt_1.size == (1376, 768)
    assert fit_cond_1.size == (1376, 768)
    assert fit_tgt_1.tobytes() == fit_tgt_2.tobytes()
    assert fit_cond_1.tobytes() == fit_cond_2.tobytes()
    # Left half keeps the marker (never flipped right)
    left_px = fit_tgt_1.getpixel((int(350 * 768 / 1080), int(250 * 768 / 1080)))
    assert left_px[0] > 180


def test_dynamic_flow_shift_and_logit_normal_sampling() -> None:
    mu_small = compute_dynamic_flow_shift_mu(256)
    mu_large = compute_dynamic_flow_shift_mu(4096)
    assert mu_small == pytest.approx(0.5)
    assert mu_large > mu_small

    u = torch.linspace(0.05, 0.95, 19)
    sig_small = apply_exponential_flow_shift(u, mu_small)
    sig_large = apply_exponential_flow_shift(u, mu_large)
    assert torch.all(sig_large > sig_small)
    assert torch.all(torch.diff(sig_large) > 0)

    gen = torch.Generator().manual_seed(123)
    samples = sample_shifted_logit_normal(32, image_seq_len=4096, generator=gen)
    assert samples.shape == (32,)
    assert torch.all((samples > 0.0) & (samples < 1.0))


def test_post_encoding_text_dropout_preserves_vision_slots() -> None:
    bsz, seq_len, dim = 2, 12, 8
    embeds = torch.ones((bsz, seq_len, dim), dtype=torch.float32)
    mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    mask[:, -2:] = False  # simulate right padding

    # Tokens [0..1] system/prefix, [2..5] <image> slots, [6..9] user text
    spans = [(6, 10), (6, 9)]

    kept_e, kept_m = apply_post_encoding_text_dropout(embeds, mask, spans, dropout_prob=0.0)
    assert torch.equal(kept_e, embeds)
    assert torch.equal(kept_m, mask)

    dropped_e, dropped_m = apply_post_encoding_text_dropout(embeds, mask, spans, dropout_prob=1.0)
    # Prefix + vision tokens remain untouched
    assert torch.equal(dropped_e[:, :6], torch.ones((bsz, 6, dim)))
    assert torch.equal(dropped_m[:, :6], torch.ones((bsz, 6), dtype=torch.bool))
    # User text spans are zeroed + masked out
    assert torch.equal(dropped_e[0, 6:10], torch.zeros((4, dim)))
    assert torch.equal(dropped_m[0, 6:10], torch.zeros((4,), dtype=torch.bool))
    assert torch.equal(dropped_e[1, 6:9], torch.zeros((3, dim)))
    assert torch.equal(dropped_e[1, 9:10], torch.ones((1, dim)))


def test_latent_sobel_edge_loss_exact_zero_gating_and_gradients() -> None:
    torch.manual_seed(7)
    clean = torch.randn((2, 16, 1, 16, 16), dtype=torch.float32)
    noise = torch.randn_like(clean)

    sig_low = torch.tensor([0.2, 0.4], dtype=torch.float32)
    s_view = sig_low.view(2, 1, 1, 1, 1)
    noisy = (1.0 - s_view) * clean + s_view * noise
    exact_v = (noise - clean).clone().requires_grad_(True)

    zero_loss = latent_sobel_edge_loss(exact_v, clean, noisy, sig_low, sigma_cutoff=0.55)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-6)

    perturbed_v = (exact_v.detach() + 0.5).requires_grad_(True)
    pos_loss = latent_sobel_edge_loss(perturbed_v, clean, noisy, sig_low, sigma_cutoff=0.55)
    assert float(pos_loss.item()) > 0.0
    pos_loss.backward()
    assert perturbed_v.grad is not None and float(perturbed_v.grad.abs().sum().item()) > 0.0

    # Above cutoff returns exact zero
    sig_high = torch.tensor([0.8, 0.95], dtype=torch.float32)
    gated = latent_sobel_edge_loss(perturbed_v.detach(), clean, noisy, sig_high, sigma_cutoff=0.55)
    assert float(gated.item()) == pytest.approx(0.0, abs=1e-7)


def test_loraplus_dora_param_groups_and_cpu_ema_roundtrip(tmp_path: Path) -> None:
    from peft import LoraConfig, get_peft_model

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(32, 32, bias=False)
            self.norm = nn.LayerNorm(32)

    base = _ToyBlock()
    base.requires_grad_(False)
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=4,
            target_modules=["to_q"],
            use_dora=True,
            use_rslora=True,
        ),
    )

    groups = build_loraplus_dora_param_groups(
        peft_model,
        base_lr=1e-4,
        loraplus_lr_ratio=4.0,
        weight_decay=0.01,
        magnitude_weight_decay=0.0,
    )
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"lora_A", "lora_B_loraplus", "dora_magnitude_nodecay"}
    assert by_name["lora_A"]["lr"] == pytest.approx(1e-4)
    assert by_name["lora_A"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["lora_B_loraplus"]["lr"] == pytest.approx(4e-4)
    assert by_name["lora_B_loraplus"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["dora_magnitude_nodecay"]["lr"] == pytest.approx(1e-4)
    assert by_name["dora_magnitude_nodecay"]["weight_decay"] == pytest.approx(0.0)
    assert all(p.ndim == 1 for p in by_name["dora_magnitude_nodecay"]["params"])

    ema = CpuEmaShadow(peft_model, decay=0.999, warmup_steps=500)
    assert ema.current_decay(0) < ema.current_decay(100) < ema.current_decay(500)
    assert ema.current_decay(500) == pytest.approx(0.999)

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    orig_snapshot = [p.detach().clone() for p in trainable]
    with torch.no_grad():
        for p in trainable:
            p.add_(1.0)
    ema.update(step=10)
    changed_snapshot = [p.detach().clone() for p in trainable]

    ckpt_ema = tmp_path / "ema_shadow.pt"
    ema.save_state_dict(ckpt_ema)

    ema.swap_in()
    for orig, swapped in zip(orig_snapshot, trainable):
        assert not torch.equal(orig, swapped)
    ema.restore()
    for changed, restored in zip(changed_snapshot, trainable):
        assert torch.equal(changed, restored)

    fresh_ema = CpuEmaShadow(peft_model, decay=0.999, warmup_steps=500)
    assert fresh_ema.load_state_dict(ckpt_ema) is True
    for key in ema._shadow:
        assert torch.allclose(fresh_ema._shadow[key], ema._shadow[key])


def test_precompute_cache_dedup_and_span_extraction(tmp_path: Path) -> None:
    ds_dir = tmp_path / "polish_pairs"
    for split in ("train", "validation"):
        (ds_dir / split / "images").mkdir(parents=True, exist_ok=True)
    img_w = Image.new("RGBA", (1920, 1080), (10, 20, 30, 255))
    img_c = Image.new("RGBA", (1920, 1080), (255, 255, 255, 255))
    t_path = ds_dir / "train" / "images" / "ui1.png"
    c_path = ds_dir / "train" / "images" / "wire1.png"
    v_t = ds_dir / "validation" / "images" / "val_ui1.png"
    v_c = ds_dir / "validation" / "images" / "val_wire1.png"
    for p, im in [(t_path, img_w), (c_path, img_c), (v_t, img_w), (v_c, img_c)]:
        im.save(p)

    train_rows = [
        {
            "pair_id": "rec1_rep1",
            "split": "train",
            "source_dataset": "figma2code",
            "condition_image": "images/wire1.png",
            "image": "images/ui1.png",
            "caption": "Create a billing pricing card UI",
            "condition_sha256": "condhash1",
            "target_sha256": "tgthash1",
        },
        {
            "pair_id": "rec1_rep2",
            "split": "train",
            "source_dataset": "figma2code",
            "condition_image": "images/wire1.png",
            "image": "images/ui1.png",
            "caption": "Create a billing pricing card UI",
            "condition_sha256": "condhash1",
            "target_sha256": "tgthash1",
        },
    ]
    val_rows = [
        {
            "pair_id": "val1",
            "split": "validation",
            "source_dataset": "figma2code",
            "condition_image": "images/val_wire1.png",
            "image": "images/val_ui1.png",
            "caption": "Different prompt on val",
            "condition_sha256": "condhash2",
            "target_sha256": "tgthash2",
        }
    ]
    (ds_dir / "train" / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    (ds_dir / "validation" / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8"
    )

    loaded = load_manifest_records(ds_dir)
    items, unique = build_cache_index(loaded, buckets=list(SWEET_SPOT_UI_BUCKETS), center_crop=True)
    assert len(items) == 3
    assert len(unique) == 2  # rec1_rep1 + rec1_rep2 deduplicated cleanly
    assert all(it["bucket_h"] == 768 and it["bucket_w"] == 1376 for it in items)

    k1 = compute_sample_cache_key("a", "b", "cap", (768, 1376), center_crop=True)
    k2 = compute_sample_cache_key("a", "b", "cap", (768, 1376), center_crop=False)
    assert k1 != k2

    # Test _extract_user_text_span: drop_idx=3, vision_end=99, im_end=100, img_pad=88
    unpadded = torch.tensor([1, 2, 3, 50, 88, 88, 99, 200, 201, 202, 100, 10], dtype=torch.long)
    img_mask = unpadded[3:] == 88
    t_start, t_end = _extract_user_text_span(
        unpadded, drop_idx=3, vision_end_id=99, im_end_id=100, image_pad_mask_sliced=img_mask
    )
    assert (t_start, t_end) == (4, 7)
    assert torch.equal(unpadded[3:][t_start:t_end], torch.tensor([200, 201, 202]))


def test_shard_dataset_bucket_sampler_and_collate_quantization(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    (cache_dir / "tensors" / "aa").mkdir(parents=True, exist_ok=True)
    items = []
    for idx, (bh, bw, seq_len) in enumerate([(768, 1376, 70), (768, 1376, 85), (1024, 1024, 90)]):
        rel = f"tensors/aa/s{idx}.safetensors"
        ipm = torch.zeros((seq_len,), dtype=torch.uint8)
        ipm[:12] = 1
        save_file(
            {
                "target_latent": torch.randn((4, 1, 8, 8), dtype=torch.bfloat16),
                "condition_latent": torch.randn((4, 1, 8, 8), dtype=torch.bfloat16),
                "prompt_embeds": torch.randn((seq_len, 16), dtype=torch.bfloat16),
                "image_pad_mask": ipm,
            },
            str(cache_dir / rel),
            metadata={"bucket_h": str(bh), "bucket_w": str(bw), "text_start": "13", "text_end": "25"},
        )
        items.append({"pair_id": f"p{idx}", "split": "train", "bucket_h": bh, "bucket_w": bw, "shard_rel": rel})

    (cache_dir / "shard_index.json").write_text(json.dumps({"items": items}), encoding="utf-8")

    ds = PrecomputedShardDataset(cache_dir, split="train")
    sampler = BucketShardSampler(ds, batch_size=2, drop_last=True, shuffle=False)
    batches = list(sampler)
    assert len(batches) == 1
    assert batches[0] == [0, 1]

    collated = collate_shard_batch([ds[i] for i in batches[0]], pad_prompt_multiple=64)
    assert collated["prompt_embeds"].shape == (2, 128, 16)  # ceil(85/64)*64 = 128
    assert collated["prompt_embeds_mask"][0, 70:].sum() == 0
    assert collated["prompt_embeds_mask"][1, :85].all()
    assert collated["user_text_spans"] == [(13, 25), (13, 25)]


def test_trainer_contract_preflight_and_production_yaml_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_diff = _valid_base_config(tmp_path, trainer_backend="diffusers", caption_dropout=0.10)
    with pytest.raises(ValueError, match="caption_dropout > 0"):
        prepare_trainer_config(cfg_diff)

    cfg_sft = _valid_base_config(tmp_path, trainer_backend="krivex_sft_dora")
    ds_dir = Path(cfg_sft["dataset_name"])
    ds_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_sft), encoding="utf-8")

    monkeypatch.setattr(
        "krivex_training.polish.train_preflight.verify_diffusers_checkout",
        lambda d: (Path(d) / "stub.py", False),
    )
    monkeypatch.setattr(
        "krivex_training.polish.train_preflight.audit_prepared_dataset",
        lambda d: {"split_counts": {"train": 10, "validation": 2}, "columns": ["image", "condition_image"]},
    )

    _, _, dirty = preflight(cfg_path, dry_run=True)
    assert dirty is False
    dry_out = json.loads(capsys.readouterr().out.strip())
    assert dry_out["status"] == "preflight_ok"
    assert dry_out["trainer_backend"] == "krivex_sft_dora"
    assert dry_out["shard_cache_ready"] is False

    # Strict mode blocks launch when shard_index.json is missing
    with pytest.raises(ValueError, match="Precomputed NVMe shard cache missing"):
        preflight(cfg_path, dry_run=False)

    # Write shard_index.json and re-check readiness
    cache_dir = Path(cfg_sft["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "shard_index.json").write_text('{"items": [{"split": "train"}]}', encoding="utf-8")
    _, cmd_out, _ = preflight(cfg_path, dry_run=False)
    ready_out = json.loads(capsys.readouterr().out.strip())
    assert ready_out["shard_cache_ready"] is True
    assert "krivex_training.polish.train_sft_dora" in cmd_out
    assert "--no_random_flip" in cmd_out

    # Real production YAMLs roundtrip cleanly into train_sft_dora CLI parser
    repo_root = Path(__file__).resolve().parents[2]
    for name, exp_rank, exp_steps in [
        ("polish_qwen_image21_lora_a6000_max.yaml", 128, 2800),
        ("polish_qwen_image21_lora.yaml", 64, 4400),
    ]:
        raw = yaml.safe_load((repo_root / "training" / "configs" / name).read_text(encoding="utf-8"))
        cmd = build_accelerate_command(raw, diffusers_dir=raw["diffusers_dir"])
        m_idx = cmd.index("-m")
        parsed = build_parser().parse_args(cmd[m_idx + 2 :])
        assert parsed.rank == exp_rank
        assert parsed.max_train_steps == exp_steps
        assert parsed.use_dora is True
        assert parsed.use_rslora is True
        assert parsed.random_flip is False
        assert parsed.center_crop is True
        assert len(parsed.aspect_ratio_buckets.split(";")) == 12

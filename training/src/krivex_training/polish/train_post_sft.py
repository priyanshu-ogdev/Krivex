"""Unified Linux Post-SFT Alignment Trainer: Verifiable DiffusionNFT & Rollout Flow-DPO.

Consumes the converged Stage 1 SFT DoRA adapter + NVMe shard cache and executes:
1. Rollout & Deterministic Verification Phase (no AI-judge RLHF loop; PRD §6 compliant):
   Generates `G` candidate renders per UI wireframe/caption prompt using `QwenImage21Pipeline`,
   scores each render deterministically on OCR legibility/CER (`rapidocr_onnxruntime`),
   Layout IoU + wireframe edge adherence, and high-frequency sharpness/seam continuity,
   computes Pref-GRPO group-relative optimality `r in [0, 1]` (plus optional anchor targets),
   and encodes rollouts once to fast NVMe `.safetensors` shards.
2. Single-Transformer Forward Policy Optimization Phase:
   Loads ONE `QwenImage21Transformer2DModel` (~14 GB BF16) with `"sft_ref"` (frozen SFT) and
   `"policy"` (trainable DoRA/rsLoRA), toggles adapters cleanly in-place, and trains using
   either `diffusion_nft_loss` (ICLR 2026 Oral, default) or paired `flow_matching_dpo_loss`.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import logging
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from .dora_sota import (
    CpuEmaShadow,
    build_loraplus_dora_param_groups,
    infer_lora_config_from_checkpoint,
    load_lora_adapter_into_transformer,
    resolve_lora_target_modules,
    sample_shifted_logit_normal,
    save_peft_adapter_config_if_missing,
)
from .dpo_loss import flow_matching_dpo_loss
from .post_sft_algs import (
    diffusion_nft_loss,
    pref_grpo_group_optimality,
    select_best_worst_pair,
    summarize_group_rewards,
)
from .qwen_buckets import _cover_resize_and_crop
from .qwen_manifest import write_manifest
from .qwen_trainer_contract import (
    MODEL_ID,
    MODEL_REVISION,
    audit_prepared_dataset,
    verify_diffusers_checkout,
)
from .verifiable_rewards import VerifiableRewardEngine

log = logging.getLogger("krivex_training.polish.train_post_sft")


def _add_bool_flag(parser: argparse.ArgumentParser, name: str, *, default: bool) -> None:
    hy = name.replace("_", "-")
    un = name.replace("-", "_")
    pos = list(dict.fromkeys([f"--{hy}", f"--{un}"]))
    neg = list(dict.fromkeys([f"--no-{hy}", f"--no_{un}"]))
    parser.add_argument(*pos, dest=un, action="store_true", default=default)
    parser.add_argument(*neg, dest=un, action="store_false")


class RolloutShardDataset(Dataset):
    """Dataset over verified rollout shards (single candidates for NFT or chosen/rejected for DPO)."""

    def __init__(self, rollout_dir: str | Path, *, mode: str = "nft") -> None:
        self.root = Path(rollout_dir).resolve()
        self.mode = mode
        meta_path = self.root / "rollout_index.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"rollout_index.json not found under {self.root}")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_items = payload.get("items", [])
        if mode == "dpo_rollout":
            # Build pairs from grouped items matching same prompt_key
            by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in raw_items:
                by_group[str(it["group_key"])].append(it)
            self.items: list[dict[str, Any]] = []
            for group in by_group.values():
                rollouts = [g for g in group if not g.get("is_anchor", False)]
                if len(rollouts) < 2:
                    continue
                wi, li, margin = select_best_worst_pair([float(r["raw_reward"]) for r in rollouts])
                if wi == li:
                    continue
                self.items.append(
                    {
                        "chosen": rollouts[wi],
                        "rejected": rollouts[li],
                        "margin": margin,
                        "bucket_h": int(rollouts[wi]["bucket_h"]),
                        "bucket_w": int(rollouts[wi]["bucket_w"]),
                    }
                )
        else:
            self.items = list(raw_items)
        if not self.items:
            raise ValueError(f"No valid rollout entries found in {meta_path} for mode={mode}")

        self.buckets: list[tuple[int, int]] = []
        self.bucket_indices: list[int] = []
        bmap: dict[tuple[int, int], int] = {}
        for it in self.items:
            bhw = (int(it["bucket_h"]), int(it["bucket_w"]))
            if bhw not in bmap:
                bmap[bhw] = len(self.buckets)
                self.buckets.append(bhw)
            self.bucket_indices.append(bmap[bhw])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from safetensors import safe_open

        it = self.items[idx]
        if self.mode == "dpo_rollout":
            ch, rj = it["chosen"], it["rejected"]
            with safe_open(str(self.root / ch["rollout_shard"]), framework="pt", device="cpu") as fc:
                ch_lat = fc.get_tensor("target_latent")
            with safe_open(str(self.root / rj["rollout_shard"]), framework="pt", device="cpu") as fr:
                rj_lat = fr.get_tensor("target_latent")
            with safe_open(str(ch["prompt_shard_abs"]), framework="pt", device="cpu") as fp:
                cond_lat = fp.get_tensor("condition_latent")
                pe = fp.get_tensor("prompt_embeds")
                ipm = fp.get_tensor("image_pad_mask").bool()
                lwm = fp.get_tensor("loss_weight_mask") if "loss_weight_mask" in set(fp.keys()) else None
            return {
                "chosen_latent": ch_lat,
                "rejected_latent": rj_lat,
                "condition_latent": cond_lat,
                "prompt_embeds": pe,
                "image_pad_mask": ipm,
                "loss_weight_mask": lwm,
                "margin": float(it["margin"]),
                "bucket_h": int(it["bucket_h"]),
                "bucket_w": int(it["bucket_w"]),
            }

        with safe_open(str(it["prompt_shard_abs"]), framework="pt", device="cpu") as fp:
            cond_lat = fp.get_tensor("condition_latent")
            pe = fp.get_tensor("prompt_embeds")
            ipm = fp.get_tensor("image_pad_mask").bool()
            lwm = fp.get_tensor("loss_weight_mask") if "loss_weight_mask" in set(fp.keys()) else None
            if it.get("is_anchor", False):
                tgt_lat = fp.get_tensor("target_latent")
            else:
                with safe_open(str(self.root / it["rollout_shard"]), framework="pt", device="cpu") as fr:
                    tgt_lat = fr.get_tensor("target_latent")
        return {
            "target_latent": tgt_lat,
            "condition_latent": cond_lat,
            "prompt_embeds": pe,
            "image_pad_mask": ipm,
            "loss_weight_mask": lwm,
            "optimality_r": float(it["optimality_r"]),
            "is_anchor": bool(it.get("is_anchor", False)),
            "bucket_h": int(it["bucket_h"]),
            "bucket_w": int(it["bucket_w"]),
        }


class RolloutBucketSampler(Sampler[list[int]]):
    """Single-bucket batch sampler preserving 100% image slot parity across batches."""

    def __init__(self, dataset: RolloutShardDataset, batch_size: int, *, shuffle: bool = True, seed: int = 42) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self._by_bucket: dict[int, list[int]] = defaultdict(list)
        for i, b in enumerate(dataset.bucket_indices):
            self._by_bucket[b].append(i)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for b_idx in sorted(self._by_bucket):
            ids = list(self._by_bucket[b_idx])
            if self.shuffle:
                rng.shuffle(ids)
            for s in range(0, len(ids), self.batch_size):
                chunk = ids[s : s + self.batch_size]
                if len(chunk) == self.batch_size or len(ids) < self.batch_size:
                    batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return sum(max(1, len(ids) // self.batch_size) for ids in self._by_bucket.values() if ids)


def collate_rollout_batch(examples: list[dict[str, Any]], *, pad_prompt_multiple: int = 64, mode: str = "nft") -> dict[str, Any]:
    """Collate homogeneous-bucket rollout batch with quantized right-padding."""
    max_len = max(int(ex["prompt_embeds"].shape[0]) for ex in examples)
    if pad_prompt_multiple > 1:
        t_len = ((max_len + pad_prompt_multiple - 1) // pad_prompt_multiple) * pad_prompt_multiple
    else:
        t_len = max_len
    bsz = len(examples)
    dim = int(examples[0]["prompt_embeds"].shape[1])
    dt = examples[0]["prompt_embeds"].dtype

    cond_lat = torch.stack([ex["condition_latent"] for ex in examples], dim=0)
    pe = torch.zeros((bsz, t_len, dim), dtype=dt)
    pmask = torch.zeros((bsz, t_len), dtype=torch.bool)
    ipm = torch.zeros((bsz, t_len), dtype=torch.bool)
    for i, ex in enumerate(examples):
        clen = int(ex["prompt_embeds"].shape[0])
        pe[i, :clen] = ex["prompt_embeds"]
        pmask[i, :clen] = True
        ipm[i, :clen] = ex["image_pad_mask"]

    lwm: torch.Tensor | None = None
    if any(ex.get("loss_weight_mask") is not None for ex in examples):
        lh, lw = int(cond_lat.shape[3]), int(cond_lat.shape[4])
        masks = [
            torch.ones((1, 1, lh, lw), dtype=torch.float32)
            if ex.get("loss_weight_mask") is None
            else ex["loss_weight_mask"].reshape(1, 1, lh, lw).to(torch.float32)
            for ex in examples
        ]
        lwm = torch.stack(masks, dim=0)

    out: dict[str, Any] = {
        "condition_latents": cond_lat,
        "prompt_embeds": pe,
        "prompt_embeds_mask": pmask,
        "image_pad_mask": ipm,
        "loss_weight_mask": lwm,
    }
    if mode == "dpo_rollout":
        out["chosen_latents"] = torch.stack([ex["chosen_latent"] for ex in examples], dim=0)
        out["rejected_latents"] = torch.stack([ex["rejected_latent"] for ex in examples], dim=0)
        out["margins"] = torch.tensor([ex["margin"] for ex in examples], dtype=torch.float32)
    else:
        out["target_latents"] = torch.stack([ex["target_latent"] for ex in examples], dim=0)
        out["optimality_r"] = torch.tensor([ex["optimality_r"] for ex in examples], dtype=torch.float32)
        out["anchor_mask"] = torch.tensor([1.0 if ex["is_anchor"] else 0.0 for ex in examples], dtype=torch.float32)
    return out


def _ensure_diffusers_on_path(diffusers_dir: str | Path) -> None:
    verify_diffusers_checkout(diffusers_dir)
    if importlib.util.find_spec("diffusers") is None:
        src_path = str((Path(diffusers_dir) / "src").resolve())
        if src_path not in sys.path:
            sys.path.insert(0, src_path)


def _generate_and_verify_rollouts(args: argparse.Namespace, round_idx: int) -> Path:
    """Sample rollouts from current LoRA adapter, score deterministically, and encode to NVMe."""
    from diffusers import QwenImage21Pipeline
    from safetensors import safe_open
    from safetensors.torch import save_file

    cache_root = Path(args.cache_dir).resolve()
    shard_index_path = cache_root / "shard_index.json"
    if not shard_index_path.is_file():
        raise FileNotFoundError(f"SFT cache shard_index.json missing: {shard_index_path}")

    index_payload = json.loads(shard_index_path.read_text(encoding="utf-8"))
    candidates = [
        it
        for it in index_payload.get("items", [])
        if it.get("split") == "train"
        and not str(it.get("source_dataset") or "").startswith("replay_")
        and it.get("cond_path")
    ]
    if not candidates:
        raise ValueError("No UI training candidates with cond_path found in shard_index.json")

    rng = random.Random(args.seed + round_idx * 97)
    rng.shuffle(candidates)
    selected = candidates[: min(len(candidates), int(args.rollout_prompts_per_round))]

    rollout_dir = Path(args.output_dir).resolve() / f"round_{round_idx}_rollouts"
    (rollout_dir / "shards").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if (args.mixed_precision == "bf16" and torch.cuda.is_available()) else torch.float32

    pipe = QwenImage21Pipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        revision=args.revision,
        torch_dtype=weight_dtype,
    )
    adapter_to_eval = args.base_lora_path
    prev_ckpt = Path(args.output_dir).resolve() / "latest_adapter"
    if round_idx > 0 and prev_ckpt.is_dir() and any(prev_ckpt.glob("*.safetensors")):
        adapter_to_eval = str(prev_ckpt)
    try:
        load_lora_adapter_into_transformer(
            pipe.transformer,
            adapter_to_eval,
            adapter_name="default",
            fallback_rank=int(args.rank),
            fallback_alpha=int(args.lora_alpha),
            fallback_use_dora=bool(args.use_dora),
            fallback_use_rslora=bool(args.use_rslora),
            requested_targets=[m.strip() for m in str(args.lora_layers).split(",") if m.strip()],
        )
    except (ValueError, OSError, RuntimeError):
        pipe.load_lora_weights(adapter_to_eval)
    pipe.to(device)

    vae = pipe.vae
    vae.requires_grad_(False).eval()
    latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32, device=device).view(
        1, vae.config.z_dim, 1, 1, 1
    )
    latents_inv_std = (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32, device=device)).view(
        1, vae.config.z_dim, 1, 1, 1
    )

    reward_engine = VerifiableRewardEngine(auto_init_ocr=True)
    call_sig = set(__import__("inspect").signature(pipe.__call__).parameters)
    enc_sig = (
        set(__import__("inspect").signature(pipe.encode_prompt).parameters)
        if hasattr(pipe, "encode_prompt")
        else set()
    )

    def _encode_negative_for_cond(
        cond_image: Image.Image,
        *,
        _pipe: Any = pipe,
        _call_sig: set[str] = call_sig,
        _enc_sig: set[str] = enc_sig,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if "negative_prompt_embeds" not in _call_sig or float(args.rollout_true_cfg) <= 1.0 or not hasattr(_pipe, "encode_prompt"):
            return None, None
        enc_kw: dict[str, Any] = {"prompt": "", "device": device, "num_images_per_prompt": 1}
        if "image" in _enc_sig:
            enc_kw["image"] = [cond_image]
        try:
            enc_neg = _pipe.encode_prompt(**enc_kw)
            if isinstance(enc_neg, (tuple, list)):
                return enc_neg[0], (enc_neg[1] if len(enc_neg) > 1 else None)
            if isinstance(enc_neg, dict):
                return enc_neg.get("prompt_embeds"), enc_neg.get("prompt_embeds_mask")
        except (RuntimeError, TypeError, ValueError, AttributeError):
            if "image" in enc_kw:
                enc_kw.pop("image", None)
                try:
                    enc_neg = _pipe.encode_prompt(**enc_kw)
                    if isinstance(enc_neg, (tuple, list)):
                        return enc_neg[0], (enc_neg[1] if len(enc_neg) > 1 else None)
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    pass
        return None, None

    rollout_items: list[dict[str, Any]] = []
    reward_stats: list[dict[str, Any]] = []
    base_probe_rewards: list[float] = []
    policy_probe_rewards: list[float] = []

    for item in tqdm(selected, desc=f"NFT Rollout Round {round_idx}"):
        bh, bw = int(item["bucket_h"]), int(item["bucket_w"])
        cond_path = Path(item["cond_path"])
        tgt_path = Path(item["tgt_path"]) if item.get("tgt_path") else None
        prompt_shard_abs = cache_root / item["shard_rel"]
        if not cond_path.is_file() or not prompt_shard_abs.is_file():
            continue

        with Image.open(cond_path) as raw_c:
            cond_fit = _cover_resize_and_crop(
                ImageOps.exif_transpose(raw_c), (bh, bw), is_wireframe=True, center_crop=True
            ).convert("RGB")
        tgt_fit: Image.Image | None = None
        if tgt_path is not None and tgt_path.is_file():
            with Image.open(tgt_path) as raw_t:
                tgt_fit = _cover_resize_and_crop(
                    ImageOps.exif_transpose(raw_t), (bh, bw), is_wireframe=False, center_crop=True
                ).convert("RGB")

        with safe_open(str(prompt_shard_abs), framework="pt", device="cpu") as fp:
            shard_keys = set(fp.keys())
            pe = fp.get_tensor("prompt_embeds").unsqueeze(0).to(device=device, dtype=weight_dtype)
            pmask = (
                fp.get_tensor("prompt_embeds_mask").unsqueeze(0).to(device=device)
                if "prompt_embeds_mask" in shard_keys
                else None
            )

        neg_pe, neg_pmask = _encode_negative_for_cond(cond_fit)
        group_imgs: list[Image.Image] = []
        group_scores: list[float] = []
        for k in range(int(args.group_size)):
            step_seed = args.seed + round_idx * 10000 + len(rollout_items) + k
            gen = torch.Generator(device=device).manual_seed(step_seed)
            call_kw: dict[str, Any] = {
                "image": cond_fit,
                "prompt": item.get("caption") or "a polished production UI screen",
                "num_inference_steps": int(args.rollout_steps),
                "width": bw,
                "height": bh,
                "generator": gen,
            }
            if "prompt_embeds" in call_sig:
                call_kw.pop("prompt", None)
                call_kw["prompt_embeds"] = pe
                if pmask is not None and "prompt_embeds_mask" in call_sig:
                    call_kw["prompt_embeds_mask"] = pmask
            if "true_cfg_scale" in call_sig:
                if float(args.rollout_true_cfg) > 1.0 and "negative_prompt_embeds" in call_sig:
                    if neg_pe is not None:
                        call_kw["true_cfg_scale"] = float(args.rollout_true_cfg)
                        call_kw["negative_prompt_embeds"] = neg_pe
                        if neg_pmask is not None and "negative_prompt_embeds_mask" in call_sig:
                            call_kw["negative_prompt_embeds_mask"] = neg_pmask
                    else:
                        call_kw["true_cfg_scale"] = 1.0
                else:
                    call_kw["true_cfg_scale"] = float(args.rollout_true_cfg)
            with torch.inference_mode():
                out = pipe(**call_kw).images[0]
            brk = reward_engine.score(
                out,
                cond_image=cond_fit,
                target_image=tgt_fit,
                expected_texts=item.get("expected_texts"),
                expected_regions=item.get("expected_regions"),
            )
            if (
                round_idx == 0
                and k == 0
                and len(base_probe_rewards) < 4
                and hasattr(pipe.transformer, "disable_adapter")
            ):
                try:
                    base_kw = dict(call_kw)
                    base_kw["generator"] = torch.Generator(device=device).manual_seed(step_seed)
                    with pipe.transformer.disable_adapter(), torch.inference_mode():
                        base_out = pipe(**base_kw).images[0]
                    base_brk = reward_engine.score(
                        base_out,
                        cond_image=cond_fit,
                        target_image=tgt_fit,
                        expected_texts=item.get("expected_texts"),
                        expected_regions=item.get("expected_regions"),
                    )
                    base_probe_rewards.append(float(base_brk.total_reward))
                    policy_probe_rewards.append(float(brk.total_reward))
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    pass
            group_imgs.append(out)
            group_scores.append(brk.total_reward)
            reward_stats.append(
                {
                    "total_reward": brk.total_reward,
                    "ocr_score": brk.ocr_score,
                    "layout_iou": brk.layout_iou,
                    "wireframe_edge_align": brk.wireframe_edge_align,
                    "sharpness_score": brk.sharpness_score,
                }
            )

        opt_weights = pref_grpo_group_optimality(group_scores, temperature=float(args.grpo_temp))
        group_key = f"r{round_idx}_{item['pair_id']}"

        # Batch-encode K generated rollouts cleanly with 5D per-channel AutoencoderKLQwenImage21 scaling
        import numpy as np

        tensors = []
        for im in group_imgs:
            arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(1))
        batch_px = torch.stack(tensors, dim=0).to(device=device, dtype=weight_dtype)
        with torch.inference_mode():
            lats = vae.encode(batch_px).latent_dist.mode().float()
        lats = ((lats - latents_mean.float()) * latents_inv_std.float()).to(torch.bfloat16).cpu()

        for k in range(len(group_imgs)):
            rel = f"shards/{group_key}_k{k}.safetensors"
            save_file({"target_latent": lats[k].contiguous()}, str(rollout_dir / rel))
            rollout_items.append(
                {
                    "group_key": group_key,
                    "pair_id": item["pair_id"],
                    "bucket_h": bh,
                    "bucket_w": bw,
                    "prompt_shard_abs": str(prompt_shard_abs),
                    "rollout_shard": rel,
                    "optimality_r": float(opt_weights[k].item()),
                    "raw_reward": float(group_scores[k]),
                    "is_anchor": False,
                }
            )
        if args.anchor_mix_ratio > 0.0 and rng.random() < float(args.anchor_mix_ratio):
            rollout_items.append(
                {
                    "group_key": group_key,
                    "pair_id": item["pair_id"],
                    "bucket_h": bh,
                    "bucket_w": bw,
                    "prompt_shard_abs": str(prompt_shard_abs),
                    "rollout_shard": "",
                    "optimality_r": 1.0,
                    "raw_reward": 1.0,
                    "is_anchor": True,
                }
            )

    summary = summarize_group_rewards(reward_stats)
    base_vs_policy_probe: dict[str, Any] | None = None
    if base_probe_rewards and policy_probe_rewards:
        base_mean = round(sum(base_probe_rewards) / len(base_probe_rewards), 4)
        pol_mean = round(sum(policy_probe_rewards) / len(policy_probe_rewards), 4)
        base_vs_policy_probe = {
            "probe_n": len(base_probe_rewards),
            "base_mean_reward": base_mean,
            "policy_mean_reward": pol_mean,
            "delta_vs_base_reward": round(pol_mean - base_mean, 4),
            "improved_over_base": pol_mean >= base_mean,
        }
        log.info("base_vs_policy_rollout_probe", extra={"round": round_idx, **base_vs_policy_probe})
    log.info("rollout_verification_summary", extra={"round": round_idx, **summary, "entries": len(rollout_items)})
    idx_out = rollout_dir / "rollout_index.json"
    idx_out.write_text(
        json.dumps(
            {
                "round": round_idx,
                "reward_summary": summary,
                "base_vs_policy_probe": base_vs_policy_probe,
                "items": rollout_items,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del pipe, vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rollout_dir


def _forward_post_sft_pred(
    transformer: Any,
    accelerator: Any,
    pipeline_cls: Any,
    latent_5d: torch.Tensor,
    *,
    packed_cond: torch.Tensor,
    pe: torch.Tensor,
    pmask: torch.Tensor,
    u_s: torch.Tensor,
    img_shapes: list[Any],
    img_mask: torch.Tensor,
    lh: int,
    lw: int,
    weight_dtype: torch.dtype,
    adapter: str,
    no_grad: bool,
) -> torch.Tensor:
    bsz = latent_5d.shape[0]
    unwrapped = accelerator.unwrap_model(transformer)
    unwrapped.set_adapter(adapter)
    packed_n = pipeline_cls._pack_latents(latent_5d, bsz, latent_5d.shape[1], lh, lw)
    packed_in = torch.cat([packed_cond, packed_n], dim=1)
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        raw_p = transformer(
            hidden_states=packed_in,
            encoder_hidden_states=pe,
            encoder_hidden_states_mask=pmask,
            timestep=u_s.to(dtype=weight_dtype),
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
    raw_p = raw_p[:, -packed_n.shape[1] :]
    return pipeline_cls._unpack_latents(raw_p, lh * 16, lw * 16, 16)


def _run_optimization_round(args: argparse.Namespace, rollout_dir: Path, round_idx: int) -> None:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import (
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )
    from diffusers.models.transformers.transformer_qwenimage21 import (
        _FLEX_AVAILABLE,
        QwenImage21FlexAttnProcessor,
    )
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audited = audit_prepared_dataset(args.dataset_name)
    receipt = audited["receipt"]

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision if torch.cuda.is_available() else "no",
    )
    set_seed(args.seed + round_idx)
    weight_dtype = torch.bfloat16 if (args.mixed_precision == "bf16" and torch.cuda.is_available()) else torch.float32
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler", revision=args.revision
    )
    scheduler_cfg = dict(getattr(scheduler, "config", {}) or {})

    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer", revision=args.revision, torch_dtype=weight_dtype
    )
    transformer.requires_grad_(False)
    if args.use_flex_attention and torch.cuda.is_available() and _FLEX_AVAILABLE:
        transformer.set_attn_processor(QwenImage21FlexAttnProcessor())
    if args.gradient_checkpointing:
        ck = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        if hasattr(transformer, "_set_gradient_checkpointing"):
            transformer._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=ck)

    raw_target_modules = [m.strip() for m in args.lora_layers.split(",") if m.strip()]
    target_modules = resolve_lora_target_modules(transformer, raw_target_modules)
    ckpt_rank, ckpt_alpha, ckpt_use_dora, ckpt_use_rslora, ref_state = infer_lora_config_from_checkpoint(
        args.base_lora_path,
        fallback_rank=args.rank,
        fallback_alpha=args.lora_alpha,
        fallback_use_dora=args.use_dora,
        fallback_use_rslora=args.use_rslora,
    )
    lora_cfg = LoraConfig(
        r=ckpt_rank,
        lora_alpha=ckpt_alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
        use_dora=ckpt_use_dora,
        use_rslora=ckpt_use_rslora,
    )
    # Single-transformer dual-adapter topology ("sft_ref" frozen + "policy" trainable) saves 14GB VRAM!
    transformer.add_adapter(lora_cfg, adapter_name="sft_ref")
    transformer.add_adapter(lora_cfg, adapter_name="policy")
    set_peft_model_state_dict(transformer, ref_state, adapter_name="sft_ref")
    prev_ckpt = output_dir / "latest_adapter"
    if round_idx > 0 and prev_ckpt.is_dir() and any(prev_ckpt.glob("*.safetensors")):
        _, _, _, _, pol_state = infer_lora_config_from_checkpoint(
            prev_ckpt,
            fallback_rank=ckpt_rank,
            fallback_alpha=ckpt_alpha,
            fallback_use_dora=ckpt_use_dora,
            fallback_use_rslora=ckpt_use_rslora,
        )
    else:
        pol_state = ref_state
    set_peft_model_state_dict(transformer, pol_state, adapter_name="policy")

    for n, p in transformer.named_parameters():
        p.requires_grad_(".policy." in n or n.endswith(".policy.weight"))
    transformer.set_adapter("policy")
    transformer.to(accelerator.device)
    if args.compile_blocks and torch.cuda.is_available() and hasattr(transformer, "compile_repeated_blocks"):
        try:
            transformer.compile_repeated_blocks(mode="default", dynamic=True)
        except (RuntimeError, NotImplementedError, TypeError, AttributeError):
            pass

    ds = RolloutShardDataset(rollout_dir, mode=args.mode)
    sampler = RolloutBucketSampler(ds, batch_size=args.train_batch_size, shuffle=True, seed=args.seed + round_idx)
    dl = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=0 if os.name == "nt" else int(args.dataloader_num_workers),
        collate_fn=functools.partial(collate_rollout_batch, pad_prompt_multiple=64, mode=args.mode),
    )

    param_groups = build_loraplus_dora_param_groups(
        transformer, base_lr=args.learning_rate, loraplus_lr_ratio=args.loraplus_lr_ratio, magnitude_weight_decay=0.0
    )
    trainable = [p for g in param_groups for p in g["params"]]
    opt_kw: dict[str, Any] = {"betas": (0.9, 0.999), "eps": 1e-8}
    if torch.cuda.is_available():
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kw)
    lr_sched = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=args.lr_warmup_steps, num_training_steps=args.steps_per_round)
    transformer, optimizer, dl, lr_sched = accelerator.prepare(transformer, optimizer, dl, lr_sched)
    ema = CpuEmaShadow(accelerator.unwrap_model(transformer), decay=args.ema_decay, warmup_steps=100)

    step = 0
    while step < args.steps_per_round:
        for batch in dl:
            with accelerator.accumulate(transformer):
                cond_lat = batch["condition_latents"].to(device=accelerator.device, dtype=weight_dtype)
                pe = batch["prompt_embeds"].to(device=accelerator.device, dtype=weight_dtype)
                pmask = batch["prompt_embeds_mask"].to(device=accelerator.device)
                ipm = batch["image_pad_mask"].to(device=accelerator.device)
                spatial_m = (
                    batch["loss_weight_mask"].to(device=accelerator.device, dtype=torch.float32)
                    if batch["loss_weight_mask"] is not None
                    else None
                )
                bsz = cond_lat.shape[0]
                lh, lw = cond_lat.shape[3], cond_lat.shape[4]
                target_slots = (lh * lw) // 4
                packed_cond = QwenImage21Pipeline._pack_latents(cond_lat, bsz, cond_lat.shape[1], lh, lw)
                img_shapes = [[(1, lh, lw), (1, lh, lw)]] * bsz
                img_mask = torch.cat([ipm.bool(), torch.ones((bsz, target_slots), dtype=torch.bool, device=accelerator.device)], dim=1)

                u_s = sample_shifted_logit_normal(
                    bsz,
                    image_seq_len=target_slots,
                    use_dynamic_shifting=True,
                    base_seq_len=int(scheduler_cfg.get("base_image_seq_len", 256)),
                    max_seq_len=int(scheduler_cfg.get("max_image_seq_len", 8192)),
                    base_shift=float(scheduler_cfg.get("base_shift", 0.5)),
                    max_shift=float(scheduler_cfg.get("max_shift", 0.9)),
                    device=accelerator.device,
                )
                sigs = u_s.view(bsz, 1, 1, 1, 1).to(dtype=weight_dtype)

                fwd_kw = {
                    "transformer": transformer,
                    "accelerator": accelerator,
                    "pipeline_cls": QwenImage21Pipeline,
                    "packed_cond": packed_cond,
                    "pe": pe,
                    "pmask": pmask,
                    "u_s": u_s,
                    "img_shapes": img_shapes,
                    "img_mask": img_mask,
                    "lh": lh,
                    "lw": lw,
                    "weight_dtype": weight_dtype,
                }

                if args.mode == "dpo_rollout":
                    ch = batch["chosen_latents"].to(device=accelerator.device, dtype=weight_dtype)
                    rj = batch["rejected_latents"].to(device=accelerator.device, dtype=weight_dtype)
                    nc = torch.randn_like(ch)
                    nr = nc if ch.shape == rj.shape else torch.randn_like(rj)
                    x_c, x_r = (1.0 - sigs) * ch + sigs * nc, (1.0 - sigs) * rj + sigs * nr
                    v_tc, v_tr = nc - ch, nr - rj
                    ref_vc = _forward_post_sft_pred(**fwd_kw, latent_5d=x_c, adapter="sft_ref", no_grad=True)
                    ref_vr = _forward_post_sft_pred(**fwd_kw, latent_5d=x_r, adapter="sft_ref", no_grad=True)
                    pol_vc = _forward_post_sft_pred(**fwd_kw, latent_5d=x_c, adapter="policy", no_grad=False)
                    pol_vr = _forward_post_sft_pred(**fwd_kw, latent_5d=x_r, adapter="policy", no_grad=False)
                    out = flow_matching_dpo_loss(
                        pol_vc, pol_vr, ref_vc, ref_vr, v_tc, v_tr,
                        beta=args.dpo_beta,
                        fm_anchor_weight=args.anchor_weight,
                        pair_margins=batch["margins"].to(accelerator.device),
                        spatial_mask=spatial_m,
                    )
                    loss = out.loss
                else:
                    tgt = batch["target_latents"].to(device=accelerator.device, dtype=weight_dtype)
                    noise = torch.randn_like(tgt)
                    noisy = (1.0 - sigs) * tgt + sigs * noise
                    v_tgt = noise - tgt
                    v_old = _forward_post_sft_pred(**fwd_kw, latent_5d=noisy, adapter="sft_ref", no_grad=True)
                    v_pol = _forward_post_sft_pred(**fwd_kw, latent_5d=noisy, adapter="policy", no_grad=False)
                    out = diffusion_nft_loss(
                        v_pol,
                        v_old,
                        v_tgt,
                        batch["optimality_r"].to(device=accelerator.device),
                        noisy_latent=noisy,
                        clean_latent=tgt,
                        sigmas=sigs,
                        beta=args.nft_beta,
                        anchor_weight=args.anchor_weight,
                        anchor_mask=batch["anchor_mask"].to(device=accelerator.device),
                        kl_weight=args.kl_weight,
                        haar_weight=args.haar_loss_weight,
                        ffl_weight=args.ffl_loss_weight,
                        spatial_mask=spatial_m,
                    )
                    loss = out.loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                lr_sched.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                ema.update(step + 1)
                step += 1
                if step >= args.steps_per_round:
                    break

    unwrapped = accelerator.unwrap_model(transformer)
    unwrapped.set_adapter("policy")
    ema.swap_in()
    try:
        lora_state = get_peft_model_state_dict(unwrapped, adapter_name="policy")
        dest = output_dir / "latest_adapter"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        QwenImage21Pipeline.save_lora_weights(save_directory=str(dest), transformer_lora_layers=lora_state)
        save_peft_adapter_config_if_missing(
            dest,
            unwrapped,
            adapter_name="policy",
            fallback_rank=int(args.rank),
            fallback_alpha=int(args.lora_alpha),
            fallback_use_dora=bool(args.use_dora),
            fallback_use_rslora=bool(args.use_rslora),
        )
        final_dir = output_dir / "final"
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.copytree(dest, final_dir)
        write_manifest(
            str(final_dir),
            dataset_dir=str(args.dataset_name),
            rank=args.rank,
            lora_alpha=args.lora_alpha,
            adaptation="dora" if args.use_dora else "lora",
            use_dora=args.use_dora,
            use_rslora=args.use_rslora,
            training_script="krivex_training.polish.train_post_sft",
            base_revision=args.revision,
            dataset_manifest_sha256=receipt["manifest_sha256"],
            split_counts=receipt["split_counts"],
            lora_target_modules=target_modules,
            prompt_template_version="krivex.polish_prompt.v3.pe_prose",
            seed=args.seed,
        )
        for sf in final_dir.glob("*.safetensors"):
            shutil.copy2(sf, output_dir / sf.name)
        for meta_name in ("manifest.json", "adapter_config.json"):
            mp = final_dir / meta_name
            if mp.is_file():
                shutil.copy2(mp, output_dir / meta_name)
    finally:
        ema.restore()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["nft", "dpo_rollout"], default="nft")
    p.add_argument("--diffusers-dir", default="./third_party/diffusers")
    p.add_argument("--pretrained-model-name-or-path", default=MODEL_ID)
    p.add_argument("--revision", default=MODEL_REVISION)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-lora-path", required=True, help="Converged Stage 1 SFT DoRA directory")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--rollout-prompts-per-round", type=int, default=1500)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--rollout-true-cfg", type=float, default=4.0)
    p.add_argument("--grpo-temp", type=float, default=0.25)
    p.add_argument("--anchor-mix-ratio", type=float, default=0.20)
    p.add_argument("--nft-beta", type=float, default=1.0)
    p.add_argument("--dpo-beta", type=float, default=2000.0)
    p.add_argument("--anchor-weight", type=float, default=0.05)
    p.add_argument("--kl-weight", type=float, default=0.02)
    p.add_argument("--haar-loss-weight", type=float, default=0.03)
    p.add_argument("--ffl-loss-weight", type=float, default=0.02)
    p.add_argument("--steps-per-round", type=int, default=400)
    p.add_argument("--train-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=2.0e-5)
    p.add_argument("--loraplus-lr-ratio", type=float, default=4.0)
    p.add_argument("--lr-warmup-steps", type=int, default=40)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=24)
    p.add_argument("--lora-layers", default="to_q,to_k,to_v,to_out.0,img_mlp.gate_layer,img_mlp.proj,img_mlp.out")
    _add_bool_flag(p, "use_dora", default=True)
    _add_bool_flag(p, "use_rslora", default=True)
    _add_bool_flag(p, "use_flex_attention", default=True)
    _add_bool_flag(p, "compile_blocks", default=True)
    _add_bool_flag(p, "gradient_checkpointing", default=True)
    p.add_argument("--mixed-precision", default="bf16")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--dataloader-num-workers", type=int, default=8)
    p.add_argument("--skip-rollout", default=None, help="Existing rollout dir to train directly without generation")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _ensure_diffusers_on_path(args.diffusers_dir)

    if args.skip_rollout:
        _run_optimization_round(args, Path(args.skip_rollout), round_idx=0)
        return 0

    for r in range(int(args.rounds)):
        r_dir = _generate_and_verify_rollouts(args, r)
        _run_optimization_round(args, r_dir, round_idx=r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

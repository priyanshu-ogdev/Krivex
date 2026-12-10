"""Linux-native SOTA SFT DoRA trainer for Qwen/Qwen-Image-2.1 image-conditioned UI synthesis.

Consumes disk-cached NVMe tensor shards created by ``precompute_qwen_shards.py`` so
35k+ UI training pairs run in ~2-4 GB host RAM (zero OOM, zero runtime VLM/VAE cost),
with:
- PEFT DoRA + rank-stabilized scaling (``use_dora=True``, ``use_rslora=True``).
- LoRA+ 3-group fused AdamW (``lora_B`` LR multiplier + ``weight_decay=0.0`` on
  ``lora_magnitude_vector`` to protect ``||W_0||`` norms).
- ``QwenImage21FlexAttnProcessor`` + ``compile_repeated_blocks(dynamic=True)`` and
  64-token prompt length quantization to eliminate recompilation storms.
- Post-encoding user-text token dropout for CFG without shifting ``<image1>`` slots.
- Scheduler-aligned exponential dynamic flow-matching timestep shifting.
- High-frequency latent Sobel gradient edge loss on one-step clean estimates.
- CPU-pinned FP32 EMA shadow, held-out split validation, and strict serving manifest export.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from .dora_sota import (
    CpuEmaShadow,
    apply_post_encoding_text_dropout,
    build_loraplus_dora_param_groups,
    compute_masked_flow_matching_loss,
    latent_focal_frequency_loss,
    latent_haar_frequency_loss,
    latent_sobel_edge_loss,
    resolve_lora_target_modules,
    sample_shifted_logit_normal,
    save_peft_adapter_config_if_missing,
)
from .qwen_buckets import SWEET_SPOT_UI_BUCKETS, format_buckets_string
from .qwen_manifest import write_manifest
from .qwen_trainer_contract import (
    DIFFUSERS_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    audit_prepared_dataset,
    verify_diffusers_checkout,
)

log = logging.getLogger("krivex_training.polish.train_sft_dora")


class PrecomputedShardDataset(Dataset):
    """Memory-efficient NVMe dataset backed by ``precompute_qwen_shards.py``."""

    def __init__(self, cache_dir: str | Path, split: str = "train") -> None:
        self.cache_dir = Path(cache_dir).resolve()
        index_path = self.cache_dir / "shard_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Precomputed shard_index.json not found at {index_path}. "
                "Run `python -m krivex_training.polish.precompute_qwen_shards` first."
            )
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = [
            item for item in index_data.get("items", []) if item.get("split") == split
        ]
        if not self.items:
            raise ValueError(f"No precomputed shard items found for split={split!r} in {index_path}")
        self.buckets: list[tuple[int, int]] = []
        self.bucket_indices: list[int] = []
        bucket_map: dict[tuple[int, int], int] = {}
        for item in self.items:
            bhw = (int(item["bucket_h"]), int(item["bucket_w"]))
            if bhw not in bucket_map:
                bucket_map[bhw] = len(self.buckets)
                self.buckets.append(bhw)
            self.bucket_indices.append(bucket_map[bhw])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from safetensors import safe_open

        item = self.items[idx]
        shard_path = self.cache_dir / item["shard_rel"]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            target_latent = f.get_tensor("target_latent")
            condition_latent = f.get_tensor("condition_latent")
            prompt_embeds = f.get_tensor("prompt_embeds")
            image_pad_mask = f.get_tensor("image_pad_mask").bool()
            loss_weight_mask = f.get_tensor("loss_weight_mask") if "loss_weight_mask" in keys else None
        return {
            "index": idx,
            "target_latent": target_latent,
            "condition_latent": condition_latent,
            "prompt_embeds": prompt_embeds,
            "image_pad_mask": image_pad_mask,
            "loss_weight_mask": loss_weight_mask,
            "text_start": int(meta.get("text_start", 0)),
            "text_end": int(meta.get("text_end", 0)),
            "bucket_h": int(item["bucket_h"]),
            "bucket_w": int(item["bucket_w"]),
        }


class BucketShardSampler(Sampler[list[int]]):
    """Yields pure single-bucket batches per step with optional epoch reshuffling."""

    def __init__(
        self,
        dataset: PrecomputedShardDataset,
        batch_size: int,
        *,
        drop_last: bool = True,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        self._by_bucket: dict[int, list[int]] = defaultdict(list)
        for idx, b_idx in enumerate(dataset.bucket_indices):
            self._by_bucket[b_idx].append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for b_idx in sorted(self._by_bucket):
            ids = list(self._by_bucket[b_idx])
            if self.shuffle:
                rng.shuffle(ids)
            for start in range(0, len(ids), self.batch_size):
                chunk = ids[start : start + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        total = 0
        for ids in self._by_bucket.values():
            if self.drop_last:
                total += len(ids) // self.batch_size
            else:
                total += math.ceil(len(ids) / self.batch_size)
        return total


def collate_shard_batch(
    examples: list[dict[str, Any]],
    *,
    pad_prompt_multiple: int = 64,
) -> dict[str, Any]:
    """Collate same-bucket cached shard samples with quantized right-padding for compile stability."""
    target_latents = torch.stack([ex["target_latent"] for ex in examples], dim=0)
    condition_latents = torch.stack([ex["condition_latent"] for ex in examples], dim=0)

    max_len = max(int(ex["prompt_embeds"].shape[0]) for ex in examples)
    if pad_prompt_multiple > 1:
        target_len = ((max_len + pad_prompt_multiple - 1) // pad_prompt_multiple) * pad_prompt_multiple
    else:
        target_len = max_len

    embed_dim = int(examples[0]["prompt_embeds"].shape[1])
    embed_dtype = examples[0]["prompt_embeds"].dtype
    bsz = len(examples)

    prompt_embeds = torch.zeros((bsz, target_len, embed_dim), dtype=embed_dtype)
    prompt_embeds_mask = torch.zeros((bsz, target_len), dtype=torch.bool)
    image_pad_masks = torch.zeros((bsz, target_len), dtype=torch.bool)
    user_text_spans: list[tuple[int, int]] = []

    for i, ex in enumerate(examples):
        pe = ex["prompt_embeds"]
        ipm = ex["image_pad_mask"]
        cur_len = int(pe.shape[0])
        prompt_embeds[i, :cur_len] = pe
        prompt_embeds_mask[i, :cur_len] = True
        image_pad_masks[i, :cur_len] = ipm
        user_text_spans.append((int(ex["text_start"]), int(ex["text_end"])))

    if bsz > 1 and not torch.equal(image_pad_masks, image_pad_masks[:1].expand_as(image_pad_masks)):
        raise ValueError("Condition image vision token alignment differs within bucket batch")

    loss_weight_mask: torch.Tensor | None = None
    if any(ex.get("loss_weight_mask") is not None for ex in examples):
        lh, lw = int(target_latents.shape[3]), int(target_latents.shape[4])
        masks: list[torch.Tensor] = []
        for ex in examples:
            m = ex.get("loss_weight_mask")
            if m is None:
                masks.append(torch.ones((1, 1, lh, lw), dtype=torch.float32))
            else:
                masks.append(m.reshape(1, 1, lh, lw).to(torch.float32))
        loss_weight_mask = torch.stack(masks, dim=0)

    return {
        "target_latents": target_latents,
        "condition_latents": condition_latents,
        "prompt_embeds": prompt_embeds,
        "prompt_embeds_mask": prompt_embeds_mask,
        "image_pad_mask": image_pad_masks,
        "loss_weight_mask": loss_weight_mask,
        "user_text_spans": user_text_spans,
    }


def _ensure_diffusers_on_path(diffusers_dir: str | Path) -> None:
    verify_diffusers_checkout(diffusers_dir)
    if importlib.util.find_spec("diffusers") is None:
        src_path = str((Path(diffusers_dir) / "src").resolve())
        if src_path not in sys.path:
            sys.path.insert(0, src_path)


def _enable_modern_gradient_checkpointing(transformer: Any) -> None:
    """Prefer non-reentrant checkpointing for torch.compile + DoRA compatibility."""
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    if hasattr(transformer, "_set_gradient_checkpointing"):
        try:
            transformer._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=ckpt_fn)
            log.info("gradient_checkpointing_enabled", extra={"use_reentrant": False})
            return
        except TypeError:
            pass
    transformer.enable_gradient_checkpointing()
    log.info("gradient_checkpointing_enabled", extra={"use_reentrant": "default"})


def _add_bool_flag(parser: argparse.ArgumentParser, name: str, *, default: bool, help_text: str = "") -> None:
    """Register `--foo-bar`, `--foo_bar`, `--no-foo-bar`, and `--no_foo_bar` for clean contract parity."""
    hy = name.replace("_", "-")
    un = name.replace("-", "_")
    pos_flags = list(dict.fromkeys([f"--{hy}", f"--{un}"]))
    neg_flags = list(dict.fromkeys([f"--no-{hy}", f"--no_{un}"]))
    parser.add_argument(*pos_flags, dest=un, action="store_true", default=default, help=help_text)
    parser.add_argument(*neg_flags, dest=un, action="store_false")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusers-dir", "--diffusers_dir", dest="diffusers_dir", default="./third_party/diffusers")
    p.add_argument(
        "--pretrained-model-name-or-path",
        "--pretrained_model_name_or_path",
        dest="pretrained_model_name_or_path",
        default=MODEL_ID,
    )
    p.add_argument("--revision", default=MODEL_REVISION)
    p.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", required=True)
    p.add_argument("--cache-dir", "--cache_dir", dest="cache_dir", required=True)
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True)
    p.add_argument(
        "--instance-prompt", "--instance_prompt", dest="instance_prompt", default="a polished production UI screen"
    )
    p.add_argument("--cond-image-column", "--cond_image_column", dest="cond_image_column", default="condition_image")
    p.add_argument("--image-column", "--image_column", dest="image_column", default="image")
    p.add_argument("--caption-column", "--caption_column", dest="caption_column", default="caption")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument(
        "--aspect-ratio-buckets",
        "--aspect_ratio_buckets",
        dest="aspect_ratio_buckets",
        default=format_buckets_string(SWEET_SPOT_UI_BUCKETS),
    )
    _add_bool_flag(p, "use_aspect_ratio_buckets", default=True)
    _add_bool_flag(p, "center_crop", default=True)
    _add_bool_flag(p, "random_flip", default=False)
    _add_bool_flag(p, "cache_latents", default=True)
    _add_bool_flag(p, "with_prior_preservation", default=False)

    # DoRA / rsLoRA / LoRA+
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lora-alpha", "--lora_alpha", dest="lora_alpha", type=int, default=16)
    p.add_argument("--lora-dropout", "--lora_dropout", dest="lora_dropout", type=float, default=0.0)
    _add_bool_flag(p, "use_dora", default=True)
    _add_bool_flag(p, "use_rslora", default=True)
    p.add_argument(
        "--lora-layers",
        "--lora_layers",
        dest="lora_layers",
        default="to_q,to_k,to_v,to_out.0,img_mlp.gate_layer,img_mlp.proj,img_mlp.out",
    )

    # Optimizer & Schedule
    p.add_argument("--train-batch-size", "--train_batch_size", dest="train_batch_size", type=int, default=16)
    p.add_argument(
        "--gradient-accumulation-steps",
        "--gradient_accumulation_steps",
        dest="gradient_accumulation_steps",
        type=int,
        default=2,
    )
    _add_bool_flag(p, "gradient_checkpointing", default=True)
    p.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=8.0e-5)
    p.add_argument("--loraplus-lr-ratio", "--loraplus_lr_ratio", dest="loraplus_lr_ratio", type=float, default=4.0)
    p.add_argument("--magnitude-lr-scale", "--magnitude_lr_scale", dest="magnitude_lr_scale", type=float, default=1.0)
    p.add_argument("--adam-beta1", "--adam_beta1", dest="adam_beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", "--adam_beta2", dest="adam_beta2", type=float, default=0.999)
    p.add_argument("--adam-weight-decay", "--adam_weight_decay", dest="adam_weight_decay", type=float, default=0.01)
    p.add_argument(
        "--magnitude-weight-decay", "--magnitude_weight_decay", dest="magnitude_weight_decay", type=float, default=0.0
    )
    p.add_argument("--adam-epsilon", "--adam_epsilon", dest="adam_epsilon", type=float, default=1.0e-8)
    p.add_argument("--max-grad-norm", "--max_grad_norm", dest="max_grad_norm", type=float, default=1.0)
    p.add_argument("--lr-scheduler", "--lr_scheduler", dest="lr_scheduler", default="cosine")
    p.add_argument("--lr-warmup-steps", "--lr_warmup_steps", dest="lr_warmup_steps", type=int, default=200)
    p.add_argument("--max-train-steps", "--max_train_steps", dest="max_train_steps", type=int, default=2800)
    p.add_argument("--num-train-epochs", "--num_train_epochs", dest="num_train_epochs", type=int, default=3)

    # Flow-matching loss & conditioning
    p.add_argument("--weighting-scheme", "--weighting_scheme", dest="weighting_scheme", default="logit_normal")
    p.add_argument("--logit-mean", "--logit_mean", dest="logit_mean", type=float, default=0.0)
    p.add_argument("--logit-std", "--logit_std", dest="logit_std", type=float, default=1.0)
    _add_bool_flag(p, "dynamic_flow_shift", default=True)
    p.add_argument("--caption-dropout", "--caption_dropout", dest="caption_dropout", type=float, default=0.10)
    p.add_argument("--edge-loss-weight", "--edge_loss_weight", dest="edge_loss_weight", type=float, default=0.05)
    p.add_argument(
        "--edge-loss-sigma-cutoff", "--edge_loss_sigma_cutoff", dest="edge_loss_sigma_cutoff", type=float, default=0.55
    )
    p.add_argument("--haar-loss-weight", "--haar_loss_weight", dest="haar_loss_weight", type=float, default=0.04)
    p.add_argument(
        "--haar-loss-sigma-cutoff", "--haar_loss_sigma_cutoff", dest="haar_loss_sigma_cutoff", type=float, default=0.65
    )
    p.add_argument("--haar-levels", "--haar_levels", dest="haar_levels", type=int, default=2)
    p.add_argument("--ffl-loss-weight", "--ffl_loss_weight", dest="ffl_loss_weight", type=float, default=0.03)
    p.add_argument(
        "--minimal-edit-prob",
        "--minimal_edit_prob",
        dest="minimal_edit_prob",
        type=float,
        default=0.25,
    )

    # Throughput / Hardware
    p.add_argument("--mixed-precision", "--mixed_precision", dest="mixed_precision", default="bf16")
    _add_bool_flag(p, "allow_tf32", default=True)
    _add_bool_flag(p, "use_flex_attention", default=True)
    _add_bool_flag(p, "compile_blocks", default=True)
    p.add_argument("--compile-mode", "--compile_mode", dest="compile_mode", default="default")
    p.add_argument("--pad-prompt-multiple", "--pad_prompt_multiple", dest="pad_prompt_multiple", type=int, default=64)
    p.add_argument("--dataloader-num-workers", "--dataloader_num_workers", dest="dataloader_num_workers", type=int, default=8)
    p.add_argument("--bnb-quantization-config-path", "--bnb_quantization_config_path", dest="bnb_quantization_config_path", default=None)

    # EMA / Eval / Checkpointing
    p.add_argument("--ema-decay", "--ema_decay", dest="ema_decay", type=float, default=0.999)
    p.add_argument("--ema-warmup-steps", "--ema_warmup_steps", dest="ema_warmup_steps", type=int, default=500)
    p.add_argument("--eval-every-steps", "--eval_every_steps", dest="eval_every_steps", type=int, default=250)
    p.add_argument("--val-batches", "--val_batches", dest="val_batches", type=int, default=24)
    p.add_argument("--validation-epochs", "--validation_epochs", dest="validation_epochs", type=int, default=25)
    p.add_argument("--validation-prompt", "--validation_prompt", dest="validation_prompt", default=None)
    p.add_argument("--validation-image", "--validation_image", dest="validation_image", default=None)
    p.add_argument("--validation-num-inference-steps", "--validation_num_inference_steps", dest="validation_num_inference_steps", type=int, default=40)
    p.add_argument("--num-validation-images", "--num_validation_images", dest="num_validation_images", type=int, default=4)
    p.add_argument("--final-validation-prompt", "--final_validation_prompt", dest="final_validation_prompt", default=None)
    _add_bool_flag(p, "skip_final_inference", default=True)
    p.add_argument("--report-to", "--report_to", dest="report_to", default="none")
    _add_bool_flag(p, "use_8bit_adam", default=False)
    _add_bool_flag(p, "offload", default=False)
    p.add_argument("--checkpointing-steps", "--checkpointing_steps", dest="checkpointing_steps", type=int, default=500)
    p.add_argument("--checkpoints-total-limit", "--checkpoints_total_limit", dest="checkpoints_total_limit", type=int, default=6)
    p.add_argument("--resume-from-checkpoint", "--resume_from_checkpoint", dest="resume_from_checkpoint", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def _forward_batch_loss(
    *,
    batch: dict[str, Any],
    transformer: Any,
    pipeline_cls: Any,
    weighting_fn: Any,
    device: torch.device,
    weight_dtype: torch.dtype,
    args: argparse.Namespace,
    scheduler_cfg: dict[str, Any],
    caption_dropout: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model_input = batch["target_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
    cond_model_input = batch["condition_latents"].to(device=device, dtype=weight_dtype, non_blocking=True)
    prompt_embeds = batch["prompt_embeds"].to(device=device, dtype=weight_dtype, non_blocking=True)
    prompt_embeds_mask = batch["prompt_embeds_mask"].to(device=device, non_blocking=True)
    image_pad_mask = batch["image_pad_mask"].to(device=device, non_blocking=True)
    raw_spatial_mask = batch.get("loss_weight_mask")
    spatial_mask = (
        raw_spatial_mask.to(device=device, dtype=torch.float32, non_blocking=True)
        if raw_spatial_mask is not None
        else None
    )

    if caption_dropout > 0.0:
        prompt_embeds, prompt_embeds_mask = apply_post_encoding_text_dropout(
            prompt_embeds,
            prompt_embeds_mask,
            batch["user_text_spans"],
            dropout_prob=caption_dropout,
            generator=generator,
        )

    bsz = model_input.shape[0]
    latent_height, latent_width = model_input.shape[3], model_input.shape[4]
    cond_h, cond_w = cond_model_input.shape[3], cond_model_input.shape[4]
    target_slots = (latent_height * latent_width) // 4
    cond_slots = (cond_h * cond_w) // 4

    if int(image_pad_mask[0].sum().item()) != cond_slots:
        raise ValueError(
            f"Prompt carries {int(image_pad_mask[0].sum().item())} condition slots, expected {cond_slots}"
        )

    u_shifted = sample_shifted_logit_normal(
        bsz,
        image_seq_len=target_slots,
        logit_mean=args.logit_mean,
        logit_std=args.logit_std,
        use_dynamic_shifting=args.dynamic_flow_shift,
        base_seq_len=int(scheduler_cfg.get("base_image_seq_len", 256)),
        max_seq_len=int(scheduler_cfg.get("max_image_seq_len", 8192)),
        base_shift=float(scheduler_cfg.get("base_shift", 0.5)),
        max_shift=float(scheduler_cfg.get("max_shift", 0.9)),
        minimal_edit_prob=float(args.minimal_edit_prob) if caption_dropout > 0.0 else 0.0,
        device=device,
        generator=generator,
    )
    sigmas = u_shifted.view(bsz, 1, 1, 1, 1).to(dtype=weight_dtype)

    if generator is not None:
        noise = torch.randn(model_input.shape, device=device, dtype=weight_dtype, generator=generator)
    else:
        noise = torch.randn_like(model_input)
    noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

    packed_noisy = pipeline_cls._pack_latents(
        noisy_model_input,
        batch_size=bsz,
        num_channels_latents=model_input.shape[1],
        height=latent_height,
        width=latent_width,
    )
    packed_cond = pipeline_cls._pack_latents(
        cond_model_input,
        batch_size=bsz,
        num_channels_latents=cond_model_input.shape[1],
        height=cond_h,
        width=cond_w,
    )
    packed_input = torch.cat([packed_cond, packed_noisy], dim=1)
    img_shapes = [[(1, cond_h, cond_w), (1, latent_height, latent_width)]] * bsz
    img_mask = torch.cat(
        [
            image_pad_mask.bool(),
            torch.ones((bsz, target_slots), dtype=torch.bool, device=device),
        ],
        dim=1,
    )

    model_pred = transformer(
        hidden_states=packed_input,
        encoder_hidden_states=prompt_embeds,
        encoder_hidden_states_mask=prompt_embeds_mask,
        timestep=u_shifted.to(dtype=weight_dtype),
        img_shapes=img_shapes,
        img_mask=img_mask,
        return_dict=False,
    )[0]
    model_pred = model_pred[:, -packed_noisy.shape[1] :]
    vae_scale = 16
    model_pred = pipeline_cls._unpack_latents(
        model_pred, latent_height * vae_scale, latent_width * vae_scale, vae_scale
    )

    weighting = weighting_fn(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
    target = noise - model_input
    fm_loss = compute_masked_flow_matching_loss(
        model_pred, target, weighting, spatial_mask=spatial_mask
    )

    edge_loss = model_pred.new_zeros((), dtype=torch.float32)
    if args.edge_loss_weight > 0.0:
        edge_loss = latent_sobel_edge_loss(
            model_pred,
            model_input,
            noisy_model_input,
            sigmas,
            sigma_cutoff=args.edge_loss_sigma_cutoff,
            spatial_mask=spatial_mask,
        )
    haar_loss = model_pred.new_zeros((), dtype=torch.float32)
    if args.haar_loss_weight > 0.0:
        haar_loss = latent_haar_frequency_loss(
            model_pred,
            model_input,
            noisy_model_input,
            sigmas,
            sigma_cutoff=args.haar_loss_sigma_cutoff,
            levels=args.haar_levels,
            spatial_mask=spatial_mask,
        )
    ffl_loss = model_pred.new_zeros((), dtype=torch.float32)
    if getattr(args, "ffl_loss_weight", 0.0) > 0.0:
        ffl_loss = latent_focal_frequency_loss(
            model_pred,
            model_input,
            noisy_model_input,
            sigmas,
            sigma_cutoff=args.haar_loss_sigma_cutoff,
            spatial_mask=spatial_mask,
        )
    total_loss = (
        fm_loss
        + float(args.edge_loss_weight) * edge_loss
        + float(args.haar_loss_weight) * haar_loss
        + float(getattr(args, "ffl_loss_weight", 0.0)) * ffl_loss
    )
    return total_loss, fm_loss, edge_loss


def evaluate_base_regression_gate(
    base_val_fm_loss: float | None,
    best_val_fm_loss: float | None,
) -> dict[str, Any]:
    """Compare best EMA validation flow-matching loss against zero-shot base Qwen-Image-2.1."""
    if base_val_fm_loss is None or best_val_fm_loss is None:
        return {"base_val_fm_loss": base_val_fm_loss, "delta_vs_base_fm": None, "improved_over_base": None}
    delta = round(float(best_val_fm_loss) - float(base_val_fm_loss), 6)
    return {
        "base_val_fm_loss": round(float(base_val_fm_loss), 6),
        "delta_vs_base_fm": delta,
        "improved_over_base": delta <= 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.random_flip:
        raise ValueError("random_flip must remain False: flipping reverses UI text.")

    _ensure_diffusers_on_path(args.diffusers_dir)
    audited = audit_prepared_dataset(args.dataset_name)
    receipt = audited["receipt"]

    import diffusers
    from accelerate import Accelerator
    from accelerate.utils import ProjectConfiguration, set_seed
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
    from diffusers.training_utils import compute_loss_weighting_for_sd3
    from peft import (
        LoraConfig,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        if args.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision if torch.cuda.is_available() else "no",
        project_config=ProjectConfiguration(project_dir=str(output_dir), logging_dir=str(output_dir / "logs")),
    )
    set_seed(args.seed)

    weight_dtype = torch.bfloat16 if (args.mixed_precision == "bf16" and torch.cuda.is_available()) else torch.float32
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler", revision=args.revision
    )
    scheduler_cfg = dict(getattr(scheduler, "config", {}) or {})

    quantization_config = None
    if args.bnb_quantization_config_path:
        from transformers import BitsAndBytesConfig

        cfg_kw = json.loads(Path(args.bnb_quantization_config_path).read_text(encoding="utf-8"))
        if cfg_kw.get("load_in_4bit"):
            cfg_kw["bnb_4bit_compute_dtype"] = weight_dtype
        quantization_config = BitsAndBytesConfig(**cfg_kw)

    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        quantization_config=quantization_config,
        torch_dtype=weight_dtype,
    )
    if args.bnb_quantization_config_path:
        transformer = prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)
    transformer.requires_grad_(False)

    if args.use_flex_attention and torch.cuda.is_available() and _FLEX_AVAILABLE:
        transformer.set_attn_processor(QwenImage21FlexAttnProcessor())
        log.info("flex_attention_enabled")

    if args.gradient_checkpointing:
        _enable_modern_gradient_checkpointing(transformer)

    raw_target_modules = [m.strip() for m in args.lora_layers.split(",") if m.strip()]
    target_modules = resolve_lora_target_modules(transformer, raw_target_modules)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
        use_dora=args.use_dora,
        use_rslora=args.use_rslora,
    )
    transformer.add_adapter(lora_cfg)

    transformer.to(accelerator.device)
    if args.compile_blocks and torch.cuda.is_available() and hasattr(transformer, "compile_repeated_blocks"):
        try:
            transformer.compile_repeated_blocks(mode=args.compile_mode, dynamic=True)
            log.info("compiled_repeated_blocks", extra={"mode": args.compile_mode, "dynamic": True})
        except (RuntimeError, NotImplementedError, TypeError, AttributeError) as exc:
            log.warning("compile_repeated_blocks_skipped", extra={"error": str(exc)})

    train_ds = PrecomputedShardDataset(args.cache_dir, split="train")
    train_sampler = BucketShardSampler(
        train_ds, batch_size=args.train_batch_size, drop_last=True, shuffle=True, seed=args.seed
    )
    dl_workers = 0 if os.name == "nt" else max(0, int(args.dataloader_num_workers))
    dl_kwargs = {
        "num_workers": dl_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": functools.partial(collate_shard_batch, pad_prompt_multiple=args.pad_prompt_multiple),
    }
    if dl_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **dl_kwargs)

    val_loader = None
    try:
        val_ds = PrecomputedShardDataset(args.cache_dir, split="validation")
        val_sampler = BucketShardSampler(
            val_ds, batch_size=min(args.train_batch_size, 8), drop_last=False, shuffle=False, seed=args.seed
        )
        val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **dl_kwargs)
    except ValueError:
        log.warning("no_validation_shards_available")

    param_groups = build_loraplus_dora_param_groups(
        transformer,
        base_lr=args.learning_rate,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        magnitude_lr_scale=args.magnitude_lr_scale,
        weight_decay=args.adam_weight_decay,
        magnitude_weight_decay=args.magnitude_weight_decay,
    )
    trainable_params = [p for g in param_groups for p in g["params"]]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in transformer.parameters())
    log.info(
        "sft_dora_parameters_ready",
        extra={
            "trainable_params": n_trainable,
            "total_params": n_total,
            "use_dora": args.use_dora,
            "use_rslora": args.use_rslora,
            "loraplus_lr_ratio": args.loraplus_lr_ratio,
        },
    )

    opt_kwargs: dict[str, Any] = {
        "betas": (args.adam_beta1, args.adam_beta2),
        "eps": args.adam_epsilon,
    }
    if torch.cuda.is_available():
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    transformer, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_loader, lr_scheduler
    )

    global_step = 0
    best_val_loss = float("inf")
    epoch = 0
    resumed_ckpt_dir: Path | None = None

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            ckpts = sorted(
                [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
                key=lambda p: int(p.name.split("-")[1]),
            )
            ckpt_to_load = ckpts[-1] if ckpts else None
        else:
            cand = Path(args.resume_from_checkpoint)
            ckpt_to_load = cand if cand.is_dir() else (output_dir / args.resume_from_checkpoint)
        if ckpt_to_load is not None and ckpt_to_load.is_dir():
            accelerator.load_state(str(ckpt_to_load))
            resumed_ckpt_dir = ckpt_to_load
            try:
                global_step = int(ckpt_to_load.name.split("-")[1])
            except (IndexError, ValueError):
                global_step = 0
            steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.gradient_accumulation_steps)))
            epoch = global_step // steps_per_epoch
            log.info("resumed_from_checkpoint", extra={"checkpoint": str(ckpt_to_load), "global_step": global_step})
        else:
            log.warning("resume_checkpoint_not_found", extra={"requested": args.resume_from_checkpoint})

    ema = CpuEmaShadow(
        accelerator.unwrap_model(transformer),
        decay=args.ema_decay,
        warmup_steps=args.ema_warmup_steps,
    )
    if resumed_ckpt_dir is not None and args.ema_decay > 0.0 and ema.load_state_dict(resumed_ckpt_dir / "ema_shadow.pt"):
        log.info("ema_shadow_restored", extra={"checkpoint": str(resumed_ckpt_dir)})

    def _save_portable_adapter(dest_dir: Path, *, use_ema: bool) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(transformer)
        if use_ema and args.ema_decay > 0.0:
            ema.swap_in()
        try:
            lora_state = get_peft_model_state_dict(unwrapped)
            QwenImage21Pipeline.save_lora_weights(
                save_directory=str(dest_dir),
                transformer_lora_layers=lora_state,
            )
            save_peft_adapter_config_if_missing(
                dest_dir,
                unwrapped,
                adapter_name="default",
                fallback_rank=int(args.rank),
                fallback_alpha=int(args.lora_alpha),
                fallback_use_dora=bool(args.use_dora),
                fallback_use_rslora=bool(args.use_rslora),
            )
            diffusers_ver = getattr(diffusers, "__version__", None)
            write_manifest(
                str(dest_dir),
                dataset_dir=str(args.dataset_name),
                resolution=args.resolution,
                rank=args.rank,
                lora_alpha=args.lora_alpha,
                adaptation="dora" if args.use_dora else "lora",
                use_dora=args.use_dora,
                use_rslora=args.use_rslora,
                training_script="krivex_training.polish.train_sft_dora",
                diffusers_version=diffusers_ver,
                base_revision=args.revision,
                dataset_manifest_sha256=receipt["manifest_sha256"],
                split_counts=receipt["split_counts"],
                lora_target_modules=target_modules,
                trainable_parameter_count=n_trainable,
                frozen_parameter_count=max(0, n_total - n_trainable),
                prompt_template_version="krivex.polish_prompt.v3.pe_prose",
                seed=args.seed,
            )
        finally:
            if use_ema and args.ema_decay > 0.0:
                ema.restore()

    def _evaluate_validation(*, disable_adapter: bool = False) -> dict[str, float] | None:
        if val_loader is None:
            return None
        from contextlib import nullcontext

        eval_target = accelerator.unwrap_model(transformer) if disable_adapter else transformer
        if disable_adapter and not hasattr(eval_target, "disable_adapter"):
            return None
        transformer.eval()
        if not disable_adapter and args.ema_decay > 0.0:
            ema.swap_in()
        val_rng = torch.Generator(device=accelerator.device).manual_seed(args.seed + 1337)
        tot_losses, fm_losses, edge_losses = [], [], []
        adapter_ctx = eval_target.disable_adapter() if disable_adapter else nullcontext()
        try:
            with torch.inference_mode(), adapter_ctx:
                for idx, batch in enumerate(val_loader):
                    if idx >= args.val_batches:
                        break
                    tot_l, fm_l, edge_l = _forward_batch_loss(
                        batch=batch,
                        transformer=eval_target,
                        pipeline_cls=QwenImage21Pipeline,
                        weighting_fn=compute_loss_weighting_for_sd3,
                        device=accelerator.device,
                        weight_dtype=weight_dtype,
                        args=args,
                        scheduler_cfg=scheduler_cfg,
                        caption_dropout=0.0,
                        generator=val_rng,
                    )
                    tot_losses.append(float(tot_l.item()))
                    fm_losses.append(float(fm_l.item()))
                    edge_losses.append(float(edge_l.item()))
        finally:
            if not disable_adapter and args.ema_decay > 0.0:
                ema.restore()
            transformer.train()
        if not tot_losses:
            return None
        return {
            "val_total_loss": round(sum(tot_losses) / len(tot_losses), 6),
            "val_fm_loss": round(sum(fm_losses) / len(fm_losses), 6),
            "val_edge_loss": round(sum(edge_losses) / len(edge_losses), 6),
        }

    base_val_fm_loss: float | None = None
    if val_loader is not None and accelerator.is_main_process:
        base_val_stats = _evaluate_validation(disable_adapter=True)
        if base_val_stats is not None:
            base_val_fm_loss = float(base_val_stats["val_fm_loss"])
            # Initialize regression floor from unadapted base Qwen-Image-2.1 so best_ema
            # is only saved when fine-tuning improves over zero-shot base.
            best_val_loss = min(best_val_loss, base_val_fm_loss)
            log.info("sft_dora_zero_shot_base_validation", extra=base_val_stats)

    progress_bar = tqdm(
        range(args.max_train_steps),
        initial=global_step,
        desc="SFT DoRA Steps",
        disable=not accelerator.is_local_main_process,
    )
    t_start = time.monotonic()

    while global_step < args.max_train_steps:
        train_sampler.set_epoch(epoch)
        transformer.train()
        for batch in train_loader:
            with accelerator.accumulate(transformer):
                total_loss, fm_loss, edge_loss = _forward_batch_loss(
                    batch=batch,
                    transformer=transformer,
                    pipeline_cls=QwenImage21Pipeline,
                    weighting_fn=compute_loss_weighting_for_sd3,
                    device=accelerator.device,
                    weight_dtype=weight_dtype,
                    args=args,
                    scheduler_cfg=scheduler_cfg,
                    caption_dropout=args.caption_dropout,
                )
                accelerator.backward(total_loss)
                if accelerator.sync_gradients and args.max_grad_norm > 0.0:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                ema_d = ema.update(global_step) if args.ema_decay > 0.0 else 0.0
                progress_bar.update(1)
                if global_step % 10 == 0 or global_step == 1:
                    elapsed = max(1e-3, time.monotonic() - t_start)
                    progress_bar.set_postfix(
                        loss=f"{total_loss.item():.4f}",
                        fm=f"{fm_loss.item():.4f}",
                        edge=f"{edge_loss.item():.4f}",
                        lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                        sps=f"{global_step / elapsed:.2f}",
                    )

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and accelerator.is_main_process:
                    val_stats = _evaluate_validation()
                    if val_stats is not None:
                        delta_b = (
                            round(float(val_stats["val_fm_loss"]) - base_val_fm_loss, 6)
                            if base_val_fm_loss is not None
                            else None
                        )
                        log.info(
                            "sft_dora_validation",
                            extra={"step": global_step, "ema_decay": round(ema_d, 5), "delta_vs_base_fm": delta_b, **val_stats},
                        )
                        if val_stats["val_fm_loss"] < best_val_loss:
                            best_val_loss = val_stats["val_fm_loss"]
                            _save_portable_adapter(output_dir / "best_ema", use_ema=True)

                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    if args.checkpoints_total_limit is not None:
                        ckpts = sorted(
                            [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
                            key=lambda p: int(p.name.split("-")[1]),
                        )
                        while len(ckpts) >= args.checkpoints_total_limit:
                            shutil.rmtree(ckpts.pop(0))
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    accelerator.save_state(str(ckpt_dir))
                    if args.ema_decay > 0.0:
                        ema.save_state_dict(ckpt_dir / "ema_shadow.pt")
                    _save_portable_adapter(ckpt_dir / "adapter_ema", use_ema=True)

                if global_step >= args.max_train_steps:
                    break
        epoch += 1

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        _save_portable_adapter(output_dir, use_ema=True)
        best_fm_out = best_val_loss if best_val_loss < float("inf") else None
        base_gate = evaluate_base_regression_gate(base_val_fm_loss, best_fm_out)
        (output_dir / "training_summary.json").write_text(
            json.dumps(
                {
                    "global_step": global_step,
                    "best_val_fm_loss": best_fm_out,
                    **base_gate,
                    "elapsed_seconds": round(time.monotonic() - t_start, 2),
                    "diffusers_revision": DIFFUSERS_REVISION,
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "use_dora": args.use_dora,
                    "use_rslora": args.use_rslora,
                    "loraplus_lr_ratio": args.loraplus_lr_ratio,
                    "dynamic_flow_shift": args.dynamic_flow_shift,
                    "edge_loss_weight": args.edge_loss_weight,
                    "haar_loss_weight": args.haar_loss_weight,
                    "haar_levels": args.haar_levels,
                    "ffl_loss_weight": args.ffl_loss_weight,
                    "minimal_edit_prob": args.minimal_edit_prob,
                    "ema_decay": args.ema_decay,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

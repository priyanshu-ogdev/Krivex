"""Flow-Matching DPO preference alignment for Qwen-Image-2.1.

Consumes preference-pair data from data-forge (Pick-a-Pic v2, HPDv2,
DesignSense-10k, DesignPref) stored in PreferenceStore.

Uses flow_matching_dpo_loss (see dpo_loss.py's module docstring for the
full derivation and citations — adapted from Wallace et al.'s Diffusion-
DPO, following Kim et al.'s NeurIPS 2024 velocity-prediction preference
alignment for flow-matching models and Croitoru et al.'s CVPR 2025 curriculum
guidance). Reads real PreferencePair records from
krivex_training.dpo.preference_store.PreferenceStore, resolving
chosen_ref/rejected_ref through the shared BlobStore.

Structurally sound training loop: AdamW optimizer, gradient accumulation,
reference-model parameter freezing, checkpointing, and DoRA/LoRA adaptation
targeting Qwen-Image-2.1 MMDiT attention and SwiGLU feedforward projections.

What's verified vs. flagged-as-unverified in the API surface used here,
checked directly rather than assumed: `transformer.add_adapter(LoraConfig
(...))` on a diffusers model is confirmed real (a diffusers maintainer's
own bug-report example calls this exact method on
`CogVideoXTransformer3DModel` — github.com/huggingface/peft/issues/2494),
and `save_pretrained()` as the save-side call once a model is PEFT-
wrapped is confirmed real (PEFT's own quickstart uses exactly this).
`encode_prompt()`'s return shape and the transformer's forward-call
signature are marked inline below as genuinely pipeline-specific and not
independently checked against Z-Image-Turbo's real pipeline class — same
"flag rather than guess" discipline as this project's other unverified
API surfaces (see `polish_quality_backend.py`'s `strength` kwarg note).

UPGRADE (this review pass) — why --train-batch-size stays at 1, with the
actual arithmetic rather than a hand-wave, so a real operator has a real
starting point to tune from: this project's own PRD (§7.3) reports
Z-Image-Turbo's FULL bf16 pipeline (transformer + VAE + text encoder(s))
at ~14GB resident for INFERENCE. Training keeps that same ~14GB resident
policy pipeline PLUS transiently swaps the ~14GB frozen reference
transformer onto the GPU for its brief forward call each micro-batch
(ref_transformer.to(accelerator.device) below) — so peak VRAM during
that window is already ~28GB of the real A6000 target's 48GB (PRD §3)
before counting the LoRA adapter's own (small — rank 32 on 4 attention
projections is a few tens of MB) optimizer state, or activation memory
for the batch itself. Gradient checkpointing is enabled on the policy
transformer specifically to keep that remaining ~20GB headroom mostly
available for activations rather than fixed weight/optimizer cost. This
arithmetic suggests batch_size=2 is PLAUSIBLE on the real target
hardware, not that it's unsafe — but "plausible from arithmetic" and
"verified to not OOM" are different claims, and only the second one is
safe to silently ship as a new default from an environment with no GPU
to actually test against. Raise this deliberately, watching real memory
usage, rather than treating the arithmetic above as a green light.

Usage:
    python -m krivex_training.polish.train_dpo \\
        --preference-db ./krivex_preference_pairs.db \\
        --pretrained-model-name-or-path Tongyi-MAI/Z-Image-Turbo \\
        --output-dir ./models/dpo_checkpoints/stage1_general \\
        --source pickapic_v2 --source hpdv2 \\
        --fm-anchor-weight 0.0
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("krivex_training.polish.train_dpo")

_DEFAULT_BASE_LORA_CANDIDATES: tuple[str, ...] = (
    "./checkpoints/qwen_image21_lora_a6000_max",
    "./checkpoints/qwen_image21_lora",
    "./checkpoints/polish_default_lora",
)


def _find_default_base_lora_dir(candidates: tuple[str, ...] = _DEFAULT_BASE_LORA_CANDIDATES) -> Path | None:
    """Return the first base SFT LoRA/DoRA checkpoint directory containing `.safetensors` weights."""
    for raw in candidates:
        base_path = Path(raw)
        if base_path.exists() and any(base_path.glob("*.safetensors")):
            return base_path
        final_path = base_path / "final"
        if final_path.exists() and any(final_path.glob("*.safetensors")):
            return final_path
    return None


def _extract_prompt_embeds_and_mask(pipe, prompts, device):
    """Call `pipe.encode_prompt()` defensively across Qwen-Image-2.1 and Z-Image/SD signatures."""
    import torch

    sig = set(inspect.signature(pipe.encode_prompt).parameters)
    kw: dict[str, object] = {}
    if "do_classifier_free_guidance" in sig:
        kw["do_classifier_free_guidance"] = False
    if "device" in sig:
        kw["device"] = device

    encoded = pipe.encode_prompt(prompts, **kw)
    if isinstance(encoded, (tuple, list)):
        first = encoded[0]
        second = encoded[1] if len(encoded) > 1 else None
        if isinstance(first, torch.Tensor):
            embeds = [first.to(device)]
        elif isinstance(first, list):
            embeds = [t.to(device) if hasattr(t, "to") else t for t in first]
        else:
            embeds = [first]
        mask = (
            second.to(device).bool()
            if isinstance(second, torch.Tensor) and second.dtype in (torch.bool, torch.int64, torch.long, torch.int32)
            else None
        )
        return embeds, mask

    if isinstance(encoded, list):
        return [t.to(device) if hasattr(t, "to") else t for t in encoded], None
    if hasattr(encoded, "to"):
        return [encoded.to(device)], None
    return [encoded], None


def extract_prompt_embeds(pipe, prompts, device):
    """Normalize diffusers `encode_prompt()` output into a list of device tensors."""
    embeds, _ = _extract_prompt_embeds_and_mask(pipe, prompts, device)
    return embeds


def forward_velocity(
    model,
    noisy_latents,
    timestep,
    prompt_embeds,
    *,
    prompt_embeds_mask=None,
    pipeline_cls=None,
):
    """Run flow-matching velocity forward pass for Qwen-Image-2.1 5D packed latents, Z-Image list-signature, or 4D MMDiTs."""
    import torch

    if noisy_latents.ndim == 5:
        if pipeline_cls is None:
            from diffusers import QwenImage21Pipeline

            pipeline_cls = QwenImage21Pipeline
        bsz, ch, _frames, lh, lw = noisy_latents.shape
        vae_scale = 16
        packed = pipeline_cls._pack_latents(noisy_latents, bsz, ch, lh, lw)
        img_shapes = [[(1, lh, lw)]] * bsz
        img_mask = torch.ones((bsz, packed.shape[1]), dtype=torch.bool, device=noisy_latents.device)
        enc = prompt_embeds[0] if isinstance(prompt_embeds, (list, tuple)) else prompt_embeds
        out = model(
            hidden_states=packed,
            encoder_hidden_states=enc,
            encoder_hidden_states_mask=prompt_embeds_mask,
            timestep=timestep,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
        return pipeline_cls._unpack_latents(out, lh * vae_scale, lw * vae_scale, vae_scale)

    try:
        noisy_list = list(noisy_latents.unsqueeze(2).unbind(dim=0))
        pred = model(noisy_list, timestep, prompt_embeds, return_dict=False)[0]
        return -torch.stack(pred, dim=0).squeeze(2)
    except (TypeError, RuntimeError):
        try:
            out = model(noisy_latents, timestep, prompt_embeds)
        except TypeError:
            enc = prompt_embeds[0] if isinstance(prompt_embeds, (list, tuple)) else prompt_embeds
            out = model(hidden_states=noisy_latents, timestep=timestep, encoder_hidden_states=enc, return_dict=False)
        if hasattr(out, "sample"):
            return out.sample
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preference-db", required=True, help="Path to the PreferenceStore sqlite db (see scripts/training/sync_from_data_forge_dpo.sh).")
    p.add_argument("--blob-root", default="data/blobs", help="Root dir chosen_ref/rejected_ref blob:// paths resolve against.")
    p.add_argument("--pretrained-model-name-or-path",
                   default="Qwen/Qwen-Image-2.1",
                   help=(
                       "UPDATED (training pipeline audit, Oct 2026): default changed "
                       "from Tongyi-MAI/Z-Image-Turbo (retired Polish path) to "
                       "Qwen/Qwen-Image-2.1 (active Polish path). "
                       "IMPORTANT — UNVERIFIED MODULE NAMES: this loop uses "
                       "--lora-target-modules (default: to_q,to_k,to_v,to_out.0) "
                       "and encode_prompt() which were originally calibrated for "
                       "Z-Image-Turbo's specific pipeline class. Qwen-Image-2.1 is "
                       "also a single-stream MMDiT but its exact attention module "
                       "names and encode_prompt() return shape MUST be verified "
                       "against the real model on actual hardware before a production "
                       "run. To inspect: load AutoPipelineForText2Image.from_pretrained("
                       "'Qwen/Qwen-Image-2.1') and print([name for name, _ in "
                       "pipe.transformer.named_modules()]) to confirm the target "
                       "module names. The velocity-prediction DPO loss math "
                       "(flow_matching_dpo_loss) is architecture-agnostic and "
                       "transfers directly once the API surface is confirmed."
                   ))
    p.add_argument("--lora-adapter-path", default=None, help="Existing LoRA adapter to continue from (e.g. the base fine-tune's output). If unset, DPO trains a fresh adapter on top of the base pretrained weights.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--source", action="append", default=None, help="Restrict to specific preference sources (e.g. pickapic_v2). Repeatable. Default: all sources in the db.")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--beta", type=float, default=2000.0, help="DPO inverse-temperature — see dpo_loss.py's docstring for why this default is a starting point, not a tuned value.")
    p.add_argument("--fm-anchor-weight", type=float, default=0.0, help="Flow-matching anchor regularization weight (Wallace et al. CVPR 2024 / Kim et al. NeurIPS 2024). 0.0 disables it.")
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument(
        "--lr-warmup-steps", type=int, default=100,
        help=(
            "This training loop previously had no LR scheduler at all — "
            "plain constant AdamW(lr=learning_rate) from step 0, unlike "
            "every sibling config in this repo. A randomly-initialized "
            "LoRA adapter taking full-LR AdamW steps from step 0, against "
            "a DPO loss with beta=2000, is exactly what warmup protects "
            "against. Default 100 matches the sibling dreambooth script's "
            "value."
        ),
    )
    p.add_argument(
        "--lr-scheduler", type=str, default="constant_with_warmup",
        choices=["constant", "constant_with_warmup", "linear", "cosine"],
    )
    p.add_argument("--lora-rank", type=int, default=32, help="LoRA rank dimension. Set to 64 for 48GB hardware.")
    p.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha scaling. Defaults to lora_rank // 2 (or lora_rank if rank <= 2).")
    p.add_argument(
        "--use-dora", action="store_true", default=False,
        help=(
            "Enable Weight-Decomposed Low-Rank Adaptation (DoRA, Liu et al., ICML 2024). "
            "Decomposes weights into magnitude and directional components before low-rank adaptation, "
            "empirically improving visual fidelity and prompt alignment without inference overhead."
        ),
    )
    p.add_argument(
        "--use-rslora", action="store_true", default=False,
        help="Enable rank-stabilized LoRA alpha/sqrt(r) scaling (Kalajdzievski, 2023).",
    )
    p.add_argument(
        "--loraplus-lr-ratio", type=float, default=4.0,
        help="LoRA+ differential learning rate multiplier for lora_B matrices (Hayou et al., ICML 2024).",
    )
    p.add_argument(
        "--lora-target-modules", type=str,
        default="to_q,to_k,to_v,to_out.0,img_mlp.gate_layer,img_mlp.proj,img_mlp.out",
        help=(
            "Target modules for LoRA/DoRA adaptation on Qwen-Image-2.1. "
            "Default includes attention projections (to_q,to_k,to_v,to_out.0) and "
            "SwiGLU feedforward projections (img_mlp.gate_layer,img_mlp.proj,img_mlp.out). "
            "Run scripts/inspect_qwen_transformer_modules.py to introspect and verify "
            "exact module names on physical hardware."
        ),
    )
    p.add_argument(
        "--curriculum-margin", type=float, default=None,
        help="Optional CVPR 2025 curriculum margin difficulty threshold (Croitoru et al., 2025).",
    )
    p.add_argument(
        "--lora-dropout", type=float, default=0.0,
        help=(
            "UPGRADE: LoRA dropout on the adapter's own low-rank "
            "layers (separate from the base model's own dropout, which "
            "stays frozen either way). 0.0 preserves prior behavior "
            "exactly. A small value (0.0-0.1) is a standard, cheap "
            "generalization lever worth sweeping on a preference set "
            "this small relative to the base model's pretraining "
            "corpus — set only if overfitting shows up in the "
            "train/val implicit-reward-margin gap (finding #3's new "
            "validation loop is what would surface this)."
        ),
    )
    p.add_argument(
        "--flip-prob", type=float, default=0.0,
        help=(
            "UPGRADE (reconsidered this review pass): per-pair, PAIRED "
            "horizontal flip (chosen and rejected always flipped "
            "together, never independently — see dpo_dataset.py's "
            "__getitem__ for why independent flips would corrupt the "
            "preference signal). Defaults to 0.0 (no behavior change): "
            "this is the final high-fidelity Polish stage, and a "
            "horizontal flip mirrors any on-screen UI text into "
            "unreadable backward glyphs — a real risk this project has "
            "no per-record text-density signal to guard against. Set to "
            "a small nonzero value (0.1-0.3) only once you've confirmed "
            "your preference corpus's text density tolerates it; the "
            "heldout validation split (--val-every) never applies it "
            "regardless of this flag."
        ),
    )
    p.add_argument(
        "--val-batch-size", type=int, default=None,
        help=(
            "UPGRADE: defaults to --train-batch-size if unset, but can "
            "safely be set HIGHER — validation runs entirely under "
            "torch.no_grad() (no autograd graph, no Adam moment "
            "buffers, no gradient-accumulation bookkeeping), so it has "
            "none of --train-batch-size's memory overhead and a larger "
            "value here is a real, low-risk way to make each validation "
            "pass more representative without touching the memory "
            "budget that --train-batch-size (deliberately left at 1 by "
            "default — see this file's module docstring) is "
            "conservative about."
        ),
    )
    p.add_argument("--train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--max-train-steps", type=int, default=1000)
    p.add_argument("--checkpointing-steps", type=int, default=200)
    p.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-grad-norm", type=float, default=1.0,
        help=(
            "UPGRADE (finding #6): this loop previously had NO gradient "
            "clipping at all, unlike sketch/train.py (grad_clip: 1.0). "
            "DPO's loss is beta * (implicit reward margin) with "
            "beta=2000 by default — a large multiplier on an already-"
            "noisy quantity (a difference of two MSE differences), "
            "exactly the setup where one outlier batch produces a "
            "destabilizing gradient spike. Diffusion-DPO reference "
            "implementations clip for this reason. Set to 0 to disable."
        ),
    )
    p.add_argument(
        "--ema-decay", type=float, default=0.9995,
        help=(
            "UPGRADE (finding #5): EMA of the trainable LoRA parameters, "
            "checkpointed and used for the FINAL saved adapter (not for "
            "the loss/backward path, which always uses the live weights "
            "— standard EMA usage). A 2024 ablation comparing diffusion "
            "vs. token-based (MaskGIT-style) generative training found "
            "EMA 'beneficial almost universally' for diffusion models, "
            "vs. negligible-or-harmful for token-based ones — this tier "
            "(Z-Image-Turbo, flow-matching/diffusion family) is exactly "
            "the regime where it helps; the Sketch tier (MaskGIT-style) "
            "deliberately does NOT get EMA for the same reason (see "
            "sketch/train.py — no code change there is not an oversight)."
            " Set to 0 to disable."
        ),
    )
    p.add_argument("--val-fraction", type=float, default=0.05, help="Deterministic heldout fraction of preference pairs, matching the PRD's 5%% stratified holdout convention.")
    p.add_argument("--val-every", type=int, default=100, help="Run heldout implicit-reward-margin eval every N optimizer steps. 0 disables validation.")
    p.add_argument("--val-batches", type=int, default=20, help="Cap on validation batches per eval call — mirrors sketch/train.py's val_batches for the same reason (a monitoring signal, not a full pass every time).")
    p.add_argument(
        "--target-passes", type=float, default=None,
        help=(
            "UPGRADE (finding #4): when set, --max-train-steps is IGNORED "
            "and recomputed as round(target_passes * len(train_pairs) / "
            "(train_batch_size * gradient_accumulation_steps)) from the "
            "actual synced preference-pair count. max_train_steps=1000 "
            "against Pick-a-Pic v2 + HPDv2's combined ~1.8M-pair volume "
            "sees only ~0.2%% of available pairs at effective batch 4 — "
            "calibrated as a smoke-test default (Oxen.ai's own reference "
            "table calls 1000 steps 'quick test runs'), not scaled up "
            "once real preference-pair volume was known. Leave unset to "
            "keep --max-train-steps exactly as given."
        ),
    )
    p.add_argument(
        "--dataloader-num-workers", type=int, default=None,
        help="Number of PyTorch DataLoader workers (auto-tuned on Linux/0 on Windows if unset).",
    )
    p.add_argument(
        "--allow-tf32", action="store_true", default=False,
        help="Enable TF32 matrix math on Ampere/Ada/Hopper CUDA GPUs.",
    )
    p.add_argument(
        "--offload-ref", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "Keep frozen ref_transformer on CPU between micro-batch forward passes to save ~14GB VRAM. "
            "Pass --no-offload-ref only when GPU VRAM accommodates both policy and reference models simultaneously."
        ),
    )
    p.add_argument(
        "--share-ref-transformer", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "Share a single BF16 base transformer across frozen reference ('sft_ref' or disabled adapter) "
            "and trainable 'policy' adapter to eliminate the second ~14GB transformer weight copy."
        ),
    )
    return p


def build_dataset(args, split: str = "train"):
    """Returns a torch.utils.data.Dataset yielding
    (chosen_pixel_values, rejected_pixel_values, prompt) triples from
    real PreferenceStore records — resolved through the shared BlobStore.
    split="val" returns the deterministic heldout complement (finding #3).
    Validation never applies flip augmentation (flip_prob=0.0 regardless
    of --flip-prob) — augmentation exists to widen the TRAINING
    distribution; the heldout eval should measure real performance on
    the actual (unflipped) held-out data, matching sketch/train.py's own
    choice to force cfg_dropout_prob=0.0 for its validation loader.
    """
    from krivex_training.polish.dpo_dataset import PreferencePairDataset

    return PreferencePairDataset(
        args.preference_db, args.blob_root, args.source, args.resolution,
        split=split, val_fraction=args.val_fraction,
        flip_prob=args.flip_prob if split == "train" else 0.0,
    )


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO)

    import torch
    from accelerate import Accelerator
    from diffusers import AutoPipelineForText2Image
    from diffusers.training_utils import compute_density_for_timestep_sampling
    from peft import LoraConfig
    from torch.utils.data import DataLoader

    from krivex_training.polish.dora_sota import (
        build_loraplus_dora_param_groups,
        encode_vae_latents_qwen_or_standard,
        infer_lora_config_from_checkpoint,
        load_lora_adapter_into_transformer,
        resolve_lora_target_modules,
        save_peft_adapter_config_if_missing,
    )
    from krivex_training.polish.dpo_loss import (
        apply_exponential_dpo_shift,
        apply_flow_matching_shift,
        ema_warmup_decay,
        flow_matching_dpo_loss,
        flow_matching_velocity_target,
        noise_latent_at_timestep,
    )

    mixed_precision = args.mixed_precision if torch.cuda.is_available() else "no"
    if torch.cuda.is_available():
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if args.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=mixed_precision,
    )
    torch.manual_seed(args.seed)

    # UPGRADE (finding #2, [Critical]): this is the single most severe
    # bug this review found. The documented, canonical path (./train.sh
    # --all) is supposed to run polish-default (base LoRA fine-tune)
    # THEN polish-dpo continuing from it (train.sh --list's own text:
    # "via diffusers' own dreambooth-LoRA script, THEN refined further
    # by polish-dpo"; PRD §6's model-stack table describes one
    # continuous "LoRA fine-tune + Diffusion-DPO" line). But both
    # shipped DPO configs default lora-adapter-path to null, and neither
    # train_polish_dpo.sh nor this script ever threaded the base
    # fine-tune's output_dir through automatically — so the documented
    # default run silently DPO-aligns the vanilla pretrained weights,
    # never the UI-domain-adapted ones, and throws away the base
    # fine-tune step with no error and no log line. Fixed here (not just
    # in the shell wrapper) so this is loud and correct regardless of
    # how train_dpo.py is invoked: if the caller didn't pass
    # --lora-adapter-path, auto-detect the base fine-tune's conventional
    # output_dir (training/configs/polish_stage1_default_lora.yaml's
    # output_dir) and use it, unless it genuinely doesn't exist yet — in
    # which case this is loud about falling back to a fresh adapter
    # rather than silently doing so.
    if args.lora_adapter_path is None:
        base_lora_path = _find_default_base_lora_dir()
        if base_lora_path is not None:
            args.lora_adapter_path = str(base_lora_path)
            log.warning(
                "auto_detected_base_lora_adapter",
                extra={
                    "path": args.lora_adapter_path,
                    "note": "--lora-adapter-path was not set; auto-continuing DPO from the "
                             "base fine-tune's conventional output_dir. Pass "
                             "--lora-adapter-path explicitly to silence this, or to "
                             "point at a different checkpoint.",
                },
            )
        else:
            log.warning(
                "dpo_training_fresh_adapter_no_base_finetune",
                extra={
                    "checked_paths": list(_DEFAULT_BASE_LORA_CANDIDATES),
                    "note": "No --lora-adapter-path given and no base fine-tune checkpoint "
                             "found at any candidate output_dir. DPO will train a FRESH "
                             "adapter on top of the raw pretrained weights, NOT the "
                             "UI-domain-adapted ones — this means the base fine-tune stage "
                             "is being skipped for this run. This is intentional only if "
                             "that is really what you want; otherwise run polish-default "
                             "first (./train.sh polish-default) before polish-dpo.",
                },
            )

    dataset = build_dataset(args, split="train")
    is_cuda = torch.cuda.is_available()
    dl_workers = 0 if os.name == "nt" else (
        args.dataloader_num_workers
        if args.dataloader_num_workers is not None
        else min(8, max(2, (os.cpu_count() or 4) // 2))
    )
    dl_kwargs = {
        "num_workers": dl_workers,
        "pin_memory": is_cuda,
        "persistent_workers": dl_workers > 0,
    }
    dataloader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, **dl_kwargs)

    if args.target_passes is not None:
        effective_batch = max(1, args.train_batch_size * args.gradient_accumulation_steps)
        scaled_steps = max(1, round(args.target_passes * len(dataset) / effective_batch))
        log.info(
            "max_train_steps_rescaled_to_corpus",
            extra={
                "configured_max_train_steps": args.max_train_steps, "available_pairs": len(dataset),
                "effective_batch": effective_batch, "target_passes": args.target_passes,
                "scaled_max_train_steps": scaled_steps,
            },
        )
        args.max_train_steps = scaled_steps
    else:
        effective_batch = max(1, args.train_batch_size * args.gradient_accumulation_steps)
        approx_passes = (args.max_train_steps * effective_batch) / max(1, len(dataset))
        if approx_passes < 0.5:
            log.warning(
                "max_train_steps_may_be_undersized",
                extra={
                    "max_train_steps": args.max_train_steps, "available_pairs": len(dataset),
                    "approx_passes_covered": round(approx_passes, 4),
                    "note": "max_train_steps covers well under half a pass over the available "
                             "preference pairs at this effective batch size — consider "
                             "--target-passes instead of a fixed step count.",
                },
            )

    val_dataloader = None
    if args.val_every > 0:
        try:
            val_dataset = build_dataset(args, split="val")
            val_batch_size = args.val_batch_size if args.val_batch_size is not None else args.train_batch_size
            val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, **dl_kwargs)
        except ValueError as e:
            log.warning("dpo_validation_split_empty", extra={"error": str(e)})

    # Policy pipeline — trainable LoRA adapter on the transformer only
    # (VAE and text encoder stay frozen, matching the base fine-tune's
    # own convention — see training/README.md's polish-tier section).
    weight_dtype = torch.bfloat16 if (mixed_precision == "bf16" and torch.cuda.is_available()) else torch.float32
    if "qwen-image-2.1" in args.pretrained_model_name_or_path.lower():
        from diffusers import QwenImage21Pipeline

        policy_pipe = QwenImage21Pipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            torch_dtype=weight_dtype,
        )
    else:
        policy_pipe = AutoPipelineForText2Image.from_pretrained(
            args.pretrained_model_name_or_path,
            torch_dtype=weight_dtype,
        )

    fm_shift = float(getattr(policy_pipe.scheduler.config, "shift", 1.0))
    log.info("flow_matching_shift_detected", extra={"shift": fm_shift, "resolution": args.resolution})

    _alpha = args.lora_alpha if args.lora_alpha is not None else max(1, args.lora_rank // 2)
    _raw_targets = (
        [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        if getattr(args, "lora_target_modules", None)
        else ["to_q", "to_k", "to_v", "to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"]
    )
    _target_list = resolve_lora_target_modules(policy_pipe.transformer, _raw_targets)

    _shared_ref_mode = bool(args.share_ref_transformer and hasattr(policy_pipe.transformer, "set_adapter"))
    _has_sft_ref_adapter = False

    if args.lora_adapter_path:
        if _shared_ref_mode:
            from peft import set_peft_model_state_dict

            ckpt_rank, ckpt_alpha, ckpt_use_dora, ckpt_use_rslora, cleaned_state = (
                infer_lora_config_from_checkpoint(
                    args.lora_adapter_path,
                    fallback_rank=args.lora_rank,
                    fallback_alpha=_alpha,
                    fallback_use_dora=getattr(args, "use_dora", True),
                    fallback_use_rslora=getattr(args, "use_rslora", True),
                )
            )
            lora_cfg = LoraConfig(
                r=ckpt_rank,
                lora_alpha=ckpt_alpha,
                lora_dropout=args.lora_dropout,
                init_lora_weights="gaussian",
                use_dora=ckpt_use_dora,
                use_rslora=ckpt_use_rslora,
                target_modules=_target_list,
            )
            policy_pipe.transformer.add_adapter(lora_cfg, adapter_name="sft_ref")
            policy_pipe.transformer.add_adapter(lora_cfg, adapter_name="policy")
            set_peft_model_state_dict(policy_pipe.transformer, cleaned_state, adapter_name="sft_ref")
            set_peft_model_state_dict(policy_pipe.transformer, cleaned_state, adapter_name="policy")
            for name, param in policy_pipe.transformer.named_parameters():
                param.requires_grad_(".policy." in name or name.endswith(".policy.weight"))
            policy_pipe.transformer.set_adapter("policy")
            _has_sft_ref_adapter = True
            log.info(
                "loaded_shared_sft_ref_adapter",
                extra={"path": args.lora_adapter_path, "rank": ckpt_rank, "alpha": ckpt_alpha, "use_dora": ckpt_use_dora},
            )
        else:
            from peft import set_peft_model_state_dict

            ckpt_rank, ckpt_alpha, ckpt_use_dora, ckpt_use_rslora, cleaned_state = (
                infer_lora_config_from_checkpoint(
                    args.lora_adapter_path,
                    fallback_rank=args.lora_rank,
                    fallback_alpha=_alpha,
                    fallback_use_dora=getattr(args, "use_dora", True),
                    fallback_use_rslora=getattr(args, "use_rslora", True),
                )
            )
            if cleaned_state and hasattr(policy_pipe.transformer, "add_adapter"):
                lora_cfg = LoraConfig(
                    r=ckpt_rank,
                    lora_alpha=ckpt_alpha,
                    lora_dropout=args.lora_dropout,
                    init_lora_weights="gaussian",
                    use_dora=ckpt_use_dora,
                    use_rslora=ckpt_use_rslora,
                    target_modules=_target_list,
                )
                policy_pipe.transformer.add_adapter(lora_cfg, adapter_name="default")
                set_peft_model_state_dict(policy_pipe.transformer, cleaned_state, adapter_name="default")
                log.info(
                    "continuing_from_existing_adapter",
                    extra={
                        "path": args.lora_adapter_path,
                        "rank": ckpt_rank,
                        "alpha": ckpt_alpha,
                        "use_dora": ckpt_use_dora,
                        "use_rslora": ckpt_use_rslora,
                    },
                )
            else:
                try:
                    load_lora_adapter_into_transformer(
                        policy_pipe.transformer,
                        args.lora_adapter_path,
                        adapter_name="default",
                        fallback_rank=args.lora_rank,
                        fallback_alpha=_alpha,
                        fallback_use_dora=getattr(args, "use_dora", True),
                        fallback_use_rslora=getattr(args, "use_rslora", True),
                        requested_targets=_raw_targets,
                    )
                except (ValueError, OSError, RuntimeError):
                    policy_pipe.load_lora_weights(args.lora_adapter_path, adapter_name="default")
                log.info("continuing_from_existing_adapter", extra={"path": args.lora_adapter_path})
            for name, param in policy_pipe.transformer.named_parameters():
                if "lora_" in name.lower():
                    param.requires_grad_(True)
    else:
        policy_pipe.transformer.add_adapter(
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=_alpha,
                lora_dropout=args.lora_dropout,
                init_lora_weights="gaussian",
                use_dora=getattr(args, "use_dora", False),
                use_rslora=getattr(args, "use_rslora", False),
                target_modules=_target_list,
            ),
            adapter_name="policy",
        )
        policy_pipe.transformer.set_adapter("policy")
        _num_layers = getattr(getattr(policy_pipe.transformer, "config", None), "num_layers", 32)
        _matched_lora_modules = [
            name for name, mod in policy_pipe.transformer.named_modules()
            if hasattr(mod, "lora_A") or type(mod).__name__.startswith("Lora")
        ]
        if not _matched_lora_modules:
            raise RuntimeError(
                f"LoRA target module mismatch: zero modules matched in policy_pipe.transformer for {_target_list}."
            )
        _expected_module_count = len(_target_list) * _num_layers
        if len(_matched_lora_modules) != _expected_module_count:
            log.warning(
                "lora_module_count_differs_from_32_block_estimate",
                extra={
                    "expected": _expected_module_count,
                    "matched": len(_matched_lora_modules),
                    "targets": _target_list,
                },
            )
    _n_trainable = sum(p.numel() for p in policy_pipe.transformer.parameters() if p.requires_grad)
    if _n_trainable == 0:
        raise RuntimeError(
            "No trainable parameters found on policy_pipe.transformer after adapter setup — "
            "LoRA loading/attachment silently produced zero trainable weights. Check "
            "--lora-target-modules against the real module names on this pipeline's "
            "transformer class, or that --lora-adapter-path points at a real LoRA checkpoint."
        )
    log.info("policy_adapter_ready", extra={"trainable_params": _n_trainable, "matched_modules": len(_matched_lora_modules) if "_matched_lora_modules" in locals() else None})

    ref_transformer = None
    if not _shared_ref_mode:
        if "qwen-image-2.1" in args.pretrained_model_name_or_path.lower():
            from diffusers import QwenImage21Pipeline

            ref_pipe = QwenImage21Pipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=weight_dtype,
            )
        else:
            ref_pipe = AutoPipelineForText2Image.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=weight_dtype,
            )
        if args.lora_adapter_path:
            try:
                load_lora_adapter_into_transformer(
                    ref_pipe.transformer,
                    args.lora_adapter_path,
                    adapter_name="default",
                    fallback_rank=args.lora_rank,
                    fallback_alpha=_alpha,
                    fallback_use_dora=getattr(args, "use_dora", True),
                    fallback_use_rslora=getattr(args, "use_rslora", True),
                    requested_targets=_raw_targets,
                )
            except (ValueError, OSError, RuntimeError):
                ref_pipe.load_lora_weights(args.lora_adapter_path, adapter_name="default")
        ref_pipe.transformer.requires_grad_(False)
        ref_pipe.transformer.eval()
        ref_transformer = ref_pipe.transformer

        del ref_pipe.vae
        if hasattr(ref_pipe, "text_encoder"):
            del ref_pipe.text_encoder
        if hasattr(ref_pipe, "text_encoder_2"):
            del ref_pipe.text_encoder_2
        if hasattr(ref_pipe, "text_encoder_3"):
            del ref_pipe.text_encoder_3
        del ref_pipe
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.offload_ref:
            ref_transformer.to("cpu")
        else:
            ref_transformer.to(accelerator.device)
    else:
        log.info("dpo_shared_ref_transformer_enabled", extra={"has_sft_ref_adapter": _has_sft_ref_adapter})

    vae = policy_pipe.vae
    vae.requires_grad_(False)
    vae.to(accelerator.device)
    # Move text encoders to accelerator device so encode_prompt runs on GPU
    for attr in ["text_encoder", "text_encoder_2", "text_encoder_3"]:
        te = getattr(policy_pipe, attr, None)
        if te is not None and hasattr(te, "to"):
            te.to(accelerator.device)
            te.requires_grad_(False)
    policy_transformer = policy_pipe.transformer

    if hasattr(policy_transformer, "enable_gradient_checkpointing"):
        policy_transformer.enable_gradient_checkpointing()
        log.info("policy_transformer_gradient_checkpointing_enabled")
    else:
        log.warning("policy_transformer_gradient_checkpointing_unavailable")

    optimizer_kwargs: dict[str, object] = {}
    if torch.cuda.is_available():
        optimizer_kwargs["fused"] = True
    loraplus_ratio = float(getattr(args, "loraplus_lr_ratio", 4.0))
    if getattr(args, "use_dora", False) or loraplus_ratio != 1.0:
        opt_params = build_loraplus_dora_param_groups(
            policy_transformer,
            base_lr=args.learning_rate,
            loraplus_lr_ratio=loraplus_ratio,
            magnitude_lr_scale=1.0,
            weight_decay=0.01,
            magnitude_weight_decay=0.0,
        )
    else:
        optimizer_kwargs["lr"] = args.learning_rate
        opt_params = [p for p in policy_transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, **optimizer_kwargs)
    from diffusers.optimization import get_scheduler

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # ref_transformer removed from accelerator.prepare() — that call
    # would move/wrap it onto the accelerator device immediately,
    # undoing the CPU-resident placement above before training starts.
    policy_transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        policy_transformer, optimizer, dataloader, lr_scheduler
    )

    # UPGRADE (finding #5): EMA of the trainable (LoRA) parameters.
    # Standard usage — the live weights are always what's optimized and
    # used for the forward passes below; the EMA shadow is only read at
    # checkpoint/save time, giving the diffusion-family regime's
    # documented benefit without touching the loss/backward path at all.
    ema_params = None
    if args.ema_decay > 0.0:
        trainable_params = [p for p in accelerator.unwrap_model(policy_transformer).parameters() if p.requires_grad]
        ema_params = [p.detach().clone() for p in trainable_params]

    def _update_ema(step: int) -> None:
        if ema_params is None:
            return
        # UPGRADE (this review pass): warmup the decay rather than pinning
        # it at args.ema_decay from step 0 — see dpo_loss.py's
        # ema_warmup_decay docstring for why a fixed 0.9995-class decay
        # is close to a no-op improvement over ~1000-4000 step DPO runs
        # without this.
        decay = ema_warmup_decay(step, args.ema_decay)
        trainable_params = [p for p in accelerator.unwrap_model(policy_transformer).parameters() if p.requires_grad]
        with torch.no_grad():
            for ema_p, p in zip(ema_params, trainable_params):
                ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)

    def _save_adapter(path: str | Path, use_ema: bool) -> None:
        from peft.utils import get_peft_model_state_dict

        save_dir = str(path)
        unwrapped = accelerator.unwrap_model(policy_transformer)
        peft_keys = list(unwrapped.peft_config.keys()) if (hasattr(unwrapped, "peft_config") and unwrapped.peft_config) else []
        adapter_name = "policy" if "policy" in peft_keys else (peft_keys[0] if peft_keys else "default")

        def _write_weights() -> None:
            transformer_lora_layers = get_peft_model_state_dict(unwrapped, adapter_name=adapter_name)
            save_fn = getattr(type(policy_pipe), "save_lora_weights", None)
            if callable(save_fn):
                save_fn(save_directory=save_dir, transformer_lora_layers=transformer_lora_layers)
                save_peft_adapter_config_if_missing(
                    save_dir,
                    unwrapped,
                    adapter_name=adapter_name,
                    fallback_rank=int(args.lora_rank),
                    fallback_alpha=int(_alpha),
                    fallback_use_dora=bool(args.use_dora),
                    fallback_use_rslora=bool(args.use_rslora),
                )
            else:
                unwrapped.save_pretrained(save_dir)

        if use_ema and ema_params is not None:
            trainable_params = [p for p in unwrapped.parameters() if p.requires_grad]
            originals = [p.detach().clone() for p in trainable_params]
            with torch.no_grad():
                for p, ema_p in zip(trainable_params, ema_params):
                    p.copy_(ema_p)
            try:
                _write_weights()
            finally:
                with torch.no_grad():
                    for p, orig in zip(trainable_params, originals):
                        p.copy_(orig)
        else:
            _write_weights()

    def _forward_dpo_ref_pair(
        noisy_c: torch.Tensor,
        noisy_r: torch.Tensor,
        t_c: torch.Tensor,
        t_r: torch.Tensor,
        prompt_embeds: list[torch.Tensor] | torch.Tensor,
        prompt_embeds_mask: list[torch.Tensor] | torch.Tensor | None,
        pipe_cls: type,
        *,
        empty_cache_after_offload: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ref_transformer is None:
            unwrapped_pol = accelerator.unwrap_model(policy_transformer)
            if _has_sft_ref_adapter:
                unwrapped_pol.set_adapter("sft_ref")
                try:
                    rv_c = forward_velocity(
                        unwrapped_pol, noisy_c, t_c, prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                    )
                    rv_r = forward_velocity(
                        unwrapped_pol, noisy_r, t_r, prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                    )
                    return rv_c, rv_r
                finally:
                    unwrapped_pol.set_adapter("policy")
            with unwrapped_pol.disable_adapter():
                rv_c = forward_velocity(
                    unwrapped_pol, noisy_c, t_c, prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                )
                rv_r = forward_velocity(
                    unwrapped_pol, noisy_r, t_r, prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                )
                return rv_c, rv_r
        if args.offload_ref:
            ref_transformer.to(accelerator.device)
        rv_c = forward_velocity(
            ref_transformer, noisy_c, t_c, prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
        )
        rv_r = forward_velocity(
            ref_transformer, noisy_r, t_r, prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
        )
        if args.offload_ref:
            ref_transformer.to("cpu")
            if empty_cache_after_offload and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return rv_c, rv_r

    def _sample_paired_noised_latents(
        chosen_latents: torch.Tensor, rejected_latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample shared flow-matching timestep and Gaussian noise for paired DPO preference paths
        (Wallace et al. CVPR 2024 Eq. 14), falling back cleanly when tensor shapes differ."""
        bsz = chosen_latents.shape[0]
        u = compute_density_for_timestep_sampling(
            weighting_scheme="logit_normal", batch_size=bsz,
            logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
        )
        shared_shape = chosen_latents.shape == rejected_latents.shape
        u_r = u if shared_shape else compute_density_for_timestep_sampling(
            weighting_scheme="logit_normal", batch_size=bsz,
            logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
        )
        if chosen_latents.ndim == 5:
            u = apply_exponential_dpo_shift(u, (chosen_latents.shape[-2] * chosen_latents.shape[-1]) // 4)
            u_r = apply_exponential_dpo_shift(u_r, (rejected_latents.shape[-2] * rejected_latents.shape[-1]) // 4)
        else:
            u = apply_flow_matching_shift(u, fm_shift)
            u_r = apply_flow_matching_shift(u_r, fm_shift)
        sigma_shape = (bsz, *([1] * (chosen_latents.ndim - 1)))
        sigma_c = u.to(chosen_latents.device).view(*sigma_shape)
        sigma_r = u_r.to(rejected_latents.device).view(*sigma_shape)
        noise_c = torch.randn_like(chosen_latents)
        noise_r = noise_c if shared_shape else torch.randn_like(rejected_latents)
        noisy_c = noise_latent_at_timestep(chosen_latents, noise_c, sigma_c)
        noisy_r = noise_latent_at_timestep(rejected_latents, noise_r, sigma_r)
        target_c = flow_matching_velocity_target(chosen_latents, noise_c)
        target_r = flow_matching_velocity_target(rejected_latents, noise_r)
        return noisy_c, noisy_r, sigma_c.flatten(), sigma_r.flatten(), target_c, target_r

    def _run_dpo_validation() -> dict | None:
        """Heldout implicit-reward-margin eval (finding #3) — the metric
        dpo_loss.py already computes per-batch but this loop previously
        discarded entirely; no validation signal existed anywhere for
        the DPO stage. model.eval()/no_grad, never affects optimization.
        """
        if val_dataloader is None:
            return None
        policy_transformer.eval()
        margins, losses = [], []

        try:
            with torch.no_grad():
                for i, batch in enumerate(val_dataloader):
                    if i >= args.val_batches:  # cap eval cost, same discipline as sketch/train.py's val_batches
                        break
                    chosen_latents = encode_vae_latents_qwen_or_standard(
                        vae, batch["chosen_pixel_values"].to(accelerator.device)
                    )
                    rejected_latents = encode_vae_latents_qwen_or_standard(
                        vae, batch["rejected_pixel_values"].to(accelerator.device)
                    )
                    noisy_c, noisy_r, t_c, t_r, target_c, target_r = _sample_paired_noised_latents(
                        chosen_latents, rejected_latents
                    )

                    prompt_embeds, prompt_embeds_mask = _extract_prompt_embeds_and_mask(
                        policy_pipe, batch["prompt"], accelerator.device
                    )

                    pipe_cls = type(policy_pipe)
                    pv_c = forward_velocity(
                        policy_transformer, noisy_c, t_c, prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                    )
                    pv_r = forward_velocity(
                        policy_transformer, noisy_r, t_r, prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                    )

                    rv_c, rv_r = _forward_dpo_ref_pair(
                        noisy_c, noisy_r, t_c, t_r, prompt_embeds, prompt_embeds_mask, pipe_cls,
                        empty_cache_after_offload=True,
                    )

                    out = flow_matching_dpo_loss(
                        policy_v_chosen=pv_c, policy_v_rejected=pv_r, ref_v_chosen=rv_c, ref_v_rejected=rv_r,
                        target_v_chosen=target_c, target_v_rejected=target_r, beta=args.beta, fm_anchor_weight=args.fm_anchor_weight,
                        curriculum_margin=args.curriculum_margin,
                    )
                    margins.append(out.implicit_reward_margin.item())
                    losses.append(out.loss.item())
        finally:
            policy_transformer.train()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not margins:
            return None
        return {
            "val_loss": round(sum(losses) / len(losses), 4),
            "val_implicit_reward_margin": round(sum(margins) / len(margins), 4),
            "val_batches": len(margins),
        }

    global_step = 0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    init_val_metrics = _run_dpo_validation() if args.val_every > 0 else None
    best_val_margin = float(init_val_metrics["val_implicit_reward_margin"]) if init_val_metrics else float("-inf")
    best_val_metrics: dict[str, Any] | None = init_val_metrics
    if init_val_metrics is not None:
        log.info("dpo_initial_baseline_val", extra=init_val_metrics)

    while global_step < args.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(policy_transformer):
                chosen_latents = encode_vae_latents_qwen_or_standard(
                    vae, batch["chosen_pixel_values"].to(accelerator.device)
                )
                rejected_latents = encode_vae_latents_qwen_or_standard(
                    vae, batch["rejected_pixel_values"].to(accelerator.device)
                )

                noisy_chosen, noisy_rejected, t_chosen, t_rejected, target_chosen, target_rejected = (
                    _sample_paired_noised_latents(chosen_latents, rejected_latents)
                )

                prompt_embeds, prompt_embeds_mask = _extract_prompt_embeds_and_mask(
                    policy_pipe, batch["prompt"], accelerator.device
                )

                pipe_cls = type(policy_pipe)

                policy_v_chosen = forward_velocity(
                    policy_transformer, noisy_chosen, t_chosen, prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                )
                policy_v_rejected = forward_velocity(
                    policy_transformer, noisy_rejected, t_rejected, prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask, pipeline_cls=pipe_cls,
                )

                with torch.no_grad():
                    ref_v_chosen, ref_v_rejected = _forward_dpo_ref_pair(
                        noisy_chosen, noisy_rejected, t_chosen, t_rejected,
                        prompt_embeds, prompt_embeds_mask, pipe_cls,
                    )

                out = flow_matching_dpo_loss(
                    policy_v_chosen=policy_v_chosen, policy_v_rejected=policy_v_rejected,
                    ref_v_chosen=ref_v_chosen, ref_v_rejected=ref_v_rejected,
                    target_v_chosen=target_chosen, target_v_rejected=target_rejected,
                    beta=args.beta, fm_anchor_weight=args.fm_anchor_weight,
                    curriculum_margin=args.curriculum_margin,
                )

                accelerator.backward(out.loss)
                if accelerator.sync_gradients and args.max_grad_norm > 0.0:
                    # UPGRADE (finding #6): previously no clipping at all in
                    # this loop. Only meaningful once grads are fully
                    # accumulated (accelerator.sync_gradients), matching
                    # accelerate's own documented pattern for combining
                    # clip_grad_norm_ with gradient accumulation.
                    accelerator.clip_grad_norm_(
                        [p for p in policy_transformer.parameters() if p.requires_grad],
                        args.max_grad_norm,
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                _update_ema(global_step)
                global_step += 1
                if args.val_every > 0 and global_step % args.val_every == 0:
                    val_metrics = _run_dpo_validation()
                    if val_metrics is not None:
                        log.info("dpo_val_step", extra={"step": global_step, **val_metrics})
                        if float(val_metrics["val_implicit_reward_margin"]) > best_val_margin:
                            best_val_margin = float(val_metrics["val_implicit_reward_margin"])
                            best_val_metrics = {**val_metrics, "step": global_step}
                            _save_adapter(output_dir / "best", use_ema=True)
                if global_step % 10 == 0:
                    log.info(
                        "dpo_step",
                        extra={
                            "step": global_step,
                            "loss": out.loss.item(),
                            "dpo_term": out.dpo_term.item(),
                            "fm_anchor_term": out.fm_anchor_term.item(),
                            "implicit_reward_margin": out.implicit_reward_margin.item(),
                        },
                    )
                if global_step % args.checkpointing_steps == 0:
                    _save_adapter(output_dir / f"checkpoint-{global_step}", use_ema=False)
                if global_step >= args.max_train_steps:
                    break

    _save_adapter(output_dir / "final", use_ema=True)
    summary_payload = {
        "max_train_steps": global_step,
        "use_dora": bool(getattr(args, "use_dora", False)),
        "use_rslora": bool(getattr(args, "use_rslora", False)),
        "loraplus_lr_ratio": loraplus_ratio,
        "initial_val_metrics": init_val_metrics,
        "best_val_metrics": best_val_metrics,
        "improved_over_initial_ref": (
            bool(
                best_val_metrics
                and init_val_metrics
                and best_val_metrics.get("val_implicit_reward_margin", 0.0)
                > init_val_metrics.get("val_implicit_reward_margin", 0.0)
            )
            if (init_val_metrics is not None and best_val_metrics is not None)
            else None
        ),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    log.info("dpo_training_complete", extra={"output_dir": str(output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

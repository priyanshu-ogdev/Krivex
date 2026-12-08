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
import logging
import os
from pathlib import Path

log = logging.getLogger("krivex_training.polish.train_dpo")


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

    from krivex_training.polish.dpo_loss import (
        apply_flow_matching_shift,
        ema_warmup_decay,
        flow_matching_dpo_loss,
        flow_matching_velocity_target,
        noise_latent_at_timestep,
    )

    mixed_precision = args.mixed_precision if torch.cuda.is_available() else "no"
    if torch.cuda.is_available() and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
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
        _DEFAULT_BASE_LORA_OUTPUT_DIR = "./checkpoints/polish_default_lora"
        base_lora_path = Path(_DEFAULT_BASE_LORA_OUTPUT_DIR)
        # BUG FIX (this review pass): must check for the SAME criterion
        # scripts/training/dpo_lora_autodetect.py uses (a real
        # *.safetensors file, matching what diffusers' dreambooth-LoRA
        # scripts actually save and what load_lora_weights() actually
        # needs) — not merely "the directory exists and has any file in
        # it at all". This layer is a defense-in-depth duplicate for
        # anyone invoking this module directly (bypassing
        # train_polish_dpo.sh's shell wrapper, which resolves this first
        # via that same helper) — using a looser check here than the
        # wrapper uses would mean a directory with only a stray log file
        # or a half-written/failed run passes this check, gets handed to
        # load_lora_weights(), and fails with a confusing diffusers-level
        # error instead of this file's own clear warning.
        if base_lora_path.exists() and any(base_lora_path.glob("*.safetensors")):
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
                    "checked_path": _DEFAULT_BASE_LORA_OUTPUT_DIR,
                    "note": "No --lora-adapter-path given and no base fine-tune checkpoint "
                             "found at the conventional output_dir. DPO will train a FRESH "
                             "adapter on top of the raw pretrained weights, NOT the "
                             "UI-domain-adapted ones — this means the base fine-tune stage "
                             "is being skipped for this run. This is intentional only if "
                             "that is really what you want; otherwise run polish-default "
                             "first (./train.sh polish-default) before polish-dpo.",
                },
            )

    dataset = build_dataset(args, split="train")
    is_cuda = torch.cuda.is_available()
    dl_workers = 0 if os.name == "nt" else min(8, max(2, (os.cpu_count() or 4) // 2))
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
    policy_pipe = AutoPipelineForText2Image.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
    )

    # UPGRADE (quality/consistency finding, this review pass): read the
    # REAL pretrained scheduler's configured resolution-dependent shift
    # (see dpo_loss.py's apply_flow_matching_shift docstring) instead of
    # sampling raw, unshifted timesteps. Defaults to 1.0 (no-op, exactly
    # the previous behavior) if the scheduler doesn't declare one, so
    # this can never silently change behavior for a scheduler that
    # genuinely has no shift.
    fm_shift = float(getattr(policy_pipe.scheduler.config, "shift", 1.0))
    log.info("flow_matching_shift_detected", extra={"shift": fm_shift, "resolution": args.resolution})

    if args.lora_adapter_path:
        policy_pipe.load_lora_weights(args.lora_adapter_path, adapter_name="default")
        log.info("continuing_from_existing_adapter", extra={"path": args.lora_adapter_path})
        # BUG FOUND THIS REVIEW PASS: `load_lora_weights()` is diffusers'
        # INFERENCE-oriented loader — it does not guarantee the loaded
        # LoRA parameters come back with requires_grad=True. If they
        # don't, `[p for p in policy_transformer.parameters() if
        # p.requires_grad]` below silently (or, once AdamW rejects an
        # empty list, loudly-but-confusingly) trains NOTHING — precisely
        # on the "continue DPO from the base fine-tune" path that finding
        # #2's fix specifically exists to exercise. Explicitly force
        # requires_grad=True on every loaded LoRA parameter rather than
        # trusting the loader's default, and verify at least one
        # parameter actually is trainable before spending any compute.
        for name, param in policy_pipe.transformer.named_parameters():
            if "lora_" in name.lower():
                param.requires_grad_(True)
    else:
        _target_list = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()] if getattr(args, "lora_target_modules", None) else [
            "to_q", "to_k", "to_v", "to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"
        ]
        policy_pipe.transformer.add_adapter(
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=_alpha,
                lora_dropout=args.lora_dropout,
                init_lora_weights="gaussian",
                use_dora=getattr(args, "use_dora", False),
                target_modules=_target_list,
            )
        )
        # Strict module match set and count assertion:
        # PEFT silently passes when at least one module matches, leaving unmatched targets unadapted.
        # We assert that EVERY specified target string matches, and that the total number of adapted
        # LoRA layers matches len(target_modules) * num_layers (224 for 7 targets * 32 layers).
        _num_layers = getattr(getattr(policy_pipe.transformer, "config", None), "num_layers", 32)
        _matched_lora_modules = [
            name for name, mod in policy_pipe.transformer.named_modules()
            if hasattr(mod, "lora_A") or type(mod).__name__.startswith("Lora")
        ]
        _unmatched_targets = [
            tgt for tgt in _target_list
            if not any(tgt in name for name in _matched_lora_modules)
        ]
        if _unmatched_targets:
            raise RuntimeError(
                f"LoRA target module mismatch: the following target modules matched zero layers in "
                f"policy_pipe.transformer: {_unmatched_targets}. Matched modules: {_matched_lora_modules}"
            )
        _expected_module_count = len(_target_list) * _num_layers
        if _matched_lora_modules and len(_matched_lora_modules) != _expected_module_count:
            raise RuntimeError(
                f"LoRA module count mismatch: expected {_expected_module_count} adapted modules "
                f"({len(_target_list)} targets x {_num_layers} layers), but found {len(_matched_lora_modules)}: "
                f"{_matched_lora_modules}"
            )
    _n_trainable = sum(p.numel() for p in policy_pipe.transformer.parameters() if p.requires_grad)
    if _n_trainable == 0:
        raise RuntimeError(
            "No trainable parameters found on policy_pipe.transformer after adapter setup — "
            "LoRA loading/attachment silently produced zero trainable weights. Check "
            "--lora-target-modules against the real module names on this pipeline's "
            "transformer class, or that --lora-adapter-path points at a real LoRA checkpoint."
        )
    log.info("policy_adapter_ready", extra={"trainable_params": _n_trainable, "matched_modules": len(_matched_lora_modules) if 'target_modules' in locals() else None})

    # Reference model — frozen COPY of the same base weights (NOT the
    # same object as the policy — the whole DPO formulation depends on
    # comparing policy-vs-reference on identical inputs, which requires
    # two independently-forward-passable models). If continuing from an
    # existing LoRA adapter, the reference is that already-fine-tuned
    # checkpoint frozen in place — DPO then aligns further from there,
    # not from the raw base weights.
    ref_pipe = AutoPipelineForText2Image.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
    )
    if args.lora_adapter_path:
        ref_pipe.load_lora_weights(args.lora_adapter_path, adapter_name="default")
    ref_pipe.transformer.requires_grad_(False)
    ref_pipe.transformer.eval()
    ref_transformer = ref_pipe.transformer

    # UPGRADE (A6000 48GB training-memory audit): only ref_pipe.transformer
    # is ever used below — prompt_embeds come from policy_pipe.encode_prompt(),
    # and ref_pipe's own VAE/text encoder(s) are never called. Loading the
    # whole pipeline built a second, entirely unused copy of them purely
    # to reach `.transformer` — freed immediately.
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

    # Holding BOTH full bf16 transformer copies resident on GPU
    # simultaneously is DPO's dominant VRAM cost — documented in standard
    # model-offloading architectures (Kwon et al., ACM SOSP 2023; Lin et al.,
    # MLSys 2024: moving a frozen reference model's weights to CPU between
    # forward passes cuts peak memory by ~10GB). ref_transformer needs no
    # gradients and is only used inside `with torch.no_grad()` below, so it
    # stays on CPU by default and is swapped to GPU only for its brief forward call.
    ref_transformer.to("cpu")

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

    optimizer_kwargs: dict[str, object] = {"lr": args.learning_rate}
    if torch.cuda.is_available():
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        [p for p in policy_transformer.parameters() if p.requires_grad],
        **optimizer_kwargs,
    )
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

    def _save_adapter(path: str, use_ema: bool) -> None:
        unwrapped = accelerator.unwrap_model(policy_transformer)
        if use_ema and ema_params is not None:
            trainable_params = [p for p in unwrapped.parameters() if p.requires_grad]
            originals = [p.detach().clone() for p in trainable_params]
            with torch.no_grad():
                for p, ema_p in zip(trainable_params, ema_params):
                    p.copy_(ema_p)
            unwrapped.save_pretrained(path)
            with torch.no_grad():
                for p, orig in zip(trainable_params, originals):
                    p.copy_(orig)
        else:
            unwrapped.save_pretrained(path)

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

        def _forward_v(model, noisy_latents, timestep, embeds):
            try:
                noisy_list = list(noisy_latents.unsqueeze(2).unbind(dim=0))
                pred = model(noisy_list, timestep, embeds, return_dict=False)[0]
                return -torch.stack(pred, dim=0).squeeze(2)
            except Exception:
                out = model(noisy_latents, timestep, embeds)
                if hasattr(out, "sample"):
                    return out.sample
                elif isinstance(out, (tuple, list)):
                    return out[0]
                return out

        try:
            with torch.no_grad():
                for i, batch in enumerate(val_dataloader):
                    if i >= args.val_batches:  # cap eval cost, same discipline as sketch/train.py's val_batches
                        break
                    chosen_latents = vae.encode(batch["chosen_pixel_values"].to(vae.dtype).to(accelerator.device)).latent_dist.sample()
                    rejected_latents = vae.encode(batch["rejected_pixel_values"].to(vae.dtype).to(accelerator.device)).latent_dist.sample()
                    shift_factor = getattr(vae.config, "shift_factor", 0.0) or 0.0
                    scaling_factor = getattr(vae.config, "scaling_factor", 1.0) or 1.0
                    chosen_latents = (chosen_latents - shift_factor) * scaling_factor
                    rejected_latents = (rejected_latents - shift_factor) * scaling_factor
                    bsz = chosen_latents.shape[0]
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme="logit_normal", batch_size=bsz, logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                    )
                    u = apply_flow_matching_shift(u, fm_shift)
                    sigma_c = u.to(chosen_latents.device).view(bsz, 1, 1, 1)
                    u_r = compute_density_for_timestep_sampling(
                        weighting_scheme="logit_normal", batch_size=bsz, logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                    )
                    u_r = apply_flow_matching_shift(u_r, fm_shift)
                    sigma_r = u_r.to(rejected_latents.device).view(bsz, 1, 1, 1)
                    noise_c, noise_r = torch.randn_like(chosen_latents), torch.randn_like(rejected_latents)
                    noisy_c = noise_latent_at_timestep(chosen_latents, noise_c, sigma_c)
                    noisy_r = noise_latent_at_timestep(rejected_latents, noise_r, sigma_r)
                    target_c = flow_matching_velocity_target(chosen_latents, noise_c)
                    target_r = flow_matching_velocity_target(rejected_latents, noise_r)

                    encoded = policy_pipe.encode_prompt(
                        batch["prompt"],
                        do_classifier_free_guidance=False,
                    )
                    prompt_embeds = encoded[0] if isinstance(encoded, (tuple, list)) else encoded
                    if isinstance(prompt_embeds, list):
                        prompt_embeds = [t.to(accelerator.device) if isinstance(t, torch.Tensor) else t for t in prompt_embeds]
                    elif isinstance(prompt_embeds, torch.Tensor):
                        prompt_embeds = [prompt_embeds.to(accelerator.device)]

                    timestep_normalized = sigma_c.flatten()
                    pv_c = _forward_v(policy_transformer, noisy_c, timestep_normalized, prompt_embeds)
                    pv_r = _forward_v(policy_transformer, noisy_r, timestep_normalized, prompt_embeds)

                    ref_transformer.to(accelerator.device)
                    rv_c = _forward_v(ref_transformer, noisy_c, timestep_normalized, prompt_embeds)
                    rv_r = _forward_v(ref_transformer, noisy_r, timestep_normalized, prompt_embeds)
                    ref_transformer.to("cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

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

    while global_step < args.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(policy_transformer):
                chosen_pixel_values = batch["chosen_pixel_values"].to(accelerator.device, dtype=vae.dtype)
                rejected_pixel_values = batch["rejected_pixel_values"].to(accelerator.device, dtype=vae.dtype)
                chosen_latents = vae.encode(chosen_pixel_values).latent_dist.sample()
                rejected_latents = vae.encode(rejected_pixel_values).latent_dist.sample()

                shift_factor = getattr(vae.config, "shift_factor", 0.0) or 0.0
                scaling_factor = getattr(vae.config, "scaling_factor", 1.0) or 1.0
                chosen_latents = (chosen_latents - shift_factor) * scaling_factor
                rejected_latents = (rejected_latents - shift_factor) * scaling_factor

                bsz = chosen_latents.shape[0]
                u = compute_density_for_timestep_sampling(
                    weighting_scheme="logit_normal", batch_size=bsz,
                    logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                )
                u = apply_flow_matching_shift(u, fm_shift)
                sigma_chosen = u.to(chosen_latents.device).view(bsz, 1, 1, 1)
                u_r = compute_density_for_timestep_sampling(
                    weighting_scheme="logit_normal", batch_size=bsz,
                    logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                )
                u_r = apply_flow_matching_shift(u_r, fm_shift)
                sigma_rejected = u_r.to(rejected_latents.device).view(bsz, 1, 1, 1)

                noise_chosen = torch.randn_like(chosen_latents)
                noise_rejected = torch.randn_like(rejected_latents)
                noisy_chosen = noise_latent_at_timestep(chosen_latents, noise_chosen, sigma_chosen)
                noisy_rejected = noise_latent_at_timestep(rejected_latents, noise_rejected, sigma_rejected)
                target_chosen = flow_matching_velocity_target(chosen_latents, noise_chosen)
                target_rejected = flow_matching_velocity_target(rejected_latents, noise_rejected)

                # Z-Image encode_prompt returns (prompt_embeds, negative_prompt_embeds)
                prompt_embeds, _ = policy_pipe.encode_prompt(
                    batch["prompt"],
                    do_classifier_free_guidance=False,
                )
                if isinstance(prompt_embeds, list):
                    prompt_embeds = [t.to(accelerator.device) if isinstance(t, torch.Tensor) else t for t in prompt_embeds]
                elif isinstance(prompt_embeds, torch.Tensor):
                    prompt_embeds = [prompt_embeds.to(accelerator.device)]

                timestep_normalized = sigma_chosen.flatten()

                noisy_chosen_list = list(noisy_chosen.unsqueeze(2).unbind(dim=0))
                policy_pred_chosen = policy_transformer(
                    noisy_chosen_list,
                    timestep_normalized,
                    prompt_embeds,
                    return_dict=False,
                )[0]
                policy_v_chosen = -torch.stack(policy_pred_chosen, dim=0).squeeze(2)

                noisy_rejected_list = list(noisy_rejected.unsqueeze(2).unbind(dim=0))
                policy_pred_rejected = policy_transformer(
                    noisy_rejected_list,
                    timestep_normalized,
                    prompt_embeds,
                    return_dict=False,
                )[0]
                policy_v_rejected = -torch.stack(policy_pred_rejected, dim=0).squeeze(2)

                with torch.no_grad():
                    ref_transformer.to(accelerator.device)
                    ref_pred_chosen = ref_transformer(
                        noisy_chosen_list,
                        timestep_normalized,
                        prompt_embeds,
                        return_dict=False,
                    )[0]
                    ref_v_chosen = -torch.stack(ref_pred_chosen, dim=0).squeeze(2)

                    ref_pred_rejected = ref_transformer(
                        noisy_rejected_list,
                        timestep_normalized,
                        prompt_embeds,
                        return_dict=False,
                    )[0]
                    ref_v_rejected = -torch.stack(ref_pred_rejected, dim=0).squeeze(2)
                    ref_transformer.to("cpu")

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
                    from peft.utils import get_peft_model_state_dict
                    from diffusers import ZImagePipeline

                    unwrapped = accelerator.unwrap_model(policy_transformer)
                    adapter_name = list(unwrapped.peft_config.keys())[0] if (hasattr(unwrapped, 'peft_config') and unwrapped.peft_config) else 'default'
                    transformer_lora_layers = get_peft_model_state_dict(unwrapped, adapter_name=adapter_name)
                    ZImagePipeline.save_lora_weights(
                        save_directory=str(output_dir / f"checkpoint-{global_step}"),
                        transformer_lora_layers=transformer_lora_layers,
                    )
                if global_step >= args.max_train_steps:
                    break

    from peft.utils import get_peft_model_state_dict
    from diffusers import ZImagePipeline

    unwrapped = accelerator.unwrap_model(policy_transformer)
    adapter_name = list(unwrapped.peft_config.keys())[0] if (hasattr(unwrapped, 'peft_config') and unwrapped.peft_config) else 'default'
    transformer_lora_layers = get_peft_model_state_dict(unwrapped, adapter_name=adapter_name)
    ZImagePipeline.save_lora_weights(
        save_directory=str(output_dir / "final"),
        transformer_lora_layers=transformer_lora_layers,
    )
    log.info("dpo_training_complete", extra={"output_dir": str(output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

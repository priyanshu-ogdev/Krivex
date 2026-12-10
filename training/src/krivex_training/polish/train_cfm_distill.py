"""Stage 3 Consistency Flow Matching (CFM) & Shortcut Trajectory Distiller for Qwen-Image-2.1.

Distills a 24-30 step Stage 1 SFT DoRA or Stage 2 DiffusionNFT teacher adapter into a
4-8 step student DoRA adapter (`r=32`, `alpha=16`, `use_dora=True`, `use_rslora=True`)
sharing ONE base `QwenImage21Transformer2DModel` (`"teacher"` frozen + `"student"`
trainable + fast EMA target parameters), consuming the existing precomputed NVMe
shard cache (`PrecomputedShardDataset` + `loss_weight_mask` privacy weighting).

References:
- Song & Dhariwal (ICLR 2024): Improved Techniques for Training Consistency Models (Pseudo-Huber)
- Luo et al. (ECCV 2024): Latent Consistency Models (LCM-LoRA)
- Frans et al. (ICLR 2025): One Step Diffusion via Shortcut Models
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .cfm_loss import (
    consistency_distillation_loss,
    consistency_flow_step,
    pseudo_huber_loss,
)
from .dora_sota import (
    apply_exponential_flow_shift,
    build_loraplus_dora_param_groups,
    compute_dynamic_flow_shift_mu,
    infer_lora_config_from_checkpoint,
    latent_focal_frequency_loss,
    latent_haar_frequency_loss,
    resolve_lora_target_modules,
    save_peft_adapter_config_if_missing,
)
from .qwen_manifest import write_manifest
from .qwen_trainer_contract import (
    MODEL_ID,
    MODEL_REVISION,
    audit_prepared_dataset,
)
from .train_sft_dora import (
    BucketShardSampler,
    PrecomputedShardDataset,
    _add_bool_flag,
    _enable_modern_gradient_checkpointing,
    _ensure_diffusers_on_path,
    collate_shard_batch,
)

log = logging.getLogger("krivex_training.polish.train_cfm_distill")

_DEFAULT_TEACHER_LORA_CANDIDATES: tuple[str, ...] = (
    "./checkpoints/polish_qwen_image21_nft/final",
    "./checkpoints/polish_qwen_image21_nft",
    "./checkpoints/polish_qwen_image21_dpo/final",
    "./checkpoints/polish_qwen_image21_dpo/best",
    "./checkpoints/qwen_image21_nft/final",
    "./checkpoints/qwen_image21_nft",
    "./checkpoints/qwen_image21_dpo/final",
    "./checkpoints/qwen_image21_lora_a6000_max/best_ema",
    "./checkpoints/qwen_image21_lora_a6000_max/final",
    "./checkpoints/qwen_image21_lora_a6000_max",
    "./checkpoints/qwen_image21_lora/final",
    "./checkpoints/qwen_image21_lora",
)


def _find_teacher_lora(requested: str | None) -> Path | None:
    if requested:
        cand = Path(requested)
        if cand.is_dir() and any(cand.glob("*.safetensors")):
            return cand
        if (cand / "final").is_dir() and any((cand / "final").glob("*.safetensors")):
            return cand / "final"
    for raw in _DEFAULT_TEACHER_LORA_CANDIDATES:
        cand = Path(raw)
        if cand.is_dir() and any(cand.glob("*.safetensors")):
            return cand
    return None


def _build_discrete_schedule(num_steps: int = 24, *, shift_mu: float | None = None) -> list[float]:
    """Shifted flow timestamps `(t_0=0.0, ..., t_N=1.0)` matching 4-8..24 step Qwen-Image-2.1 ODE."""
    n = max(4, int(num_steps))
    if shift_mu is None:
        return [float(i) / float(n) for i in range(n + 1)]
    ts = torch.linspace(0.0, 1.0, n + 1, dtype=torch.float32)
    shifted = apply_exponential_flow_shift(ts, float(shift_mu))
    shifted[0] = 0.0
    shifted[-1] = 1.0
    return [float(v) for v in shifted.tolist()]


def _build_cfm_img_shapes_and_mask(
    lh: int,
    lw: int,
    image_pad_mask: torch.Tensor,
) -> tuple[list[list[tuple[int, int, int]]], torch.Tensor]:
    """Construct packed `(cond, target)` `img_shapes` and concatenated `img_mask` for `QwenImage21Transformer2DModel`."""
    bsz = image_pad_mask.shape[0]
    target_slots = (lh * lw) // 4
    img_shapes = [[(1, lh, lw), (1, lh, lw)]] * bsz
    img_mask = torch.cat(
        [image_pad_mask.bool(), torch.ones((bsz, target_slots), dtype=torch.bool, device=image_pad_mask.device)],
        dim=1,
    )
    return img_shapes, img_mask


def _cfm_forward_velocity(
    transformer: Any,
    pipeline_cls: Any,
    x_lat: torch.Tensor,
    packed_cond: torch.Tensor,
    pe: torch.Tensor,
    pmask: torch.Tensor,
    img_shapes: list[Any],
    img_mask: torch.Tensor,
    t_val: torch.Tensor,
    *,
    lh: int,
    lw: int,
    weight_dtype: torch.dtype,
    grad: bool,
) -> torch.Tensor:
    bsz = x_lat.shape[0]
    p_x = pipeline_cls._pack_latents(x_lat, bsz, x_lat.shape[1], lh, lw)
    p_in = torch.cat([packed_cond, p_x], dim=1)
    ts = t_val.reshape(bsz).to(device=x_lat.device, dtype=weight_dtype)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = transformer(
            hidden_states=p_in,
            encoder_hidden_states=pe,
            encoder_hidden_states_mask=pmask,
            timestep=ts,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
    out = out[:, -p_x.shape[1] :]
    return pipeline_cls._unpack_latents(out, lh * 16, lw * 16, 16)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="training/configs/cfm_distill_qwen_image21.yaml")
    p.add_argument("--diffusers-dir", default="./third_party/diffusers")
    p.add_argument("--teacher-model-name-or-path", default=MODEL_ID)
    p.add_argument("--pretrained-model-revision", default=MODEL_REVISION)
    p.add_argument("--teacher-lora-path", default=None)
    p.add_argument("--dataset-name", default="./data/polish_qwen_image21_pairs")
    p.add_argument("--cache-dir", default="./data/cache/qwen_shards")
    p.add_argument("--output-dir", default="./checkpoints/qwen_image21_cfm_fast")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument(
        "--lora-layers",
        default="to_q,to_k,to_v,to_out.0,img_mlp.gate_layer,img_mlp.proj,img_mlp.out",
    )
    _add_bool_flag(p, "use_dora", default=True)
    _add_bool_flag(p, "use_rslora", default=True)
    _add_bool_flag(p, "use_flex_attention", default=True)
    _add_bool_flag(p, "compile_blocks", default=True)
    _add_bool_flag(p, "gradient_checkpointing", default=True)
    _add_bool_flag(p, "allow_tf32", default=True)
    p.add_argument("--train-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5.0e-5)
    p.add_argument("--loraplus-lr-ratio", type=float, default=4.0)
    p.add_argument("--lr-scheduler", default="cosine")
    p.add_argument("--lr-warmup-steps", type=int, default=200)
    p.add_argument("--max-train-steps", type=int, default=4000)
    p.add_argument("--checkpointing-steps", type=int, default=500)
    p.add_argument("--huber-c", type=float, default=0.001)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--teacher-num-steps", type=int, default=24)
    p.add_argument("--shortcut-weight", type=float, default=0.25)
    p.add_argument("--haar-loss-weight", type=float, default=0.03)
    p.add_argument("--ffl-loss-weight", type=float, default=0.02)
    p.add_argument("--ode-solver", choices=["euler", "midpoint", "rf_solver"], default="midpoint")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    p.add_argument("--dataloader-num-workers", type=int, default=8)
    p.add_argument("--pad-prompt-multiple", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    return p


def parse_args_with_config(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="training/configs/cfm_distill_qwen_image21.yaml")
    pre_args, _ = pre.parse_known_args(argv)

    parser = build_parser()
    cfg_path = Path(pre_args.config)
    if cfg_path.is_file():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        valid_dests = {act.dest for act in parser._actions}
        defaults = {
            k: v
            for k, v in raw.items()
            if isinstance(k, str) and k in valid_dests and v is not None
        }
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args_with_config(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    _ensure_diffusers_on_path(args.diffusers_dir)
    audited = audit_prepared_dataset(args.dataset_name)
    receipt = audited["receipt"]

    from accelerate import Accelerator
    from accelerate.utils import ProjectConfiguration, set_seed
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import (
        _FLEX_AVAILABLE,
        QwenImage21FlexAttnProcessor,
    )
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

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

    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.teacher_model_name_or_path,
        subfolder="transformer",
        revision=args.pretrained_model_revision,
        torch_dtype=weight_dtype,
    )
    transformer.requires_grad_(False)
    if args.use_flex_attention and torch.cuda.is_available() and _FLEX_AVAILABLE:
        transformer.set_attn_processor(QwenImage21FlexAttnProcessor())
    if args.gradient_checkpointing:
        _enable_modern_gradient_checkpointing(transformer)

    raw_targets = [m.strip() for m in str(args.lora_layers).split(",") if m.strip()]
    target_modules = resolve_lora_target_modules(transformer, raw_targets)

    teacher_lora_dir = _find_teacher_lora(args.teacher_lora_path)
    has_teacher_adapter = teacher_lora_dir is not None
    if has_teacher_adapter and teacher_lora_dir is not None:
        teacher_rank, teacher_alpha, teacher_dora, teacher_rslora, teacher_state = (
            infer_lora_config_from_checkpoint(
                teacher_lora_dir,
                fallback_rank=int(args.rank),
                fallback_alpha=max(1, int(args.rank) // 2),
                fallback_use_dora=bool(args.use_dora),
                fallback_use_rslora=bool(args.use_rslora),
            )
        )
        teacher_cfg = LoraConfig(
            r=teacher_rank,
            lora_alpha=teacher_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
            use_dora=teacher_dora,
            use_rslora=teacher_rslora,
        )
        transformer.add_adapter(teacher_cfg, adapter_name="teacher")
        set_peft_model_state_dict(transformer, teacher_state, adapter_name="teacher")
        log.info(
            "loaded_teacher_adapter",
            extra={"path": str(teacher_lora_dir), "rank": teacher_rank, "alpha": teacher_alpha, "use_dora": teacher_dora},
        )
    else:
        log.warning("distilling_from_base_teacher_no_lora_found", extra={"requested": args.teacher_lora_path})

    student_cfg = LoraConfig(
        r=int(args.rank),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=target_modules,
        use_dora=bool(args.use_dora),
        use_rslora=bool(args.use_rslora),
    )
    transformer.add_adapter(student_cfg, adapter_name="student")
    for name, param in transformer.named_parameters():
        param.requires_grad_(".student." in name or name.endswith(".student.weight"))
    transformer.set_adapter("student")
    transformer.to(accelerator.device)
    if args.compile_blocks and torch.cuda.is_available() and hasattr(transformer, "compile_repeated_blocks"):
        try:
            transformer.compile_repeated_blocks(mode="default", dynamic=True)
        except (RuntimeError, NotImplementedError, TypeError, AttributeError):
            pass

    train_ds = PrecomputedShardDataset(args.cache_dir, split="train")
    train_sampler = BucketShardSampler(
        train_ds, batch_size=args.train_batch_size, drop_last=True, shuffle=True, seed=args.seed
    )
    dl_workers = 0 if os.name == "nt" else max(0, int(args.dataloader_num_workers))
    dl_kwargs: dict[str, Any] = {
        "num_workers": dl_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": functools.partial(collate_shard_batch, pad_prompt_multiple=args.pad_prompt_multiple),
    }
    if dl_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **dl_kwargs)

    param_groups = build_loraplus_dora_param_groups(
        transformer,
        base_lr=args.learning_rate,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        magnitude_weight_decay=0.0,
    )
    trainable_params = [p for g in param_groups for p in g["params"]]
    opt_kw: dict[str, Any] = {"betas": (0.9, 0.999), "eps": 1e-8}
    if torch.cuda.is_available():
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kw)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    transformer, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_loader, lr_scheduler
    )

    unwrapped_ref = accelerator.unwrap_model(transformer)
    named_student = [(n, p) for n, p in unwrapped_ref.named_parameters() if p.requires_grad]
    ema_shadow: dict[str, torch.Tensor] = {
        n: p.detach().to(dtype=torch.float32).clone() for n, p in named_student
    }

    def _update_ema(step_idx: int) -> None:
        decay = min(float(args.ema_decay), (1.0 + step_idx) / (10.0 + step_idx))
        with torch.no_grad():
            for n, p in named_student:
                ema_shadow[n].mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)

    def _save_student(dest_dir: Path, *, use_ema: bool) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(transformer)
        unwrapped.set_adapter("student")
        backups = None
        if use_ema:
            backups = {n: p.detach().clone() for n, p in named_student}
            with torch.no_grad():
                for n, p in named_student:
                    p.data.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))
        try:
            lora_state = get_peft_model_state_dict(unwrapped, adapter_name="student")
            QwenImage21Pipeline.save_lora_weights(save_directory=str(dest_dir), transformer_lora_layers=lora_state)
            save_peft_adapter_config_if_missing(
                dest_dir,
                unwrapped,
                adapter_name="student",
                fallback_rank=int(args.rank),
                fallback_alpha=int(args.lora_alpha),
                fallback_use_dora=bool(args.use_dora),
                fallback_use_rslora=bool(args.use_rslora),
            )
            write_manifest(
                str(dest_dir),
                dataset_dir=str(args.dataset_name),
                resolution=1024,
                rank=int(args.rank),
                lora_alpha=int(args.lora_alpha),
                adaptation="dora" if args.use_dora else "lora",
                use_dora=bool(args.use_dora),
                use_rslora=bool(args.use_rslora),
                training_script="krivex_training.polish.train_cfm_distill",
                base_revision=args.pretrained_model_revision,
                dataset_manifest_sha256=receipt["manifest_sha256"],
                split_counts=receipt["split_counts"],
                lora_target_modules=target_modules,
                trainable_parameter_count=sum(p.numel() for _, p in named_student),
                prompt_template_version="krivex.polish_prompt.v3.pe_prose",
                seed=args.seed,
            )
        finally:
            if backups is not None:
                with torch.no_grad():
                    for n, p in named_student:
                        p.data.copy_(backups[n])

    probe_seq_len = 1024
    if len(train_ds) > 0:
        sample0 = train_ds[0]
        t0 = sample0.get("target_latent")
        if t0 is not None and t0.ndim >= 2:
            probe_seq_len = max(256, int((t0.shape[-2] * t0.shape[-1]) // 4))
    schedule_shift_mu = float(compute_dynamic_flow_shift_mu(probe_seq_len))
    schedule_t = _build_discrete_schedule(args.teacher_num_steps, shift_mu=schedule_shift_mu)
    rng = random.Random(args.seed)
    global_step = 0
    epoch = 0
    t_start = time.monotonic()
    pbar = tqdm(range(args.max_train_steps), desc="CFM Distill Steps", disable=not accelerator.is_local_main_process)

    while global_step < args.max_train_steps:
        train_sampler.set_epoch(epoch)
        transformer.train()
        for batch in train_loader:
            with accelerator.accumulate(transformer):
                tgt = batch["target_latents"].to(device=accelerator.device, dtype=weight_dtype)
                cond = batch["condition_latents"].to(device=accelerator.device, dtype=weight_dtype)
                pe = batch["prompt_embeds"].to(device=accelerator.device, dtype=weight_dtype)
                pmask = batch["prompt_embeds_mask"].to(device=accelerator.device)
                ipm = batch["image_pad_mask"].to(device=accelerator.device)
                spatial_m = (
                    batch["loss_weight_mask"].to(device=accelerator.device, dtype=torch.float32)
                    if batch.get("loss_weight_mask") is not None
                    else None
                )

                bsz, _, _, lh, lw = tgt.shape
                packed_cond = QwenImage21Pipeline._pack_latents(cond, bsz, cond.shape[1], lh, lw)
                img_shapes, img_mask = _build_cfm_img_shapes_and_mask(lh, lw, ipm.to(accelerator.device))

                max_stride = min(4, len(schedule_t) - 1)
                stride = min(max_stride, rng.choice((1, 1, 2, 4)))
                idx_curr = rng.randrange(0, len(schedule_t) - stride)
                t_curr = schedule_t[idx_curr]
                t_next = schedule_t[idx_curr + stride]
                noise = torch.randn_like(tgt)

                unwrapped = accelerator.unwrap_model(transformer)
                fwd_kw: dict[str, Any] = {
                    "transformer": transformer,
                    "pipeline_cls": QwenImage21Pipeline,
                    "packed_cond": packed_cond,
                    "pe": pe,
                    "pmask": pmask,
                    "img_shapes": img_shapes,
                    "img_mask": img_mask,
                    "lh": lh,
                    "lw": lw,
                    "weight_dtype": weight_dtype,
                }

                teacher_v_cache: dict[float, torch.Tensor] = {}

                def _teacher_v_fn(
                    x_next: torch.Tensor,
                    scalar_t: float,
                    _unwrapped: Any = unwrapped,
                    _fwd: dict[str, Any] = fwd_kw,
                    _bsz: int = bsz,
                    _has_t: bool = has_teacher_adapter,
                    _dev: torch.device = accelerator.device,
                    _dt: torch.dtype = weight_dtype,
                    _tcache: dict[float, torch.Tensor] = teacher_v_cache,
                ) -> torch.Tensor:
                    t_key = round(float(scalar_t), 6)
                    if t_key in _tcache:
                        return _tcache[t_key]
                    t_vec = torch.full((_bsz,), float(scalar_t), device=_dev, dtype=_dt)
                    if _has_t:
                        _unwrapped.set_adapter("teacher")
                        try:
                            out_v = _cfm_forward_velocity(x_lat=x_next, t_val=t_vec, grad=False, **_fwd)
                        finally:
                            _unwrapped.set_adapter("student")
                    else:
                        with _unwrapped.disable_adapter():
                            out_v = _cfm_forward_velocity(x_lat=x_next, t_val=t_vec, grad=False, **_fwd)
                    _tcache[t_key] = out_v
                    return out_v

                last_v_student: dict[str, torch.Tensor] = {}

                def _student_x0_net(
                    x_lat: torch.Tensor,
                    t_tensor: torch.Tensor,
                    _unwrapped: Any = unwrapped,
                    _fwd: dict[str, Any] = fwd_kw,
                    _cache: dict[str, torch.Tensor] = last_v_student,
                ) -> torch.Tensor:
                    _unwrapped.set_adapter("student")
                    v_pred = _cfm_forward_velocity(x_lat=x_lat, t_val=t_tensor, grad=True, **_fwd)
                    _cache["v"] = v_pred
                    t_b = t_tensor.to(dtype=x_lat.dtype)
                    return x_lat - t_b * v_pred

                def _ema_x0_net(
                    x_lat: torch.Tensor,
                    t_tensor: torch.Tensor,
                    _unwrapped: Any = unwrapped,
                    _fwd: dict[str, Any] = fwd_kw,
                    _named: list[tuple[str, torch.nn.Parameter]] = named_student,
                    _ema: dict[str, torch.Tensor] = ema_shadow,
                ) -> torch.Tensor:
                    _unwrapped.set_adapter("student")
                    orig = {n: p.detach().clone() for n, p in _named}
                    with torch.no_grad():
                        for n, p in _named:
                            p.data.copy_(_ema[n].to(device=p.device, dtype=p.dtype))
                        v_ema = _cfm_forward_velocity(x_lat=x_lat, t_val=t_tensor, grad=False, **_fwd)
                        for n, p in _named:
                            p.data.copy_(orig[n])
                    t_b = t_tensor.to(dtype=x_lat.dtype)
                    return x_lat - t_b * v_ema

                cfm_out = consistency_distillation_loss(
                    student_net=_student_x0_net,
                    target_net=_ema_x0_net,
                    teacher_v_fn=_teacher_v_fn,
                    clean_latent=tgt,
                    noise=noise,
                    t_next=t_next,
                    t_curr=t_curr,
                    huber_c=float(args.huber_c),
                    spatial_mask=spatial_m,
                    solver=args.ode_solver,
                    ict_weighting=True,
                    euler_flow_parameterization=True,
                )

                total_loss = cfm_out.loss
                v_stu = last_v_student["v"]
                need_x_next = float(args.shortcut_weight) > 0.0 or float(args.haar_loss_weight) > 0.0 or float(args.ffl_loss_weight) > 0.0
                x_next_lat = (1.0 - t_next) * tgt + t_next * noise if need_x_next else tgt
                if float(args.shortcut_weight) > 0.0:
                    with torch.no_grad():
                        v_t1 = _teacher_v_fn(x_next_lat, t_next)
                        t_mid = 0.5 * (t_curr + t_next)
                        x_mid = consistency_flow_step(x_next_lat, t_next, t_mid, v_t1)
                        v_t2 = _teacher_v_fn(x_mid, t_mid)
                        v_shortcut_tgt = 0.5 * (v_t1 + v_t2)
                    v_s = v_stu.float()
                    v_t = v_shortcut_tgt.float()
                    if spatial_m is not None:
                        v_s = v_s * spatial_m
                        v_t = v_t * spatial_m
                    total_loss = total_loss + float(args.shortcut_weight) * pseudo_huber_loss(
                        v_s, v_t, c=float(args.huber_c)
                    )

                if float(args.haar_loss_weight) > 0.0 or float(args.ffl_loss_weight) > 0.0:
                    sig_vec = torch.full((bsz, 1, 1, 1, 1), t_next, device=accelerator.device, dtype=torch.float32)
                    if float(args.haar_loss_weight) > 0.0:
                        haar_term = latent_haar_frequency_loss(
                            v_stu,
                            tgt,
                            x_next_lat,
                            sig_vec,
                            sigma_cutoff=0.65,
                            levels=2,
                            spatial_mask=spatial_m,
                        )
                        total_loss = total_loss + float(args.haar_loss_weight) * haar_term
                    if float(args.ffl_loss_weight) > 0.0:
                        ffl_term = latent_focal_frequency_loss(
                            v_stu,
                            tgt,
                            x_next_lat,
                            sig_vec,
                            sigma_cutoff=0.65,
                            spatial_mask=spatial_m,
                        )
                        total_loss = total_loss + float(args.ffl_loss_weight) * ffl_term

                accelerator.backward(total_loss)
                if accelerator.sync_gradients and float(args.max_grad_norm) > 0.0:
                    accelerator.clip_grad_norm_(trainable_params, float(args.max_grad_norm))
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                _update_ema(global_step)
                pbar.update(1)
                if global_step % 50 == 0:
                    pbar.set_postfix(loss=f"{total_loss.item():.4f}", cfm=f"{cfm_out.loss.item():.4f}")
                if (
                    args.checkpointing_steps > 0
                    and global_step % int(args.checkpointing_steps) == 0
                    and accelerator.is_main_process
                ):
                    _save_student(output_dir / f"checkpoint-{global_step}", use_ema=False)
                if global_step >= int(args.max_train_steps):
                    break
        epoch += 1

    if accelerator.is_main_process:
        final_dir = output_dir / "final"
        _save_student(final_dir, use_ema=True)
        # Mirror final weights at output_dir root so env KRIVEX_POLISH_FAST_LORA_PATH works out of the box
        for sf in final_dir.glob("*.safetensors"):
            shutil.copy2(sf, output_dir / sf.name)
        for meta_name in ("manifest.json", "adapter_config.json"):
            mp = final_dir / meta_name
            if mp.is_file():
                shutil.copy2(mp, output_dir / meta_name)

        # Held-out student (EMA) vs unadapted zero-shot base Qwen-Image-2.1 comparison probe
        base_val_fm_loss: float | None = None
        student_val_fm_loss: float | None = None
        try:
            probe_ds = PrecomputedShardDataset(args.cache_dir, split="validation")
        except (ValueError, FileNotFoundError):
            probe_ds = train_ds
        if len(probe_ds) > 0:
            eval_unwrapped = accelerator.unwrap_model(transformer)
            eval_unwrapped.eval()
            named_s = [(n, p) for n, p in eval_unwrapped.named_parameters() if "student" in n and p.requires_grad]
            backups_eval: dict[str, torch.Tensor] = {}
            if ema_shadow is not None:
                with torch.no_grad():
                    for n, p in named_s:
                        backups_eval[n] = p.detach().clone()
                        p.data.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))
            t_mid_eval = float(schedule_t[len(schedule_t) // 2])
            eval_gen = torch.Generator(device=accelerator.device).manual_seed(int(args.seed) + 2026)
            base_losses: list[float] = []
            stud_losses: list[float] = []
            try:
                probe_sampler = BucketShardSampler(
                    probe_ds, batch_size=min(4, len(probe_ds)), drop_last=False, shuffle=False
                )
                probe_indices = next(iter(probe_sampler))
                probe_batch = collate_shard_batch([probe_ds[i] for i in probe_indices])
                p_tgt = probe_batch["target_latents"].to(device=accelerator.device, dtype=weight_dtype)
                p_cond = probe_batch["condition_latents"].to(device=accelerator.device, dtype=weight_dtype)
                p_pe = probe_batch["prompt_embeds"].to(device=accelerator.device, dtype=weight_dtype)
                p_pmask = probe_batch["prompt_embeds_mask"].to(device=accelerator.device)
                p_ipm = probe_batch["image_pad_mask"].to(device=accelerator.device)
                p_spatial = (
                    probe_batch["loss_weight_mask"].to(device=accelerator.device, dtype=torch.float32)
                    if probe_batch["loss_weight_mask"] is not None
                    else None
                )
                p_bsz, _, _, p_lh, p_lw = p_tgt.shape
                p_packed = QwenImage21Pipeline._pack_latents(p_cond, p_bsz, p_cond.shape[1], p_lh, p_lw)
                p_shapes, p_img_mask = _build_cfm_img_shapes_and_mask(p_lh, p_lw, p_ipm)
                p_noise = torch.randn(p_tgt.shape, generator=eval_gen, device=p_tgt.device, dtype=p_tgt.dtype)
                p_xt = (1.0 - t_mid_eval) * p_tgt + t_mid_eval * p_noise
                p_v_tgt = (p_noise - p_tgt).float()
                p_t_tensor = torch.full((p_bsz,), t_mid_eval, device=accelerator.device, dtype=weight_dtype)
                with torch.inference_mode():
                    eval_unwrapped.set_adapter("student")
                    v_stud = _cfm_forward_velocity(
                        eval_unwrapped, QwenImage21Pipeline, p_xt, p_packed, p_pe, p_pmask,
                        p_shapes, p_img_mask, p_t_tensor, lh=p_lh, lw=p_lw, weight_dtype=weight_dtype, grad=False,
                    ).float()
                    diff_s = (v_stud - p_v_tgt).pow(2)
                    stud_losses.append(float((diff_s * p_spatial).mean().item() if p_spatial is not None else diff_s.mean().item()))
                    if hasattr(eval_unwrapped, "disable_adapter"):
                        with eval_unwrapped.disable_adapter():
                            v_base = _cfm_forward_velocity(
                                eval_unwrapped, QwenImage21Pipeline, p_xt, p_packed, p_pe, p_pmask,
                                p_shapes, p_img_mask, p_t_tensor, lh=p_lh, lw=p_lw, weight_dtype=weight_dtype, grad=False,
                            ).float()
                        diff_b = (v_base - p_v_tgt).pow(2)
                        base_losses.append(float((diff_b * p_spatial).mean().item() if p_spatial is not None else diff_b.mean().item()))
            except (RuntimeError, ValueError, TypeError, AttributeError) as probe_exc:
                log.warning("cfm_base_comparison_probe_skipped", extra={"error": str(probe_exc)})
            finally:
                if backups_eval:
                    with torch.no_grad():
                        for n, p in named_s:
                            p.data.copy_(backups_eval[n])
                eval_unwrapped.train()
            if stud_losses:
                student_val_fm_loss = round(sum(stud_losses) / len(stud_losses), 6)
            if base_losses:
                base_val_fm_loss = round(sum(base_losses) / len(base_losses), 6)

        delta_vs_base = (
            round(student_val_fm_loss - base_val_fm_loss, 6)
            if (student_val_fm_loss is not None and base_val_fm_loss is not None)
            else None
        )
        summary = {
            "status": "complete",
            "steps_completed": global_step,
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "teacher_lora_path": str(teacher_lora_dir) if teacher_lora_dir else None,
            "student_rank": int(args.rank),
            "student_alpha": int(args.lora_alpha),
            "use_dora": bool(args.use_dora),
            "use_rslora": bool(args.use_rslora),
            "schedule_shift_mu": round(schedule_shift_mu, 4),
            "shortcut_weight": float(args.shortcut_weight),
            "haar_loss_weight": float(args.haar_loss_weight),
            "base_val_fm_loss": base_val_fm_loss,
            "student_val_fm_loss": student_val_fm_loss,
            "delta_vs_base_fm": delta_vs_base,
            "improved_over_base": (delta_vs_base <= 0.0) if delta_vs_base is not None else None,
            "output_dir": str(output_dir),
        }
        (output_dir / "distillation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log.info("cfm_distillation_complete", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

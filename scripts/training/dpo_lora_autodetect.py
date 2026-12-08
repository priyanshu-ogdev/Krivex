"""Auto-detection helper for scripts/training/train_polish_dpo.sh.

BUG FIX (docs/review/27_dpo_base_lora_wiring.md): both general-DPO configs
ship with `lora-adapter-path: null`. Per train_dpo.py's own --lora-adapter-path help
text, an unset value means "DPO trains a fresh adapter on top of the base
pretrained weights" — so running the documented, canonical flow
(./train.sh --all, or train_polish_dpo.sh with its default config and no
manual edit) used to silently throw away the polish-default stage's LoRA
fine-tune entirely. The DPO stage would preference-align the vanilla
pretrained base, not the UI-domain-adapted one train.sh --list's
own docstring describes ("...via diffusers' own dreambooth-LoRA script,
THEN refined further by polish-dpo"), and the PRD's §6 model-stack table
describes as ONE continuous "LoRA fine-tune + Diffusion-DPO" line, not two
independent adapters.

Extracted into its own importable module (rather than left inline in the
bash heredoc) specifically so this logic has a real, direct unit test
(tests/training/test_dpo_lora_autodetect.py) instead of only being
exercised by a full end-to-end training run.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

DEFAULT_BASE_LORA_CANDIDATES: tuple[str, ...] = (
    "./checkpoints/qwen_image21_lora_a6000_max",
    "./checkpoints/qwen_image21_lora",
    "./checkpoints/polish_default_lora",
)


def _find_lora_weights_dir(candidate: Path) -> Path | None:
    if candidate.exists() and any(
        p.suffix == ".safetensors" for p in candidate.glob("*.safetensors")
    ):
        return candidate
    final_dir = candidate / "final"
    if final_dir.exists() and any(
        p.suffix == ".safetensors" for p in final_dir.glob("*.safetensors")
    ):
        return final_dir
    return None


def resolve_lora_adapter_path(
    cfg: dict, base_lora_output_dir: str | Path | Iterable[str | Path]
) -> tuple[dict, str]:
    """Given a parsed DPO training config dict, fill in `lora-adapter-path`
    (or `lora_adapter_path`) when the config leaves it unset (None or missing),
    by probing the base SFT LoRA/DoRA output directories in priority order and
    picking the first one with a real `.safetensors` checkpoint.

    An explicit value already in `cfg` (under either hyphenated or underscored
    key) is never touched.

    Returns (possibly-updated cfg, human-readable message to print).
    """
    cfg = dict(cfg)  # don't mutate the caller's dict

    explicit = (
        cfg.get("lora-adapter-path")
        if cfg.get("lora-adapter-path") is not None
        else cfg.get("lora_adapter_path")
    )
    if explicit is not None:
        return cfg, (
            f"[polish-dpo] Using explicit lora-adapter-path from config: {explicit}"
        )

    if isinstance(base_lora_output_dir, (str, Path)):
        candidates = [Path(base_lora_output_dir)]
    else:
        candidates = [Path(p) for p in base_lora_output_dir]

    for candidate in candidates:
        resolved = _find_lora_weights_dir(candidate)
        if resolved is not None:
            if cfg.get("lora_adapter_path") is None:
                cfg.pop("lora_adapter_path", None)
            cfg["lora-adapter-path"] = str(resolved)
            return cfg, (
                f"[polish-dpo] lora-adapter-path was unset — auto-continuing "
                f"from the base fine-tune at {resolved}."
            )

    checked_display = ", ".join(str(c) for c in candidates)
    return cfg, (
        f"[polish-dpo] WARNING: lora-adapter-path is unset and no base LoRA "
        f"fine-tune was found at {checked_display} (run "
        "./scripts/training/train_polish_default_lora.sh first). Proceeding "
        "WITHOUT it — DPO will train a fresh adapter on top of the base "
        "pretrained weights, NOT the UI-domain fine-tune. This is very "
        "likely not what you want for the default (general) DPO stage; "
        "set lora-adapter-path explicitly to silence this warning if it's "
        "intentional."
    )

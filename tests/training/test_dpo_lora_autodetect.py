"""Regression test for docs/review/27_dpo_base_lora_wiring.md's fix:
scripts/training/train_polish_dpo.sh must never silently run the DPO
stage disconnected from the base LoRA fine-tune when a real checkpoint
for it exists on disk.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

from dpo_lora_autodetect import resolve_lora_adapter_path  # noqa: E402


def _make_fake_lora_checkpoint(tmp_path: Path) -> Path:
    lora_dir = tmp_path / "checkpoints" / "polish_default_lora"
    lora_dir.mkdir(parents=True)
    (lora_dir / "pytorch_lora_weights.safetensors").write_bytes(b"fake")
    return lora_dir


def test_auto_detects_base_lora_when_checkpoint_exists(tmp_path) -> None:
    lora_dir = _make_fake_lora_checkpoint(tmp_path)
    cfg = {"lora-adapter-path": None, "output-dir": "x"}

    new_cfg, message = resolve_lora_adapter_path(cfg, lora_dir)

    assert new_cfg["lora-adapter-path"] == str(lora_dir)
    assert "auto-continuing" in message
    assert "WARNING" not in message


def test_warns_and_leaves_unset_when_no_checkpoint_exists(tmp_path) -> None:
    missing_dir = tmp_path / "checkpoints" / "polish_default_lora"
    cfg = {"lora-adapter-path": None, "output-dir": "x"}

    new_cfg, message = resolve_lora_adapter_path(cfg, missing_dir)

    assert new_cfg["lora-adapter-path"] is None
    assert "WARNING" in message
    assert "fresh adapter" in message


def test_explicit_config_value_is_never_overridden(tmp_path) -> None:
    lora_dir = _make_fake_lora_checkpoint(tmp_path)
    explicit_path = "models/dpo_checkpoints/stage1_general"
    cfg = {"lora-adapter-path": explicit_path, "output-dir": "x"}

    new_cfg, message = resolve_lora_adapter_path(cfg, lora_dir)

    assert new_cfg["lora-adapter-path"] == explicit_path
    assert explicit_path in message


def test_missing_key_entirely_is_treated_same_as_none(tmp_path) -> None:
    """A config dict that never had the key at all (e.g. a hand-edited
    YAML that dropped the line) must be handled the same way as an
    explicit `null` — .get() with no default returns None either way,
    but this locks that equivalence in."""
    lora_dir = _make_fake_lora_checkpoint(tmp_path)
    cfg = {"output-dir": "x"}  # no "lora-adapter-path" key at all

    new_cfg, message = resolve_lora_adapter_path(cfg, lora_dir)

    assert new_cfg["lora-adapter-path"] == str(lora_dir)


def test_does_not_mutate_caller_dict(tmp_path) -> None:
    lora_dir = _make_fake_lora_checkpoint(tmp_path)
    cfg = {"lora-adapter-path": None, "output-dir": "x"}

    resolve_lora_adapter_path(cfg, lora_dir)

    assert cfg["lora-adapter-path"] is None  # original untouched


def test_auto_detects_qwen_candidates_and_underscore_yaml_key(tmp_path) -> None:
    qwen_dir = tmp_path / "checkpoints" / "qwen_image21_lora"
    (qwen_dir / "final").mkdir(parents=True)
    (qwen_dir / "final" / "pytorch_lora_weights.safetensors").write_bytes(b"qwen")
    cfg = {"lora_adapter_path": None, "output_dir": "x"}

    new_cfg, message = resolve_lora_adapter_path(
        cfg,
        [
            tmp_path / "checkpoints" / "qwen_image21_lora_a6000_max",
            qwen_dir,
            tmp_path / "checkpoints" / "polish_default_lora",
        ],
    )

    assert new_cfg["lora-adapter-path"] == str(qwen_dir / "final")
    assert "lora_adapter_path" not in new_cfg
    assert "auto-continuing" in message
    assert cfg["lora_adapter_path"] is None


def test_explicit_underscore_lora_adapter_path_is_preserved(tmp_path) -> None:
    qwen_dir = _make_fake_lora_checkpoint(tmp_path)
    cfg = {"lora_adapter_path": "./checkpoints/custom_dora", "output_dir": "x"}

    new_cfg, message = resolve_lora_adapter_path(cfg, [qwen_dir])

    assert new_cfg["lora_adapter_path"] == "./checkpoints/custom_dora"
    assert "./checkpoints/custom_dora" in message


def test_polish_qwen_dpo_yaml_cli_flags_parse_cleanly() -> None:
    import yaml
    from krivex_training.polish.train_dpo import build_parser

    cfg_path = Path(__file__).resolve().parents[2] / "training" / "configs" / "polish_qwen_image21_dpo.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ignored = {"pipeline_class", "conditioning_contract", "ablation_id", "ablation_hypothesis"}

    cli_args: list[str] = []
    for key, value in cfg.items():
        if key in ignored or value is None:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cli_args.append(flag)
            continue
        cli_args.append(f"{flag}={value}")

    parsed = build_parser().parse_args(cli_args)
    assert parsed.dataloader_num_workers == 8
    assert parsed.allow_tf32 is True
    assert parsed.offload_ref is True
    assert parsed.use_dora is True


def test_forward_velocity_handles_mmdit_and_zimage_signatures() -> None:
    import torch
    from krivex_training.polish.train_dpo import forward_velocity

    class _StandardMMDiT:
        def __call__(self, noisy_latents, timestep, embeds):
            # Echo timestep along channel 0 so tests can confirm chosen vs rejected timesteps match!
            return noisy_latents * timestep.view(-1, 1, 1, 1)

    class _ZImageLike:
        def __call__(self, noisy_list, timestep, embeds, return_dict=False):
            assert isinstance(noisy_list, list)
            preds = [-t.squeeze(1) * 0.5 for t in noisy_list]
            return (preds,)

    latents = torch.ones((2, 4, 4, 4))
    timesteps = torch.tensor([0.25, 0.75])
    embeds = [torch.zeros((2, 8, 16))]

    out_std = forward_velocity(_StandardMMDiT(), latents, timesteps, embeds)
    assert torch.allclose(out_std[0], torch.full((4, 4, 4), 0.25))
    assert torch.allclose(out_std[1], torch.full((4, 4, 4), 0.75))

    out_zi = forward_velocity(_ZImageLike(), latents, timesteps, embeds)
    assert torch.allclose(out_zi, torch.full((2, 4, 4, 4), 0.5))

"""Tests for the VAE config checker."""

import json
from pathlib import Path

import pytest

from data_forge.agents.vae_checker import VAEConfigError, check_vae_config


class TestVAEChecker:
    def test_valid_config(self, sample_vae_config: Path):
        result = check_vae_config(sample_vae_config, expected_channels=64, expected_downsample=16)
        assert result["verified"] is True
        assert result["channels"] == 64

    def test_wrong_channels(self, tmp_path: Path):
        config_dir = tmp_path / "vae"
        config_dir.mkdir()
        (config_dir / "config.json").write_text(json.dumps({"latent_channels": 32}))

        with pytest.raises(VAEConfigError, match="channel count mismatch"):
            check_vae_config(config_dir, expected_channels=64)

    def test_missing_config(self, tmp_path: Path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(VAEConfigError, match="No VAE config found"):
            check_vae_config(empty_dir)

    def test_qwen_image_21_vae_config_with_z_dim_and_scale_factor_spatial(self, tmp_path: Path):
        """Qwen-Image-2.1 uses in/out_channels=4 (RGBA), z_dim=64, scale_factor_spatial=16, and 64-d mean/std."""
        config_dir = tmp_path / "qwen_vae"
        config_dir.mkdir()
        (config_dir / "config.json").write_text(json.dumps({
            "_class_name": "AutoencoderKLQwenImage21",
            "in_channels": 4,
            "out_channels": 4,
            "z_dim": 64,
            "scale_factor_spatial": 16,
            "temperal_downsample": [False, True, True, True],
            "latents_mean": [0.5] * 64,
            "latents_std": [3.2] * 64,
        }))

        result = check_vae_config(config_dir, expected_channels=64, expected_downsample=16)
        assert result["verified"] is True
        assert result["channels"] == 64
        assert result["downsample"] == 16

        (config_dir / "config.json").write_text(json.dumps({
            "in_channels": 4,
            "out_channels": 4,
            "z_dim": 64,
            "scale_factor_spatial": 16,
            "latents_mean": [0.5] * 16,
        }))
        with pytest.raises(VAEConfigError, match="latents_mean length mismatch"):
            check_vae_config(config_dir, expected_channels=64, expected_downsample=16)
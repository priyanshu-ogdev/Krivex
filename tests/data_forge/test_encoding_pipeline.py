from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from data_forge.config import EncoderSpec, PipelineConfig, StageConfig
from data_forge.data.storage import StorageManager
from data_forge.stages.s08_encoding import EncodingStage


class _Manifest:
    def __init__(self, records):
        self.records = records
        self.updates = []

    def get_records_by_ids(self, record_ids):
        by_id = {record.id: record for record in self.records}
        return [by_id[record_id] for record_id in record_ids if record_id in by_id]

    def bulk_update_records(self, updates, stage):
        self.updates.extend(updates)


class _Vae:
    def __init__(self):
        self.batch_sizes = []

    def encode(self, batch):
        self.batch_sizes.append(batch.shape[0])
        latents = torch.zeros((batch.shape[0], 4, 8, 8), dtype=batch.dtype)
        return SimpleNamespace(
            latent_dist=SimpleNamespace(sample=lambda: latents)
        )


class _Engine:
    def __init__(self, vae):
        self.vae = vae

    def get_encoder(self, name):
        assert name == "z_image_vae"
        return self.vae


@pytest.mark.asyncio
async def test_encoding_pipeline_batches_and_invalidates_stale_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(StorageManager, "mid_flight_check", lambda self: {"safe": True})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    config = PipelineConfig()
    config.data_root = tmp_path
    config.encoders = {
        "z_image_vae": EncoderSpec(model_id="test-vae", revision="test-revision")
    }
    config.stages["s08_encoding"] = StageConfig(
        enabled=True,
        params={"vae_batch_size": 2, "max_encoding_resolution": 256},
    )

    records = []
    image_paths = []
    for index in range(3):
        image_path = tmp_path / f"input-{index}.png"
        Image.new("RGB", (64, 64), (index * 20, 40, 80)).save(image_path)
        image_paths.append(image_path)
        records.append(
            SimpleNamespace(
                id=f"record-{index}",
                status="routed",
                scrubbed_image_path=image_path.name,
                structure_output={"layout_type": "test"},
            )
        )

    manifest = _Manifest(records)
    vae = _Vae()
    stage = EncodingStage()

    first = await stage.run(
        manifest, config, [record.id for record in records], _Engine(vae)
    )
    assert first.records_processed == len(records)
    assert sorted(vae.batch_sizes) == [1, 2]
    assert all(
        {"z_image_latent", "control_map"}.issubset(update["encoding_paths"])
        for update in manifest.updates
        if update.get("new_status") == "encoded"
    )

    calls_after_first_run = len(vae.batch_sizes)
    second = await stage.run(
        manifest, config, [record.id for record in records], _Engine(vae)
    )
    assert second.records_processed == len(records)
    assert len(vae.batch_sizes) == calls_after_first_run

    Image.new("RGB", (64, 64), (255, 0, 0)).save(image_paths[0])
    os_timestamp_ns = 2_000_000_000_000_000_000
    os.utime(image_paths[0], ns=(os_timestamp_ns, os_timestamp_ns))
    await stage.run(manifest, config, [records[0].id], _Engine(vae))
    assert len(vae.batch_sizes) == calls_after_first_run + 1


@pytest.mark.asyncio
async def test_encoding_pipeline_normalizes_mode_latent_and_edge_pads_after_canny(tmp_path, monkeypatch):
    from safetensors import safe_open
    from data_forge.utils.image_utils import pad_to_multiple

    monkeypatch.setattr(StorageManager, "mid_flight_check", lambda self: {"safe": True})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    edge_src = Image.new("RGB", (600, 400), (210, 220, 230))
    padded = pad_to_multiple(edge_src, 32, pad_mode="edge")
    assert padded.size == (608, 416)
    assert padded.getpixel((605, 412)) == (210, 220, 230)

    class _ModeVae:
        def __init__(self):
            self.config = SimpleNamespace(scaling_factor=0.3611, shift_factor=0.1159)
            self.seen_shapes = []

        def encode(self, batch):
            self.seen_shapes.append(tuple(batch.shape))
            raw = torch.full((batch.shape[0], 16, batch.shape[2] // 8, batch.shape[3] // 8), 2.1159, dtype=torch.float32)

            def _forbid_sample():
                raise AssertionError("deterministic mode() must be preferred over sample()")

            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw, sample=_forbid_sample))

    config = PipelineConfig()
    config.data_root = tmp_path
    config.encoders = {"z_image_vae": EncoderSpec(model_id="test-vae", revision="test-revision")}
    config.stages["s08_encoding"] = StageConfig(
        enabled=True,
        params={"vae_batch_size": 1, "max_encoding_resolution": 1024},
    )

    image_path = tmp_path / "ui-nonmult.png"
    edge_src.save(image_path)
    rec = SimpleNamespace(
        id="rec-sota-0",
        status="routed",
        scrubbed_image_path=image_path.name,
        domain="ui_first",
        structure_output={"layout_type": "dashboard", "elements": []},
        ocr_output=None,
    )
    manifest = _Manifest([rec])
    vae = _ModeVae()
    res = await EncodingStage().run(manifest, config, [rec.id], _Engine(vae))
    assert res.records_processed == 1
    assert vae.seen_shapes == [(1, 3, 416, 608)]

    encoded_update = next(u for u in manifest.updates if u.get("new_status") == "encoded")
    latent_path = tmp_path / encoded_update["encoding_paths"]["z_image_latent"]
    with safe_open(str(latent_path), framework="pt") as sf:
        meta = sf.metadata()
        tensor = sf.get_tensor("latent")
        assert meta["latent_mode"] == "mode"
        assert meta["latent_normalized"] == "true"
        assert float(meta["scaling_factor"]) == pytest.approx(0.3611)
        assert float(meta["shift_factor"]) == pytest.approx(0.1159)
        assert float(tensor.mean()) == pytest.approx((2.1159 - 0.1159) * 0.3611, rel=1e-4, abs=1e-4)

    if "canny_edges" in encoded_update["encoding_paths"]:
        with Image.open(tmp_path / encoded_update["encoding_paths"]["canny_edges"]) as edges_img:
            assert edges_img.size == (600, 400)


@pytest.mark.asyncio
async def test_encoding_pipeline_dual_zimage_and_qwen_rgba_paired_latents(tmp_path, monkeypatch):
    from safetensors import safe_open
    from data_forge.utils.completeness import is_encoding_complete

    monkeypatch.setattr(StorageManager, "mid_flight_check", lambda self: {"safe": True})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _ZImgVae:
        config = SimpleNamespace(scaling_factor=0.36, shift_factor=0.1)

        def encode(self, batch):
            raw = torch.ones((batch.shape[0], 16, batch.shape[2] // 8, batch.shape[3] // 8), dtype=torch.float32)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw))

    class _QwenVae:
        def __init__(self):
            self.config = SimpleNamespace(
                z_dim=64,
                scale_factor_spatial=16,
                latents_mean=[0.5] * 64,
                latents_std=[2.0] * 64,
            )
            self.calls = []

        def encode(self, batch):
            self.calls.append(tuple(batch.shape))
            raw = torch.full(
                (batch.shape[0], 64, 1, batch.shape[3] // 16, batch.shape[4] // 16),
                2.5,
                dtype=torch.float32,
            )
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw))

    class _DualEngine:
        def __init__(self, zv, qv):
            self.encoders = {"z_image_vae": zv, "qwen_image_vae": qv}

        def get_encoder(self, name):
            return self.encoders[name]

    config = PipelineConfig()
    config.data_root = tmp_path
    config.encoders = {
        "z_image_vae": EncoderSpec(model_id="z-vae", revision="a" * 40),
        "qwen_image_vae": EncoderSpec(
            model_id="Qwen/Qwen-Image-2.1",
            revision="b" * 40,
            expected_channels=64,
            expected_downsample=16,
        ),
    }
    config.stages["s08_encoding"] = StageConfig(
        enabled=True,
        params={"vae_batch_size": 2, "encode_zimage_latents": True, "encode_qwen_latents": True},
    )

    img_path = tmp_path / "ui_1080p.png"
    Image.new("RGB", (1920, 1080), (24, 36, 52)).save(img_path)
    rec = SimpleNamespace(
        id="rec-dual-0",
        status="routed",
        scrubbed_image_path=img_path.name,
        domain="ui_first",
        source_dataset="seeclick_web",
        structure_output={
            "layout_type": "dashboard",
            "hierarchy_depth": 1,
            "background_style": "solid_dark",
            "elements": [{"type": "button", "bbox": [0.1, 0.2, 0.3, 0.3], "label": "Save"}],
        },
        ocr_output={"text_regions": [{"text": "Save", "bbox": [0.12, 0.22, 0.28, 0.28]}]},
    )
    manifest = _Manifest([rec])
    z_vae, q_vae = _ZImgVae(), _QwenVae()
    res = await EncodingStage().run(manifest, config, [rec.id], _DualEngine(z_vae, q_vae))
    assert res.records_processed == 1

    # Qwen VAE receives 5D 4-channel RGBA at nearest 12-bucket 16:9 sweet-spot size (768, 1376) for both target & condition
    assert q_vae.calls == [(1, 4, 1, 768, 1376), (1, 4, 1, 768, 1376)]
    upd = next(u for u in manifest.updates if u.get("new_status") == "encoded")
    ep = upd["encoding_paths"]
    assert {"z_image_latent", "qwen_image_latent", "condition_image", "control_map"}.issubset(ep)
    rec.encoding_paths = ep
    assert is_encoding_complete(rec, config=config) is True

    with safe_open(str(tmp_path / ep["qwen_image_latent"]), framework="pt") as sf:
        meta = sf.metadata()
        assert meta["z_dim"] == "64"
        assert meta["bucket_height"] == "768"
        assert meta["bucket_width"] == "1376"
        t_lat = sf.get_tensor("target_latent")
        c_lat = sf.get_tensor("condition_latent")
        assert tuple(t_lat.shape) == (1, 64, 1, 48, 86)
        assert tuple(c_lat.shape) == (1, 64, 1, 48, 86)
        assert float(t_lat.mean()) == pytest.approx((2.5 - 0.5) / 2.0, rel=1e-4, abs=1e-4)

    # Re-running cleanly hits both Z-Image and Qwen caches with 0 extra forward calls
    calls_before = len(q_vae.calls)
    res2 = await EncodingStage().run(manifest, config, [rec.id], _DualEngine(z_vae, q_vae))
    assert res2.records_processed == 1
    assert len(q_vae.calls) == calls_before


@pytest.mark.asyncio
async def test_s08_encoding_preserves_rgba_alpha_and_skips_canny_when_zimage_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(StorageManager, "mid_flight_check", lambda self: {"safe": True})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    seen_corner_alphas = []

    class _QwenOnlyVae:
        def __init__(self):
            self.config = SimpleNamespace(
                z_dim=64,
                scale_factor_spatial=16,
                latents_mean=[0.0] * 64,
                latents_std=[1.0] * 64,
            )

        def encode(self, batch):
            seen_corner_alphas.append(float(batch[0, 3, 0, 0, 0].item()))
            raw = torch.zeros((batch.shape[0], 64, 1, batch.shape[3] // 16, batch.shape[4] // 16), dtype=torch.float32)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw))

    class _QwenOnlyEngine:
        def __init__(self, vae):
            self.vae = vae

        def get_encoder(self, name):
            assert name == "qwen_image_vae"
            return self.vae

    config = PipelineConfig()
    config.data_root = tmp_path
    config.encoders = {
        "qwen_image_vae": EncoderSpec(model_id="Qwen/Qwen-Image-2.1", revision="b" * 40, expected_channels=64, expected_downsample=16),
    }
    config.stages["s08_encoding"] = StageConfig(
        enabled=True,
        params={"vae_batch_size": 1, "encode_zimage_latents": False, "encode_qwen_latents": True},
    )

    img_path = tmp_path / "figma_rgba.png"
    rgba_im = Image.new("RGBA", (1024, 1024), (240, 240, 240, 255))
    rgba_im.putpixel((0, 0), (0, 0, 0, 0))
    rgba_im.save(img_path)

    rec = SimpleNamespace(
        id="rec-rgba-0",
        status="routed",
        scrubbed_image_path=img_path.name,
        domain="ui_first",
        source_dataset="figma2code",
        structure_output={"layout_type": "grid", "hierarchy_depth": 1, "elements": [{"type": "card", "bbox": [0.1, 0.1, 0.9, 0.9]}]},
        ocr_output={"text_regions": [{"text": "Figma Card", "bbox": [0.2, 0.2, 0.6, 0.3]}]},
    )
    res = await EncodingStage().run(_Manifest([rec]), config, [rec.id], _QwenOnlyEngine(_QwenOnlyVae()))
    assert res.records_processed == 1
    assert not (tmp_path / "processed" / "control_tokens" / f"{rec.id}_edges.png").exists()
    # Target (idx 0) preserves alpha=0 (-1.0) at (0, 0), while wireframe condition (idx 1) stays opaque (+1.0)
    assert seen_corner_alphas[0] == pytest.approx(-1.0, abs=0.05)
    assert seen_corner_alphas[1] == pytest.approx(1.0, abs=0.05)

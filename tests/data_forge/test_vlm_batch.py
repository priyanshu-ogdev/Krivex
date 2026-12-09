"""Tests for VLMRecordContext, VLMUnifiedPassCoordinator, and unified Phase 4 execution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from data_forge.config import PathsConfig, PipelineConfig, StageConfig
from data_forge.inference.client import ImagePayloadCache
from data_forge.inference.structured_output import CaptionOutput, OCROutput, StructureOutput, TextRegion, UIElement
from data_forge.inference.vlm_batch import VLMRecordContext, VLMUnifiedPassCoordinator
from data_forge.manifest import Manifest, ManifestRecord
from data_forge.orchestrator import Orchestrator


@pytest.fixture
def dummy_image(tmp_path: Path) -> Path:
    img_path = tmp_path / "test_screen.png"
    img = Image.new("RGB", (64, 64), color="blue")
    img.save(img_path)
    return img_path


@pytest.fixture
def mock_tier1():
    t1 = MagicMock()
    t1.generate_caption = AsyncMock(
        return_value=CaptionOutput(
            caption="A modern blue login screen for user authentication",
            ui_elements_mentioned=["button", "input"],
            confidence=0.98,
        )
    )
    t1.extract_structure = AsyncMock(
        return_value=StructureOutput(
            elements=[
                UIElement(
                    type="button",
                    label="Submit",
                    bbox=[0.1, 0.1, 0.3, 0.4],
                )
            ],
            layout_type="form",
            hierarchy_depth=1,
        )
    )
    return t1


@pytest.fixture
def mock_ocr():
    ocr = MagicMock()
    ocr.extract_text = AsyncMock(
        return_value=OCROutput(
            text_regions=[
                TextRegion(text="Submit", bbox=[0.1, 0.1, 0.3, 0.4], role="button_label")
            ],
            confidence=0.95,
        )
    )
    return ocr


@pytest.mark.asyncio
async def test_vlm_record_context_and_coordinator_success(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
):
    config = PipelineConfig()
    config.data_root = tmp_path
    cache = ImagePayloadCache(max_size=10)

    coordinator = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
        image_cache=cache,
    )

    manifest_rec = ManifestRecord(
        id="rec_001",
        source_dataset="test_ui",
        image_path=dummy_image.name,
        safety_tier="safe",
        status="safety_classified",
    )

    ctx = VLMRecordContext(record_id="rec_001", manifest_record=manifest_rec)
    res_ctx = await coordinator.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)

    assert res_ctx.status == "structured"
    assert res_ctx.caption_output is not None
    assert res_ctx.caption_output.caption == "A modern blue login screen for user authentication"
    assert res_ctx.structure_output is not None
    assert len(res_ctx.structure_output.elements) == 1
    assert res_ctx.ocr_output is not None
    assert len(res_ctx.ocr_output.text_regions) == 1

    # Image payload was encoded and cached
    assert res_ctx.image_payload is not None
    mime, b64 = res_ctx.image_payload
    assert mime == "image/png"
    assert len(b64) > 0

    # Verify coordinator passed image_payload to tier1 and ocr
    mock_tier1.generate_caption.assert_awaited_once_with(
        res_ctx.image_path,
        source_caption_hint=None,
        image_payload=res_ctx.image_payload,
    )
    mock_tier1.extract_structure.assert_awaited_once_with(
        res_ctx.image_path,
        image_payload=res_ctx.image_payload,
    )
    mock_ocr.extract_text.assert_awaited_once_with(
        res_ctx.image_path,
        image_payload=res_ctx.image_payload,
    )

    # Convert to manifest updates
    updates = coordinator.to_manifest_updates([res_ctx], run_recaption=True, run_structure=True, run_ocr=True)
    assert len(updates) == 1
    up = updates[0]
    assert up["id"] == "rec_001"
    assert up["new_status"] == "structured"
    assert up["caption"] == "A modern blue login screen for user authentication"
    assert "structure_output" in up
    assert "ocr_output" in up


@pytest.mark.asyncio
async def test_vlm_coordinator_missing_image(tmp_path: Path, mock_tier1, mock_ocr):
    config = PipelineConfig()
    config.data_root = tmp_path

    coordinator = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
    )

    manifest_rec = ManifestRecord(
        id="rec_missing",
        source_dataset="test_ui",
        image_path="non_existent.png",
        safety_tier="safe",
        status="safety_classified",
    )

    ctx = VLMRecordContext(record_id="rec_missing", manifest_record=manifest_rec)
    res_ctx = await coordinator.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)

    assert res_ctx.status == "excluded_failed"
    assert res_ctx.exclusion_reason == "image_missing"

    updates = coordinator.to_manifest_updates([res_ctx])
    assert updates[0]["new_status"] == "excluded_failed"
    assert updates[0]["exclusion_reason"] == "image_missing"


@pytest.mark.asyncio
async def test_vlm_coordinator_subchunk_concurrency(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
):
    config = PipelineConfig()
    config.data_root = tmp_path

    coordinator = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
    )

    records = [
        ManifestRecord(
            id=f"rec_{i:03d}",
            source_dataset="test_ui",
            image_path=dummy_image.name,
            safety_tier="safe",
            status="safety_classified",
        )
        for i in range(5)
    ]

    contexts = await coordinator.process_subchunk(
        records,
        run_recaption=True,
        run_structure=True,
        run_ocr=False,
        concurrency=2,
    )

    assert len(contexts) == 5
    assert all(c.status == "structured" for c in contexts)
    assert mock_tier1.generate_caption.await_count == 5
    assert mock_tier1.extract_structure.await_count == 5


@pytest.mark.asyncio
async def test_orchestrator_phase4_unified_pass(
    tmp_path: Path,
    dummy_image: Path,
    monkeypatch,
):
    config = PipelineConfig()
    config.data_root = tmp_path
    config.paths = PathsConfig(checkpoints="checkpoints")
    config.chunk_size = 10
    config.checkpoint_enabled = True
    from data_forge.config import ModelSpec
    config.models = {
        "tier1": ModelSpec(model_id="test-tier1"),
    }
    config.stages = {
        "s05_recaption": StageConfig(enabled=True),
        "s06_structure": StageConfig(enabled=True),
    }

    manifest = Manifest(tmp_path / "manifest.db")
    rec = manifest.create_record(
        source_dataset="test_ui",
        image_path=dummy_image.name,
    )
    manifest.update_record(
        rec.id,
        "test_init",
        status="safety_classified",
        safety_tier="safe",
    )

    orch = Orchestrator(config, manifest)

    # Mock tier1 engine inside vllm_session
    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()

    class FakeVLMCoordinator:
        def __init__(self, cfg, t1, ocr):
            self.cfg = cfg

        async def process_subchunk(self, records, run_recaption=True, run_structure=True, run_ocr=False):
            return [
                VLMRecordContext(
                    record_id=r.id,
                    manifest_record=r,
                    status="structured",
                    caption_output=CaptionOutput(
                        caption="Unified test caption with details",
                        ui_elements_mentioned=["form"],
                        confidence=0.99,
                    ),
                    structure_output=StructureOutput(elements=[], layout_type="form", hierarchy_depth=1),
                )
                for r in records
            ]

        def to_manifest_updates(self, contexts, run_recaption=True, run_structure=True, run_ocr=False):
            return VLMUnifiedPassCoordinator.to_manifest_updates(
                contexts, run_recaption, run_structure, run_ocr
            )

    import data_forge.inference.vlm_batch as vlm_batch_mod
    monkeypatch.setattr(vlm_batch_mod, "VLMUnifiedPassCoordinator", FakeVLMCoordinator)

    # Run phase 4 via execute_pipeline
    import contextlib

    @contextlib.asynccontextmanager
    async def fake_session(*a, **k):
        yield mock_engine

    import data_forge.inference.engine as engine_module
    monkeypatch.setattr(engine_module.ModelEngine, "vllm_session", staticmethod(fake_session))

    results = await orch.execute_pipeline(stages_filter=["s05_recaption", "s06_structure"])

    updated_rec = manifest.get_record(rec.id)
    assert updated_rec.status == "structured"
    assert updated_rec.caption == "Unified test caption with details"
    assert updated_rec.structure_output is not None

    # Check that stage results were appended for both stages
    assert len(results) == 1
    stage_results = results[0].stage_results
    assert len(stage_results) == 2
    assert stage_results[0].stage_name == "s05_recaption"
    assert stage_results[0].records_processed == 1
    assert stage_results[1].stage_name == "s06_structure"
    assert stage_results[1].records_processed == 1

    # Checkpoints were marked
    assert orch._is_stage_complete("s05_recaption", "chunk_0000_0", [rec.id]) is True
    assert orch._is_stage_complete("s06_structure", "chunk_0000_0", [rec.id]) is True


@pytest.mark.asyncio
async def test_vlm_coordinator_skips_base64_for_local_inference_client(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
    monkeypatch,
):
    """Local loopback InferenceClient must receive local file path rather than 512px JPEG base64."""
    import importlib.util
    import sys
    import httpx
    from data_forge.inference.client import InferenceClient

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    config = PipelineConfig()
    config.data_root = tmp_path

    async_http = httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1")
    try:
        mock_tier1._client = InferenceClient(async_http, model_id="Qwen/Qwen3.5-9B")
        cache = ImagePayloadCache(max_size=10)
        coordinator = VLMUnifiedPassCoordinator(
            config=config,
            tier1_engine=mock_tier1,
            ocr_engine=mock_ocr,
            image_cache=cache,
        )
        rec = ManifestRecord(
            id="rec_local_001",
            source_dataset="test_ui",
            image_path=dummy_image.name,
            safety_tier="safe",
            status="safety_classified",
        )
        ctx = VLMRecordContext(record_id=rec.id, manifest_record=rec)
        res_ctx = await coordinator.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)

        assert res_ctx.status == "structured"
        assert res_ctx.image_payload is None
        mock_tier1.generate_caption.assert_awaited_once_with(
            res_ctx.image_path,
            source_caption_hint=None,
            image_payload=None,
        )
    finally:
        await async_http.aclose()


@pytest.mark.asyncio
async def test_vlm_coordinator_filters_android_control_goal_hints(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
):
    """Trajectory instructions in android_control.source_caption must not leak into caption prompts."""
    config = PipelineConfig()
    config.data_root = tmp_path
    coordinator = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
        image_cache=ImagePayloadCache(max_size=10),
    )
    rec = ManifestRecord(
        id="rec_ac_001",
        source_dataset="android_control",
        image_path=dummy_image.name,
        source_caption="Open Google Maps and make sure the restaurant rating is above 4.5",
        safety_tier="safe",
        status="safety_classified",
    )
    ctx = VLMRecordContext(record_id=rec.id, manifest_record=rec)
    res_ctx = await coordinator.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)
    assert res_ctx.status == "structured"
    mock_tier1.generate_caption.assert_awaited_once_with(
        res_ctx.image_path,
        source_caption_hint="Mobile application user interface screenshot",
        image_payload=res_ctx.image_payload,
    )


@pytest.mark.asyncio
async def test_vlm_coordinator_reuses_valid_source_structure_and_strips_grounding_hints(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
):
    """Canonical source_structure is reused without redundant VLM inference and grounding commands are stripped."""
    config = PipelineConfig()
    config.data_root = tmp_path
    coordinator = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
        image_cache=ImagePayloadCache(max_size=10),
    )
    canonical_struct = {
        "elements": [{"type": "button", "bbox": [0.1, 0.2, 0.4, 0.3], "label": "Save"}],
        "layout_type": "form",
        "hierarchy_depth": 1,
        "background_style": "solid_light",
    }
    rec = ManifestRecord(
        id="rec_seeclick_001",
        source_dataset="seeclick_web",
        image_path=dummy_image.name,
        source_caption="Click the Save icon at [0.25, 0.25]",
        source_structure=canonical_struct,
        safety_tier="safe",
        status="safety_classified",
    )
    ctx = VLMRecordContext(record_id=rec.id, manifest_record=rec)
    res_ctx = await coordinator.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)
    assert res_ctx.status == "structured"
    mock_tier1.extract_structure.assert_not_awaited()
    assert len(res_ctx.structure_output.elements) == 1
    mock_tier1.generate_caption.assert_awaited_once_with(
        res_ctx.image_path,
        source_caption_hint="Web or application user interface screenshot",
        image_payload=res_ctx.image_payload,
    )


@pytest.mark.asyncio
async def test_vlm_coordinator_multi_res_tiers_pii_safe_hint_and_refusal_retry(tmp_path: Path) -> None:
    """High-res UIs get 1024/1280px payloads for Structure/OCR, OCR PII stays out of caption hints, and refusals retry."""
    from PIL import ImageDraw

    config = PipelineConfig()
    config.data_root = tmp_path
    config.stages["s05_recaption"] = StageConfig(params={"ground_with_ocr": True, "batch_size": 320})

    big_img = tmp_path / "scrubbed" / "os_atlas_desktop_windows" / "desk.png"
    big_img.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1920, 1080), (20, 24, 32))
    ImageDraw.Draw(im).rectangle([100, 100, 1800, 960], fill=(45, 95, 180))
    im.save(big_img)

    seen_struct_payloads: list[tuple[str, str] | None] = []
    seen_ocr_payloads: list[tuple[str, str] | None] = []
    seen_caption_calls: list[dict] = []

    t1 = MagicMock()

    async def _struct(path, image_payload=None):
        seen_struct_payloads.append(image_payload)
        return StructureOutput(
            elements=[UIElement(type="card", label="Main panel", bbox=[0.0, 0.0, 0.98, 0.98])],
            layout_type="presentation",
            hierarchy_depth=1,
            background_style="solid_dark",
        )

    async def _cap(path, source_caption_hint=None, image_payload=None):
        seen_caption_calls.append({"hint": source_caption_hint, "payload": image_payload})
        if len(seen_caption_calls) == 1:
            return CaptionOutput(
                caption="As an AI language model I am unable to view this image.",
                ui_elements_mentioned=[],
                confidence=0.2,
            )
        return CaptionOutput(
            caption="Dark themed desktop workspace containing a primary panel and action button.",
            ui_elements_mentioned=["card", "button"],
            confidence=0.96,
        )

    t1.extract_structure = AsyncMock(side_effect=_struct)
    t1.generate_caption = AsyncMock(side_effect=_cap)

    ocr = MagicMock()

    async def _ocr(path, image_payload=None):
        seen_ocr_payloads.append(image_payload)
        return OCROutput(
            text_regions=[
                TextRegion(text="alice@private.io", bbox=[0.1, 0.1, 0.3, 0.15], role="body"),
                TextRegion(text="Deploy App", bbox=[0.5, 0.5, 0.7, 0.6], role="button_label"),
            ],
            confidence=0.95,
        )

    ocr.extract_text = AsyncMock(side_effect=_ocr)

    cache = ImagePayloadCache(max_size=16)
    coord = VLMUnifiedPassCoordinator(config=config, tier1_engine=t1, ocr_engine=ocr, image_cache=cache)
    rec = ManifestRecord(
        id="rec_desk_01",
        source_dataset="os_atlas_desktop_windows",
        scrubbed_image_path="scrubbed/os_atlas_desktop_windows/desk.png",
        image_width=1920,
        image_height=1080,
        safety_tier="safe",
        status="safety_classified",
    )
    out_ctx = await coord.process_record(
        VLMRecordContext(record_id=rec.id, manifest_record=rec),
        run_recaption=True,
        run_structure=True,
        run_ocr=True,
    )
    assert out_ctx.status == "structured"
    assert len(seen_caption_calls) == 2
    assert "As an AI" not in out_ctx.caption_output.caption
    assert out_ctx.structure_output.layout_type == "split"
    assert len(out_ctx.structure_output.elements) == 1
    hint = seen_caption_calls[1]["hint"]
    assert "Theme: solid_dark" in hint
    assert "button_label:Deploy App" in hint
    assert "alice@private.io" not in hint
    # Confirm higher-resolution encoded payloads were supplied cleanly (different size from 768px caption payload)
    assert seen_caption_calls[1]["payload"] is not None
    assert seen_struct_payloads[0] != seen_caption_calls[1]["payload"]
    assert seen_ocr_payloads[0] != seen_caption_calls[1]["payload"]


@pytest.mark.asyncio
async def test_vlm_coordinator_streams_incremental_flushes_without_duplicates(
    tmp_path: Path,
    dummy_image: Path,
    mock_tier1,
    mock_ocr,
):
    """process_subchunk must invoke on_flush at flush_every boundaries and flush trailing items once."""
    config = PipelineConfig()
    config.data_root = tmp_path
    coord = VLMUnifiedPassCoordinator(
        config=config,
        tier1_engine=mock_tier1,
        ocr_engine=mock_ocr,
        image_cache=ImagePayloadCache(max_size=16),
    )
    recs = [
        ManifestRecord(
            id=f"rec_stream_{i}",
            source_dataset="test_ui",
            image_path=dummy_image.name,
            safety_tier="safe",
            status="safety_classified",
        )
        for i in range(5)
    ]
    flush_batches: list[list[str]] = []

    def _on_flush(batch: list[VLMRecordContext]) -> None:
        flush_batches.append([c.record_id for c in batch])

    out = await coord.process_subchunk(
        recs,
        run_recaption=True,
        run_structure=True,
        run_ocr=True,
        concurrency=3,
        on_flush=_on_flush,
        flush_every=2,
    )
    assert [len(b) for b in flush_batches] == [2, 2, 1]
    flushed_ids = [rid for b in flush_batches for rid in b]
    assert set(flushed_ids) == {f"rec_stream_{i}" for i in range(5)}
    assert len(flushed_ids) == 5
    assert [c.record_id for c in out] == [f"rec_stream_{i}" for i in range(5)]

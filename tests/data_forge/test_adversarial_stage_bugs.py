"""Adversarial bug tests covering edge cases across pipeline stages s00-s12."""

import asyncio
import json
from pathlib import Path
import pytest
from PIL import Image

from data_forge.config import PipelineConfig, StageConfig
from data_forge.manifest import Manifest
from data_forge.stages.s03_quality import QualityStage
from data_forge.stages.s04_safety import SafetyStage
from data_forge.stages.s04_5_escalation import EscalationStage
from data_forge.stages.s05_recaption import RecaptionStage
from data_forge.stages.s05_ocr_enrichment import OCREnrichmentStage
from data_forge.stages.s05_5_pii_text_redact import PIITextRedactStage
from data_forge.stages.s06_structure import StructureStage
from data_forge.stages.s07_routing import RoutingStage
from data_forge.stages.s09_heldout import HeldoutStage
from data_forge.stages.s10_audit import AuditStage


@pytest.mark.asyncio
async def test_escalation_handles_exceptions_and_missing_images_without_dropping(manifest, config, sample_image, data_root):
    """Borderline records where Tier-2 fails, throws an exception, or encounters a missing image
    must be marked as excluded_pending_review, NEVER silently dropped."""
    rec1 = manifest.create_record(source_dataset="test", image_path="missing_file.png")
    manifest.update_record(rec1.id, "test", safety_tier="borderline", new_status="safety_classified")

    rel_sample = str(sample_image.relative_to(data_root))
    rec2 = manifest.create_record(source_dataset="test", image_path=rel_sample)
    manifest.update_record(rec2.id, "test", safety_tier="borderline", new_status="safety_classified")

    class MockFailingTier2Engine:
        def __init__(self, *args, **kwargs):
            pass
        async def reclassify_safety(self, img_path, tier1_output):
            raise RuntimeError("Tier-2 GPU inference crash simulation")

    import data_forge.stages.s04_5_escalation as s04_5_mod
    orig_engine = s04_5_mod.Tier2Engine
    s04_5_mod.Tier2Engine = MockFailingTier2Engine
    try:
        stage = EscalationStage()
        result = await stage.run(manifest, config, [rec1.id, rec2.id], engine=object())
        assert result.records_excluded == 2
        
        updated1 = manifest.get_record(rec1.id)
        assert updated1.status == "excluded_pending_review"
        assert updated1.exclusion_reason in ("image_missing", "escalation_exception")

        updated2 = manifest.get_record(rec2.id)
        assert updated2.status == "excluded_pending_review"
        assert updated2.exclusion_reason == "escalation_exception"
    finally:
        s04_5_mod.Tier2Engine = orig_engine


@pytest.mark.asyncio
async def test_stages_handle_none_image_paths_without_directory_open_errors(manifest, config):
    """Stages must cleanly exclude records with None image_path instead of resolving to data_root."""
    from unittest.mock import MagicMock
    from data_forge.config import ModelSpec
    config.models["tier1"] = ModelSpec(model_id="mock-tier1")
    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()
    rec = manifest.create_record(source_dataset="test", image_path=None)
    manifest.update_record(rec.id, "test", new_status="deduped")

    # Stage 3
    q_stage = QualityStage()
    q_res = await q_stage.run(manifest, config, [rec.id], engine=mock_engine)
    rec_after = manifest.get_record(rec.id)
    assert rec_after.status == "excluded_failed"
    assert rec_after.exclusion_reason == "image_missing"

    # Reset and test Stage 4
    manifest.update_record(rec.id, "test", new_status="pii_scrubbed")
    s_stage = SafetyStage()
    s_res = await s_stage.run(manifest, config, [rec.id], engine=mock_engine)
    rec_after = manifest.get_record(rec.id)
    assert rec_after.status == "excluded_failed"
    assert rec_after.exclusion_reason == "image_missing"


@pytest.mark.asyncio
async def test_pii_text_redact_handles_both_normalized_and_pixel_bboxes(manifest, config, sample_image, data_root):
    """Stage 5.5 must redact correctly whether OCR returned normalized [0-1] or pixel coordinates."""
    rel_sample = str(sample_image.relative_to(data_root))
    rec = manifest.create_record(
        source_dataset="test",
        image_path=rel_sample,
    )
    manifest.update_record(
        rec.id, "test",
        new_status="structured",
        scrubbed_image_path=rel_sample,
        ocr_output={
            "text_regions": [
                {"text": "secret@example.com", "bbox": [0.1, 0.1, 0.4, 0.2]},
                {"text": "555-123-4567", "bbox": [50, 60, 200, 100]},  # pixel coords
            ]
        }
    )
    config.stages["s05_5_pii_text_redact"] = StageConfig(
        enabled=True,
        params={
            "regex_patterns": {
                "email": r"[\w\.-]+@[\w\.-]+\.\w+",
                "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
            }
        }
    )
    stage = PIITextRedactStage()
    res = await stage.run(manifest, config, [rec.id])
    assert res.records_processed == 1
    assert res.metadata["regions_redacted"] == 2
    
    updated = manifest.get_record(rec.id)
    assert "email_in_ocr_text" in updated.pii_detections
    assert "phone_in_ocr_text" in updated.pii_detections


def test_phase4_truncation_recovery_language_norm_and_financial_phone_guard():
    """Verify truncated JSON array trimming, OCR primary_language normalization, and financial table safety."""
    from data_forge.inference.client import _parse_json_robustly
    from data_forge.inference.structured_output import OCROutput
    from data_forge.stages.s05_5_pii_text_redact import _contains_phone_number, _redact_phone_numbers

    # Truncated mid-element JSON array must recover intact elements without corrupt [0,0,1,1] boxes
    trunc_json = '{"elements": [{"type": "button", "bbox": [0.1, 0.2, 0.3, 0.4], "label": "Save"}, {"type": "input", "bbo'
    parsed = _parse_json_robustly(trunc_json)
    assert len(parsed["elements"]) == 1
    assert parsed["elements"][0]["label"] == "Save"

    # OCR primary_language full names normalize cleanly inside 2..5 char schema limit
    ocr_norm = OCROutput.model_validate({"text_regions": [], "primary_language": "English", "confidence": 0.99})
    assert ocr_norm.primary_language == "en"

    # Financial figures, decimals, and spaced dates must NOT be masked; real phones MUST be masked
    assert _contains_phone_number("2024 03 15") is False
    assert _contains_phone_number("1234.567") is False
    assert _contains_phone_number("10000000") is False
    assert _contains_phone_number("+1 415-555-0199") is True
    assert _redact_phone_numbers("Revenue 2024 03 15 call 415-555-0199") == "Revenue 2024 03 15 call [REDACTED]"


@pytest.mark.asyncio
async def test_routing_accepts_recaptioned_records_when_structure_skipped(manifest, config):
    """Stage 7 routing must route records in recaptioned status if structure extraction was skipped."""
    config.stages["s07_routing"] = StageConfig(params={"ui_first_ratio": 1.0})
    rec = manifest.create_record(source_dataset="rico_core", image_path="x.png")
    manifest.update_record(rec.id, "test", new_status="recaptioned")

    stage = RoutingStage()
    res = await stage.run(manifest, config, [rec.id])
    assert res.records_processed == 1
    updated = manifest.get_record(rec.id)
    assert updated.status == "routed"
    assert updated.domain == "ui_first"


@pytest.mark.asyncio
async def test_heldout_sampling_is_deterministic(manifest, config):
    """Stage 9 heldout sampling with a configured seed must be completely reproducible."""
    rec_ids = []
    for i in range(20):
        rec = manifest.create_record(source_dataset="rico_core", image_path=f"img_{i}.png")
        manifest.update_record(
            rec.id, "test",
            new_status="encoded",
            domain="ui_first",
            encoding_paths={"z_image_latent": f"z_{i}.safetensors", "control_map": f"c_{i}.json"},
        )
        rec_ids.append(rec.id)

    stage = HeldoutStage()
    config.stages["s09_heldout"] = StageConfig(params={"heldout_fraction": 0.2, "random_seed": 12345})
    await stage.run(manifest, config, rec_ids)
    heldout_run1 = [r.id for r in manifest.get_heldout()]

    # Reset statuses
    for rid in rec_ids:
        manifest.update_record(rid, "test", new_status="encoded")
    await stage.run(manifest, config, rec_ids)
    heldout_run2 = [r.id for r in manifest.get_heldout()]

    assert heldout_run1 == heldout_run2
    assert len(heldout_run1) > 0


@pytest.mark.asyncio
async def test_heldout_default_keeps_source_identities_disjoint(manifest, config):
    """Production held-out carving must not split one upstream source."""
    rec_ids = []
    for source, count in (("source_a", 3), ("source_b", 3), ("source_c", 3)):
        for index in range(count):
            rec = manifest.create_record(source_dataset=source, image_path=f"{source}_{index}.png")
            manifest.update_record(
                rec.id, "test", new_status="encoded", domain="ui_first",
                encoding_paths={"z_image_latent": f"z_{source}_{index}.safetensors", "control_map": f"c_{source}_{index}.json"},
            )
            rec_ids.append(rec.id)

    config.stages["s09_heldout"] = StageConfig(
        params={"heldout_fraction": 0.34, "random_seed": 12345}
    )
    await HeldoutStage().run(manifest, config, rec_ids)

    heldout_sources = {r.source_dataset for r in manifest.get_heldout()}
    training_sources = {
        r.source_dataset for r in manifest.get_records_by_ids(rec_ids)
        if r.status == "training_pool"
    }
    assert heldout_sources
    assert heldout_sources.isdisjoint(training_sources)


@pytest.mark.asyncio
async def test_inference_exceptions_do_not_crash_stages(manifest, config, sample_image, data_root):
    """Stages 03, 04, 05, 06 must handle inference exceptions per record without crashing the batch."""
    from unittest.mock import MagicMock, AsyncMock, patch
    from data_forge.config import ModelSpec
    config.models["tier1"] = ModelSpec(model_id="mock-tier1")
    config.stages["s03_quality"] = StageConfig(params={"min_resolution": [64, 64], "max_resolution": [4096, 4096]})

    rel_sample = str(sample_image.relative_to(data_root))
    rec = manifest.create_record(source_dataset="test", image_path=rel_sample, image_width=512, image_height=512)
    manifest.update_record(rec.id, "test", new_status="deduped")

    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()

    # Stage 3 exception
    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", new_callable=AsyncMock, side_effect=RuntimeError("vLLM OOM")):
        q_stage = QualityStage()
        res = await q_stage.run(manifest, config, [rec.id], engine=mock_engine)
        assert res.records_failed == 1
        rec_after = manifest.get_record(rec.id)
        assert rec_after.status == "excluded_failed"
        assert rec_after.exclusion_reason == "inference_failed"

    # Stage 4 exception
    manifest.update_record(rec.id, "test", new_status="pii_scrubbed")
    with patch("data_forge.stages.s04_safety.Tier1Engine.classify_safety", new_callable=AsyncMock, side_effect=ConnectionResetError("Connection lost")):
        s_stage = SafetyStage()
        res = await s_stage.run(manifest, config, [rec.id], engine=mock_engine)
        assert res.records_failed == 1
        rec_after = manifest.get_record(rec.id)
        assert rec_after.status == "excluded_failed"
        assert rec_after.exclusion_reason == "inference_failed"

    # Stage 5 exception
    manifest.update_record(rec.id, "test", new_status="safety_classified", safety_tier="safe")
    with patch("data_forge.stages.s05_recaption.Tier1Engine.generate_caption", new_callable=AsyncMock, side_effect=TimeoutError("Request timed out")):
        r_stage = RecaptionStage()
        res = await r_stage.run(manifest, config, [rec.id], engine=mock_engine)
        assert res.records_failed == 1
        rec_after = manifest.get_record(rec.id)
        assert rec_after.status == "excluded_failed"
        assert rec_after.exclusion_reason == "inference_failed"

    # Stage 6 exception
    manifest.update_record(rec.id, "test", new_status="recaptioned")
    with patch("data_forge.stages.s06_structure.Tier1Engine.extract_structure", new_callable=AsyncMock, side_effect=Exception("Unexpected API error")):
        st_stage = StructureStage()
        res = await st_stage.run(manifest, config, [rec.id], engine=mock_engine)
        assert res.records_failed == 1
        rec_after = manifest.get_record(rec.id)
        assert rec_after.status == "excluded_failed"
        assert rec_after.exclusion_reason == "structure_extraction_failed"


@pytest.mark.asyncio
async def test_audit_stage_failing_records_not_promoted(manifest, config, sample_image, data_root):
    """AuditStage must never mark records with status='audited' if overall_pass is False."""
    from unittest.mock import MagicMock, AsyncMock, patch
    from data_forge.stages.s10_audit import AuditStage
    from data_forge.config import ModelSpec
    config.models["tier1"] = ModelSpec(model_id="mock-tier1")

    rel_sample = str(sample_image.relative_to(data_root))
    rec = manifest.create_record(source_dataset="test", image_path=rel_sample)
    manifest.update_record(
        rec.id, "test",
        new_status="training_pool",
        domain="ui_first",
        quality_output={"aesthetic_score": 0.2},
    )

    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()

    from data_forge.inference.structured_output import AuditOutput
    mock_failing_audit = AuditOutput(
        caption_matches_image=False,
        structure_matches_image=False,
        quality_issues=["low aesthetic score"],
        safety_issues=[],
        accuracy_issues=["caption mismatch"],
        hallucination_issues=[],
        overall_pass=False,
        confidence=0.9,
        rationale="Image does not match caption at all.",
    )

    with patch("data_forge.agents.audit_agent.AuditAgent.audit_record", new_callable=AsyncMock, return_value=mock_failing_audit):
        audit_stage = AuditStage()
        res = await audit_stage.run(manifest, config, [rec.id], engine=mock_engine)
        assert res.metadata["failed"] == 1
        assert res.metadata["passed"] == 0
        rec_after = manifest.get_record(rec.id)
        assert rec_after.status != "audited"


@pytest.mark.asyncio
async def test_registry_watcher_handles_malformed_json(manifest, config, tmp_path):
    """Stage 11 must handle corrupt/malformed registry JSON reports safely without throwing."""
    from data_forge.stages.s11_registry_watcher import RegistryWatcherStage
    reg_dir = tmp_path / "registry_reports"
    reg_dir.mkdir(parents=True, exist_ok=True)
    report_file = reg_dir / "latest.json"
    report_file.write_text("{malformed_json: true", encoding="utf-8")

    config.resolved_paths["registry_reports"] = reg_dir
    stage = RegistryWatcherStage()
    res = await stage.run(manifest, config, [])
    assert res.records_failed == 1


@pytest.mark.asyncio
async def test_registry_watcher_handles_valid_recommendations(manifest, config, tmp_path):
    """Stage 11 must parse valid recommendations without NameError."""
    from data_forge.stages.s11_registry_watcher import RegistryWatcherStage
    reg_dir = tmp_path / "registry_reports"
    reg_dir.mkdir(parents=True, exist_ok=True)
    report_file = reg_dir / "latest.json"
    report_file.write_text(
        json.dumps({
            "timestamp": "2026-10-07T00:00:00Z",
            "recommendations": [
                {"action": "swap", "model": "clip", "new_version": "v2", "reason": "better"},
                {"action": "investigate", "model": "ocr", "reason": "drift"},
            ]
        }),
        encoding="utf-8"
    )

    config.resolved_paths["registry_reports"] = reg_dir
    stage = RegistryWatcherStage()
    res = await stage.run(manifest, config, [])
    assert res.records_processed == 1
    assert res.metadata["recommendations"] == 2


def test_bulk_update_records_grouping(manifest):
    """Manifest bulk_update_records with executemany signature grouping must update all fields correctly."""
    rec1 = manifest.create_record(source_dataset="test_ds", source_file="1.png")
    rec2 = manifest.create_record(source_dataset="test_ds", source_file="2.png")
    rec3 = manifest.create_record(source_dataset="test_ds", source_file="3.png")

    updates = [
        {"id": rec1.id, "new_status": "quality_scored", "aesthetic_score": 0.85, "reason": "high quality"},
        {"id": rec2.id, "new_status": "quality_scored", "aesthetic_score": 0.90, "reason": "very high quality"},
        {"id": rec3.id, "new_status": "excluded_low_quality", "reason": "too low", "exclusion_reason": "low_score"},
    ]

    manifest.bulk_update_records(updates, stage="test_stage")

    r1 = manifest.get_record(rec1.id)
    r2 = manifest.get_record(rec2.id)
    r3 = manifest.get_record(rec3.id)

    assert r1.status == "quality_scored"
    assert r1.aesthetic_score == 0.85
    assert r2.status == "quality_scored"
    assert r2.aesthetic_score == 0.90
    assert r3.status == "excluded_low_quality"
    assert r3.exclusion_reason == "low_score"

    # Verify stage history was batch inserted
    hist1 = manifest._conn.execute(
        "SELECT * FROM stage_history WHERE record_id = ? AND stage = 'test_stage'",
        (rec1.id,),
    ).fetchall()
    assert len(hist1) == 1
    assert hist1[0]["new_status"] == "quality_scored"


@pytest.mark.asyncio
async def test_ocr_enrichment_bypasses_general_design_sources(manifest, config, sample_image, data_root):
    """General design non-UI images (pd12m, cc12m) must bypass OCR without calling the engine,
    preventing prompt echo hallucinations and saving massive GPU compute."""
    rel_sample = str(sample_image.relative_to(data_root))
    rec = manifest.create_record(source_dataset="pd12m", image_path=rel_sample)
    manifest.update_record(rec.id, "test", new_status="structured", domain="general_design")

    from unittest.mock import MagicMock
    mock_engine = MagicMock()
    stage = OCREnrichmentStage()
    res = await stage.run(manifest, config, [rec.id], engine=mock_engine)

    assert res.records_processed == 1
    updated = manifest.get_record(rec.id)
    assert updated.ocr_output is not None
    assert updated.ocr_output["text_regions"] == []
    assert updated.ocr_output["total_text_regions"] == 0


@pytest.mark.asyncio
async def test_safety_and_escalation_flush_incrementally(manifest, config, sample_image, data_root):
    """SafetyStage and EscalationStage must flush SQLite updates per subchunk instead of buffering all rows."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from data_forge.config import ModelSpec
    from data_forge.inference.structured_output import SafetyOutput

    config.models["tier1"] = ModelSpec(model_id="mock-tier1")
    config.models["tier2"] = ModelSpec(model_id="mock-tier2")
    config.stages["s04_safety"] = StageConfig(params={"batch_size": 128, "confidence_threshold": 0.8})
    config.stages["s04_5_escalation"] = StageConfig(params={"batch_size": 4})

    rel_sample = str(sample_image.relative_to(data_root))
    safety_recs = [
        manifest.create_record(source_dataset="test", image_path=rel_sample)
        for _ in range(300)
    ]
    manifest.bulk_update_status([r.id for r in safety_recs], new_status="pii_scrubbed", stage="test")

    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()
    safe_out = SafetyOutput(tier="safe", flags=[], rationale="clean", confidence=0.95)
    orig_bulk = manifest.bulk_update_records
    safety_calls: list[int] = []

    def _spy_bulk(updates, stage=""):
        if stage == "safety":
            safety_calls.append(len(updates))
        return orig_bulk(updates, stage=stage)

    with (
        patch.object(manifest, "bulk_update_records", side_effect=_spy_bulk),
        patch("data_forge.stages.s04_safety.Tier1Engine.classify_safety", new_callable=AsyncMock, return_value=safe_out),
    ):
        res = await SafetyStage().run(manifest, config, [r.id for r in safety_recs], engine=mock_engine)

    assert res.records_processed == 300
    assert len(safety_calls) == 2
    assert safety_calls == [256, 44]

    esc_recs = safety_recs[:6]
    manifest.bulk_update_records(
        [{"id": r.id, "new_status": "safety_classified", "safety_tier": "borderline", "safety_output": {"rationale": "x"}} for r in esc_recs],
        stage="test",
    )
    esc_calls: list[int] = []

    def _spy_esc_bulk(updates, stage=""):
        if stage == "escalation":
            esc_calls.append(len(updates))
        return orig_bulk(updates, stage=stage)

    with (
        patch.object(manifest, "bulk_update_records", side_effect=_spy_esc_bulk),
        patch("data_forge.stages.s04_5_escalation.Tier2Engine") as t2_cls,
    ):
        t2_cls.return_value.reclassify_safety = AsyncMock(return_value=safe_out)
        esc_res = await EscalationStage().run(manifest, config, [r.id for r in esc_recs], engine=mock_engine)

    assert esc_res.records_processed == 6
    assert esc_calls == [4, 2]


@pytest.mark.asyncio
async def test_s03_5_skips_completed_scrubbed_records_on_resume(manifest, config, sample_image, data_root):
    """PIIScrubStage must skip records already pii_scrubbed when scrubbed file exists on disk."""
    from unittest.mock import MagicMock, patch
    from data_forge.stages.s03_5_pii_scrub import PIIScrubStage

    rel_sample = str(sample_image.relative_to(data_root))
    rec_done = manifest.create_record(source_dataset="test", image_path=rel_sample)
    manifest.update_record(
        rec_done.id,
        "pii_scrub",
        new_status="pii_scrubbed",
        pii_scrubbed=True,
        scrubbed_image_path=rel_sample,
    )
    rec_todo = manifest.create_record(source_dataset="test", image_path=rel_sample)
    manifest.update_record(rec_todo.id, "quality", new_status="quality_scored")

    seen: list[str] = []

    def _spy_blur(image, *args):
        seen.append("called")
        return (image, False, [])

    with (
        patch("data_forge.stages.s03_5_pii_scrub.load_face_detector", return_value=MagicMock()),
        patch("data_forge.stages.s03_5_pii_scrub.blur_faces", side_effect=_spy_blur),
    ):
        res = await PIIScrubStage().run(manifest, config, [rec_done.id, rec_todo.id], engine=None)

    assert res.records_processed == 1
    assert len(seen) == 1
    assert manifest.get_record(rec_todo.id).pii_scrubbed is True


@pytest.mark.asyncio
async def test_s07_routing_counts_non_routed_assignments_as_excluded(manifest, config):
    """Non-'routed' assignments from ShardRouter must increment records_excluded without assigning shard_id."""
    from unittest.mock import patch

    config.stages["s07_routing"] = StageConfig(params={"ui_first_ratio": 0.7, "records_per_shard": 10})
    r1 = manifest.create_record(source_dataset="rico_core", image_path="a.png")
    r2 = manifest.create_record(source_dataset="crello", image_path="b.png")
    manifest.bulk_update_status([r1.id, r2.id], new_status="structured", stage="test")

    fake_assignments = [
        {"record_id": r1.id, "domain": "ui_first", "shard_id": "shard_0000", "status": "routed"},
        {"record_id": r2.id, "domain": "general_design", "shard_id": None, "status": "overflow_excluded"},
    ]
    with patch("data_forge.stages.s07_routing.ShardRouter.route", return_value=fake_assignments):
        res = await RoutingStage().run(manifest, config, [r1.id, r2.id])

    assert res.records_processed == 1
    assert res.records_excluded == 1
    assert manifest.get_record(r1.id).shard_id == "shard_0000"
    assert manifest.get_record(r2.id).status == "overflow_excluded"
    assert manifest.get_record(r2.id).shard_id is None


def test_production_preflight_allows_windows_native_vlm_without_vllm(monkeypatch):
    """On win32, _production_preflight should accept native_vlm_server + transformers + uvicorn instead of vllm."""
    import importlib.util
    import sys
    from types import SimpleNamespace
    from data_forge.stages.s00_manifest_planning import _production_preflight

    monkeypatch.setattr(sys, "platform", "win32")
    orig_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str):
        if name == "vllm":
            return None
        if name in ("transformers", "uvicorn", "mediapipe"):
            return SimpleNamespace(name=name)
        return orig_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    cfg = PipelineConfig()
    blockers = _production_preflight(cfg)
    assert "vLLM is not installed" not in blockers


def test_prebudget_deduped_sources_preserves_cluster_diversity_and_caps_cleanly(manifest):
    """prebudget_deduped_sources must keep unique source_group_id representatives first and mark surplus overflow_excluded."""
    from data_forge.data.prebudget import prebudget_deduped_sources

    recs = []
    # Cluster g1 has 3 items (higher res), cluster g2 has 1 item (smaller res), unrelated dataset untouched
    specs = [
        ("doclaynet", "g1", 2000, 2000),
        ("doclaynet", "g1", 1800, 1800),
        ("doclaynet", "g1", 1600, 1600),
        ("doclaynet", "g2", 900, 900),
        ("seeclick_web", "w1", 1920, 1080),
    ]
    for idx, (ds, gid, w, h) in enumerate(specs):
        r = manifest.create_record(
            source_dataset=ds,
            source_file=f"{idx}.png",
            image_path=f"raw/{ds}/{idx}.png",
            image_width=w,
            image_height=h,
        )
        manifest.update_record(r.id, "dedup", new_status="deduped", source_group_id=gid)
        recs.append(manifest.get_record(r.id))

    summary = prebudget_deduped_sources(manifest, {"doclaynet": 2}, flush_batch=1)
    assert summary["doclaynet"] == {"before": 4, "kept": 2, "excluded": 2}

    kept_doc = manifest.query_by_status_and_dataset("deduped", "doclaynet")
    excl_doc = manifest.query_by_status_and_dataset("overflow_excluded", "doclaynet")
    assert len(kept_doc) == 2
    assert len(excl_doc) == 2
    # Cluster g2 (900x900) must survive ahead of duplicate g1 siblings (1800x1800, 1600x1600)
    assert {r.source_group_id for r in kept_doc} == {"g1", "g2"}
    assert len(manifest.query_by_status_and_dataset("deduped", "seeclick_web")) == 1
    assert manifest.get_record(excl_doc[0].id).exclusion_reason == "prebudget_excess"


def test_prebudget_post_safety_sources_ranks_aesthetic_and_preserves_borderline(manifest):
    """prebudget_post_safety_sources keeps top-aesthetic safe rows, subtracts advanced, preserves borderline."""
    from data_forge.data.prebudget import prebudget_post_safety_sources

    # 1 already recaptioned row counts toward headroom quota (target_total=max(1, round(1*1.0)+1)=2 -> remaining=1)
    r_adv = manifest.create_record(source_dataset="crello", source_file="adv.png", image_path="raw/crello/adv.png")
    manifest.update_record(r_adv.id, "recaption", new_status="recaptioned")

    # 1 borderline row must remain completely untouched
    r_bord = manifest.create_record(source_dataset="crello", source_file="b.png", image_path="raw/crello/b.png")
    manifest.update_record(r_bord.id, "safety", new_status="safety_classified", safety_tier="borderline")

    # 3 safe candidates: highest aesthetic score in g1, lower score in g2 (novel cluster), medium score in g1
    specs = [
        ("s_best.png", "g1", 0.92, 1024, 1024),
        ("s_mid.png", "g1", 0.70, 1024, 1024),
        ("s_low.png", "g2", 0.55, 800, 800),
    ]
    created_ids = {}
    for fname, gid, aes, w, h in specs:
        r = manifest.create_record(
            source_dataset="crello",
            source_file=fname,
            image_path=f"raw/crello/{fname}",
            image_width=w,
            image_height=h,
        )
        manifest.update_record(
            r.id,
            "safety",
            new_status="safety_classified",
            safety_tier="safe",
            aesthetic_score=aes,
            source_group_id=gid,
        )
        created_ids[fname] = r.id

    summary = prebudget_post_safety_sources(
        manifest,
        {"crello": 1},
        headroom_multiplier=1.0,
        extra_headroom=1,
        flush_batch=1,
    )
    assert summary["crello"] == {"before": 3, "kept": 1, "excluded": 2, "already_advanced": 1}

    kept = [r for r in manifest.query_by_status_and_dataset("safety_classified", "crello") if r.safety_tier == "safe"]
    assert [r.id for r in kept] == [created_ids["s_best.png"]]
    assert manifest.get_record(created_ids["s_mid.png"]).status == "overflow_excluded"
    assert manifest.get_record(created_ids["s_low.png"]).status == "overflow_excluded"
    assert manifest.get_record(r_bord.id).status == "safety_classified"
    assert manifest.get_record(r_adv.id).status == "recaptioned"


def test_native_vlm_server_classifies_all_prompt_templates_without_collisions():
    """Every prompt template in configs/prompts/ must map to its exact task without keyword collisions."""
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    srv_path = repo_root / "scripts" / "native_vlm_server.py"
    spec = importlib.util.spec_from_file_location("native_vlm_server_test", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    prompts_dir = repo_root / "data-forge" / "configs" / "prompts"
    expected = {
        "aesthetic_scoring.txt": ("quality", '{\n  "aesthetic_score": '),
        "audit_caption.txt": ("audit_caption", '{\n  "caption_matches_image": '),
        "audit_structure.txt": ("audit_structure", '{\n  "structure_matches_image": '),
        "license_verification.txt": ("license", '{\n  "license_type": "'),
        "ocr_extraction.txt": ("ocr", '{\n  "text_regions": '),
        "recaption.txt": ("caption", '{\n  "caption": "'),
        "safety_classification.txt": ("safety", '{\n  "tier": "'),
        "safety_classification_general.txt": ("safety", '{\n  "tier": "'),
        "structural_extraction.txt": ("structure", '{\n  "elements": ['),
    }
    for fname, (exp_task, exp_prefix) in expected.items():
        text = (prompts_dir / fname).read_text(encoding="utf-8")
        got_task = mod._classify_prompt_task(text)
        assert got_task == exp_task, f"{fname} misclassified as {got_task!r} instead of {exp_task!r}"
        assert mod._TASK_PREFIXES[got_task] == exp_prefix


def test_orchestrator_registers_all_stages_when_one_stage_preimported(config, manifest):
    """_get_stage must register remaining stages even when _STAGE_REGISTRY is partially populated."""
    from data_forge.orchestrator import Orchestrator, _STAGE_REGISTRY
    from data_forge.stages.s01_6_preference_pairs import PreferencePairsStage

    saved = dict(_STAGE_REGISTRY)
    try:
        _STAGE_REGISTRY.clear()
        _STAGE_REGISTRY["s01_6_preference_pairs"] = PreferencePairsStage
        orch = Orchestrator(config, manifest)
        s03 = orch._get_stage("s03_quality")
        assert s03.name == "s03_quality"
        assert "s12_model_data_export" in _STAGE_REGISTRY
    finally:
        _STAGE_REGISTRY.clear()
        _STAGE_REGISTRY.update(saved)


def test_native_vlm_server_double_buffered_batch_preserves_order_and_part_sizes():
    """_infer_batch_sync must group mixed tasks into adaptive parts and restore original batch order."""
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    srv_path = repo_root / "scripts" / "native_vlm_server.py"
    spec = importlib.util.spec_from_file_location("native_vlm_server_db_test", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        assert mod._TASK_PART_SIZES["safety"] == 44
        assert mod._TASK_PART_SIZES["quality"] == 40
        assert mod._TASK_PART_SIZES["structure"] == 20
        assert mod._TASK_PART_SIZES["ocr"] == 20
        assert mod.MAX_RAM_IMAGES == 60_000

        seen_parts: list[tuple[str, int]] = []

        def _fake_prep(sub):
            tasks = [mod._classify_prompt_task(it.prompt_text) for it in sub]
            seen_parts.append((tasks[0], len(sub)))
            return (sub, tasks, [], {}, 64, 0.01)

        def _fake_infer(prep):
            sub, tasks, *_ = prep
            return [f"{t}:{it.max_tokens}" for it, t in zip(sub, tasks)]

        orig_prep, orig_infer = mod._prepare_part_tensors, mod._infer_prepared_part
        mod._prepare_part_tensors = _fake_prep
        mod._infer_prepared_part = _fake_infer
        try:
            safety_prompt = (repo_root / "data-forge" / "configs" / "prompts" / "safety_classification.txt").read_text(encoding="utf-8")
            ocr_prompt = (repo_root / "data-forge" / "configs" / "prompts" / "ocr_extraction.txt").read_text(encoding="utf-8")
            reqs = []
            for idx in range(100):
                p = safety_prompt if idx % 2 == 0 else ocr_prompt
                reqs.append(mod.InferenceRequest(prompt_text=p, pil_image=None, max_tokens=idx, temperature=0.0, future=None))  # type: ignore[arg-type]
            out = mod._infer_batch_sync(reqs)
            assert len(out) == 100
            for idx, val in enumerate(out):
                exp_t = "safety" if idx % 2 == 0 else "ocr"
                assert val == f"{exp_t}:{idx}"
            # 50 safety split into 44 + 6 (768px VRAM ceiling), 50 ocr split into 20 + 20 + 10
            assert ("safety", 44) in seen_parts
            assert ("safety", 6) in seen_parts
            assert ("ocr", 20) in seen_parts
            assert ("ocr", 10) in seen_parts
        finally:
            mod._prepare_part_tensors = orig_prep
            mod._infer_prepared_part = orig_infer
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.asyncio
async def test_routing_interleaves_datasets_and_audit_sample_stratifies(manifest, config):
    """RoutingStage round-robin interleaves source datasets across shards and AuditAgent covers every pillar."""
    from data_forge.agents.audit_agent import AuditAgent

    config.stages["s07_routing"] = StageConfig(params={"ui_first_ratio": 1.0, "records_per_shard": 6})
    rec_ids = []
    for ds in ("rico_core", "enrico", "screenspot"):
        for idx in range(6):
            rec = manifest.create_record(source_dataset=ds, image_path=f"{ds}_{idx}.png")
            manifest.update_record(rec.id, "test", new_status="structured")
            rec_ids.append(rec.id)

    res = await RoutingStage().run(manifest, config, rec_ids)
    assert res.records_processed == 18

    routed_records = [manifest.get_record(rid) for rid in rec_ids]
    shard_0_sources = {r.source_dataset for r in routed_records if r.shard_id == "shard_0000"}
    assert shard_0_sources == {"rico_core", "enrico", "screenspot"}

    skewed = []
    for i in range(25):
        skewed.append(manifest.create_record(source_dataset="rico_core", image_path=f"maj_{i}.png"))
    for i in range(2):
        skewed.append(manifest.create_record(source_dataset="enrico", image_path=f"min1_{i}.png"))
        skewed.append(manifest.create_record(source_dataset="screenspot", image_path=f"min2_{i}.png"))

    sample = AuditAgent(config, sample_rate=0.20, min_samples=6, random_seed=42).select_audit_sample(skewed)
    assert len(sample) == 6
    assert {r.source_dataset for r in sample} == {"rico_core", "enrico", "screenspot"}


@pytest.mark.asyncio
async def test_s05_5_redacts_secrets_with_surface_fill_and_prunes_nested_bad_boxes(manifest, config, data_root):
    """Stage 5.5 masks secret tokens with local surface color and schemas prune zero-area nested children/OCR dups."""
    from data_forge.inference.structured_output import OCROutput, StructureOutput

    white_img_path = data_root / "raw" / "white_ui.png"
    white_img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 400), (242, 244, 247)).save(white_img_path)

    rec = manifest.create_record(source_dataset="ui2app", image_path=str(white_img_path.relative_to(data_root)))
    token = "ghp_" + "A" * 24
    manifest.update_record(
        rec.id, "test",
        new_status="structured",
        ocr_output={"text_regions": [{"text": f"Token {token}", "bbox": [0.2, 0.2, 0.8, 0.3], "role": "body"}]},
        caption="Developer settings page showing token " + token,
    )
    res = await PIITextRedactStage().run(manifest, config, [rec.id])
    assert res.records_processed == 1
    assert res.metadata["regions_redacted"] == 1
    updated = manifest.get_record(rec.id)
    assert token not in (updated.caption or "")
    assert "github_token_in_ocr_text" in updated.pii_detections
    with Image.open(data_root / updated.scrubbed_image_path) as scrubbed_im:
        # Adaptive background-ring fill matches light UI surface instead of black (0, 0, 0) stamp
        assert scrubbed_im.getpixel((200, 100)) == (242, 244, 247)

    struct_clean = StructureOutput.model_validate({
        "elements": [{
            "type": "container",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "children": [
                {"type": "button", "bbox": [0.5, 0.5, 0.5, 0.5]},
                {"type": "button", "bbox": [0.1, 0.2, 0.3, 0.3], "label": "OK"},
            ],
        }],
        "layout_type": "form",
        "hierarchy_depth": 2,
    })
    assert len(struct_clean.elements[0].children) == 1
    assert struct_clean.elements[0].children[0].label == "OK"

    ocr_clean = OCROutput.model_validate({
        "text_regions": [
            {"text": "Save", "bbox": [0.1, 0.1, 0.2, 0.2], "role": "button_label"},
            {"text": "Save", "bbox": [0.1, 0.1, 0.2, 0.2], "role": "button_label"},
            {"text": "Ghost", "bbox": [0.5, 0.5, 0.5, 0.6], "role": "body"},
        ],
        "confidence": 0.98,
    })
    assert len(ocr_clean.text_regions) == 1
    assert ocr_clean.total_text_regions == 1


def test_native_vlm_inode_cache_json_stopper_and_phase2_rescue(tmp_path, manifest, monkeypatch):
    """Hardlinked images share one RAM cache entry, JSON stopper halts on root close brace, and rescue skips banned doclaynet."""
    import importlib.util
    import os
    import sys
    import torch

    repo_root = Path(__file__).resolve().parents[2]
    srv_path = repo_root / "scripts" / "native_vlm_server.py"
    spec = importlib.util.spec_from_file_location("native_vlm_server_opt_test", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        mod.RAM_IMAGE_CACHE.clear()
        mod.RAM_CACHE_HITS = 0
        mod.RAM_CACHE_MISSES = 0
        monkeypatch.setattr(mod, "MIN_FREE_RAM_BYTES", 0)

        raw_img = tmp_path / "raw_ui.png"
        scrub_img = tmp_path / "scrub_ui.png"
        Image.new("RGB", (64, 64), (10, 40, 80)).save(raw_img)
        os.link(raw_img, scrub_img)
        assert mod._ram_cache_key_for_path(str(raw_img)) == mod._ram_cache_key_for_path(str(scrub_img))
        assert mod.get_or_load_ram_image(str(raw_img)) is not None
        assert mod.get_or_load_ram_image(str(scrub_img)) is not None
        assert mod.RAM_CACHE_MISSES == 1
        assert mod.RAM_CACHE_HITS == 1

        # Verify JSON early stopper handles braces inside strings cleanly
        id_to_piece = {1: ' "ok}"', 2: "}", 3: ' "x"'}
        fake_tok = type(
            "FakeTok",
            (),
            {"decode": staticmethod(lambda ids, skip_special_tokens=True: id_to_piece.get(ids[0], ""))},
        )()
        crit = mod._build_json_stopping_criteria(['{"tier": ', '{"aesthetic_score": 0.9, "note": '], fake_tok, {99})
        assert crit(torch.tensor([[1], [1]]), None) is False  # inside string / unclosed root
        assert crit(torch.tensor([[3], [2]]), None) is False  # row 0 still open, row 1 closed
        assert crit(torch.tensor([[2], [99]]), None) is True  # both closed!
    finally:
        sys.modules.pop(spec.name, None)

    runner_path = repo_root / "scripts" / "data-forge" / "run_ui_s3_to_s12.py"
    rspec = importlib.util.spec_from_file_location("run_ui_s3_to_s12_test", runner_path)
    assert rspec is not None and rspec.loader is not None
    rmod = importlib.util.module_from_spec(rspec)
    sys.modules[rspec.name] = rmod
    try:
        rspec.loader.exec_module(rmod)
        r_fin = manifest.create_record(source_dataset="doclaynet", image_path="fin.png", source_caption="financial_reports")
        r_sci = manifest.create_record(source_dataset="doclaynet", image_path="sci.png", source_caption="scientific_articles")
        r_cre = manifest.create_record(source_dataset="crello", image_path="cre.png")
        manifest.update_record(r_fin.id, "t", new_status="excluded_low_quality", exclusion_reason="defect_non_design_content")
        manifest.update_record(r_sci.id, "t", new_status="excluded_low_quality", exclusion_reason="defect_non_design_content")
        manifest.update_record(r_cre.id, "t", new_status="excluded_low_quality", exclusion_reason="legacy_design_era")
        out = rmod._rescue_false_phase2_exclusions(manifest)
        assert out == {"doclaynet_rescued": 1, "crello_rescued": 1}
        assert manifest.get_record(r_fin.id).status == "deduped"
        assert manifest.get_record(r_sci.id).status == "excluded_low_quality"
        assert manifest.get_record(r_cre.id).status == "deduped"
    finally:
        sys.modules.pop(rspec.name, None)


@pytest.mark.asyncio
async def test_dora_pillar_balance_figma_ar_android_tags_and_exif_dims(tmp_path: Path, manifest, config, data_root: Path) -> None:
    """Verify finalized datasets.yaml/pipeline.yaml balance, figma2code AR<=4.0, android_control tag guard, and EXIF dim sync."""
    from unittest.mock import MagicMock, patch
    import importlib.util
    import sys
    from PIL import Image, ImageDraw
    from data_forge.config import StageConfig, load_config
    from data_forge.inference.structured_output import QualityOutput
    from data_forge.stages.s03_quality import QualityStage
    from data_forge.stages.s03_5_pii_scrub import PIIScrubStage

    repo_root = Path(__file__).resolve().parents[2]
    prod_cfg = load_config(
        pipeline_yaml=repo_root / "data-forge" / "configs" / "pipeline.yaml",
        models_yaml=repo_root / "data-forge" / "configs" / "models.yaml",
        datasets_yaml=repo_root / "data-forge" / "configs" / "datasets.yaml",
    )
    assert prod_cfg.datasets["doclaynet"].resample_weight == 1
    assert prod_cfg.datasets["doclaynet"].export_sample_cap == 2500
    assert prod_cfg.datasets["crello"].export_sample_cap == 5000
    assert prod_cfg.datasets["android_control"].export_sample_cap == 6500
    assert prod_cfg.datasets["seeclick_web"].export_sample_cap == 5000
    assert prod_cfg.datasets["figma2code"].resample_weight == 4
    assert prod_cfg.datasets["ui2app"].resample_weight == 4
    assert prod_cfg.datasets["figma_slides"].resample_weight == 5
    assert prod_cfg.datasets["omniact"].resample_weight == 5
    assert prod_cfg.datasets["os_atlas_desktop"].resample_weight == 4
    assert prod_cfg.datasets["os_atlas_desktop_windows"].resample_weight == 3
    assert prod_cfg.datasets["os_atlas_desktop_windows"].fetch_config["sample_size"] == 11769
    for st_name in ("s05_recaption", "s05_ocr_enrichment", "s06_structure"):
        assert prod_cfg.get_stage(st_name).get("batch_size") == 112
    assert prod_cfg.vllm_server.max_num_seqs == 160
    assert prod_cfg.vllm_server.enable_prefix_caching is False
    assert prod_cfg.vllm_server.enforce_eager is False
    assert prod_cfg.vllm_server.cudagraph_mode == "FULL_DECODE_ONLY"
    assert prod_cfg.vllm_server.encoder_cache_size == 65536
    assert prod_cfg.get_stage("s05_recaption").get("ground_with_ocr") is True
    assert prod_cfg.get_stage("s04_5_escalation").enabled is False
    assert prod_cfg.get_stage("s11_registry_watcher").enabled is False
    assert prod_cfg.get_stage("s10_audit").get("ensemble_escalation") is False
    assert prod_cfg.get_stage("s12_model_data_export").get("active_targets") == [
        "polish_qwen_image21",
        "eval_external",
    ]

    config.models = {"tier1": prod_cfg.models["tier1"]}
    config.stages["s03_quality"] = StageConfig(params={
        "aesthetic_score_threshold": 0.70,
        "max_aspect_ratio": 2.5,
        "min_resolution": [400, 400],
        "max_resolution": [8192, 8192],
        "purge_legacy_era": True,
        "require_complete_ui": True,
    })
    config.stages["s03_5_pii_scrub"] = StageConfig(params={"face_detection_confidence": 0.72, "blur_kernel_size": 99})

    (data_root / "raw" / "figma2code").mkdir(parents=True, exist_ok=True)
    (data_root / "raw" / "seeclick_web").mkdir(parents=True, exist_ok=True)
    (data_root / "raw" / "android_control").mkdir(parents=True, exist_ok=True)
    p_fig_ok = data_root / "raw" / "figma2code" / "tall_ok.png"
    p_see_bad = data_root / "raw" / "seeclick_web" / "tall_bad.png"
    p_and_ok = data_root / "raw" / "android_control" / "screen_ok.jpg"
    im_fig = Image.new("RGB", (600, 2280), (245, 247, 250))
    ImageDraw.Draw(im_fig).rectangle((40, 60, 560, 2200), fill=(30, 80, 180))
    im_fig.save(p_fig_ok)  # AR=3.8
    Image.new("RGB", (600, 2280), (40, 80, 120)).save(p_see_bad)  # AR=3.8 -> rejected for non-figma2code
    im_exif = Image.new("RGB", (1200, 800), (245, 247, 250))
    ImageDraw.Draw(im_exif).rectangle((80, 80, 1120, 720), fill=(25, 110, 90))
    exif = im_exif.getexif()
    exif[274] = 6  # 90 deg CW -> upright dims become 800x1200
    im_exif.save(p_and_ok, format="JPEG", exif=exif)

    r_fig = manifest.create_record(source_dataset="figma2code", image_path="raw/figma2code/tall_ok.png", image_width=600, image_height=2280)
    r_see = manifest.create_record(source_dataset="seeclick_web", image_path="raw/seeclick_web/tall_bad.png", image_width=600, image_height=2280)
    r_and = manifest.create_record(source_dataset="android_control", image_path="raw/android_control/screen_ok.jpg", image_width=1200, image_height=800)
    for rec in (r_fig, r_see, r_and):
        manifest.update_record(rec.id, "dedup", new_status="deduped")

    fake_engine = MagicMock()
    fake_engine.vllm_client = MagicMock()
    q_resp = {
        "tall_ok.png": QualityOutput(aesthetic_score=0.78, resolution_adequate=True, is_complete_ui=True, design_era="modern", issues=[], confidence=0.95),
        "screen_ok.jpg": QualityOutput(aesthetic_score=0.74, resolution_adequate=True, is_complete_ui=True, design_era="modern", issues=["placeholder_content", "system_overlay"], confidence=0.95),
    }

    async def _fake_score(self, image_path, source_dataset=None):
        return q_resp[Path(image_path).name]

    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", new=_fake_score):
        q_res = await QualityStage().run(manifest, config, [r_fig.id, r_see.id, r_and.id], engine=fake_engine)
    assert q_res.records_processed == 2
    assert q_res.records_excluded == 1
    assert manifest.get_record(r_see.id).exclusion_reason == "extreme_aspect_ratio"
    assert manifest.get_record(r_fig.id).status == "quality_scored"
    assert manifest.get_record(r_and.id).status == "quality_scored"

    # Early domain tagging in s03_quality must populate domain for known datasets (scored or excluded)
    # without prematurely marking unknown datasets as general_design before Stage 6 structure runs.
    from data_forge.data.domain_tagger import tag_known_source_domain

    for rec_id in (r_fig.id, r_see.id, r_and.id):
        updated_rec = manifest.get_record(rec_id)
        assert updated_rec.domain == "ui_first"
        assert updated_rec.domain == tag_known_source_domain(updated_rec)

    # EXIF transpose in s03_5 must sync manifest image_width / image_height to upright dimensions (800x1200)
    with patch("data_forge.stages.s03_5_pii_scrub.load_face_detector", return_value=MagicMock(close=lambda: None)), \
         patch("data_forge.stages.s03_5_pii_scrub.blur_faces", side_effect=lambda img, det, bk: (img, False, [])):
        await PIIScrubStage().run(manifest, config, [r_and.id], engine=None)
    and_after = manifest.get_record(r_and.id)
    assert and_after.status == "pii_scrubbed"
    assert (and_after.image_width, and_after.image_height) == (800, 1200)

    # Verify curated-UI rescue helper
    runner_path = repo_root / "scripts" / "data-forge" / "run_ui_s3_to_s12.py"
    rspec = importlib.util.spec_from_file_location("run_ui_s3_to_s12_curated_test", runner_path)
    assert rspec is not None and rspec.loader is not None
    rmod = importlib.util.module_from_spec(rspec)
    sys.modules[rspec.name] = rmod
    try:
        rspec.loader.exec_module(rmod)
        assert rmod.UI_PHASE2_STAGES == ["s03_quality", "s03_5_pii_scrub", "s04_safety"]
        assert rmod.UI_STAGE5_TO_6_STAGES == [
            "s05_recaption",
            "s06_structure",
            "s05_ocr_enrichment",
            "s05_5_pii_text_redact",
        ]
        f_38 = manifest.create_record(source_dataset="figma2code", image_path="f38.png", image_width=600, image_height=2280)
        f_48 = manifest.create_record(source_dataset="figma2code", image_path="f48.png", image_width=500, image_height=2400)
        a_ph = manifest.create_record(source_dataset="android_control", image_path="aph.jpg")
        a_inc = manifest.create_record(source_dataset="android_control", image_path="ainc.jpg")
        manifest.update_record(f_38.id, "q", new_status="excluded_low_quality", exclusion_reason="extreme_aspect_ratio")
        manifest.update_record(f_48.id, "q", new_status="excluded_low_quality", exclusion_reason="extreme_aspect_ratio")
        manifest.update_record(a_ph.id, "q", new_status="excluded_low_quality", exclusion_reason="defect_broken_layout", aesthetic_score=0.65, quality_output={"is_complete_ui": True, "issues": ["placeholder_content"]})
        manifest.update_record(a_inc.id, "q", new_status="excluded_low_quality", exclusion_reason="defect_broken_layout", aesthetic_score=0.65, quality_output={"is_complete_ui": False, "issues": ["system_overlay"]})
        res_cur = rmod._rescue_curated_ui_exclusions(manifest)
        assert res_cur == {"figma2code_rescued": 1, "android_control_rescued": 1}
        assert manifest.get_record(f_38.id).status == "deduped"
        assert manifest.get_record(f_48.id).status == "excluded_low_quality"
        assert manifest.get_record(a_ph.id).status == "deduped"
        assert manifest.get_record(a_inc.id).status == "excluded_low_quality"
    finally:
        sys.modules.pop(rspec.name, None)


@pytest.mark.asyncio
async def test_s08_figma_ar_parity_ocr_grounded_caption_and_windows_expand(tmp_path: Path, manifest, config, data_root: Path) -> None:
    """Verify Stage 8 allows figma2code AR<=4.0, OCR-grounded Stage 5 captions, and incremental Windows desktop scan."""
    import importlib.util
    import sys
    from unittest.mock import AsyncMock, MagicMock
    from PIL import Image, ImageDraw
    import torch
    from data_forge.config import StageConfig
    from data_forge.inference.structured_output import CaptionOutput, OCROutput, StructureOutput, TextRegion, UIElement
    from data_forge.inference.vlm_batch import VLMRecordContext, VLMUnifiedPassCoordinator
    from data_forge.manifest import ManifestRecord
    from data_forge.stages.s08_encoding import EncodingStage

    # 1. Stage 8 must encode figma2code at AR=3.8 while rejecting seeclick_web at AR=3.8
    fig_dir = data_root / "scrubbed" / "figma2code"
    see_dir = data_root / "scrubbed" / "seeclick_web"
    fig_dir.mkdir(parents=True, exist_ok=True)
    see_dir.mkdir(parents=True, exist_ok=True)
    p_fig = fig_dir / "fig_tall.png"
    p_see = see_dir / "see_tall.png"
    im_fig = Image.new("RGB", (600, 2280), (245, 247, 250))
    ImageDraw.Draw(im_fig).rectangle((40, 40, 560, 2240), fill=(30, 80, 180))
    im_fig.save(p_fig)
    im_fig.save(p_see)

    r_fig = manifest.create_record(source_dataset="figma2code", image_path="scrubbed/figma2code/fig_tall.png", image_width=600, image_height=2280)
    r_see = manifest.create_record(source_dataset="seeclick_web", image_path="scrubbed/seeclick_web/see_tall.png", image_width=600, image_height=2280)
    manifest.update_record(
        r_fig.id,
        "route",
        new_status="routed",
        scrubbed_image_path="scrubbed/figma2code/fig_tall.png",
        domain="ui_first",
        structure_output={"layout_type": "landing", "elements": [{"type": "container", "bbox": [0.05, 0.05, 0.95, 0.95]}]},
    )
    manifest.update_record(
        r_see.id,
        "route",
        new_status="routed",
        scrubbed_image_path="scrubbed/seeclick_web/see_tall.png",
        domain="ui_first",
        structure_output={"layout_type": "landing", "elements": [{"type": "container", "bbox": [0.05, 0.05, 0.95, 0.95]}]},
    )

    class _DummyLatentDist:
        def __init__(self, shape):
            self._t = torch.zeros((shape[0], 16, max(1, shape[2] // 8), max(1, shape[3] // 8)), dtype=torch.float32)

        def mode(self):
            return self._t

    class _DummyVAE:
        config = type("Cfg", (), {"scaling_factor": 0.3611, "shift_factor": 0.1159})()

        def encode(self, x):
            return type("Out", (), {"latent_dist": _DummyLatentDist(x.shape)})()

    eng = MagicMock()
    eng.get_encoder.return_value = _DummyVAE()
    config.stages["s08_encoding"] = StageConfig(params={"max_aspect_ratio": 2.5, "max_encoding_resolution": 1024, "vae_batch_size": 4})

    res8 = await EncodingStage().run(manifest, config, [r_fig.id, r_see.id], engine=eng)
    assert res8.records_processed == 1
    assert manifest.get_record(r_fig.id).status == "encoded"
    assert manifest.get_record(r_see.id).exclusion_reason == "extreme_aspect_ratio"

    # 2. OCR-grounded Stage 5 caption receives layout pattern + OCR labels when ground_with_ocr=True
    config.stages["s05_recaption"] = StageConfig(params={"ground_with_ocr": True, "batch_size": 320})
    t1 = MagicMock()
    t1.extract_structure = AsyncMock(return_value=StructureOutput(
        elements=[UIElement(type="button", label="Deploy", bbox=[0.1, 0.1, 0.4, 0.2])],
        layout_type="dashboard",
        hierarchy_depth=1,
    ))
    t1.generate_caption = AsyncMock(return_value=CaptionOutput(
        caption="A dashboard interface featuring a Deploy button.",
        ui_elements_mentioned=["button"],
        confidence=0.96,
    ))
    ocr_mock = MagicMock()
    ocr_mock.extract_text = AsyncMock(return_value=OCROutput(
        text_regions=[TextRegion(text="Deploy Cluster", bbox=[0.1, 0.1, 0.4, 0.2], role="button_label")],
        confidence=0.97,
    ))
    coord = VLMUnifiedPassCoordinator(config=config, tier1_engine=t1, ocr_engine=ocr_mock)
    ctx = VLMRecordContext(
        record_id="g1",
        manifest_record=ManifestRecord(id="g1", source_dataset="ui2app", scrubbed_image_path="scrubbed/figma2code/fig_tall.png", safety_tier="safe"),
    )
    out_ctx = await coord.process_record(ctx, run_recaption=True, run_structure=True, run_ocr=True)
    assert out_ctx.status == "structured"
    hint_passed = t1.generate_caption.await_args.kwargs["source_caption_hint"]
    assert "Layout pattern: dashboard" in hint_passed
    assert "Deploy Cluster" in hint_passed

    # 3. Incremental unpacked Windows expansion avoids duplicates and skips HF download when local PNGs exist
    from data_forge.config import DatasetSpec
    win_dir = data_root / "raw" / "os_atlas_desktop_windows" / "windows"
    win_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(win_dir / "win_old.png")
    Image.new("RGB", (64, 64), (80, 90, 100)).save(win_dir / "win_new.png")
    old_rec = manifest.create_record(source_dataset="os_atlas_desktop_windows", source_file="win_old.png", image_path="raw/os_atlas_desktop_windows/windows/win_old.png")
    manifest.update_record(old_rec.id, "d", new_status="deduped")

    config.datasets["os_atlas_desktop_windows"] = DatasetSpec(
        display_name="Win",
        source_type="huggingface",
        repo_id="OS-Copilot/OS-Atlas-data",
        revision="e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f",
        category="desktop_ui",
        enabled=True,
        training_eligible=True,
        license_status="verified",
        fetch_config={"sample_size": 100},
    )
    repo_root = Path(__file__).resolve().parents[2]
    runner_path = repo_root / "scripts" / "data-forge" / "run_ui_s3_to_s12.py"
    rspec = importlib.util.spec_from_file_location("run_ui_s3_to_s12_win_test", runner_path)
    assert rspec is not None and rspec.loader is not None
    rmod = importlib.util.module_from_spec(rspec)
    sys.modules[rspec.name] = rmod
    try:
        rspec.loader.exec_module(rmod)
        exp_out = await rmod._expand_local_windows_desktop(config, manifest, run_dedup=False)
        assert exp_out == {"scanned": 2, "inserted": 1, "deduped": 0}
    finally:
        sys.modules.pop(rspec.name, None)


@pytest.mark.asyncio
async def test_stage3_4_hardening_fail_closed_alpha_white_sharpness_and_figma_tags(
    tmp_path: Path, manifest, config, data_root: Path
) -> None:
    """Verify Stage 3-4 hardening: SafetyOutput fail-closed, QualityOutput fallback reject,
    RGBA-to-white in Stage 3.5, figma2code placeholder guard, and S12 native_sharpness tie-break.
    """
    from unittest.mock import MagicMock, patch
    from PIL import Image, ImageDraw
    from data_forge.config import ModelSpec, StageConfig
    from data_forge.inference.structured_output import QualityOutput, SafetyOutput
    from data_forge.stages.s03_quality import QualityStage
    from data_forge.stages.s03_5_pii_scrub import PIIScrubStage

    # 1. Fail-closed validators: non-string SafetyOutput tier -> borderline; missing QualityOutput score -> conf 0.0
    s_null = SafetyOutput.model_validate({"tier": None, "confidence": 0.9, "rationale": "Missing tier field"})
    assert s_null.tier == "borderline"
    q_fallback = QualityOutput.model_validate({})
    assert q_fallback.aesthetic_score == 0.0
    assert q_fallback.confidence == 0.0

    # 2. s03_quality rejects fallback confidence=0.0, records native_sharpness, and protects complete figma2code mockups
    config.models = {"tier1": ModelSpec(model_id="mock-tier1")}
    config.stages["s03_quality"] = StageConfig(params={
        "aesthetic_score_threshold": 0.70,
        "max_aspect_ratio": 2.5,
        "min_resolution": [400, 400],
        "max_resolution": [8192, 8192],
        "purge_legacy_era": True,
        "require_complete_ui": True,
    })
    config.stages["s03_5_pii_scrub"] = StageConfig(params={"face_detection_confidence": 0.72, "blur_kernel_size": 99})

    (data_root / "raw" / "figma2code").mkdir(parents=True, exist_ok=True)
    p_sharp = data_root / "raw" / "figma2code" / "sharp_ph.png"
    p_blur = data_root / "raw" / "figma2code" / "blur_fb.png"
    im_sharp = Image.new("RGB", (640, 640), (245, 245, 245))
    drw = ImageDraw.Draw(im_sharp)
    for y in range(40, 600, 40):
        drw.rectangle((40, y, 600, y + 20), fill=(20, 40, 120))
    im_sharp.save(p_sharp)
    Image.new("RGB", (640, 640), (200, 205, 210)).save(p_blur)

    r_sharp = manifest.create_record(source_dataset="figma2code", image_path="raw/figma2code/sharp_ph.png", image_width=640, image_height=640)
    r_fb = manifest.create_record(source_dataset="figma2code", image_path="raw/figma2code/blur_fb.png", image_width=640, image_height=640)
    manifest.update_record(r_sharp.id, "d", new_status="deduped")
    manifest.update_record(r_fb.id, "d", new_status="deduped")

    fake_eng = MagicMock()
    fake_eng.vllm_client = MagicMock()
    q_map = {
        "sharp_ph.png": QualityOutput(aesthetic_score=0.78, resolution_adequate=True, is_complete_ui=True, design_era="modern", issues=["placeholder_content"], confidence=0.95),
        "blur_fb.png": q_fallback,
    }

    async def _score(self, image_path, source_dataset=None):
        return q_map[Path(image_path).name]

    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", new=_score):
        q_res = await QualityStage().run(manifest, config, [r_sharp.id, r_fb.id], engine=fake_eng)
    assert q_res.records_processed == 1
    assert q_res.records_failed == 1
    assert manifest.get_record(r_sharp.id).status == "quality_scored"
    assert manifest.get_record(r_sharp.id).quality_output["native_sharpness"] > 0.2
    assert manifest.get_record(r_fb.id).status == "excluded_failed"

    # 3. Stage 3.5 composites transparent RGBA onto white (never black) when face blur runs
    p_rgba = data_root / "raw" / "crello" / "avatar_alpha.png"
    p_rgba.parent.mkdir(parents=True, exist_ok=True)
    im_rgba = Image.new("RGBA", (500, 500), (0, 0, 0, 0))
    ImageDraw.Draw(im_rgba).rectangle((100, 100, 300, 300), fill=(210, 160, 140, 255))
    im_rgba.save(p_rgba)
    r_rgba = manifest.create_record(source_dataset="crello", image_path="raw/crello/avatar_alpha.png", image_width=500, image_height=500)
    manifest.update_record(r_rgba.id, "q", new_status="quality_scored")

    with patch("data_forge.stages.s03_5_pii_scrub.load_face_detector", return_value=MagicMock(close=lambda: None)), \
         patch("data_forge.stages.s03_5_pii_scrub.blur_faces", side_effect=lambda img, det, bk: (img, True, ["face_detected_at_100_100"])):
        await PIIScrubStage().run(manifest, config, [r_rgba.id], engine=None)
    scrub_out = data_root / manifest.get_record(r_rgba.id).scrubbed_image_path
    with Image.open(scrub_out) as saved:
        assert saved.getpixel((10, 10))[:3] == (255, 255, 255)


def test_manifest_and_path_safety_normalize_windows_backslashes_on_posix(tmp_path: Path) -> None:
    """Windows-created manifest rows with backslashes resolve cleanly under POSIX/WSL2."""
    from unittest.mock import patch
    from pathlib import PurePosixPath
    from data_forge.manifest import _norm_manifest_path
    from data_forge.utils.path_safety import resolve_data_path

    with patch("data_forge.manifest.os.name", "posix"):
        assert _norm_manifest_path(r"raw\seeclick_web\sample.png") == "raw/seeclick_web/sample.png"
        assert PurePosixPath(_norm_manifest_path(r"scrubbed\crello\id.png")).parts == ("scrubbed", "crello", "id.png")

    sub = tmp_path / "raw" / "crello"
    sub.mkdir(parents=True, exist_ok=True)
    target = sub / "item.png"
    target.write_bytes(b"png")
    resolved = resolve_data_path(tmp_path, r"raw\crello\item.png")
    assert resolved == target.resolve()










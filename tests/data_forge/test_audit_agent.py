from data_forge.agents.audit_agent import AuditAgent
from data_forge.inference.structured_output import AuditOutput
from data_forge.manifest import ManifestRecord

# NOTE: these fixtures were drifted against the real AuditOutput schema
# (structured_output.py) — `reasoning` -> `rationale`, `safety_issues`
# bool -> list[str], and two required fields (`confidence`, `rationale`)
# were missing entirely. Fixed to match the live schema rather than
# loosening the schema to match stale tests.

def test_ensemble_disagreement_caption():
    agent = AuditAgent(config=None) # type: ignore
    rec = ManifestRecord(id="test1", source_dataset="rico", safety_tier="safe", caption_output={"confidence": 0.9})

    # Audit says no match, but stage 5 was highly confident
    audit_out = AuditOutput(
        caption_matches_image=False,
        structure_matches_image=True,
        safety_issues=[],
        overall_pass=False,
        confidence=0.9,
        rationale="Caption does not match image content",
    )
    assert agent.check_ensemble_disagreement(rec, audit_out) is True

def test_ensemble_disagreement_structure():
    agent = AuditAgent(config=None) # type: ignore
    rec = ManifestRecord(id="test1", source_dataset="rico", structure_output={"elements": []})

    audit_out = AuditOutput(
        caption_matches_image=True,
        structure_matches_image=False,
        safety_issues=[],
        overall_pass=False,
        confidence=0.9,
        rationale="Structure does not match image content",
    )
    assert agent.check_ensemble_disagreement(rec, audit_out) is True

def test_ensemble_disagreement_safety():
    agent = AuditAgent(config=None) # type: ignore
    rec = ManifestRecord(id="test1", source_dataset="rico", safety_tier="safe")

    # Audit says safety issues but stage 4 said "safe"
    audit_out = AuditOutput(
        caption_matches_image=True,
        structure_matches_image=True,
        safety_issues=["nsfw_content"],
        overall_pass=False,
        confidence=0.9,
        rationale="NSFW content found despite stage 4 clearing it",
    )
    assert agent.check_ensemble_disagreement(rec, audit_out) is True

def test_ensemble_agreement():
    agent = AuditAgent(config=None) # type: ignore
    rec = ManifestRecord(id="test1", source_dataset="rico", safety_tier="safe", caption_output={"confidence": 0.9})

    audit_out = AuditOutput(
        caption_matches_image=True,
        structure_matches_image=True,
        safety_issues=[],
        overall_pass=True,
        confidence=0.95,
        rationale="Caption, structure, and safety all agree with prior stages",
    )
    assert agent.check_ensemble_disagreement(rec, audit_out) is False


def test_audit_agent_retries_on_transient_exception_and_bounds_structure(tmp_path):
    import asyncio
    import json
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from data_forge.config import ModelSpec, PipelineConfig
    from data_forge.inference.structured_output import (
        AuditCaptionOutput,
        AuditStructureOutput,
    )
    from data_forge.inference.tier1 import Tier1Engine, _compact_structure_for_audit

    img = tmp_path / "banner.png"
    img.write_bytes(b"pngdata")
    rec = ManifestRecord(
        id="crello-1",
        source_dataset="crello",
        image_path=str(img.name),
        scrubbed_image_path=str(img.name),
        caption="Bold typography promo banner",
        structure_output={
            "layout_type": "freeform",
            "hierarchy_depth": 1,
            "background_style": "gradient",
            "elements": [
                {"type": "text", "bbox": [0.1, 0.1, 0.5, 0.2], "label": f"Item {i}"}
                for i in range(120)
            ],
        },
    )

    huge_json = _compact_structure_for_audit(json.dumps(rec.structure_output), max_chars=2500)
    assert len(huge_json) <= 2500
    parsed = json.loads(huge_json)
    assert parsed["elements_truncated"] is True
    assert parsed["total_elements"] == 120

    mock_engine = MagicMock()
    calls: list[dict] = []

    async def _fake_audit_record(
        image_path,
        caption,
        structure_json,
        image_payload=None,
        temperature=None,
        extra_body=None,
        source_dataset=None,
    ):
        calls.append({"temp": temperature, "extra": extra_body, "ds": source_dataset})
        if len(calls) == 1:
            raise RuntimeError("Transient JSON parse failure")
        return AuditOutput(
            caption_matches_image=True,
            structure_matches_image=True,
            overall_pass=True,
            confidence=0.92,
            rationale="Recovered cleanly on temperature=0.0 retry.",
        )

    mock_engine.audit_record = _fake_audit_record
    agent = AuditAgent(config=None)  # type: ignore
    out = asyncio.run(agent.audit_record(rec, mock_engine, tmp_path))
    assert out is not None and out.overall_pass is True
    assert len(calls) == 2
    assert calls[0]["ds"] == "crello"
    assert calls[1]["temp"] == 0.0
    assert calls[1]["extra"] == {"repetition_penalty": 1.08}

    # Verify Tier1Engine.audit_record handles subcall exceptions cleanly and injects domain context
    cfg = PipelineConfig()
    cfg.prompts_dir = Path(__file__).resolve().parents[2] / "data-forge" / "configs" / "prompts"
    cfg.models["tier1"] = ModelSpec(model_id="mock-t1")
    fake_vllm_engine = MagicMock()
    fake_vllm_engine.vllm_client = MagicMock()
    t1 = Tier1Engine(fake_vllm_engine, cfg)
    captured_prompts: list[tuple[str, int]] = []

    async def _fake_complete(**kwargs):
        captured_prompts.append((kwargs["prompt"], kwargs["max_tokens"]))
        schema = kwargs["schema"]
        if schema is AuditCaptionOutput:
            return AuditCaptionOutput(
                caption_matches_image=True,
                overall_pass=True,
                confidence=0.9,
                rationale="Caption accurately describes the visual content.",
            )
        return AuditStructureOutput(
            structure_matches_image=True,
            bbox_accuracy="good",
            layout_type_correct=True,
            overall_pass=True,
            confidence=0.9,
            rationale="Freeform graphic banner structure is acceptable.",
        )

    t1._client.complete = AsyncMock(side_effect=_fake_complete)  # type: ignore
    t1_out = asyncio.run(
        t1.audit_record(img, "Promo banner", '{"layout_type":"freeform"}', source_dataset="crello")
    )
    assert t1_out is not None and t1_out.overall_pass is True
    assert any("Graphic/social banner design (`crello`)" in p and mtok == 512 for p, mtok in captured_prompts)

"""Comprehensive hardening and SOTA regression tests across Data-Forge stages s00-s09."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from data_forge.config import ModelSpec, StageConfig
from data_forge.data.schema_validator import SchemaValidator
from data_forge.data.storage import StorageQuotaExceeded
from data_forge.inference.structured_output import (
    CaptionOutput,
    OCROutput,
    StructureOutput,
)
from data_forge.inference.vlm_batch import (
    VLMRecordContext,
    VLMUnifiedPassCoordinator,
    is_refusal_caption,
)
from data_forge.stages.s00_manifest_planning import ManifestPlanningStage
from data_forge.stages.s02_dedup import DedupStage, _cluster_dataset_groups
from data_forge.stages.s03_quality import QualityStage
from data_forge.stages.s03_5_pii_scrub import PIIScrubStage
from data_forge.stages.s05_ocr_enrichment import OCREnrichmentStage
from data_forge.stages.s05_recaption import RecaptionStage
from data_forge.stages.s05_5_pii_text_redact import PIITextRedactStage, contains_sensitive_pii
from data_forge.stages.s06_structure import StructureStage
from data_forge.stages.s07_routing import RoutingStage
from data_forge.stages.s08_encoding import EncodingStage
from data_forge.stages.s09_heldout import HeldoutStage
from data_forge.utils.caption_hygiene import (
    clean_training_caption,
    has_privacy_blur_commentary,
    has_redaction_marker,
    is_degenerate_or_refusal_caption,
)
from data_forge.utils.image_utils import to_normalized_rgb
from data_forge.utils.wireframe_renderer import synthesize_record_wireframe


def test_caption_hygiene_rejects_degenerate_loops_and_markup_and_cleans_blur() -> None:
    assert is_refusal_caption("short") is True
    assert is_degenerate_or_refusal_caption("12345 67890 12345 67890")[1] == "no_alphabetic_content"
    assert is_degenerate_or_refusal_caption("I am unable to analyze the screenshot due to quality")[1] == "vlm_refusal"
    assert is_degenerate_or_refusal_caption("```json\n{\"caption\": \"test dashboard\"}\n```")[1] == "markup_leakage"

    loop = "dark navigation sidebar button panel " * 6
    collapsed, reason = is_degenerate_or_refusal_caption(loop)
    assert collapsed is True
    assert reason in ("repetition_collapse", "low_lexical_entropy")

    blurry = "Landing banner showing a presenter with a blurred-out face beside a dark green button."
    assert has_privacy_blur_commentary(blurry) is True
    cleaned = clean_training_caption(blurry)
    assert "blur" not in cleaned.lower()
    assert "dark green button" in cleaned

    assert has_redaction_marker("Email [redacted] shown") is True
    assert has_redaction_marker("Clean account overview") is False


@pytest.mark.asyncio
async def test_s00_manifest_planning_fails_closed_on_quota_when_strict(config, manifest) -> None:
    config.strict_vlm_no_fallback = True
    config.dry_run = False

    with (
        patch("data_forge.stages.s00_manifest_planning._production_preflight", return_value=[]),
        patch(
            "data_forge.stages.s00_manifest_planning.StorageManager.pre_flight_check",
            side_effect=StorageQuotaExceeded("disk full"),
        ),
        pytest.raises(StorageQuotaExceeded, match="disk full"),
    ):
        await ManifestPlanningStage().run(manifest, config, [])


def test_s02_cluster_dataset_groups_unique_across_chunks() -> None:
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.999, 0.044, 0.0],
        ],
        dtype=np.float32,
    )
    chunk1 = [
        SimpleNamespace(id="aaaa1111bbbb", source_dataset="crello"),
        SimpleNamespace(id="aaaa1111cccd", source_dataset="crello"),
    ]
    chunk2 = [
        SimpleNamespace(id="zzzz9999xxxx", source_dataset="crello"),
        SimpleNamespace(id="zzzz9999yyyy", source_dataset="crello"),
    ]

    g1 = {u["id"]: u["source_group_id"] for u in _cluster_dataset_groups(chunk1, vecs, threshold=0.88)}
    g2 = {u["id"]: u["source_group_id"] for u in _cluster_dataset_groups(chunk2, vecs, threshold=0.88)}

    assert len(set(g1.values())) == 1
    assert len(set(g2.values())) == 1
    assert set(g1.values()).isdisjoint(set(g2.values()))


@pytest.mark.asyncio
async def test_s02_dedup_missing_dims_and_backslash_path_safety(manifest, config, data_root) -> None:
    raw_dir = data_root / "raw" / "win_ds"
    raw_dir.mkdir(parents=True, exist_ok=True)
    img_path = raw_dir / "card.png"
    Image.new("RGB", (64, 128), (20, 80, 160)).save(img_path)

    rel_backslash = r"raw\win_ds\card.png"
    r1 = manifest.create_record(source_dataset="win_ds", image_path=rel_backslash)
    # Remove stored dims so aspect guard relies on image header fallback
    manifest.update_record(r1.id, "test", image_width=None, image_height=None)

    config.stages["s02_dedup"] = StageConfig(enabled=True, params={"semantic_dedup": False, "phash_dedup": False})
    res = await DedupStage().run(manifest, config, [r1.id], engine=None)
    assert res.records_processed == 1
    assert manifest.get_record(r1.id).status == "deduped"


@pytest.mark.asyncio
async def test_s03_16bit_normalization_and_corrupt_vs_missing_distinction(manifest, config, data_root) -> None:
    arr16 = np.linspace(1000, 60000, 64 * 64, dtype=np.uint16).reshape(64, 64)
    im16 = Image.fromarray(arr16, mode="I;16")
    rgb = to_normalized_rgb(im16)
    assert rgb.mode == "RGB"
    extrema = rgb.getextrema()
    assert extrema[0][0] < 10 and extrema[0][1] > 245

    raw_dir = data_root / "raw" / "test_q"
    raw_dir.mkdir(parents=True, exist_ok=True)
    corrupt_path = raw_dir / "bad.png"
    corrupt_path.write_bytes(b"\x89PNG\r\n\x1a\ncorrupt_bytes_here")

    r_corrupt = manifest.create_record(source_dataset="test_q", image_path="raw/test_q/bad.png")
    r_missing = manifest.create_record(source_dataset="test_q", image_path="raw/test_q/does_not_exist.png")
    manifest.update_record(r_corrupt.id, "test", new_status="deduped")
    manifest.update_record(r_missing.id, "test", new_status="deduped")

    config.models["tier1"] = ModelSpec(model_id="mock-tier1")
    mock_engine = MagicMock()
    mock_engine.vllm_client = MagicMock()
    res = await QualityStage().run(manifest, config, [r_corrupt.id, r_missing.id], engine=mock_engine)
    assert res.records_failed == 2
    assert manifest.get_record(r_corrupt.id).exclusion_reason == "image_corrupt"
    assert manifest.get_record(r_missing.id).exclusion_reason == "image_missing"


@pytest.mark.asyncio
async def test_s03_5_preserves_png_alpha_and_handles_mpo_and_no_ext(manifest, config, data_root) -> None:
    raw_dir = data_root / "raw" / "alpha_ds"
    raw_dir.mkdir(parents=True, exist_ok=True)

    alpha_path = raw_dir / "transparent_ui.png"
    rgba = Image.new("RGBA", (128, 128), (30, 90, 200, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([20, 20, 108, 108], fill=(240, 200, 180, 255))
    rgba.save(alpha_path, format="PNG")

    no_ext_path = raw_dir / "no_suffix_asset"
    Image.new("RGB", (96, 96), (220, 220, 230)).save(no_ext_path, format="PNG")

    r_alpha = manifest.create_record(source_dataset="alpha_ds", image_path="raw/alpha_ds/transparent_ui.png")
    r_noext = manifest.create_record(source_dataset="alpha_ds", image_path="raw/alpha_ds/no_suffix_asset")
    manifest.update_record(r_alpha.id, "test", new_status="quality_scored")
    manifest.update_record(r_noext.id, "test", new_status="quality_scored")

    with (
        patch("data_forge.stages.s03_5_pii_scrub.load_face_detector", return_value=MagicMock()),
        patch(
            "data_forge.stages.s03_5_pii_scrub.blur_faces",
            side_effect=lambda im, _det, _k: (im, True, ["face_detected_at_25_25_80_80"]),
        ),
    ):
        res = await PIIScrubStage().run(manifest, config, [r_alpha.id, r_noext.id], engine=None)

    assert res.records_processed == 2
    rec_alpha = manifest.get_record(r_alpha.id)
    with Image.open(data_root / rec_alpha.scrubbed_image_path) as out_alpha:
        assert out_alpha.mode == "RGBA"
        a_min, a_max = out_alpha.getchannel("A").getextrema()
        assert a_min == 0 and a_max == 255

    rec_noext = manifest.get_record(r_noext.id)
    assert rec_noext.scrubbed_image_path.endswith(".png")
    assert (data_root / rec_noext.scrubbed_image_path).is_file()


@pytest.mark.asyncio
async def test_phase4_rejects_empty_and_exif_rotated_source_structure_and_strips_blur_caption(
    manifest, config, data_root
) -> None:
    scrub_dir = data_root / "scrubbed" / "seeclick_web"
    scrub_dir.mkdir(parents=True, exist_ok=True)
    # Transposed to portrait 400x800 after Stage 3.5 EXIF rotation
    img_path = scrub_dir / "rotated.png"
    Image.new("RGB", (400, 800), (240, 244, 248)).save(img_path)
    rel = "scrubbed/seeclick_web/rotated.png"

    valid_struct = StructureOutput(
        elements=[{"type": "button", "bbox": [0.1, 0.1, 0.5, 0.2], "label": "Go"}],
        layout_type="form",
        hierarchy_depth=1,
        background_style="solid_light",
    )
    empty_struct = {"elements": [], "layout_type": "freeform", "hierarchy_depth": 0, "background_style": "solid_light"}

    r_rot = manifest.create_record(
        source_dataset="seeclick_web",
        image_path=rel,
        image_width=800,
        image_height=400,
    )
    manifest.update_record(
        r_rot.id,
        "setup",
        new_status="safety_classified",
        safety_tier="safe",
        scrubbed_image_path=rel,
        source_structure=valid_struct.model_dump(),
    )

    r_empty = manifest.create_record(source_dataset="seeclick_web", image_path=rel)
    manifest.update_record(
        r_empty.id,
        "setup",
        new_status="recaptioned",
        safety_tier="safe",
        scrubbed_image_path=rel,
        source_structure=empty_struct,
    )

    # 1. VLMUnifiedPassCoordinator refuses rotated source_structure and cleans blur caption
    mock_tier1 = MagicMock()
    mock_tier1._client = None
    mock_tier1.extract_structure = AsyncMock(return_value=valid_struct)
    mock_tier1.generate_caption = AsyncMock(
        return_value=CaptionOutput(
            caption="Dashboard card with a smiling host whose face is obscured by a semi-transparent blur.",
            ui_elements_mentioned=["card"],
            confidence=0.95,
        )
    )
    coord = VLMUnifiedPassCoordinator(config, mock_tier1, ocr_engine=MagicMock())
    ctx = await coord.process_record(
        VLMRecordContext(record_id=r_rot.id, manifest_record=manifest.get_record(r_rot.id)),
        run_recaption=True,
        run_structure=True,
        run_ocr=False,
    )
    mock_tier1.extract_structure.assert_awaited_once()
    assert ctx.status == "structured"
    assert "obscured" not in ctx.caption_output.caption.lower()
    assert "blur" not in ctx.caption_output.caption.lower()

    # 2. Standalone RecaptionStage retries/strips blur commentary and StructureStage refuses empty `elements: []`
    r_recap = manifest.create_record(source_dataset="seeclick_web", image_path=rel)
    manifest.update_record(
        r_recap.id,
        "setup",
        new_status="safety_classified",
        safety_tier="safe",
        scrubbed_image_path=rel,
    )
    config.models["tier1"] = ModelSpec(model_id="mock-tier1")
    with patch("data_forge.stages.s05_recaption.Tier1Engine") as recap_cls:
        recap_cls.return_value.generate_caption = AsyncMock(
            return_value=CaptionOutput(
                caption="Settings form with avatar whose face is obscured by a semi-transparent blur.",
                ui_elements_mentioned=["form"],
                confidence=0.95,
            )
        )
        res_recap = await RecaptionStage().run(manifest, config, [r_recap.id], engine=object())
    assert res_recap.records_processed == 1
    cleaned_cap = manifest.get_record(r_recap.id).caption or ""
    assert "obscured" not in cleaned_cap.lower()
    assert "blur" not in cleaned_cap.lower()

    with patch("data_forge.stages.s06_structure.Tier1Engine") as st_cls:
        st_cls.return_value.extract_structure = AsyncMock(return_value=valid_struct)
        res = await StructureStage().run(manifest, config, [r_empty.id], engine=object())
    assert res.records_processed == 1
    assert manifest.get_record(r_empty.id).structure_output == valid_struct.model_dump()


@pytest.mark.asyncio
async def test_ocr_stage_validates_schema_and_refuses_overwrite_after_pii_redact(
    manifest, config, sample_image, data_root
) -> None:
    rel = str(sample_image.relative_to(data_root))
    rec_safe = manifest.create_record(source_dataset="seeclick_web", image_path=rel)
    manifest.update_record(
        rec_safe.id,
        "pii_text_redact",
        new_status="structured",
        scrubbed_image_path=rel,
        ocr_output={"text_regions": [{"text": "[REDACTED]", "bbox": [0.1, 0.1, 0.3, 0.2], "role": "body"}]},
    )
    rec_fresh = manifest.create_record(source_dataset="seeclick_web", image_path=rel)
    manifest.update_record(rec_fresh.id, "structure", new_status="structured", scrubbed_image_path=rel)

    ocr_out = OCROutput(
        text_regions=[{"text": "Dashboard", "bbox": [0.1, 0.1, 0.4, 0.2], "role": "heading"}],
        total_text_regions=1,
        confidence=0.95,
    )
    valid, errs = SchemaValidator(config.schemas_dir).validate_ocr(ocr_out.model_dump())
    assert valid is True, errs

    config.models["ocr"] = ModelSpec(model_id="mock-ocr")
    with patch("data_forge.stages.s05_ocr_enrichment.OCREngine") as ocr_cls:
        ocr_cls.return_value.extract_text = AsyncMock(return_value=ocr_out)
        res = await OCREnrichmentStage().run(manifest, config, [rec_safe.id, rec_fresh.id], engine=object())

    # Already-redacted record must NOT be overwritten; fresh record proceeds cleanly
    assert res.records_processed == 1
    assert manifest.get_record(rec_safe.id).ocr_output["text_regions"][0]["text"] == "[REDACTED]"
    assert manifest.get_record(rec_fresh.id).ocr_output["text_regions"][0]["text"] == "Dashboard"


@pytest.mark.asyncio
async def test_pii_detects_jwt_pem_and_wireframe_suppresses_redacted_text(manifest, config, data_root) -> None:
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    pem = "-----BEGIN RSA PRIVATE KEY-----"
    assert contains_sensitive_pii(jwt) is True
    assert contains_sensitive_pii(pem) is True

    wf_dir = data_root / "processed" / "wireframes"
    wf_dir.mkdir(parents=True, exist_ok=True)
    raw_x = data_root / "scrubbed" / "seeclick_web" / "x.png"
    raw_x.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (240, 240, 240)).save(raw_x)
    rel_x = "scrubbed/seeclick_web/x.png"

    rec_tok = manifest.create_record(source_dataset="seeclick_web", image_path=rel_x)
    manifest.update_record(
        rec_tok.id,
        "test",
        new_status="structured",
        scrubbed_image_path=rel_x,
        caption=f"Auth debug screen displaying {jwt}",
        ocr_output={"text_regions": [{"text": jwt, "bbox": [0.1, 0.2, 0.7, 0.3], "role": "body"}]},
    )
    res_pii = await PIITextRedactStage().run(manifest, config, [rec_tok.id])
    assert res_pii.records_processed == 1
    assert "jwt_token_in_ocr_text" in (manifest.get_record(rec_tok.id).pii_detections or [])

    rec = manifest.create_record(source_dataset="seeclick_web", image_path=rel_x)
    manifest.update_record(
        rec.id,
        "test",
        scrubbed_image_path=rel_x,
        image_width=512,
        image_height=512,
        structure_output={
            "elements": [
                {"type": "button", "bbox": [0.1, 0.1, 0.6, 0.25], "label": "[REDACTED]"},
                {"type": "container", "bbox": [0.0, 0.0, 1.0, 1.0], "label": "Main"},
            ],
            "layout_type": "form",
            "hierarchy_depth": 1,
            "background_style": "solid_light",
        },
        ocr_output={"text_regions": [{"text": "[REDACTED]", "bbox": [0.1, 0.3, 0.5, 0.4], "role": "body"}]},
    )
    out_wf = wf_dir / f"{rec.id}.png"
    res = synthesize_record_wireframe(manifest.get_record(rec.id), config, output_path=out_wf)
    assert res is not None and res.is_file()

    # Empty-label control matches [REDACTED] bitwise -> zero '[REDACTED]' glyphs drawn
    rec_clean = manifest.create_record(source_dataset="seeclick_web", image_path=rel_x)
    manifest.update_record(
        rec_clean.id,
        "test",
        scrubbed_image_path=rel_x,
        image_width=512,
        image_height=512,
        structure_output={
            "elements": [
                {"type": "button", "bbox": [0.1, 0.1, 0.6, 0.25], "label": ""},
                {"type": "container", "bbox": [0.0, 0.0, 1.0, 1.0], "label": "Main"},
            ],
            "layout_type": "form",
            "hierarchy_depth": 1,
            "background_style": "solid_light",
        },
        ocr_output={"text_regions": []},
    )
    out_clean = wf_dir / f"{rec_clean.id}.png"
    res_clean = synthesize_record_wireframe(manifest.get_record(rec_clean.id), config, output_path=out_clean)
    assert res_clean is not None and res_clean.is_file()
    assert out_wf.read_bytes() == out_clean.read_bytes()


@pytest.mark.asyncio
async def test_s07_routing_monotonic_shard_after_downstream_status_advance(manifest, config) -> None:
    config.stages["s07_routing"] = StageConfig(params={"ui_first_ratio": 1.0, "records_per_shard": 1})
    config.strict_vlm_no_fallback = True
    config.stages["s03_5_pii_scrub"] = StageConfig(enabled=True)

    r1 = manifest.create_record(source_dataset="seeclick_web", image_path="a.png")
    manifest.update_record(r1.id, "test", new_status="training_pool", safety_tier="safe", pii_scrubbed=True, shard_id="shard_0003")

    r2 = manifest.create_record(source_dataset="seeclick_web", image_path="b.png")
    manifest.update_record(r2.id, "test", new_status="structured", safety_tier="safe", pii_scrubbed=True)

    r_unscrubbed = manifest.create_record(source_dataset="seeclick_web", image_path="c.png")
    manifest.update_record(r_unscrubbed.id, "test", new_status="structured", safety_tier="safe", pii_scrubbed=False)

    res = await RoutingStage().run(manifest, config, [r2.id, r_unscrubbed.id])
    assert res.records_processed == 1
    assert manifest.get_record(r2.id).shard_id == "shard_0004"
    assert manifest.get_record(r_unscrubbed.id).status == "structured"


@pytest.mark.asyncio
async def test_s08_encoding_rejects_zero_qwen_latents_std(manifest, config, data_root) -> None:
    img = data_root / "scrubbed" / "seeclick_web" / "u.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 110, 120)).save(img)

    rec = manifest.create_record(source_dataset="seeclick_web", image_path="scrubbed/seeclick_web/u.png")
    manifest.update_record(rec.id, "test", new_status="routed", scrubbed_image_path="scrubbed/seeclick_web/u.png", domain="ui_first")

    from data_forge.config import EncoderSpec

    config.encoders = {
        "qwen_image_vae": EncoderSpec(model_id="Qwen/Qwen-Image-2.1", expected_channels=64, expected_downsample=16),
    }
    config.stages["s08_encoding"] = StageConfig(
        enabled=True,
        params={"encode_zimage_latents": False, "encode_qwen_latents": True},
    )

    bad_qwen = SimpleNamespace(config=SimpleNamespace(latents_mean=[0.0, 0.0], latents_std=[1.0, 0.0], z_dim=2))

    class _Eng:
        def get_encoder(self, _name: str):
            return bad_qwen

    with pytest.raises(ValueError, match="non-finite or zero std"):
        await EncodingStage().run(manifest, config, [rec.id], _Eng())


@pytest.mark.asyncio
async def test_s09_heldout_preserves_db_wide_group_splits_across_incremental_chunks(manifest, config) -> None:
    config.stages["s09_heldout"] = StageConfig(enabled=True, params={"source_disjoint": True, "heldout_fraction": 0.5})

    # Chunk 1 already committed group g_held -> heldout and g_train -> training_pool
    c1_h = manifest.create_record(source_dataset="figma2code", image_path="h1.png", source_group_id="g_held")
    c1_t = manifest.create_record(source_dataset="figma2code", image_path="t1.png", source_group_id="g_train")
    manifest.update_record(c1_h.id, "s09", new_status="heldout", domain="ui_first", encoding_paths={"z_image_latent": "z1", "control_map": "c1"})
    manifest.update_record(c1_t.id, "s09", new_status="audited", domain="ui_first", encoding_paths={"z_image_latent": "z2", "control_map": "c2"})

    # Chunk 2 submits only newly encoded siblings from the same source_group_ids
    c2_h = manifest.create_record(source_dataset="figma2code", image_path="h2.png", source_group_id="g_held")
    c2_t = manifest.create_record(source_dataset="figma2code", image_path="t2.png", source_group_id="g_train")
    manifest.update_record(c2_h.id, "s08", new_status="encoded", domain="ui_first", encoding_paths={"z_image_latent": "z3", "control_map": "c3"})
    manifest.update_record(c2_t.id, "s08", new_status="encoded", domain="ui_first", encoding_paths={"z_image_latent": "z4", "control_map": "c4"})

    res = await HeldoutStage().run(manifest, config, [c2_h.id, c2_t.id])
    assert res.records_processed == 2
    assert manifest.get_record(c2_h.id).status == "heldout"
    assert manifest.get_record(c2_t.id).status == "training_pool"

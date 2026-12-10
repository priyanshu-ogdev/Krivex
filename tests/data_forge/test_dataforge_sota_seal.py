"""End-to-end verification tests for Data-Forge <-> Training <-> Eval SOTA seal fixes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from data_forge.config import DatasetSpec, StageConfig
from data_forge.stages.s01_6_preference_pairs import PreferencePairsStage
from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage
from data_forge.stages.s05_5_pii_text_redact import PIITextRedactStage
from data_forge.stages.s12_model_data_export import ModelDataExportStage
from data_forge.utils.caption_hygiene import (
    clean_training_caption,
    has_privacy_blur_commentary,
)
from data_forge.utils.wireframe_renderer import synthesize_record_wireframe
from PIL import Image, ImageDraw


def test_caption_hygiene_strips_blur_commentary_and_redacted_markers() -> None:
    blurry = (
        "Hero banner showing a smiling woman whose face is obscured by a semi-transparent blur "
        "beside a blue 'Get Started' CTA button reading '[REDACTED]'."
    )
    assert has_privacy_blur_commentary(blurry) is True
    cleaned = clean_training_caption(blurry)
    assert "obscured" not in cleaned.lower()
    assert "blur" not in cleaned.lower()
    assert "[REDACTED]" not in cleaned
    assert "Get Started" in cleaned

    crisp = "Dark fintech dashboard with left navigation sidebar, 3 KPI cards, and line chart."
    assert has_privacy_blur_commentary(crisp) is False
    assert clean_training_caption(crisp) == crisp


@pytest.mark.asyncio
async def test_s05_5_emits_spatial_text_pii_coords_for_tight_latent_mask(manifest, config, data_root) -> None:
    from krivex_training.polish.dora_sota import (
        parse_pii_detection_boxes,
        pii_detections_to_latent_mask,
    )

    img_dir = data_root / "scrubbed" / "test"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "rec_email.png"
    Image.new("RGB", (1024, 1024), (245, 245, 245)).save(img_path)
    rel = str(img_path.relative_to(data_root).as_posix())

    rec = manifest.create_record(source_dataset="test", image_path=rel)
    manifest.update_record(
        rec.id,
        "test_setup",
        new_status="structured",
        scrubbed_image_path=rel,
        caption="Account screen displaying '[REDACTED]' above a save button.",
        ocr_output={"text_regions": [{"text": "alice@example.com", "bbox": [0.1, 0.2, 0.6, 0.24]}]},
        pii_detections=["face_detected_at_700_100_820_220"],
    )
    config.stages["s05_5_pii_text_redact"] = StageConfig(
        enabled=True,
        params={"regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"}} ,
    )

    res = await PIITextRedactStage().run(manifest, config, [rec.id])
    assert res.records_processed == 1
    updated = manifest.get_record(rec.id)
    assert any(d.startswith("text_pii_detected_at_") for d in (updated.pii_detections or []))
    assert "face_detected_at_700_100_820_220" in (updated.pii_detections or [])

    boxes = parse_pii_detection_boxes(updated.pii_detections, (1024, 1024))
    assert len(boxes) == 2
    # Wide email bar [102..614, 204..245] must keep tight vertical margin (< 60 px tall, not 0.25*512 bloat)
    text_box = next(b for b in boxes if b[0] < 200)
    assert (text_box[3] - text_box[1]) < 64

    latent_mask = pii_detections_to_latent_mask(
        (1024, 1024),
        updated.pii_detections,
        bucket_hw=(1024, 1024),
        vae_scale=16,
    )
    assert latent_mask is not None
    # Both email bar (row ~14, col ~20) and face blur (row ~10, col ~48) masked to 0; clean bottom stays 1
    assert int(latent_mask[0, 14, 20].item()) == 0
    assert int(latent_mask[0, 10, 48].item()) == 0
    assert int(latent_mask[0, 58, 10].item()) == 1


@pytest.mark.asyncio
async def test_s01_6_and_s01_7_preserve_face_and_text_spatial_detections(config, manifest) -> None:
    pref_root = config.resolved_paths["preference_pairs"]
    src_dir = pref_root / "pickapic_v2"
    src_dir.mkdir(parents=True, exist_ok=True)

    config.datasets["pickapic_v2"] = DatasetSpec(
        display_name="Pick-a-Pic v2",
        source_type="huggingface",
        repo_id="pickapic/pickapic_v2",
        category="dpo_preference_general",
        training_eligible=True,
        license_status="verified",
        enabled=True,
        fetch_config={"download_mode": "preference_pair"},
        revision="a" * 40,
    )
    config.stages["s01_6_preference_pairs"] = {"batch_size": 16}
    config.stages["s01_7_preference_pair_pii"] = {"batch_size": 16}
    config.stages["s05_5_pii_text_redact"] = {
        "redaction_token": "[REDACTED]",
        "regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"},
    }

    img_a = src_dir / "p1_a.png"
    img_b = src_dir / "p1_b.png"
    Image.new("RGB", (512, 512), (210, 190, 180)).save(img_a)
    Image.new("RGB", (512, 512), (60, 120, 200)).save(img_b)
    meta_p = src_dir / "p1.json"
    meta_p.write_text(
        json.dumps(
            {
                "pair_id": "p1",
                "prompt": "editorial portrait email user@example.com",
                "preferred": "a",
                "image_a": "p1_a.png",
                "image_b": "p1_b.png",
            }
        ),
        encoding="utf-8",
    )

    @dataclass
    class _Safety:
        tier: str = "safe"
        confidence: float = 0.99

    @dataclass
    class _OCR:
        text_regions: list

        def model_dump(self):
            return {"text_regions": self.text_regions}

    with (
        patch("data_forge.stages.s01_6_preference_pairs.load_face_detector", return_value=MagicMock()),
        patch(
            "data_forge.stages.s01_6_preference_pairs.blur_faces",
            side_effect=lambda im, _det, _k: (im, True, ["face_detected_at_120_80_220_190"]),
        ),
        patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1,
    ):
        MockTier1.return_value.batch_classify_safety = AsyncMock(return_value=[_Safety(), _Safety()])
        r16 = await PreferencePairsStage().run(manifest, config, [], engine=object())

    assert r16.records_processed == 1
    m16 = json.loads(meta_p.read_text(encoding="utf-8"))
    assert m16["faces_blurred_a"] == 1
    assert "face_detected_at_120_80_220_190" in m16["face_detections_a"]
    assert "face_detected_at_120_80_220_190" in m16["pii_detections"]

    with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
        MockOCR.return_value.batch_extract_text = AsyncMock(
            return_value=[
                _OCR([{"text": "user@example.com", "bbox": [0.1, 0.1, 0.4, 0.2]}]),
                _OCR([]),
            ]
        )
        r17 = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

    assert r17.records_processed == 1
    m17 = json.loads(meta_p.read_text(encoding="utf-8"))
    assert "face_detected_at_120_80_220_190" in m17["pii_detections"]
    assert any(d.startswith("text_pii_detected_at_") for d in m17["pii_detections"])
    assert any(d.startswith("text_pii_detected_at_") for d in m17.get("text_pii_detections_a", []))


def test_wireframe_renderer_discards_blank_uniform_output(manifest, config, data_root) -> None:
    tgt = data_root / "scrubbed" / "crello" / "blank_target.png"
    tgt.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (255, 255, 255)).save(tgt)
    rel = str(tgt.relative_to(data_root).as_posix())
    rec = manifest.create_record(source_dataset="crello", image_path=rel)
    manifest.update_record(
        rec.id,
        "test",
        scrubbed_image_path=rel,
        structure_output={
            "elements": [{"type": "button", "bbox": [0.1, 0.1, 0.4, 0.2], "label": "Click"}],
            "layout_type": "freeform",
            "hierarchy_depth": 1,
            "background_style": "solid_light",
        },
    )
    loaded = manifest.get_record(rec.id)
    out_wf = data_root / "processed" / "wireframes" / f"{rec.id}.png"
    blank = Image.new("RGB", (512, 512), (248, 250, 252))
    with patch("data_forge.utils.wireframe_renderer.render_wireframe") as mock_render:
        def _write_blank(_layout, p, **_kw):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            blank.save(p)
            return Path(p)

        mock_render.side_effect = _write_blank
        res = synthesize_record_wireframe(loaded, config, output_path=out_wf)
    assert res is None
    assert not out_wf.exists()


def test_s12_cap_prefers_unblurred_cleans_captions_and_normalizes_xywh_eval_sync(
    manifest, config, data_root, sample_image, tmp_path
) -> None:
    from krivex_inference.verifiers.layout_iou import LayoutIoUVerifier
    from krivex_training.polish.verifiable_rewards import (
        score_layout_and_wireframe_adherence,
    )

    from scripts.eval import run_evaluation

    config.stages["s09_heldout"] = StageConfig(enabled=True, params={"source_disjoint": True})
    config.datasets["crello"] = DatasetSpec(
        display_name="Crello",
        source_type="huggingface",
        repo_id="crello/crello",
        category="graphic_design",
        training_eligible=True,
        synthetic_status="real",
        provenance_url="https://example.test/crello",
        quality_tier="gold",
        training_targets=["polish_qwen_image21"],
        license_status="verified",
        export_sample_cap=1,
        revision="c" * 40,
    )

    cond = data_root / "processed" / "wireframes" / "wf.png"
    cond.parent.mkdir(parents=True, exist_ok=True)
    wf_im = Image.new("RGB", (512, 512), (255, 255, 255))
    d_wf = ImageDraw.Draw(wf_im)
    d_wf.rectangle([51, 102, 358, 256], outline=(20, 20, 20), width=4)
    wf_im.save(cond)

    tgt_rel = str(sample_image.relative_to(data_root).as_posix())
    cond_rel = str(cond.relative_to(data_root).as_posix())
    struct = {
        "elements": [{"type": "card", "bbox": [0.1, 0.2, 0.7, 0.5], "label": "Promo Card"}],
        "layout_type": "grid",
        "hierarchy_depth": 1,
        "background_style": "solid_light",
    }

    r_blur = manifest.create_record(source_dataset="crello", source_file="blur.png", image_path=tgt_rel, source_group_id="g1")
    manifest.update_record(
        r_blur.id,
        "s08",
        new_status="training_pool",
        domain="ui_first",
        scrubbed_image_path=tgt_rel,
        license_verified=True,
        pii_scrubbed=True,
        safety_tier="safe",
        aesthetic_score=0.86,
        caption="Poster of smiling model whose face is obscured by a semi-transparent blur",
        pii_detections=["face_detected_at_10_10_100_100"],
        ocr_output={"text_regions": [{"text": "Summer Sale", "bbox": [0.1, 0.2, 0.7, 0.3]}, {"text": "[REDACTED]", "bbox": [0.1, 0.4, 0.5, 0.45]}]},
        structure_output=struct,
        encoding_paths={"condition_image": cond_rel},
        license_output={"source_revision": "c" * 40},
    )

    r_clean = manifest.create_record(source_dataset="crello", source_file="clean.png", image_path=tgt_rel, source_group_id="g2")
    manifest.update_record(
        r_clean.id,
        "s08",
        new_status="training_pool",
        domain="ui_first",
        scrubbed_image_path=tgt_rel,
        license_verified=True,
        pii_scrubbed=True,
        safety_tier="safe",
        aesthetic_score=0.84,
        caption="Clean summer banner with bold serif heading and reading '[REDACTED]' badge.",
        ocr_output={"text_regions": [{"text": "Summer Sale", "bbox": [0.1, 0.2, 0.7, 0.3]}, {"text": "[REDACTED]", "bbox": [0.1, 0.4, 0.5, 0.45]}]},
        structure_output=struct,
        encoding_paths={"condition_image": cond_rel},
        license_output={"source_revision": "c" * 40},
    )

    recs = [manifest.get_record(r_blur.id), manifest.get_record(r_clean.id)]
    summary = ModelDataExportStage()._export_qwen_image21(recs, config, config.resolved_paths["model_data_root"])
    assert summary["pairs_exported"] == 1

    model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
    entry = json.loads((model_dir / "manifest.jsonl").read_text(encoding="utf-8").strip())
    # Clean unblurred r_clean wins inside the 0.85 aesthetic bucket over r_blur
    assert entry["record_id"] == r_clean.id
    assert "[REDACTED]" not in entry["caption"]
    assert entry["expected_texts"] == ["Summer Sale"]
    # [x1=0.1, y1=0.2, x2=0.7, y2=0.5] -> [x=0.1, y=0.2, w=0.6, h=0.3]
    assert entry["expected_regions"] == [{"bbox": [0.1, 0.2, 0.6, 0.3], "coord_format": "xywh", "type": "card"}]

    # Verify reward and eval LayoutIoU align on both converted xywh and tagged xyxy formats
    box_im = Image.new("RGB", (512, 512), (255, 255, 255))
    d_b = ImageDraw.Draw(box_im)
    d_b.rectangle([51, 102, 358, 256], fill=(30, 80, 190))

    iou_xywh, _ = score_layout_and_wireframe_adherence(box_im, cond_image=wf_im, expected_regions=entry["expected_regions"])
    iou_xyxy, _ = score_layout_and_wireframe_adherence(
        box_im, cond_image=wf_im, expected_regions=[{"bbox": [0.1, 0.2, 0.7, 0.5], "coord_format": "xyxy"}]
    )
    assert iou_xywh > 0.90
    assert iou_xyxy == pytest.approx(iou_xywh, abs=1e-3)

    verifier = LayoutIoUVerifier(detector=lambda _im: [[0.1, 0.2, 0.6, 0.3]])
    assert verifier.score(box_im, entry["expected_regions"]) == pytest.approx(1.0)
    assert verifier.score(box_im, [{"bbox": [0.1, 0.2, 0.7, 0.5], "coord_format": "xyxy"}]) == pytest.approx(1.0)

    # Stage 8 control_tokens nested `layout.elements` (xyxy) must also convert cleanly in run_evaluation
    ct_dir = tmp_path / "control_tokens"
    ct_dir.mkdir(parents=True)
    (ct_dir / f"{r_clean.id}.json").write_text(json.dumps({"layout": struct}), encoding="utf-8")
    eval_manifest = tmp_path / "eval_m.jsonl"
    eval_manifest.write_text(
        json.dumps(
            {
                "pair_id": r_clean.id,
                "split": "validation",
                "condition_image": str(cond),
                "target_image": str(sample_image),
                "caption": "Clean banner",
            }
        ),
        encoding="utf-8",
    )
    loaded_eval = run_evaluation.load_heldout_manifest_records(eval_manifest, ct_dir, limit=5)
    assert loaded_eval["expected_regions"][0] == [{"bbox": [0.1, 0.2, 0.6, 0.3], "coord_format": "xywh"}]


def test_replay_curation_rejects_blurred_faces_black_bars_and_redacted_prompts(tmp_path: Path) -> None:
    from krivex_training.polish.precompute_qwen_shards import (
        build_cache_index,
        build_general_replay_records,
    )

    pref_dir = tmp_path / "preference_pairs"
    p_dir = pref_dir / "hpdv2"
    p_dir.mkdir(parents=True)

    # Crisp clean winner
    clean_p = p_dir / "clean.png"
    im_clean = Image.new("RGB", (512, 512), (240, 232, 224))
    d = ImageDraw.Draw(im_clean)
    d.ellipse([160, 120, 350, 340], outline=(35, 35, 35), width=6)
    d.rectangle([80, 380, 420, 460], fill=(40, 100, 190))
    im_clean.save(clean_p)

    # Redacted image with solid (0, 0, 0) bar from s01_7
    black_p = p_dir / "blackbar.png"
    im_bar = im_clean.copy()
    ImageDraw.Draw(im_bar).rectangle([100, 200, 300, 240], fill=(0, 0, 0))
    im_bar.save(black_p)

    base = {
        "preferred": "a",
        "dedup_status": "unique",
        "safety_tier": "safe",
        "pii_scrubbed": True,
        "text_pii_scrubbed": True,
    }
    cases = [
        ("ok_clean", {**base, "pair_id": "ok_clean", "prompt": "portrait photography", "image_a": "clean.png", "image_b": "clean.png"}),
        ("rej_face", {**base, "pair_id": "rej_face", "prompt": "portrait photography", "image_a": "clean.png", "faces_blurred_a": 1}),
        ("rej_pii", {**base, "pair_id": "rej_pii", "prompt": "portrait photography", "image_a": "clean.png", "pii_detections": ["face_detected_at_10_10_90_90"]}),
        ("rej_txt", {**base, "pair_id": "rej_txt", "prompt": "portrait [REDACTED]", "image_a": "clean.png"}),
        ("rej_bar", {**base, "pair_id": "rej_bar", "prompt": "portrait poster", "image_a": "blackbar.png"}),
    ]
    for name, payload in cases:
        (p_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    replay = build_general_replay_records(pref_dir, tmp_path / "cache", max_records=10)
    assert [r["pair_id"] for r in replay] == ["replay_ok_clean"]

    # build_cache_index cleans any lingering blur commentary or [REDACTED] from manifest rows
    _, specs = build_cache_index(
        [
            {
                "pair_id": "ui_1",
                "split": "train",
                "source_dataset": "crello",
                "condition_image": replay[0]["condition_image"],
                "image": str(clean_p),
                "condition_sha256": replay[0]["condition_sha256"],
                "target_sha256": replay[0]["target_sha256"],
                "caption": "Hero banner with model whose face is obscured by a semi-transparent blur",
            }
        ],
        buckets=[(512, 512)],
    )
    only_spec = next(iter(specs.values()))
    assert "obscured" not in only_spec["caption"].lower()
    assert "blur" not in only_spec["caption"].lower()


def test_caption_hygiene_strips_crello_clause_fragments_preserving_motion_and_dof_blur() -> None:
    cases = [
        ("Portrait with hair visible, though her face is obscured by a semi-transparent blur.", True, "though her"),
        ("Circular photo of a smiling woman, with her face partially obscured by a blur.", True, "with her face"),
        ("Close-up portrait focusing on eyes, while her lower face is obscured by a blur effect.", True, "while her lower"),
        ("Dark hair behind her ear; her face is partially obscured by a blurred overlay.", True, "; her"),
        ("Mother and daughter holding hands, with the subjects' faces blurred for privacy.", True, "subjects'"),
        ("Woman on bedding; her face is blurred for privacy.", True, "for privacy"),
    ]
    for raw, _, forbidden in cases:
        assert has_privacy_blur_commentary(raw) is True
        cleaned = clean_training_caption(raw)
        assert forbidden not in cleaned.lower()
        assert "blur" not in cleaned.lower()
        assert not cleaned.endswith((".", ",")) or len(cleaned) > 10

    legit_motion = "Person depicted with a colorful, motion-blur effect against a blurred outdoor background."
    assert has_privacy_blur_commentary(legit_motion) is False
    assert clean_training_caption(legit_motion) == legit_motion


@pytest.mark.asyncio
async def test_s05_5_preserves_rgba_transparency_on_redacted_png(manifest, config, data_root) -> None:
    img_dir = data_root / "scrubbed" / "figma2code"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "rgba_email.png"
    im = Image.new("RGBA", (256, 256), (255, 255, 255, 255))
    im.putpixel((0, 0), (0, 0, 0, 0))
    im.putpixel((255, 0), (0, 0, 0, 0))
    im.save(img_path)
    rel = str(img_path.relative_to(data_root).as_posix())

    rec = manifest.create_record(source_dataset="figma2code", image_path=rel)
    manifest.update_record(
        rec.id,
        "test_setup",
        new_status="structured",
        scrubbed_image_path=rel,
        ocr_output={"text_regions": [{"text": "dev@example.com", "bbox": [0.2, 0.4, 0.8, 0.5]}]},
    )
    config.stages["s05_5_pii_text_redact"] = StageConfig(
        enabled=True,
        params={"regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"}} ,
    )

    res = await PIITextRedactStage().run(manifest, config, [rec.id])
    assert res.records_processed == 1
    with Image.open(img_path) as out_im:
        assert out_im.mode == "RGBA"
        assert out_im.getpixel((0, 0))[3] == 0
        assert out_im.getpixel((128, 128))[3] == 255


def test_s05_5_catches_dot_separated_toll_free_phones_and_dora_pads_text_drift() -> None:
    from data_forge.stages.s05_5_pii_text_redact import _contains_phone_number, _redact_phone_numbers
    from krivex_training.polish.dora_sota import parse_pii_detection_boxes

    assert _contains_phone_number("Call 1.800.463.5911 today") is True
    assert _redact_phone_numbers("Call 1.800.463.5911 today") == "Call [REDACTED] today"
    assert _contains_phone_number("Revenue rose to 1234.56 million") is False

    boxes = parse_pii_detection_boxes(["text_pii_detected_at_193_930_831_964"], (1024, 1024))
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert y1 <= 930 - 6
    assert y2 >= 964 + 6


def test_s08_sanitize_control_layout_removes_redacted_markers() -> None:
    from data_forge.stages.s08_encoding import _sanitize_control_layout

    cleaned = _sanitize_control_layout({
        "layout_type": "form",
        "elements": [{"type": "body_text", "bbox": [0.1, 0.2, 0.9, 0.3], "label": "Contact [REDACTED] OR CALL [REDACTED]"}],
    })
    assert "[REDACTED]" not in json.dumps(cleaned)

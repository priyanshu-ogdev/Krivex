"""Tests for Stage 3 quality hardening and fetcher manifest/filter extensions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageDraw

from data_forge.config import DatasetSpec, PipelineConfig, load_config
from data_forge.data.fetcher import DatasetFetcher
from data_forge.inference.structured_output import QualityOutput
from data_forge.manifest import Manifest
from data_forge.stages.s03_quality import (
    QualityStage,
    _SOFTWARE_UI_DATASETS,
    _has_excessive_uniform_border,
)


def _make_config(tmp_path: Path) -> PipelineConfig:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(
        pipeline_yaml=repo_root / "data-forge" / "configs" / "pipeline.yaml",
        models_yaml=repo_root / "data-forge" / "configs" / "models.yaml",
        datasets_yaml=repo_root / "data-forge" / "configs" / "datasets.yaml",
    )
    cfg.data_root = tmp_path
    cfg.resolved_paths = {
        "raw": tmp_path / "raw",
        "scrubbed": tmp_path / "scrubbed",
        "manifests": tmp_path / "manifests",
        "logs": tmp_path / "logs",
    }
    return cfg


def test_software_ui_datasets_include_expansion_and_new_pillars() -> None:
    for key in (
        "figma2code",
        "android_control",
        "seeclick_web",
        "ui2app",
        "omniact",
        "os_atlas_desktop",
        "os_atlas_desktop_windows",
        "figma_slides",
    ):
        assert key in _SOFTWARE_UI_DATASETS


def test_excessive_uniform_border_rejects_boxed_void_and_allows_full_ui(tmp_path: Path) -> None:
    void_img = tmp_path / "boxed_void.png"
    im = Image.new("RGB", (640, 640), (60, 60, 60))
    draw = ImageDraw.Draw(im)
    draw.rectangle([160, 40, 480, 180], fill=(240, 240, 240))
    im.save(void_img)

    is_void, bg_frac, bbox_area = _has_excessive_uniform_border(void_img)
    assert is_void is True
    assert bg_frac >= 0.65
    assert bbox_area <= 0.36

    full_img = tmp_path / "full_ui.png"
    im2 = Image.new("RGB", (640, 640), (255, 255, 255))
    draw2 = ImageDraw.Draw(im2)
    draw2.rectangle([40, 20, 600, 90], fill=(30, 60, 120))
    draw2.rectangle([80, 180, 560, 460], fill=(220, 230, 245))
    draw2.rectangle([40, 540, 600, 610], fill=(235, 235, 235))
    im2.save(full_img)

    is_void2, _, bbox_area2 = _has_excessive_uniform_border(full_img)
    assert is_void2 is False
    assert bbox_area2 > 0.36


@pytest.mark.asyncio
async def test_s03_quality_rejects_license_page_overlay_and_incomplete_android(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    img_paths = []
    for i in range(4):
        p = tmp_path / "raw" / f"img_{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (600, 600), (240, 242, 245))
        draw = ImageDraw.Draw(im)
        draw.rectangle([20, 20, 580, 580], fill=(40, 100, 180))
        im.save(p)
        img_paths.append(str(p.relative_to(tmp_path)))

    manifest.bulk_create_records(
        [
            {
                "source_file": "img_0.png",
                "image_path": img_paths[0],
                "content_hash_sha256": "a" * 64,
                "image_width": 600,
                "image_height": 600,
            },
            {
                "source_file": "img_1.png",
                "image_path": img_paths[1],
                "content_hash_sha256": "b" * 64,
                "image_width": 600,
                "image_height": 600,
            },
            {
                "source_file": "img_2.png",
                "image_path": img_paths[2],
                "content_hash_sha256": "c" * 64,
                "image_width": 600,
                "image_height": 600,
            },
        ],
        source_dataset="figma2code",
        license_verified=True,
    )
    manifest.bulk_create_records(
        [
            {
                "source_file": "img_3.png",
                "image_path": img_paths[3],
                "content_hash_sha256": "d" * 64,
                "image_width": 600,
                "image_height": 600,
            }
        ],
        source_dataset="android_control",
        license_verified=True,
    )

    all_recs = manifest.query_by_status("fetched")
    manifest.bulk_update_status([r.id for r in all_recs], new_status="deduped", stage="dedup")

    by_file = {r.source_file: r.id for r in all_recs}
    mock_responses = {
        "img_0.png": QualityOutput(
            aesthetic_score=0.85,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="modern",
            issues=["license_page"],
            confidence=0.95,
        ),
        "img_1.png": QualityOutput(
            aesthetic_score=0.72,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="modern",
            issues=["excessive_whitespace"],
            confidence=0.9,
        ),
        "img_2.png": QualityOutput(
            aesthetic_score=0.85,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="modern",
            issues=[],
            confidence=0.95,
        ),
        "img_3.png": QualityOutput(
            aesthetic_score=0.80,
            resolution_adequate=True,
            is_complete_ui=False,
            design_era="modern",
            issues=["system_overlay"],
            confidence=0.95,
        ),
    }

    async def _fake_score(self, image_path):
        return mock_responses[Path(image_path).name]

    engine = MagicMock()
    engine.vllm_client = MagicMock()
    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", new=_fake_score):
        res = await QualityStage().run(manifest, cfg, [r.id for r in all_recs], engine=engine)

    assert res.records_processed == 1
    assert res.records_excluded == 3

    r0 = manifest.get_record(by_file["img_0.png"])
    r1 = manifest.get_record(by_file["img_1.png"])
    r2 = manifest.get_record(by_file["img_2.png"])
    r3 = manifest.get_record(by_file["img_3.png"])
    assert r0.status == "excluded_low_quality" and r0.exclusion_reason == "defect_non_design_content"
    assert r1.status == "excluded_low_quality" and r1.exclusion_reason == "defect_empty_content"
    assert r2.status == "quality_scored"
    assert r3.status == "excluded_low_quality" and r3.exclusion_reason == "defect_broken_layout"
    manifest.close()


def test_fetcher_scan_filters_manifest_allowlist_and_excludes_subcrops(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    fetcher = DatasetFetcher(cfg)

    ds_dir = tmp_path / "raw" / "omniact"
    (ds_dir / "data" / "desktop" / "app1").mkdir(parents=True, exist_ok=True)
    (ds_dir / "data" / "desktop" / "app2").mkdir(parents=True, exist_ok=True)
    for rel in [
        "data/desktop/app1/screen_1.png",
        "data/desktop/app1/screen_1_sub0.png",
        "data/desktop/app2/screen_test.png",
    ]:
        p = ds_dir / rel
        Image.new("RGB", (64, 64), (10, 20, 30)).save(p)

    (ds_dir / "train.json").write_text(
        json.dumps({"0": {"image": "data/desktop/app1/screen_1.png"}}),
        encoding="utf-8",
    )

    spec = DatasetSpec(
        display_name="OmniACT",
        source_type="huggingface",
        category="desktop_ui",
        repo_id="Writer/omniact",
        revision="5e4bcb26745afc8d58ba9519ea9c9fb832386d26",
        provenance_url="https://huggingface.co/datasets/Writer/omniact",
        fetch_config={
            "include_manifest_json": "train.json",
            "manifest_image_key": "image",
            "exclude_path_substrings": ["_sub0"],
        },
    )
    recs = fetcher._scan_downloaded_files("omniact", ds_dir, spec=spec)
    fetcher._attach_provenance_defaults(recs, "omniact", spec)
    assert len(recs) == 1
    assert recs[0]["source_file"] == "screen_1.png"
    assert recs[0]["provenance_url"] == "https://huggingface.co/datasets/Writer/omniact"
    assert recs[0]["source_revision"] == "5e4bcb26745afc8d58ba9519ea9c9fb832386d26"


def test_fetcher_sanitize_rel_path_handles_query_chars() -> None:
    sanitized = DatasetFetcher._sanitize_rel_path("screenshots/09_alim-ecommerce/img_06_search?q=phone.png")
    assert "?" not in str(sanitized)
    assert sanitized.as_posix() == "screenshots/09_alim-ecommerce/img_06_search_q=phone.png"

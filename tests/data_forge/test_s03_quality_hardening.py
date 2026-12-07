"""Tests for Stage 3 quality hardening and fetcher manifest/filter extensions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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
        "preference_pairs": tmp_path / "preference_pairs",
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


@pytest.mark.asyncio
async def test_s01_fetch_populates_license_output_revision_for_verified_sources(tmp_path: Path) -> None:
    from data_forge.stages.s01_fetch import FetchStage

    cfg = _make_config(tmp_path)
    rev = "a" * 40
    spec = DatasetSpec(
        display_name="Crello",
        source_type="huggingface",
        category="graphic_design",
        repo_id="cyberagent/crello",
        revision=rev,
        provenance_url="https://huggingface.co/datasets/cyberagent/crello",
        license_url="https://cdla.dev/permissive-2-0/",
        license_status="verified",
        enabled=True,
        training_eligible=True,
    )
    cfg.datasets = {"crello": spec}
    img_path = tmp_path / "raw" / "crello" / "crello_0000000.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (240, 240, 240)).save(img_path)

    manifest = Manifest(cfg.resolved_paths["manifests"] / "manifest.db")
    fake_rec = {
        "source_file": "crello_0000000.png",
        "image_path": str(img_path.relative_to(cfg.data_root)),
        "content_hash_sha256": "deadbeef" * 8,
        "image_width": 512,
        "image_height": 512,
        "file_size_bytes": img_path.stat().st_size,
        "source_caption": "Minimalist flyer",
        "provenance_url": spec.provenance_url,
        "source_revision": rev,
    }
    with patch("data_forge.stages.s01_fetch.DatasetFetcher") as mock_cls:
        mock_cls.return_value.fetch_dataset = AsyncMock(return_value=[fake_rec])
        res = await FetchStage().run(manifest, cfg, [], engine=None)

    assert res.records_processed == 1
    recs = manifest.query_by_dataset("crello")
    assert len(recs) == 1
    assert recs[0].license_verified is True
    assert recs[0].license_output is not None
    assert recs[0].license_output.get("source_revision") == rev
    assert recs[0].source_revision == rev
    manifest.close()


@pytest.mark.asyncio
async def test_fetcher_dispatch_does_not_short_circuit_hf_parquet_or_sanitized(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    fetcher = DatasetFetcher(cfg)
    raw_dir = tmp_path / "raw" / "seeclick_web"
    raw_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(raw_dir / "seeclick_web_0000000.png")

    spec_pq = DatasetSpec(
        display_name="SeeClick",
        source_type="huggingface",
        category="web_ui",
        repo_id="moondream/seeclick",
        revision="b" * 40,
        fetch_config={"download_mode": "hf_parquet_images", "sample_size": 100},
    )
    with patch.object(fetcher, "_fetch_hf_parquet_images", new=AsyncMock(return_value=[{"source_file": "new.png"}])) as mock_pq:
        out = await fetcher._dispatch_fetch("seeclick_web", spec_pq, raw_dir)
    mock_pq.assert_awaited_once()
    assert out == [{"source_file": "new.png"}]

    raw_san = tmp_path / "raw" / "os_atlas_desktop_windows"
    raw_san.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(raw_san / "partial.png")
    spec_san = DatasetSpec(
        display_name="OS-Atlas Win",
        source_type="huggingface",
        category="desktop_ui",
        repo_id="OS-Copilot/OS-Atlas-data",
        revision="c" * 40,
        fetch_config={"download_mode": "hf_sanitized_files", "sample_size": 4500},
    )
    with patch.object(fetcher, "_fetch_hf_sanitized_files", new=AsyncMock(return_value=[{"source_file": "win.png"}])) as mock_san:
        out2 = await fetcher._dispatch_fetch("os_atlas_desktop_windows", spec_san, raw_san)
    mock_san.assert_awaited_once()
    assert out2 == [{"source_file": "win.png"}]


def test_extract_caption_value_handles_stringified_messages() -> None:
    from data_forge.data.fetcher import _extract_caption_value

    row = {"json": {"messages": "[{'content': 'Open Keep Notes and edit Grocery list', 'role': 'user'}]"}}
    assert _extract_caption_value(row, "json.messages") == "Open Keep Notes and edit Grocery list"


@pytest.mark.asyncio
async def test_fetch_hpdv2_ranked_pairs_archive_extraction(tmp_path: Path) -> None:
    import io
    import tarfile

    cfg = _make_config(tmp_path)
    fetcher = DatasetFetcher(cfg)

    cache_dir = tmp_path / "_mock_hf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_json = cache_dir / "train.json"
    train_json.write_text(
        json.dumps([
            {"prompt": "clean dashboard", "human_preference": [1, 0], "image_path": ["00000000.jpg", "00000001.jpg"]},
            {"prompt": "skip tie", "human_preference": [1, 1], "image_path": ["00000002.jpg", "00000003.jpg"]},
        ]),
        encoding="utf-8",
    )

    tar_path = cache_dir / "train.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fname, color in (("00000000.jpg", (20, 40, 60)), ("00000001.jpg", (200, 210, 220))):
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), color).save(buf, format="JPEG")
            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=f"train/{fname}")
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))

    spec = DatasetSpec(
        display_name="HPDv2",
        source_type="huggingface",
        category="dpo_preference_general",
        repo_id="ymhao/HPDv2",
        revision="b" * 40,
        fetch_config={"download_mode": "hpdv2_ranked_list", "sample_size": 10},
    )

    def _fake_download(*, repo_id, repo_type, filename, revision, token=None):
        if filename == "train.json":
            return str(train_json)
        if filename == "train.tar.gz":
            return str(tar_path)
        raise FileNotFoundError(filename)

    dest = tmp_path / "raw" / "hpdv2"
    with patch("huggingface_hub.hf_hub_download", side_effect=_fake_download):
        await fetcher._fetch_hpdv2_ranked_pairs("hpdv2", spec, dest)

    out_dir = cfg.resolved_paths["preference_pairs"] / "hpdv2"
    meta_files = sorted(out_dir.glob("*.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["prompt"] == "clean dashboard"
    assert meta["preferred"] == "a"
    assert (out_dir / meta["image_a"]).is_file()
    assert (out_dir / meta["image_b"]).is_file()
    assert not (dest / "_hpdv2_extracted").exists()


@pytest.mark.asyncio
async def test_solid_blank_rejected_and_minimalist_slide_allowed(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    blank_path = tmp_path / "raw" / "blank_win.png"
    blank_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 600), (255, 255, 255)).save(blank_path)

    slide_path = tmp_path / "raw" / "minimal_slide.png"
    slide_im = Image.new("RGB", (600, 600), (255, 255, 255))
    draw = ImageDraw.Draw(slide_im)
    draw.rectangle([200, 220, 400, 340], fill=(30, 40, 80))
    slide_im.save(slide_path)

    is_blank_void, bg_blank, area_blank = _has_excessive_uniform_border(blank_path)
    assert is_blank_void is False
    assert bg_blank == 1.0
    assert area_blank == 0.0

    manifest.bulk_create_records(
        [
            {
                "source_file": "blank_win.png",
                "image_path": str(blank_path.relative_to(tmp_path)),
                "content_hash_sha256": "1" * 64,
                "image_width": 600,
                "image_height": 600,
            },
            {
                "source_file": "minimal_slide.png",
                "image_path": str(slide_path.relative_to(tmp_path)),
                "content_hash_sha256": "2" * 64,
                "image_width": 600,
                "image_height": 600,
            },
        ],
        source_dataset="os_atlas_desktop_windows",
        license_verified=True,
    )
    recs = manifest.query_by_dataset("os_atlas_desktop_windows")
    for r in recs:
        if r.source_file == "minimal_slide.png":
            manifest._conn.execute("UPDATE records SET source_dataset='figma_slides' WHERE id=?", (r.id,))
        manifest.update_record(r.id, "test", new_status="deduped")
    manifest._conn.commit()

    all_recs = [manifest.get_record(r.id) for r in manifest.query_by_status("deduped")]
    by_file = {r.source_file: r.id for r in all_recs}

    good_q = QualityOutput(aesthetic_score=0.82, issues=[], rationale="Clean", is_complete_ui=True)
    with patch("data_forge.stages.s03_quality.Tier1Engine") as mock_t1:
        mock_t1.return_value.score_quality = AsyncMock(return_value=good_q)
        res = await QualityStage().run(manifest, cfg, [r.id for r in all_recs], engine=MagicMock())

    assert res.records_processed == 1
    assert res.records_excluded == 1
    assert manifest.get_record(by_file["blank_win.png"]).status == "excluded_low_quality"
    assert manifest.get_record(by_file["minimal_slide.png"]).status == "quality_scored"
    manifest.close()

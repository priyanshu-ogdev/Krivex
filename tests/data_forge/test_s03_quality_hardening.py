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


@pytest.mark.asyncio
async def test_s03_quality_excludes_doclaynet_scientific_and_patent_categories(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    paths = []
    for idx, cat in enumerate(("scientific_articles", "patents", "laws_and_regulations", "financial_reports")):
        p = tmp_path / "raw" / f"doc_{idx}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (600, 600), (245, 245, 245))
        draw = ImageDraw.Draw(im)
        draw.rectangle([30, 30, 570, 570], fill=(30, 50, 90))
        im.save(p)
        paths.append((cat, p))

    manifest.bulk_create_records(
        [
            {
                "source_file": p.name,
                "image_path": str(p.relative_to(tmp_path)),
                "content_hash_sha256": f"{i}" * 64,
                "image_width": 600,
                "image_height": 600,
                "source_caption": cat,
            }
            for i, (cat, p) in enumerate(paths)
        ],
        source_dataset="doclaynet",
        license_verified=True,
    )
    recs = manifest.query_by_dataset("doclaynet")
    for r in recs:
        manifest.update_record(r.id, "test", new_status="deduped")
    by_cat = {r.source_caption: r.id for r in recs}

    good_q = QualityOutput(aesthetic_score=0.80, issues=[], rationale="Financial report", is_complete_ui=True)
    with patch("data_forge.stages.s03_quality.Tier1Engine") as mock_t1:
        mock_t1.return_value.score_quality = AsyncMock(return_value=good_q)
        res = await QualityStage().run(manifest, cfg, [r.id for r in recs], engine=MagicMock())
        assert mock_t1.return_value.score_quality.await_count == 1

    assert res.records_processed == 1
    assert res.records_excluded == 3
    for blocked in ("scientific_articles", "patents", "laws_and_regulations"):
        r = manifest.get_record(by_cat[blocked])
        assert r.status == "excluded_low_quality"
        assert r.exclusion_reason == "defect_non_design_content"
    assert manifest.get_record(by_cat["financial_reports"]).status == "quality_scored"
    manifest.close()


@pytest.mark.asyncio
async def test_s02_dedup_priority_eval_firewall_and_group_clustering(tmp_path: Path) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from data_forge.stages.s02_dedup import DedupStage

    cfg = _make_config(tmp_path)
    cfg.resolved_paths["heldout"] = tmp_path / "heldout"
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    # 1. External eval: one loose PNG + one parquet image + ignored mask_img column
    eval_loose_dir = tmp_path / "heldout" / "external_eval" / "ui_vision"
    eval_loose_dir.mkdir(parents=True, exist_ok=True)
    eval_png = eval_loose_dir / "eval_screen.png"
    Image.new("RGB", (512, 512), (240, 20, 20)).save(eval_png)

    import io
    buf_src = io.BytesIO()
    Image.new("RGB", (512, 512), (20, 220, 40)).save(buf_src, format="PNG")
    buf_mask = io.BytesIO()
    Image.new("RGB", (512, 512), (255, 255, 255)).save(buf_mask, format="PNG")
    eval_pq_dir = tmp_path / "heldout" / "external_eval" / "screenspot"
    eval_pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"image": [buf_src.getvalue()], "mask_img": [buf_mask.getvalue()]}),
        eval_pq_dir / "eval.parquet",
    )

    # 2. Training candidates:
    #    - low_res_dup (200x200) appears BEFORE high_res_canonical (1000x1000) with identical bytes -> high_res must win!
    #    - eval_hit matches eval_png -> blocked by external_eval firewall
    #    - unique_clean -> kept & assigned source_group_id
    raw_dir = tmp_path / "raw" / "crello"
    raw_dir.mkdir(parents=True, exist_ok=True)
    small_p = raw_dir / "small.png"
    Image.new("RGB", (200, 200), (20, 40, 240)).save(small_p)
    big_p = raw_dir / "big.png"
    Image.new("RGB", (1000, 1000), (20, 40, 240)).save(big_p)
    eval_match_p = raw_dir / "eval_match.png"
    Image.new("RGB", (600, 600), (240, 20, 20)).save(eval_match_p)
    unique_p = raw_dir / "unique.png"
    Image.new("RGB", (600, 600), (20, 180, 200)).save(unique_p)

    from data_forge.utils.hashing import sha256_file
    r_small = manifest.create_record(
        "crello", source_file="small.png", image_path=str(small_p.relative_to(tmp_path)),
        content_hash_sha256="samehash" + "0" * 56, image_width=200, image_height=200, file_size_bytes=100,
    )
    r_big = manifest.create_record(
        "crello", source_file="big.png", image_path=str(big_p.relative_to(tmp_path)),
        content_hash_sha256="samehash" + "0" * 56, image_width=1000, image_height=1000, file_size_bytes=5000,
    )
    r_eval = manifest.create_record(
        "crello", source_file="eval_match.png", image_path=str(eval_match_p.relative_to(tmp_path)),
        content_hash_sha256=sha256_file(eval_match_p), image_width=600, image_height=600, file_size_bytes=3000,
    )
    r_uniq = manifest.create_record(
        "crello", source_file="unique.png", image_path=str(unique_p.relative_to(tmp_path)),
        content_hash_sha256=sha256_file(unique_p), image_width=600, image_height=600, file_size_bytes=3200,
    )

    class _ColorClipModel:
        device = "cpu"
        dtype = torch.float32
        def get_image_features(self, **kwargs):
            pv = kwargs["pixel_values"]
            # Map RGB means cleanly to distinct unit vectors
            feats = pv.mean(dim=(2, 3))
            return feats

    class _ColorClipProc:
        def __call__(self, images, return_tensors="pt", padding=True):
            arrs = [torch.from_numpy(np.array(im.resize((32, 32)), dtype=np.float32) / 255.0).permute(2, 0, 1) for im in images]
            return {"pixel_values": torch.stack(arrs)}

    eng = MagicMock()
    eng.clip_model = _ColorClipModel()
    eng.clip_processor = _ColorClipProc()

    res = await DedupStage().run(manifest, cfg, [r_small.id, r_big.id, r_eval.id, r_uniq.id], engine=eng)
    assert manifest.get_record(r_big.id).status == "deduped"
    assert manifest.get_record(r_small.id).status == "excluded_duplicate"
    assert manifest.get_record(r_small.id).duplicate_of == r_big.id
    assert manifest.get_record(r_eval.id).status == "excluded_duplicate"
    assert manifest.get_record(r_eval.id).exclusion_reason == "external_eval_overlap"
    uniq_after = manifest.get_record(r_uniq.id)
    assert uniq_after.status == "deduped"
    assert uniq_after.source_group_id is not None and uniq_after.source_group_id.startswith("crello_")
    assert res.metadata["external_eval_overlaps"] >= 1
    manifest.close()


@pytest.mark.asyncio
async def test_s01_5_uicrit_skips_when_disabled_in_registry(tmp_path: Path) -> None:
    from data_forge.stages.s01_5_uicrit_join import UICritJoinStage

    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    res = await UICritJoinStage().run(manifest, cfg, [], engine=None)
    assert res.records_processed == 0
    assert res.records_failed == 0
    manifest.close()


def test_fast_clip_prefetch_matches_reference_processor(tmp_path: Path) -> None:
    """Fast uint8 Torchvision worker + normalize must match CLIPImageProcessor numerics & keep mock fallback."""
    import numpy as np
    import torch
    import torchvision.transforms.v2.functional as tvF
    from data_forge.data.dedup import DedupEngine

    # 1. Mock objects and custom processors must safely fall back
    assert DedupEngine._extract_fast_clip_ip(MagicMock()) is None

    # 2. Fake CLIPImageProcessor matching HuggingFace Torchvision API
    class _FastIP:
        size = {"shortest_edge": 64}
        crop_size = {"height": 64, "width": 64}
        resample = 3  # BICUBIC
        rescale_factor = 1.0 / 255.0
        image_mean = (0.48145466, 0.4578275, 0.40821073)
        image_std = (0.26862954, 0.26130258, 0.27577711)
        do_rescale = True
        do_normalize = True
        do_center_crop = True

        def resize(self, image, size, resample=None):
            _, h, w = image.shape
            se = size["shortest_edge"]
            nw, nh = (se, int(se * h / w)) if w <= h else (int(se * w / h), se)
            return tvF.resize(image, [nh, nw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)

        def center_crop(self, image, size):
            _, h, w = image.shape
            ch, cw = size["height"], size["width"]
            return tvF.crop(image, (h - ch) // 2, (w - cw) // 2, ch, cw)

        def __call__(self, images, return_tensors="pt", padding=True):
            mean_t = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1)
            std_t = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1)
            out = []
            for im in images:
                t = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)
                t = self.center_crop(self.resize(t, self.size, self.resample), self.crop_size)
                out.append((t.float() * self.rescale_factor - mean_t) / std_t)
            return {"pixel_values": torch.stack(out)}

    class _WrapperProc:
        image_processor = _FastIP()

    class _EchoProjClip:
        device = "cpu"
        dtype = torch.float32

        def get_image_features(self, **kwargs):
            pv = kwargs["pixel_values"]
            # Flatten spatially downsampled 4x4 grid so geometric alignment differences show up loudly
            pooled = torch.nn.functional.adaptive_avg_pool2d(pv, (4, 4)).flatten(1)
            return pooled

    # Non-square RGBA transparent image + opaque wide image + corrupt file
    rgba_p = tmp_path / "alpha_tall.png"
    rgba = Image.new("RGBA", (80, 140), (0, 0, 0, 0))
    for y in range(20, 120):
        for x in range(10, 70):
            rgba.putpixel((x, y), (30, 160, 220, 255))
    rgba.save(rgba_p)

    wide_p = tmp_path / "wide.png"
    wide = Image.new("RGB", (190, 90), (200, 80, 40))
    wide.save(wide_p)

    bad_p = tmp_path / "corrupt.png"
    bad_p.write_bytes(b"not-a-png")

    proc = _WrapperProc()
    model = _EchoProjClip()
    assert DedupEngine._extract_fast_clip_ip(proc) is proc.image_processor

    fast_emb, valid_idx, failed_idx = DedupEngine.generate_embeddings(
        [rgba_p, bad_p, wide_p], model, proc, batch_size=2, device="cpu"
    )
    assert valid_idx == [0, 2]
    assert failed_idx == [1]

    # Reference sequential execution on composited RGB images
    ref_imgs = [DedupEngine._load_rgb_image(rgba_p), DedupEngine._load_rgb_image(wide_p)]
    ref_pv = proc.image_processor(images=ref_imgs)["pixel_values"]
    ref_feats = model.get_image_features(pixel_values=ref_pv)
    ref_feats = (ref_feats / ref_feats.norm(p=2, dim=-1, keepdim=True)).numpy()
    np.testing.assert_allclose(fast_emb, ref_feats, atol=1e-6)


def test_black_loading_screen_with_status_bar_flagged_blank(tmp_path: Path) -> None:
    """Solid dark mobile loading screen with top-left/top-right status icons must trigger blank check."""
    from data_forge.stages.s03_quality import _has_excessive_uniform_border

    p = tmp_path / "mobile_loading.png"
    im = Image.new("RGB", (540, 1200), (14, 14, 14))
    # Tiny clock on top-left and battery on top-right spanning top bar
    for x in range(18, 42):
        for y in range(10, 22):
            im.putpixel((x, y), (220, 220, 220))
    for x in range(495, 522):
        for y in range(10, 22):
            im.putpixel((x, y), (220, 220, 220))
    im.save(p)
    is_void, bg_frac, bbox_area = _has_excessive_uniform_border(p)
    assert bg_frac >= 0.985
    assert bbox_area == 0.0
    assert is_void is False


@pytest.mark.asyncio
async def test_s03_quality_skips_vlm_on_uniform_void_and_streams_flushes(tmp_path: Path) -> None:
    """Streaming Stage 3 must pre-reject boxed uniform-void non-crello images without VLM and flush continuously."""
    cfg = _make_config(tmp_path)
    cfg.stages["s03_quality"].params["batch_size"] = 2
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    void_p = tmp_path / "raw" / "void_web.png"
    void_p.parent.mkdir(parents=True, exist_ok=True)
    im_v = Image.new("RGB", (640, 640), (60, 60, 60))
    ImageDraw.Draw(im_v).rectangle([160, 40, 480, 180], fill=(240, 240, 240))
    im_v.save(void_p)

    good_paths = []
    for idx in range(3):
        gp = tmp_path / "raw" / f"good_web_{idx}.png"
        im_g = Image.new("RGB", (640, 640), (255, 255, 255))
        draw_g = ImageDraw.Draw(im_g)
        draw_g.rectangle([30, 20, 610, 100], fill=(30, 60, 120))
        draw_g.rectangle([60, 160, 580, 580], fill=(220, 230, 245))
        im_g.save(gp)
        good_paths.append(gp)

    rows = [
        {
            "source_file": void_p.name,
            "image_path": str(void_p.relative_to(tmp_path)),
            "content_hash_sha256": "v" * 64,
            "image_width": 640,
            "image_height": 640,
        },
        *[
            {
                "source_file": gp.name,
                "image_path": str(gp.relative_to(tmp_path)),
                "content_hash_sha256": f"{i}" * 64,
                "image_width": 640,
                "image_height": 640,
            }
            for i, gp in enumerate(good_paths)
        ],
    ]
    manifest.bulk_create_records(rows, source_dataset="seeclick_web", license_verified=True)
    recs = manifest.query_by_dataset("seeclick_web")
    for r in recs:
        manifest.update_record(r.id, "test", new_status="deduped")
    by_file = {r.source_file: r.id for r in recs}

    good_q = QualityOutput(aesthetic_score=0.84, issues=[], rationale="Clean", is_complete_ui=True)
    with patch("data_forge.stages.s03_quality.Tier1Engine") as mock_t1:
        mock_t1.return_value.score_quality = AsyncMock(return_value=good_q)
        res = await QualityStage().run(manifest, cfg, [r.id for r in recs], engine=MagicMock())
        assert mock_t1.return_value.score_quality.await_count == 3

    assert res.records_processed == 3
    assert res.records_excluded == 1
    assert manifest.get_record(by_file["void_web.png"]).status == "excluded_low_quality"
    assert manifest.get_record(by_file["void_web.png"]).exclusion_reason == "defect_empty_content"
    for idx in range(3):
        assert manifest.get_record(by_file[f"good_web_{idx}.png"]).status == "quality_scored"
    manifest.close()


@pytest.mark.asyncio
async def test_s03_domain_calibrated_floors_negated_issues_and_s04_blur_hint(tmp_path: Path) -> None:
    """Domain-calibrated quality gates preserve clean docs/scarce pillars, ignore negated issues, and inform s04 on privacy blurs."""
    from data_forge.config import StageConfig
    from data_forge.inference.structured_output import SafetyOutput
    from data_forge.stages.s04_safety import SafetyStage

    cfg = _make_config(tmp_path)
    cfg.stages["s03_quality"] = StageConfig(
        enabled=True,
        params={
            "aesthetic_score_threshold": 0.70,
            "purge_legacy_era": True,
            "require_complete_ui": True,
            "batch_size": 16,
        },
    )
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    created_paths: dict[str, Path] = {}
    for ds, name in (("doclaynet", "fin_table.png"), ("omniact", "desktop.png"), ("crello", "poster.png")):
        p = tmp_path / "raw" / f"{ds}_{name}"
        p.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (640, 640), (250, 250, 250))
        ImageDraw.Draw(im).rectangle([40, 40, 600, 600], fill=(35, 55, 95))
        im.save(p)
        manifest.bulk_create_records(
            [{
                "source_file": name,
                "image_path": str(p.relative_to(tmp_path)),
                "content_hash_sha256": f"{ds[:2]}" + "1" * 62,
                "image_width": 640,
                "image_height": 640,
                "source_caption": "financial_reports" if ds == "doclaynet" else None,
            }],
            source_dataset=ds,
            license_verified=True,
        )
        created_paths[ds] = p

    for ds in ("doclaynet", "omniact", "crello"):
        recs = manifest.query_by_dataset(ds)
        for r in recs:
            manifest.update_record(r.id, "test", new_status="deduped")

    mock_by_name = {
        "doclaynet_fin_table.png": QualityOutput(
            aesthetic_score=0.62,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="legacy",
            issues=["not_a_ui", "readme_cover"],
            confidence=0.95,
        ),
        "omniact_desktop.png": QualityOutput(
            aesthetic_score=0.64,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="modern",
            issues=["lazy_loading"],
            confidence=0.95,
        ),
        "crello_poster.png": QualityOutput(
            aesthetic_score=0.82,
            resolution_adequate=True,
            is_complete_ui=True,
            design_era="modern",
            issues=["no_error", "not_a_ui"],
            confidence=0.95,
        ),
    }

    seen_sources: list[str | None] = []

    async def _score(image_path: Path, source_dataset: str | None = None):
        seen_sources.append(source_dataset)
        return mock_by_name[image_path.name]

    all_ids = [r.id for r in manifest.query_by_status("deduped")]
    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", side_effect=_score):
        res = await QualityStage().run(manifest, cfg, all_ids, engine=MagicMock())

    assert res.records_processed == 3
    assert res.records_excluded == 0
    assert set(seen_sources) == {"doclaynet", "omniact", "crello"}

    # Verify Stage 4 receives had_privacy_blur=True when Stage 3.5 flagged a blurred face
    crello_rec = manifest.query_by_dataset("crello")[0]
    manifest.update_record(
        crello_rec.id, "pii_scrub",
        new_status="pii_scrubbed",
        scrubbed_image_path=str(created_paths["crello"].relative_to(tmp_path)),
        pii_detections=["face_detected_at_100_120"],
    )
    blur_flags: list[bool] = []

    async def _safety(image_path: Path, had_privacy_blur: bool = False):
        blur_flags.append(had_privacy_blur)
        return SafetyOutput(tier="safe", confidence=0.98, rationale="Privacy blur benign portrait", flags=[])

    with patch("data_forge.stages.s04_safety.Tier1Engine.classify_safety", side_effect=_safety):
        s4_res = await SafetyStage().run(manifest, cfg, [crello_rec.id], engine=MagicMock())

    assert s4_res.records_processed == 1
    assert blur_flags == [True]
    manifest.close()


@pytest.mark.asyncio
async def test_s03_quality_pre_gates_blank_and_blur_without_vlm_and_matches_sharpness(tmp_path: Path) -> None:
    """Stage 3 linear sharpness matches p95 reference, while blank and extreme-blur images reject pre-VLM."""
    import numpy as np
    from PIL import ImageFilter
    from data_forge.stages.s03_quality import _inspect_image_metrics

    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")

    p_blank = tmp_path / "raw" / "pre_blank.png"
    p_blank.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 640), (252, 252, 252)).save(p_blank)

    # Checkerboard blurred heavily so edges disappear everywhere
    arr = np.zeros((640, 640, 3), dtype=np.uint8)
    arr[::16, :] = 220
    arr[:, ::16] = 220
    im_sharp = Image.fromarray(arr)
    p_sharp = tmp_path / "raw" / "sharp_grid.png"
    im_sharp.save(p_sharp)

    p_blur = tmp_path / "raw" / "extreme_blur.png"
    im_sharp.filter(ImageFilter.GaussianBlur(radius=12)).save(p_blur)

    p_minimal = tmp_path / "raw" / "crisp_minimal.png"
    im_min = Image.new("RGB", (640, 640), (250, 250, 252))
    ImageDraw.Draw(im_min).rectangle([180, 200, 460, 360], fill=(24, 56, 128))
    im_min.save(p_minimal)

    # Verify linear-time partition sharpness matches exact np.percentile p95 on <=768px image
    _, _, _, sharp_val = _inspect_image_metrics(p_sharp)
    y = np.asarray(im_sharp.convert("L"), dtype=np.float32)
    lap = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4.0 * y[1:-1, 1:-1]
    ref_sharp = round(min(1.0, max(0.0, float(np.percentile(np.abs(lap), 95)) / 80.0)), 4)
    assert abs(sharp_val - ref_sharp) <= 0.005

    rows = [
        ("seeclick_web", p_blank, "1" * 64),
        ("seeclick_web", p_blur, "2" * 64),
        ("figma_slides", p_minimal, "3" * 64),
        ("seeclick_web", p_sharp, "4" * 64),
    ]
    for ds, path, h in rows:
        manifest.bulk_create_records(
            [{
                "source_file": path.name,
                "image_path": str(path.relative_to(tmp_path)),
                "content_hash_sha256": h,
                "image_width": 640,
                "image_height": 640,
            }],
            source_dataset=ds,
            license_verified=True,
        )
    all_recs = manifest.query_by_status("fetched")
    for r in all_recs:
        manifest.update_record(r.id, "dedup", new_status="deduped")
    by_name = {r.source_file: r.id for r in all_recs}

    vlm_calls: list[str] = []

    async def _score(image_path: Path, source_dataset: str | None = None):
        vlm_calls.append(image_path.name)
        return QualityOutput(aesthetic_score=0.84, issues=[], rationale="Clean", is_complete_ui=True)

    with patch("data_forge.stages.s03_quality.Tier1Engine.score_quality", side_effect=_score):
        res = await QualityStage().run(manifest, cfg, [r.id for r in all_recs], engine=MagicMock())

    assert res.records_processed == 2
    assert res.records_excluded == 2
    assert set(vlm_calls) == {"crisp_minimal.png", "sharp_grid.png"}
    assert manifest.get_record(by_name["pre_blank.png"]).exclusion_reason == "defect_empty_content"
    assert manifest.get_record(by_name["extreme_blur.png"]).exclusion_reason == "resolution_inadequate"
    assert manifest.get_record(by_name["crisp_minimal.png"]).status == "quality_scored"
    assert manifest.get_record(by_name["sharp_grid.png"]).status == "quality_scored"
    manifest.close()


def test_blur_faces_multiscale_tiles_wide_screen_and_iou_dedups(monkeypatch) -> None:
    """Wide/tall screenshots must trigger tiled detection so small UI avatars blur cleanly without duplicate hits."""
    import sys
    from dataclasses import dataclass
    from types import SimpleNamespace
    from data_forge.utils.pii_faces import blur_faces

    monkeypatch.setitem(
        sys.modules,
        "mediapipe",
        SimpleNamespace(Image=lambda image_format, data: data, ImageFormat=SimpleNamespace(SRGB=1)),
    )

    @dataclass
    class _BBox:
        origin_x: int
        origin_y: int
        width: int
        height: int

    @dataclass
    class _Det:
        bounding_box: _BBox

    class _TileAwareDetector:
        def detect(self, arr):
            h, w = arr.shape[:2]
            # On global 1024x576 aspect scan (w > h), simulate BlazeFace missing small face;
            # only square tile scans catch the painted right-panel face in world coords.
            if w > h:
                return SimpleNamespace(detections=[])
            # Detect red-dominant painted face region inside the cropped tile
            mask = (arr[:, :, 0] > 150) & (arr[:, :, 2] < 100)
            ys, xs = mask.nonzero()
            if len(xs) == 0:
                return SimpleNamespace(detections=[])
            return SimpleNamespace(
                detections=[
                    _Det(_BBox(int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))),
                    _Det(_BBox(int(xs.min()) + 4, int(ys.min()) + 4, int(xs.max() - xs.min()), int(ys.max() - ys.min()))),
                ]
            )

    src = Image.new("RGB", (1920, 1080), (240, 244, 248))
    draw = ImageDraw.Draw(src)
    draw.rectangle([1380, 220, 1500, 340], fill=(180, 90, 70))

    out_im, modified, dets = blur_faces(src, _TileAwareDetector(), blur_kernel_size=99)
    assert modified is True
    assert out_im is not src
    assert len(dets) == 1


@pytest.mark.asyncio
async def test_s03_to_s03_5_to_s04_cache_reuse_clean_and_blurred(tmp_path: Path) -> None:
    """Stage 3 -> 3.5 -> 4 must reuse _GLOBAL_IMAGE_CACHE payloads for both clean links and blurred faces."""
    from types import SimpleNamespace
    from data_forge.inference.client import ImagePayloadCache, get_global_image_cache
    from data_forge.inference.structured_output import SafetyOutput
    from data_forge.stages.s03_5_pii_scrub import PIIScrubStage
    from data_forge.stages.s04_safety import SafetyStage

    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    cache = get_global_image_cache()
    cache.clear()

    raw_dir = tmp_path / "raw" / "seeclick_web"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ("clean_ui.png", "face_ui.png"):
        im = Image.new("RGB", (640, 640), (250, 250, 250))
        ImageDraw.Draw(im).rectangle([40, 40, 600, 600], fill=(30, 70, 140))
        im.save(raw_dir / name)

    manifest.bulk_create_records(
        [
            {"source_file": "clean_ui.png", "image_path": r"raw\seeclick_web\clean_ui.png", "content_hash_sha256": "a" * 64, "image_width": 640, "image_height": 640},
            {"source_file": "face_ui.png", "image_path": "raw/seeclick_web/face_ui.png", "content_hash_sha256": "b" * 64, "image_width": 640, "image_height": 640},
        ],
        source_dataset="seeclick_web",
        license_verified=True,
    )
    recs = manifest.query_by_status("fetched")
    for r in recs:
        manifest.update_record(r.id, "dedup", new_status="deduped")
    ids = [r.id for r in recs]

    with patch(
        "data_forge.stages.s03_quality.Tier1Engine.score_quality",
        new=AsyncMock(return_value=QualityOutput(aesthetic_score=0.85, issues=[], rationale="ok", is_complete_ui=True)),
    ):
        s3_res = await QualityStage().run(manifest, cfg, ids, engine=MagicMock())
    assert s3_res.records_processed == 2

    hit_flag = {"used": False}

    def _blur_one(img, det, bk):
        if not hit_flag["used"]:
            hit_flag["used"] = True
            return img.copy(), True, ["face_detected_at_100_100"]
        return img, False, []

    with (
        patch("data_forge.stages.s03_5_pii_scrub.load_face_detector", return_value=SimpleNamespace(close=lambda: None)),
        patch("data_forge.stages.s03_5_pii_scrub.blur_faces", side_effect=_blur_one),
    ):
        s35_res = await PIIScrubStage().run(manifest, cfg, ids, engine=None)
    assert s35_res.records_processed == 2

    with (
        patch.object(ImagePayloadCache, "_encode_file", side_effect=AssertionError("Stage 4 decoded from disk on cached image!")),
        patch(
            "data_forge.stages.s04_safety.Tier1Engine.classify_safety",
            side_effect=lambda p, had_privacy_blur=False: (
                cache.get_or_encode(p, max_dimension=768),
                SafetyOutput(tier="safe", confidence=0.98, rationale="safe", flags=[]),
            )[1],
        ),
    ):
        s4_res = await SafetyStage().run(manifest, cfg, ids, engine=MagicMock())
    assert s4_res.records_processed == 2
    manifest.close()


@pytest.mark.asyncio
async def test_s04_safety_nan_confidence_fails_closed_and_runner_closes_borderline(tmp_path: Path) -> None:
    """NaN confidence fails closed to borderline, rescue matches benign promo borderline, and closure isolates leftovers."""
    import importlib.util
    import sys
    from data_forge.inference.structured_output import SafetyOutput
    from data_forge.stages.s04_safety import SafetyStage

    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    p = tmp_path / "scrubbed" / "crello" / "c1.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (230, 235, 240)).save(p)

    manifest.bulk_create_records(
        [
            {"source_file": "c1.png", "image_path": "scrubbed/crello/c1.png", "content_hash_sha256": "1" * 64, "image_width": 512, "image_height": 512},
            {"source_file": "c2.png", "image_path": "scrubbed/crello/c1.png", "content_hash_sha256": "2" * 64, "image_width": 512, "image_height": 512},
            {"source_file": "c3.png", "image_path": "scrubbed/crello/c1.png", "content_hash_sha256": "3" * 64, "image_width": 512, "image_height": 512},
        ],
        source_dataset="crello",
        license_verified=True,
    )
    recs = manifest.query_by_dataset("crello")
    r_nan, r_paintball, r_real_border = recs
    manifest.update_record(r_nan.id, "pii", new_status="pii_scrubbed", scrubbed_image_path="scrubbed/crello/c1.png", pii_scrubbed=True)

    nan_out = SafetyOutput.model_construct(tier="safe", confidence=float("nan"), rationale="bad score", flags=[])
    with patch("data_forge.stages.s04_safety.Tier1Engine.classify_safety", new=AsyncMock(return_value=nan_out)):
        res = await SafetyStage().run(manifest, cfg, [r_nan.id], engine=MagicMock())
    assert res.records_processed == 1
    assert manifest.get_record(r_nan.id).safety_tier == "borderline"

    manifest.update_record(
        r_paintball.id,
        "safety",
        new_status="safety_classified",
        safety_tier="borderline",
        safety_output={"tier": "borderline", "confidence": 0.9, "rationale": "Paintball poster", "flags": ["violence"]},
    )
    manifest.update_record(
        r_real_border.id,
        "safety",
        new_status="safety_classified",
        safety_tier="borderline",
        safety_output={"tier": "borderline", "confidence": 0.6, "rationale": "Unclear content", "flags": ["other"]},
    )

    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "data-forge" / "run_ui_s3_to_s12.py"
    rspec = importlib.util.spec_from_file_location("run_ui_s3_to_s12_mod", runner_path)
    mod = importlib.util.module_from_spec(rspec)
    assert rspec and rspec.loader
    sys.modules[rspec.name] = mod
    try:
        rspec.loader.exec_module(mod)
        rescued = mod._rescue_false_borderline_and_docs(manifest)
        assert rescued["false_borderline_requeued"] == 1
        assert manifest.get_record(r_paintball.id).status == "pii_scrubbed"

        closed = mod._finalize_unreviewed_borderline(manifest)
        assert closed == 2
        assert manifest.get_record(r_nan.id).status == "excluded_pending_review"
        assert manifest.get_record(r_nan.id).exclusion_reason == "borderline_unreviewed_no_escalation"
        assert manifest.get_record(r_real_border.id).status == "excluded_pending_review"
    finally:
        sys.modules.pop(rspec.name, None)
    manifest.close()


@pytest.mark.asyncio
async def test_s04_5_escalation_confidence_gate_blur_hint_and_thinking_json(tmp_path: Path) -> None:
    """Stage 4.5 enforces confidence gate on safe verdicts, propagates privacy blur + reasoning mode, and strips <think> blocks."""
    from types import SimpleNamespace
    from data_forge.config import ModelSpec
    from data_forge.inference.client import _clean_json_str, get_global_image_cache
    from data_forge.inference.structured_output import SafetyOutput
    from data_forge.stages.s04_5_escalation import EscalationStage

    raw_cot = '<think>Analyzing blurred area {not_json}.</think>\n{"tier": "safe", "confidence": 0.91, "rationale": "Benign ad", "flags": []}'
    assert _clean_json_str(raw_cot).startswith('{"tier": "safe"')

    cfg = _make_config(tmp_path)
    cfg.models["tier1"] = ModelSpec(model_id="mock-tier1")
    cfg.models["tier2"] = ModelSpec(model_id="mock-tier2")
    cfg.stages["s04_5_escalation"] = {
        "enabled": True,
        "batch_size": 16,
        "confidence_threshold": 0.85,
        "reasoning_mode": True,
        "share_tier1_engine": True,
    }
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    p = tmp_path / "scrubbed" / "crello" / "b1.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (240, 240, 240)).save(p)
    get_global_image_cache().clear()

    manifest.bulk_create_records(
        [
            {"source_file": "b1.png", "image_path": "scrubbed/crello/b1.png", "content_hash_sha256": "a" * 64, "image_width": 512, "image_height": 512},
            {"source_file": "b2.png", "image_path": "scrubbed/crello/b1.png", "content_hash_sha256": "b" * 64, "image_width": 512, "image_height": 512},
            {"source_file": "b3.png", "image_path": "scrubbed/crello/b1.png", "content_hash_sha256": "c" * 64, "image_width": 512, "image_height": 512},
        ],
        source_dataset="crello",
        license_verified=True,
    )
    r_ok, r_low_conf, r_nan = manifest.query_by_dataset("crello")
    manifest.update_record(
        r_ok.id, "safety", new_status="safety_classified", scrubbed_image_path=r"scrubbed\crello\b1.png",
        safety_tier="borderline", pii_detections=["face_detected_at_10_10"], safety_output={"rationale": "blur"},
    )
    manifest.update_record(
        r_low_conf.id, "safety", new_status="safety_classified", scrubbed_image_path="scrubbed/crello/b1.png",
        safety_tier="borderline", safety_output={"rationale": "uncertain"},
    )
    manifest.update_record(
        r_nan.id, "safety", new_status="safety_classified", scrubbed_image_path="scrubbed/crello/b1.png",
        safety_tier="borderline", safety_output={"rationale": "nan"},
    )

    seen_calls: list[dict] = []

    class _FakeHTTP:
        base_url = "http://127.0.0.1:8000/v1"

        async def post(self, path: str, json: dict):
            msg_content = json.get("messages", [{}])[0].get("content", [])
            if any(isinstance(c, dict) and c.get("text") == "ping" for c in msg_content):
                return SimpleNamespace(
                    status_code=200,
                    text="ok",
                    raise_for_status=lambda: None,
                    json=lambda: {"choices": [{"message": {"content": "pong"}}]},
                )
            seen_calls.append(json)
            prompt_txt = msg_content[0]["text"] if msg_content else ""
            if "Privacy note:" in prompt_txt:
                body = raw_cot
            elif "rationale: uncertain" in prompt_txt:
                body = '{"tier": "safe", "confidence": 0.72, "rationale": "Uncertain safe", "flags": []}'
            else:
                body = '{"tier": "safe", "confidence": 0.60, "rationale": "Low conf", "flags": []}'
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda b=body: {"choices": [{"message": {"content": b}}]},
            )

    fake_eng = SimpleNamespace(_current_model="tier1", vllm_client=_FakeHTTP())
    res = await EscalationStage().run(manifest, cfg, [r_ok.id, r_low_conf.id, r_nan.id], engine=fake_eng)
    assert res.records_processed == 1
    assert res.records_excluded == 2
    assert manifest.get_record(r_ok.id).safety_tier == "safe"
    assert manifest.get_record(r_low_conf.id).status == "excluded_pending_review"
    assert manifest.get_record(r_low_conf.id).exclusion_reason == "persistent_borderline"
    assert manifest.get_record(r_nan.id).status == "excluded_pending_review"
    # Verify single-host attachment used running tier1 model_id + enabled thinking CoT + carried privacy blur note
    blur_req = next(c for c in seen_calls if "Privacy note:" in c["messages"][0]["content"][0]["text"])
    assert blur_req["model"] == "mock-tier1"
    assert blur_req["chat_template_kwargs"] == {"enable_thinking": True}
    assert blur_req["max_tokens"] == 512
    manifest.close()


@pytest.mark.asyncio
async def test_s05_5_re_runs_after_new_extraction_and_fails_closed_on_unredactable_secret(tmp_path: Path) -> None:
    """Stage 5.5 must re-scrub records re-extracted after a prior Stage 5.5 run and fail closed when secrets lack valid bbox."""
    from data_forge.inference.structured_output import StructureOutput
    from data_forge.stages.s05_5_pii_text_redact import PIITextRedactStage

    cfg = _make_config(tmp_path)
    manifest = Manifest(tmp_path / "manifests" / "manifest.db")
    img_p = tmp_path / "scrubbed" / "seeclick_web" / "recheck.png"
    img_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 400), (242, 244, 247)).save(img_p)

    manifest.bulk_create_records(
        [
            {"source_file": "r1.png", "image_path": "scrubbed/seeclick_web/recheck.png", "content_hash_sha256": "1" * 64, "image_width": 400, "image_height": 400},
            {"source_file": "r2.png", "image_path": "scrubbed/seeclick_web/recheck.png", "content_hash_sha256": "2" * 64, "image_width": 400, "image_height": 400},
        ],
        source_dataset="seeclick_web",
        license_verified=True,
    )
    r_rerun, r_unred = manifest.query_by_dataset("seeclick_web")
    manifest.update_record(
        r_rerun.id, "recaption", new_status="structured", scrubbed_image_path="scrubbed/seeclick_web/recheck.png",
        caption="Initial clean dashboard", ocr_output={"text_regions": []},
    )
    res1 = await PIITextRedactStage().run(manifest, cfg, [r_rerun.id])
    assert res1.records_processed == 1

    # Simulate rescue + fresh extraction AFTER prior Stage 5.5 timestamp
    manifest._conn.execute(
        "INSERT INTO stage_history (record_id, stage, old_status, new_status, reason, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (r_rerun.id, "recaption", "deduped", "recaptioned", "rescued", "9999-12-31T23:59:59+00:00"),
    )
    manifest._conn.commit()
    manifest.update_record(
        r_rerun.id,
        "test",
        caption="Account contact user@leak.com",
        ocr_output={"text_regions": [{"text": "user@leak.com", "bbox": [0.1, 0.1, 0.4, 0.2], "role": "body"}]},
    )
    res2 = await PIITextRedactStage().run(manifest, cfg, [r_rerun.id])
    assert res2.records_processed == 1
    assert "user@leak.com" not in (manifest.get_record(r_rerun.id).caption or "")
    assert manifest.get_record(r_rerun.id).scrubbed_image_path == "scrubbed/seeclick_web/recheck.png"

    # Unredactable OCR secret (bbox=None) must fail closed, never promote pii_scrubbed=True
    manifest.update_record(
        r_unred.id,
        "recaption",
        new_status="structured",
        scrubbed_image_path="scrubbed/seeclick_web/recheck.png",
        ocr_output={"text_regions": [{"text": "ghp_1234567890abcdefghijklmn", "bbox": None, "role": "body"}]},
    )
    res3 = await PIITextRedactStage().run(manifest, cfg, [r_unred.id])
    assert res3.records_failed == 1
    bad_rec = manifest.get_record(r_unred.id)
    assert bad_rec.status == "excluded_failed"
    assert bad_rec.exclusion_reason == "pii_unredactable_box"
    assert bad_rec.pii_scrubbed is False

    # Validate StructureOutput keeps editorial/presentation layouts structured and keeps root cards
    st = StructureOutput.model_validate({
        "elements": [{"type": "card", "bbox": [0.0, 0.0, 0.98, 0.98], "label": "Slide canvas"}],
        "layout_type": "presentation",
        "hierarchy_depth": 1,
    })
    assert st.layout_type == "split"
    assert len(st.elements) == 1

    # Stage 5.5 must record stage_history on success so plain resumes skip unchanged records
    r_idem = manifest.create_record(source_dataset="seeclick_web", image_path="scrubbed/seeclick_web/recheck.png")
    manifest.update_record(
        r_idem.id,
        "test",
        new_status="structured",
        scrubbed_image_path="scrubbed/seeclick_web/recheck.png",
        caption="Clean product dashboard screenshot",
        ocr_output={"text_regions": []},
    )
    res_fresh = await PIITextRedactStage().run(manifest, cfg, [r_idem.id])
    assert res_fresh.records_processed == 1
    res_skip = await PIITextRedactStage().run(manifest, cfg, [r_idem.id])
    assert res_skip.records_processed == 0

    # RoutingStage must ignore safety_tier='borderline'/'unsafe' and offset shard numbering on resume
    from data_forge.config import StageConfig
    from data_forge.stages.s07_routing import RoutingStage
    r_bord = manifest.create_record(source_dataset="seeclick_web", image_path="scrubbed/seeclick_web/recheck.png")
    manifest.update_record(r_bord.id, "test", new_status="structured", safety_tier="borderline", pii_scrubbed=True)
    cfg.stages["s07_routing"] = StageConfig(params={"ui_first_ratio": 1.0, "records_per_shard": 1})
    route_res = await RoutingStage().run(manifest, cfg, [r_rerun.id, r_bord.id])
    assert route_res.records_processed == 1
    assert manifest.get_record(r_rerun.id).shard_id == "shard_0000"
    assert manifest.get_record(r_bord.id).status == "structured"

    r_inc = manifest.create_record(source_dataset="seeclick_web", image_path="scrubbed/seeclick_web/recheck.png")
    manifest.update_record(r_inc.id, "test", new_status="structured", safety_tier="safe", pii_scrubbed=True)
    route_res2 = await RoutingStage().run(manifest, cfg, [r_inc.id])
    assert route_res2.records_processed == 1
    assert manifest.get_record(r_inc.id).shard_id == "shard_0001"
    manifest.close()

"""Focused checks for the Qwen-Image-2.1 paired export contract."""

from __future__ import annotations

import json
from pathlib import Path

from data_forge.config import DatasetSpec, StageConfig
from data_forge.stages.s12_model_data_export import ModelDataExportStage
from data_forge.utils.hashing import sha256_file
from PIL import Image


def _structure() -> dict:
    return {
        "elements": [{"type": "button", "bbox": [0.1, 0.1, 0.8, 0.2], "label": "Save"}],
        "layout_type": "form",
        "hierarchy_depth": 1,
        "background_style": "solid_light",
    }


def _make_record(manifest, data_root: Path, target: Path, *, condition: Path | None, domain: str = "ui_first"):
    target_rel = str(target.relative_to(data_root))
    condition_rel = str(condition.relative_to(data_root)) if condition else None
    record = manifest.create_record(
        source_dataset="test_ui",
        source_file="screen-01.png",
        image_path=target_rel,
    )
    paths = {"condition_image": condition_rel} if condition_rel else {}
    manifest.update_record(
        record.id,
        "test_setup",
        new_status="training_pool",
        domain=domain,
        scrubbed_image_path=target_rel,
        license_verified=True,
        pii_scrubbed=True,
        safety_tier="safe",
        caption="Polish this form screen into a production UI.",
        structure_output=_structure(),
        encoding_paths=paths,
        license_output={"repo_id": "example/test-ui", "source_revision": "a" * 40},
    )
    return manifest.get_record(record.id)


def _configure_test_source(config) -> None:
    config.stages["s09_heldout"] = StageConfig(
        enabled=True,
        params={"source_disjoint": True},
    )
    config.datasets["test_ui"] = DatasetSpec(
        display_name="Test UI",
        source_type="huggingface",
        repo_id="example/test-ui",
        category="web_ui",
        training_eligible=True,
        synthetic_status="real",
        provenance_url="https://example.test/test-ui",
        quality_tier="silver",
        training_targets=["polish_qwen_image21"],
        license_status="verified",
        revision="a" * 40,
    )


class TestQwenImage21Export:
    def test_exports_distinct_pair_with_hashes_and_provenance(
        self, manifest, config, data_root, sample_image
    ):
        _configure_test_source(config)
        condition = data_root / "processed" / "wireframes" / "condition.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        record = _make_record(manifest, data_root, sample_image, condition=condition)

        summary = ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        entry = json.loads((model_dir / "manifest.jsonl").read_text().strip())
        assert summary["pairs_exported"] == 1
        assert entry["record_id"] == record.id
        assert entry["caption"] == entry["prompt"]
        assert entry["image"] == entry["target_image"]
        assert entry["source_dataset"] == "test_ui"
        assert entry["split"] == "train"
        assert entry["source_revision"] == "a" * 40
        assert entry["source_provenance"]["repo_id"] == "example/test-ui"

        condition_path = model_dir / entry["condition_image"]
        target_path = model_dir / entry["target_image"]
        assert condition_path.is_file()
        assert target_path.is_file()
        assert entry["condition_sha256"] == sha256_file(condition_path)
        assert entry["target_sha256"] == sha256_file(target_path)
        assert entry["content_hashes"] == {
            "condition_image": entry["condition_sha256"],
            "target_image": entry["target_sha256"],
        }

    def test_excludes_general_visual_record_even_if_it_has_structure_and_condition(
        self, manifest, config, data_root, sample_image
    ):
        _configure_test_source(config)
        condition = data_root / "processed" / "wireframes" / "condition.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        record = _make_record(
            manifest, data_root, sample_image, condition=condition, domain="general_design"
        )
        manifest.update_record(record.id, "test_setup", source_dataset="pd12m")
        record = manifest.get_record(record.id)

        ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        assert (model_dir / "manifest.jsonl").read_text() == ""
        exclusion = json.loads((model_dir / "exclusions.jsonl").read_text().strip())
        assert exclusion["record_id"] == record.id
        assert exclusion["reason"] == "not_explicit_ui_source"

    def test_records_renderer_unavailable_explicitly(
        self, manifest, config, data_root, sample_image
    ):
        _configure_test_source(config)
        record = _make_record(manifest, data_root, sample_image, condition=None)

        ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        summary = json.loads((model_dir / "manifest_summary.json").read_text())
        assert summary["pairs_exported"] == 0
        assert summary["condition_renderer"]["available"] is False
        assert summary["exclusions_by_reason"]["condition_renderer_unavailable"] == 1
        assert "exclusions.jsonl" in summary["note"]

    def test_rejects_policy_unapproved_record_before_pairing(
        self, manifest, config, data_root, sample_image
    ):
        _configure_test_source(config)
        condition = data_root / "processed" / "wireframes" / "condition.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        record = _make_record(manifest, data_root, sample_image, condition=condition)
        manifest.update_record(record.id, "test_setup", license_verified=False)
        record = manifest.get_record(record.id)

        ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        summary = json.loads((model_dir / "manifest_summary.json").read_text())
        assert summary["pairs_exported"] == 0
        assert summary["exclusions_by_reason"]["source_license_not_approved"] == 1

    def test_requires_stage9_source_disjoint_split(self, manifest, config, data_root, sample_image):
        _configure_test_source(config)
        config.stages["s09_heldout"] = StageConfig(
            enabled=True,
            params={"source_disjoint": False},
        )
        condition = data_root / "processed" / "wireframes" / "condition.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        record = _make_record(manifest, data_root, sample_image, condition=condition)

        ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        summary = json.loads((model_dir / "manifest_summary.json").read_text())
        assert summary["pairs_exported"] == 0
        assert summary["exclusions_by_reason"]["source_disjoint_split_not_configured"] == 1

    def test_exports_instruction_editing_pair_with_freeform_structure(
        self, manifest, config, data_root, sample_image
    ):
        _configure_test_source(config)
        config.datasets["magicbrush"] = DatasetSpec(
            display_name="MagicBrush",
            source_type="huggingface",
            repo_id="osunlp/MagicBrush",
            category="instruction_image_editing",
            training_eligible=True,
            synthetic=False,
            synthetic_status="real",
            provenance_url="https://example.test/magicbrush",
            quality_tier="gold",
            training_targets=["polish_qwen_image21"],
            license_status="verified",
            revision="a" * 40,
        )
        condition = data_root / "processed" / "source_photos" / "source.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        record = _make_record(
            manifest, data_root, sample_image, condition=condition, domain="ui_first"
        )
        manifest.update_record(
            record.id,
            "test_setup",
            source_dataset="magicbrush",
            structure_output={"layout_type": "freeform", "elements": []},
        )
        record = manifest.get_record(record.id)

        summary = ModelDataExportStage()._export_qwen_image21(
            [record], config, config.resolved_paths["model_data_root"]
        )
        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        exclusions_text = (model_dir / "exclusions.jsonl").read_text() if (model_dir / "exclusions.jsonl").is_file() else ""
        assert summary["pairs_exported"] == 1, f"Export failed. Summary: {summary}, Exclusions: {exclusions_text}"
        entry = json.loads((model_dir / "manifest.jsonl").read_text().strip())
        assert entry["record_id"] == record.id
        assert entry["source_dataset"] == "magicbrush"

    @staticmethod
    async def _run_heldout_and_export(manifest, config, rec_ids):
        from data_forge.stages.s09_heldout import HeldoutStage

        config.stages["s09_heldout"] = StageConfig(
            enabled=True,
            params={"heldout_fraction": 0.25, "source_disjoint": True, "random_seed": 42},
        )
        config.stages["s10_audit"] = StageConfig(enabled=False)
        config.stages["s12_model_data_export"] = StageConfig(
            enabled=True,
            params={"active_targets": ["polish_qwen_image21"]},
        )
        await HeldoutStage().run(manifest, config, rec_ids)
        return await ModelDataExportStage().run(manifest, config, rec_ids)

    def test_s09_stratified_disjoint_and_s12_validation_export_end_to_end(
        self, manifest, config, data_root, sample_image, tmp_path
    ):
        import asyncio

        from krivex_training.polish.prepare_dataset import (
            prepare_qwen_pairs_from_manifest,
        )

        _configure_test_source(config)
        config.datasets["test_ui"].resample_weight = 3
        config.datasets["test_ui_b"] = DatasetSpec(
            display_name="Test UI B",
            source_type="huggingface",
            repo_id="example/test-ui-b",
            category="mobile_ui",
            training_eligible=True,
            synthetic_status="real",
            provenance_url="https://example.test/test-ui-b",
            quality_tier="gold",
            training_targets=["polish_qwen_image21"],
            license_status="verified",
            revision="b" * 40,
        )

        condition = data_root / "processed" / "wireframes" / "condition_val.png"
        condition.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(condition)
        qwen_lat = data_root / "processed" / "latents_qwen" / "sample_qwen.safetensors"
        qwen_lat.parent.mkdir(parents=True, exist_ok=True)
        qwen_lat.write_bytes(b"mock_qwen_safetensors")
        target_rel = str(sample_image.relative_to(data_root).as_posix())
        cond_rel = str(condition.relative_to(data_root).as_posix())
        qlat_rel = str(qwen_lat.relative_to(data_root).as_posix())

        rec_ids = []
        for ds, rev in (("test_ui", "a" * 40), ("test_ui_b", "b" * 40)):
            for grp_idx in range(4):
                rec = manifest.create_record(
                    source_dataset=ds,
                    source_file=f"{ds}_{grp_idx}.png",
                    image_path=target_rel,
                    source_group_id=f"shared_grp_{grp_idx}",
                )
                manifest.update_record(
                    rec.id,
                    "s08_encoding",
                    new_status="encoded",
                    domain="ui_first",
                    scrubbed_image_path=target_rel,
                    license_verified=True,
                    pii_scrubbed=True,
                    safety_tier="safe",
                    caption=f"Production {ds} UI layout screen #{grp_idx}.",
                    structure_output=_structure(),
                    encoding_paths={
                        "z_image_latent": f"processed/latents/{rec.id}.safetensors",
                        "qwen_image_latent": qlat_rel,
                        "control_map": f"processed/control/{rec.id}.json",
                        "condition_image": cond_rel,
                    },
                    license_output={"repo_id": f"example/{ds}", "source_revision": rev},
                )
                rec_ids.append(rec.id)

        res = asyncio.run(self._run_heldout_and_export(manifest, config, rec_ids))
        assert res.records_processed > 0

        heldout_recs = manifest.get_heldout()
        train_recs = manifest.get_training_pool()
        assert len(heldout_recs) >= 2
        assert {r.source_dataset for r in heldout_recs} == {"test_ui", "test_ui_b"}
        assert {r.source_dataset for r in train_recs} == {"test_ui", "test_ui_b"}

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        manifest_rows = [
            json.loads(line)
            for line in (model_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_rows = [row for row in manifest_rows if row["split"] == "validation"]
        train_rows = [row for row in manifest_rows if row["split"] == "train"]
        assert len(val_rows) == len(heldout_recs)
        assert not any(row["record_id"].endswith("_rep1") for row in val_rows)
        assert all((model_dir / row["qwen_image_latent"]).is_file() for row in manifest_rows)
        assert all(row["source_group"].startswith(f"{row['source_dataset']}:") for row in manifest_rows)
        # Train records from test_ui use resample_weight=3
        ui_a_train = [r for r in train_recs if r.source_dataset == "test_ui"]
        assert len([r for r in train_rows if r["source_dataset"] == "test_ui"]) == len(ui_a_train) * 3

        prepared = prepare_qwen_pairs_from_manifest(model_dir / "manifest.jsonl", tmp_path / "qwen_pairs")
        assert (prepared / "train" / "data.parquet").is_file()
        assert (prepared / "validation" / "data.parquet").is_file()
        from krivex_training.polish.qwen_trainer_contract import audit_prepared_dataset

        audit_out = audit_prepared_dataset(prepared)
        assert audit_out["split_counts"]["train"] == len(train_rows)
        assert audit_out["split_counts"]["validation"] == len(val_rows)

    def test_s07_incremental_shard_offset_and_s12_recursive_ocr_regions(
        self, manifest, config, data_root: Path, sample_image: Path
    ) -> None:
        import asyncio

        from data_forge.stages.s07_routing import RoutingStage

        _configure_test_source(config)
        cond = data_root / "processed" / "wireframes" / "cond.png"
        cond.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(240, 240, 240)).save(cond)
        tgt_rel = str(sample_image.relative_to(data_root).as_posix())
        cond_rel = str(cond.relative_to(data_root).as_posix())
        qlat = data_root / "processed" / "latents_qwen" / "q.safetensors"
        qlat.parent.mkdir(parents=True, exist_ok=True)
        qlat.write_bytes(b"q")
        qlat_rel = str(qlat.relative_to(data_root).as_posix())

        # Pre-seed 2 existing shard_0000 records to confirm incremental routing advances to shard_0001
        config.stages["s07_routing"] = StageConfig(enabled=True, params={"records_per_shard": 2})
        for i in range(2):
            existing = manifest.create_record(source_dataset="test_ui", source_file=f"old_{i}.png", image_path=tgt_rel)
            manifest.update_record(existing.id, "s07_routing", new_status="routed", shard_id="shard_0000", domain="ui_first")

        fresh = manifest.create_record(source_dataset="test_ui", source_file="fresh.png", image_path=tgt_rel)
        manifest.update_record(fresh.id, "s06_structure", new_status="structured", safety_tier="safe", pii_scrubbed=True)
        s7_res = asyncio.run(RoutingStage().run(manifest, config, [fresh.id]))
        assert s7_res.records_processed == 1
        assert manifest.get_record(fresh.id).shard_id == "shard_0001"

        # Verify S12 extracts nested children elements + falls back to ocr_output bboxes for freeform records
        config.datasets["crello"] = DatasetSpec(
            display_name="Crello",
            source_type="huggingface",
            repo_id="cyberagent/crello",
            category="graphic_design",
            training_eligible=True,
            synthetic_status="real",
            provenance_url="https://huggingface.co/datasets/cyberagent/crello",
            quality_tier="gold",
            training_targets=["polish_qwen_image21"],
            license_status="verified",
            revision="c" * 40,
        )
        nested_rec = manifest.create_record(source_dataset="test_ui", source_file="nested.png", image_path=tgt_rel, source_group_id="g_nest")
        manifest.update_record(
            nested_rec.id,
            "s09_heldout",
            new_status="training_pool",
            domain="ui_first",
            scrubbed_image_path=tgt_rel,
            license_verified=True,
            pii_scrubbed=True,
            safety_tier="safe",
            caption="Dashboard card with child button",
            structure_output={
                "elements": [
                    {
                        "type": "card",
                        "bbox": [0.1, 0.1, 0.8, 0.8],
                        "children": [{"type": "button", "bbox": [0.2, 0.6, 0.4, 0.7]}],
                    }
                ],
                "layout_type": "dashboard",
                "hierarchy_depth": 2,
                "background_style": "solid_dark",
            },
            encoding_paths={"z_image_latent": "z", "qwen_image_latent": qlat_rel, "control_map": "c", "condition_image": cond_rel},
            license_output={"repo_id": "example/test-ui", "source_revision": "a" * 40},
        )
        ocr_only_rec = manifest.create_record(source_dataset="crello", source_file="poster.png", image_path=tgt_rel, source_group_id="g_crello")
        manifest.update_record(
            ocr_only_rec.id,
            "s09_heldout",
            new_status="training_pool",
            domain="ui_first",
            scrubbed_image_path=tgt_rel,
            license_verified=True,
            pii_scrubbed=True,
            safety_tier="safe",
            caption="Spring promo banner",
            structure_output={"elements": [], "layout_type": "freeform", "hierarchy_depth": 0, "background_style": "image"},
            ocr_output={"text_regions": [{"text": "SPRING SALE", "bbox": [100, 200, 600, 350]}]},
            encoding_paths={"z_image_latent": "z", "qwen_image_latent": qlat_rel, "control_map": "c", "condition_image": cond_rel},
            license_output={"repo_id": "cyberagent/crello", "source_revision": "c" * 40},
        )

        # Holdout one group per dataset so s12 validates source_disjoint train vs heldout separation
        val_rec = manifest.create_record(source_dataset="test_ui", source_file="v.png", image_path=tgt_rel, source_group_id="g_val")
        manifest.update_record(val_rec.id, "s09_heldout", new_status="heldout", domain="ui_first")

        config.stages["s10_audit"] = StageConfig(enabled=False, params={})
        config.stages["s09_heldout"] = StageConfig(enabled=True, params={"source_disjoint": True})
        config.stages["s12_model_data_export"] = StageConfig(
            enabled=True, params={"active_targets": ["polish_qwen_image21"]}
        )
        asyncio.run(ModelDataExportStage().run(manifest, config, [nested_rec.id, ocr_only_rec.id]))
        rows = {
            row["record_id"]: row
            for line in (config.resolved_paths["model_data_root"] / "polish_qwen_image21" / "manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        assert len(rows[nested_rec.id]["expected_regions"]) == 2
        assert rows[ocr_only_rec.id]["expected_regions"][0]["type"] == "text"
        assert rows[ocr_only_rec.id]["expected_regions"][0]["bbox"] == [0.1, 0.2, 0.5, 0.15]

    def test_s09_idempotency_preserves_updated_at_and_s12_dedupes_base_validation(
        self, manifest, config, data_root, sample_image, monkeypatch
    ):
        import asyncio

        from data_forge.stages.s09_heldout import HeldoutStage

        _configure_test_source(config)
        config.datasets["test_ui"].resample_weight = 4
        cond = data_root / "processed" / "wireframes" / "idem_cond.png"
        cond.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), color=(230, 230, 230)).save(cond)
        cond_rel = str(cond.relative_to(data_root))

        recs = []
        for idx in range(4):
            r = _make_record(manifest, data_root, sample_image, condition=cond)
            manifest.update_record(
                r.id,
                "s08",
                new_status="encoded",
                source_group_id=f"grp_{idx}",
                encoding_paths={
                    "z_image_latent": "z",
                    "control_map": "c",
                    "condition_image": cond_rel,
                },
            )
            recs.append(manifest.get_record(r.id))
        rec_ids = [r.id for r in recs]

        config.stages["s09_heldout"] = StageConfig(
            enabled=True, params={"heldout_fraction": 0.25, "source_disjoint": True, "random_seed": 7}
        )
        config.stages["s10_audit"] = StageConfig(enabled=False, params={})
        config.stages["s12_model_data_export"] = StageConfig(
            enabled=True, params={"active_targets": ["polish_qwen_image21", "eval_external"]}
        )
        res1 = asyncio.run(HeldoutStage().run(manifest, config, rec_ids))
        assert res1.records_processed == 4
        stamps_before = {r.id: r.updated_at for r in manifest.get_records_by_ids(rec_ids)}

        res2 = asyncio.run(HeldoutStage().run(manifest, config, rec_ids))
        assert res2.records_processed == 4
        stamps_after = {r.id: r.updated_at for r in manifest.get_records_by_ids(rec_ids)}
        assert stamps_after == stamps_before

        # Verify base records are validated once across resample_weight=4 clones
        calls = {"n": 0}
        orig_excl = ModelDataExportStage._qwen_pair_exclusion_reason

        @staticmethod
        def _counting_excl(rec, cfg, **kwargs):
            calls["n"] += 1
            return orig_excl(rec, cfg, **kwargs)

        monkeypatch.setattr(ModelDataExportStage, "_qwen_pair_exclusion_reason", _counting_excl)
        asyncio.run(ModelDataExportStage().run(manifest, config, rec_ids))
        assert calls["n"] == 4  # 3 train + 1 heldout unique base records, not 3*4 + 1 = 13



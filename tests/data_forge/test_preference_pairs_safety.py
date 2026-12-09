"""Tests for s01_6_preference_pairs.py, specifically the safety-
classification bug fix.

Regression coverage: an earlier revision of this stage ran with
engine=None and never classified preference-pair images for NSFW/harmful
content at all, despite these being T2I-model outputs the rest of the
pipeline never screens. These tests confirm: (1) the stage refuses to run
without an engine rather than silently skipping safety checks, (2) a pair
with either image classified "unsafe" is dropped and never marked
dedup_status: "unique" (so s08_5_dpo_encoding's skip-if-not-unique guard
also protects it), (3) "borderline" pairs are kept but flagged, (4) safe
pairs pass through cleanly, and (5) cross-source exact-duplicate pairs are
still caught alongside the new safety logic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from data_forge.config import DatasetSpec, PipelineConfig
from data_forge.stages.s01_6_preference_pairs import PreferencePairsStage


@dataclass
class _FakeSafety:
    tier: str
    confidence: float = 0.95


def _write_pair(pref_root: Path, source: str, pair_id: str, color_a=(10, 20, 30), color_b=(200, 210, 220)) -> None:
    out_dir = pref_root / source
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color_a).save(out_dir / f"{pair_id}_a.png")
    Image.new("RGB", (64, 64), color=color_b).save(out_dir / f"{pair_id}_b.png")
    (out_dir / f"{pair_id}.json").write_text(json.dumps({
        "pair_id": pair_id,
        "prompt": "a test prompt",
        "image_a": f"{pair_id}_a.png",
        "image_b": f"{pair_id}_b.png",
        "preferred": "a",
        "origin": source,
        "label_source": "human",
    }), encoding="utf-8")


def _configure_preference_source(config: PipelineConfig, key: str) -> None:
    config.datasets[key] = DatasetSpec(
        display_name=key,
        source_type="huggingface",
        category="dpo_preference_general",
        expected_record_count=100,
        fetch_config={"download_mode": "preference_pair"},
    )
    config.stages = {"s01_6_preference_pairs": {}}


@pytest.fixture(autouse=True)
def _stub_face_blur():
    """No mediapipe in the test environment — stub face detection out
    entirely (returns the image unmodified, no faces found), same
    behavior as a real run with mediapipe unavailable."""
    with patch("data_forge.stages.s01_6_preference_pairs.load_face_detector", return_value=None):
        with patch(
            "data_forge.stages.s01_6_preference_pairs.blur_faces",
            side_effect=lambda img, detector, kernel: (img, False, []),
        ):
            yield


class TestPreferencePairsSafetyGate:
    async def test_refuses_to_run_without_engine(self, config, manifest):
        """The core regression guard: no engine means no safety
        classification, which must mean no processing at all — not a
        silent skip that lets unscreened images through."""
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _write_pair(pref_root, "pickapic_v2", "p0000001")

        stage = PreferencePairsStage()
        with pytest.raises(RuntimeError, match="active Tier-1 engine"):
            await stage.run(manifest, config, [], engine=None)

        meta_path = pref_root / "pickapic_v2" / "p0000001.json"
        meta = json.loads(meta_path.read_text())
        assert "dedup_status" not in meta, "must not be marked processed without a safety pass"

    async def test_unsafe_pair_is_dropped(self, config, manifest):
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _write_pair(pref_root, "pickapic_v2", "p0000002")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("unsafe"), _FakeSafety("safe")]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 0
        assert result.metadata["dropped_unsafe"] == 1
        meta = json.loads((pref_root / "pickapic_v2" / "p0000002.json").read_text())
        assert "dedup_status" not in meta

    async def test_borderline_pair_is_kept_and_flagged(self, config, manifest):
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _write_pair(pref_root, "pickapic_v2", "p0000003")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("borderline"), _FakeSafety("safe")]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 1
        assert result.metadata["flagged_borderline"] == 1
        meta = json.loads((pref_root / "pickapic_v2" / "p0000003.json").read_text())
        assert meta["dedup_status"] == "unique"
        assert meta["safety_tier"] == "borderline"

    async def test_safe_pair_kept_low_confidence_flagged_borderline(self, config, manifest):
        """Confidence below threshold is treated the same as an explicit
        "borderline" tier — a low-confidence "safe" call shouldn't be
        trusted any more than an explicit borderline classification."""
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _write_pair(pref_root, "pickapic_v2", "p0000004")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("safe", confidence=0.5), _FakeSafety("safe", confidence=0.99)]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 1
        meta = json.loads((pref_root / "pickapic_v2" / "p0000004.json").read_text())
        assert meta["safety_tier"] == "borderline"

    async def test_clean_safe_pair_passes_through(self, config, manifest):
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _write_pair(pref_root, "pickapic_v2", "p0000005")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("safe"), _FakeSafety("safe")]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 1
        meta = json.loads((pref_root / "pickapic_v2" / "p0000005.json").read_text())
        assert meta["dedup_status"] == "unique"
        assert meta["safety_tier"] == "safe"

    async def test_cross_source_duplicate_still_caught_alongside_safety(self, config, manifest):
        """The pre-existing dedup behavior must survive the safety-check
        addition unchanged — same pixel content in two different sources
        (pickapic_v2, hpdv2) should only be kept once."""
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        config.datasets["hpdv2"] = DatasetSpec(
            display_name="hpdv2", source_type="huggingface",
            category="dpo_preference_general", expected_record_count=100,
            fetch_config={"download_mode": "preference_pair"},
        )
        _write_pair(pref_root, "pickapic_v2", "p0000006", color_a=(1, 2, 3), color_b=(4, 5, 6))
        _write_pair(pref_root, "hpdv2", "h0000006", color_a=(1, 2, 3), color_b=(4, 5, 6))

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("safe"), _FakeSafety("safe")]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 1
        assert result.metadata["dropped_duplicate"] == 1

    async def test_eval_only_source_is_skipped_even_if_misplaced(self, config, manifest):
        """Belt-and-suspenders guard: an eval_only-flagged source
        physically present under preference_pairs/ (shouldn't happen —
        see fetcher.py) must still never be processed as training data."""
        pref_root = config.resolved_paths["preference_pairs"]
        config.datasets["taste"] = DatasetSpec(
            display_name="taste", source_type="huggingface",
            category="eval_design_multiaxis", expected_record_count=100,
            eval_only=True,
            fetch_config={"download_mode": "preference_pair"},  # misconfigured on purpose
        )
        config.stages = {"s01_6_preference_pairs": {}}
        _write_pair(pref_root, "taste", "t0000001")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(return_value=[_FakeSafety("safe"), _FakeSafety("safe")])
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        assert result.records_processed == 0
        meta = json.loads((pref_root / "taste" / "t0000001.json").read_text())
        assert "dedup_status" not in meta

    async def test_symmetric_inverted_pairs_and_degenerate_self_pairs(self, config, manifest):
        """Verify:
        1. Degenerate self-pairs (image_a == image_b) are dropped with zero preference gradient.
        2. Inverted pairs (A, B) vs (B, A) are detected across datasets and deduplicated symmetrically.
        """
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        config.datasets["hpdv2"] = DatasetSpec(
            display_name="hpdv2", source_type="huggingface",
            category="dpo_preference_general", expected_record_count=100,
            fetch_config={"download_mode": "preference_pair"},
        )

        # 1. Base pair in pickapic: (red, blue)
        _write_pair(pref_root, "pickapic_v2", "pair_base", color_a=(255, 0, 0), color_b=(0, 0, 255))
        # 2. Inverted pair in hpdv2: (blue, red) -> should be caught as duplicate!
        _write_pair(pref_root, "hpdv2", "pair_inverted", color_a=(0, 0, 255), color_b=(255, 0, 0))
        # 3. Degenerate self-pair in pickapic: (green, green) -> should be dropped!
        _write_pair(pref_root, "pickapic_v2", "pair_degenerate", color_a=(0, 255, 0), color_b=(0, 255, 0))

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("safe"), _FakeSafety("safe")]
            )
            stage = PreferencePairsStage()
            result = await stage.run(manifest, config, [], engine=object())

        # Only pair_base survives (1 processed)
        assert result.records_processed == 1
        # pair_inverted and pair_degenerate are both counted in dropped_duplicate (2 dropped)
        assert result.metadata["dropped_duplicate"] == 2

    async def test_s01_6_dedups_vlm_by_sha_and_resumes_cleanly(self, config, manifest):
        """Duplicate images across pairs reuse cached VLM safety calls and resume with 0 VLM retries."""
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "hpdv2")
        # Two pairs sharing image_a pixels (red) vs distinct image_b (green, blue) -> only 3 unique images!
        _write_pair(pref_root, "hpdv2", "h1", color_a=(255, 0, 0), color_b=(0, 255, 0))
        _write_pair(pref_root, "hpdv2", "h2", color_a=(255, 0, 0), color_b=(0, 0, 255))

        captured_calls: list[tuple[int, str | None]] = []

        async def _fake_batch(paths, **kwargs):
            captured_calls.append((len(paths), kwargs.get("prompt_key")))
            return [_FakeSafety("safe") for _ in paths]

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(side_effect=_fake_batch)
            stage = PreferencePairsStage()
            res1 = await stage.run(manifest, config, [], engine=object())

        assert res1.records_processed == 2
        assert sum(cnt for cnt, _ in captured_calls) == 3
        assert all(pk == "safety_classification_general" for _, pk in captured_calls)

        # Resume pass must skip all already-vetted pairs with zero VLM calls
        captured_calls.clear()
        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            instance = MockTier1.return_value
            instance.batch_classify_safety = AsyncMock(side_effect=_fake_batch)
            res2 = await PreferencePairsStage().run(manifest, config, [], engine=object())

        assert res2.records_processed == 2
        assert captured_calls == []

    async def test_s01_7_dedups_ocr_by_sha_and_resumes_cleanly(self, config, manifest):
        """s01_7 deduplicates OCR across shared image bytes, redacts prompt PII, and skips resumed pairs."""
        from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage

        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "hpdv2")
        config.stages["s01_7_preference_pair_pii"] = {"batch_size": 128}
        config.stages["s05_5_pii_text_redact"] = {
            "redaction_token": "[REDACTED]",
            "regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"},
        }
        _write_pair(pref_root, "hpdv2", "p1", color_a=(10, 20, 30), color_b=(40, 50, 60))
        _write_pair(pref_root, "hpdv2", "p2", color_a=(10, 20, 30), color_b=(70, 80, 90))
        for pid in ("p1", "p2"):
            mp = pref_root / "hpdv2" / f"{pid}.json"
            d = json.loads(mp.read_text(encoding="utf-8"))
            d["prompt"] = "contact test@example.com for details"
            d["dedup_status"] = "unique"
            d["safety_tier"] = "safe"
            d["pii_scrubbed"] = True
            mp.write_text(json.dumps(d), encoding="utf-8")

        @dataclass
        class _FakeOCR:
            text_regions: list

            def model_dump(self):
                return {"text_regions": self.text_regions}

        ocr_calls: list[int] = []

        async def _fake_batch_ocr(paths):
            ocr_calls.append(len(paths))
            return [_FakeOCR([]) for _ in paths]

        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = AsyncMock(side_effect=_fake_batch_ocr)
            res1 = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res1.records_processed == 2
        assert res1.records_failed == 0
        assert sum(ocr_calls) == 3  # shared color_a OCR'd only once
        d1 = json.loads((pref_root / "hpdv2" / "p1.json").read_text(encoding="utf-8"))
        assert d1["text_pii_scrubbed"] is True
        assert "[REDACTED]" in d1["prompt"] and "test@example.com" not in d1["prompt"]

        # Second run skips already scrubbed pairs cleanly
        ocr_calls.clear()
        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = AsyncMock(side_effect=_fake_batch_ocr)
            res2 = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res2.records_processed == 0
        assert ocr_calls == []

    async def test_s01_6_strips_stale_safe_and_unique_tags_when_rejected(self, config, manifest):
        """Stale prior dedup_status/safety_tier keys must be cleared when live VLM rejects a pair."""
        from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage

        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        config.stages["s01_7_preference_pair_pii"] = {"batch_size": 128}
        config.stages["s05_5_pii_text_redact"] = {
            "redaction_token": "[REDACTED]",
            "regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"},
        }
        _write_pair(pref_root, "pickapic_v2", "stale1")
        mp = pref_root / "pickapic_v2" / "stale1.json"
        d = json.loads(mp.read_text(encoding="utf-8"))
        d["dedup_status"] = "unique"
        d["safety_tier"] = "safe"
        d["pii_scrubbed"] = True
        mp.write_text(json.dumps(d), encoding="utf-8")

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            MockTier1.return_value.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("unsafe"), _FakeSafety("safe")]
            )
            res = await PreferencePairsStage().run(manifest, config, [], engine=object())

        assert res.metadata["dropped_unsafe"] == 1
        updated = json.loads(mp.read_text(encoding="utf-8"))
        assert updated["safety_vlm_checked"] is True
        assert updated["safety_rejected"] == "unsafe"
        assert "dedup_status" not in updated
        assert "safety_tier" not in updated

        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = AsyncMock()
            pii_res = await PreferencePairPIIStage().run(manifest, config, [], engine=object())
        assert pii_res.records_processed == 0
        MockOCR.return_value.batch_extract_text.assert_not_called()

    async def test_s01_6_skips_disabled_preference_sources(self, config, manifest):
        """Disabled preference datasets (enabled=False) must never be scanned in Stage 1.6."""
        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _configure_preference_source(config, "hpdv2")
        config.datasets["hpdv2"].enabled = False

        _write_pair(pref_root, "pickapic_v2", "p1", color_a=(1, 2, 3), color_b=(4, 5, 6))
        _write_pair(pref_root, "hpdv2", "h1", color_a=(7, 8, 9), color_b=(10, 11, 12))

        with patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1:
            MockTier1.return_value.batch_classify_safety = AsyncMock(
                return_value=[_FakeSafety("safe"), _FakeSafety("safe")]
            )
            res = await PreferencePairsStage().run(manifest, config, [], engine=object())

        assert res.records_processed == 1
        assert res.metadata["sources"] == ["pickapic_v2"]
        assert "safety_vlm_checked" not in json.loads((pref_root / "hpdv2" / "h1.json").read_text(encoding="utf-8"))

    async def test_s01_7_guards_dates_resolutions_and_persists_ocr_sha_cache(self, config, manifest):
        """s01_7 must not treat dates/resolutions as phones and must persist SHA OCR cache across runs."""
        from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage

        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        config.stages["s01_7_preference_pair_pii"] = {"batch_size": 128}
        config.stages["s05_5_pii_text_redact"] = {
            "redaction_token": "[REDACTED]",
            "regex_patterns": {
                "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
                "phone": r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
            },
        }
        _write_pair(pref_root, "pickapic_v2", "d1", color_a=(11, 22, 33), color_b=(44, 55, 66))
        mp1 = pref_root / "pickapic_v2" / "d1.json"
        m1 = json.loads(mp1.read_text(encoding="utf-8"))
        m1["prompt"] = "UI released 2024-10-08 at 1920x1080 resolution"
        m1["dedup_status"] = "unique"
        m1["safety_tier"] = "safe"
        m1["pii_scrubbed"] = True
        mp1.write_text(json.dumps(m1), encoding="utf-8")

        @dataclass
        class _FakeOCR:
            text_regions: list

            def model_dump(self):
                return {"text_regions": self.text_regions}

        calls: list[int] = []

        async def _fake_ocr(paths):
            calls.append(len(paths))
            return [_FakeOCR([{"text": "2024-10-08 1920x1080", "bbox": [0.1, 0.1, 0.5, 0.2]}]) for _ in paths]

        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = AsyncMock(side_effect=_fake_ocr)
            res1 = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res1.records_processed == 1
        assert sum(calls) == 2
        updated1 = json.loads(mp1.read_text(encoding="utf-8"))
        assert updated1["prompt"] == "UI released 2024-10-08 at 1920x1080 resolution"
        assert (pref_root / ".ocr_sha_cache.jsonl").is_file()

        # Second new pair sharing identical images must reuse persisted .ocr_sha_cache.jsonl with 0 VLM OCR calls
        calls.clear()
        _write_pair(pref_root, "pickapic_v2", "d2", color_a=(11, 22, 33), color_b=(44, 55, 66))
        mp2 = pref_root / "pickapic_v2" / "d2.json"
        m2 = json.loads(mp2.read_text(encoding="utf-8"))
        m2["dedup_status"] = "unique"
        m2["safety_tier"] = "safe"
        m2["pii_scrubbed"] = True
        mp2.write_text(json.dumps(m2), encoding="utf-8")

        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = AsyncMock(side_effect=_fake_ocr)
            res2 = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res2.records_processed == 1
        assert calls == []

    async def test_s01_7_redacts_secrets_skips_disabled_and_empty_prompts_and_forwards_max_tokens(
        self, config, manifest
    ):
        """s01_7 catches AWS/GitHub/API keys, skips empty prompts/disabled sources, and forwards max_tokens."""
        from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage

        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "pickapic_v2")
        _configure_preference_source(config, "hpdv2")
        config.datasets["hpdv2"].enabled = False
        config.stages["s01_7_preference_pair_pii"] = {
            "batch_size": 512,
            "max_ocr_tokens": 1024,
        }
        config.stages["s05_5_pii_text_redact"] = {
            "redaction_token": "[REDACTED]",
            "regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"},
        }

        _write_pair(pref_root, "pickapic_v2", "sec1", color_a=(12, 24, 36), color_b=(48, 60, 72))
        _write_pair(pref_root, "pickapic_v2", "blank1", color_a=(90, 91, 92), color_b=(93, 94, 95))
        _write_pair(pref_root, "hpdv2", "disabled1", color_a=(10, 10, 10), color_b=(20, 20, 20))

        for name, prompt in (
            ("pickapic_v2/sec1.json", "use AKIA1234567890ABCDEF and ghp_abcdefghijklmnopqrst1234"),
            ("pickapic_v2/blank1.json", "   "),
            ("hpdv2/disabled1.json", "enabled prompt that is in a disabled source"),
        ):
            mp = pref_root / name
            d = json.loads(mp.read_text(encoding="utf-8"))
            d["prompt"] = prompt
            d["dedup_status"] = "unique"
            d["safety_tier"] = "safe"
            d["pii_scrubbed"] = True
            mp.write_text(json.dumps(d), encoding="utf-8")

        @dataclass
        class _FakeOCR:
            text_regions: list

            def model_dump(self):
                return {"text_regions": self.text_regions}

        captured_max_tokens: list[int | None] = []

        async def _fake_ocr_with_tokens(image_paths, max_tokens: int | None = None):
            captured_max_tokens.append(max_tokens)
            return [
                _FakeOCR([{"text": "sk-abcdefghijklmnopqrst123456", "bbox": [0.0, 0.0, 0.5, 0.5]}])
                for _ in image_paths
            ]

        with patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR:
            MockOCR.return_value.batch_extract_text = _fake_ocr_with_tokens
            res = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res.records_processed == 1
        assert res.records_failed == 0
        assert captured_max_tokens == [1024]

        sec1 = json.loads((pref_root / "pickapic_v2" / "sec1.json").read_text(encoding="utf-8"))
        assert sec1["text_pii_scrubbed"] is True
        assert "AKIA1234567890ABCDEF" not in sec1["prompt"]
        assert "ghp_abcdefghijklmnopqrst1234" not in sec1["prompt"]
        assert "[REDACTED]" in sec1["prompt"]
        assert "api_bearer_key" in sec1["pii_detections"]
        # Pixel region [0.0..0.5] must be redacted black
        with Image.open(pref_root / "pickapic_v2" / "sec1_a.png") as im:
            assert im.getpixel((5, 5)) == (0, 0, 0)

        blank1 = json.loads((pref_root / "pickapic_v2" / "blank1.json").read_text(encoding="utf-8"))
        assert "text_pii_scrubbed" not in blank1

        dis1 = json.loads((pref_root / "hpdv2" / "disabled1.json").read_text(encoding="utf-8"))
        assert "text_pii_scrubbed" not in dis1

    async def test_s01_7_text_gate_skips_clean_forwards_payloads_and_rescues_fallback(
        self, config, manifest
    ):
        """s01_7 uses TextPresenceGate to skip blank-text images, passes image_payloads + pii_mode, catches slack/sk-proj tokens, and rescues partial None."""
        from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage
        from data_forge.utils.text_gate import TextPresenceGate

        pref_root = config.resolved_paths["preference_pairs"]
        _configure_preference_source(config, "hpdv2")
        config.stages["s01_7_preference_pair_pii"] = {
            "batch_size": 128,
            "max_ocr_tokens": 384,
            "max_ocr_dimension": 640,
            "lean_pii_prompt": True,
            "text_presence_gate": "auto",
        }
        config.stages["s05_5_pii_text_redact"] = {
            "redaction_token": "[REDACTED]",
            "regex_patterns": {"email": r"[\w.+-]+@[\w-]+\.[\w.]+"},
        }

        _write_pair(pref_root, "hpdv2", "g1", color_a=(200, 10, 10), color_b=(10, 200, 10))
        _write_pair(pref_root, "hpdv2", "same1", color_a=(15, 15, 220), color_b=(15, 15, 220))
        same_mp = pref_root / "hpdv2" / "same1.json"
        same_d = json.loads(same_mp.read_text(encoding="utf-8"))
        same_d["image_b"] = same_d["image_a"]
        same_mp.write_text(json.dumps(same_d), encoding="utf-8")

        for pid, prompt in (
            ("g1", "token sk-proj-abcdefghijklmnopqrstuvwx and xoxb-123456789012-abcd"),
            ("same1", "clean prompt"),
        ):
            mp = pref_root / "hpdv2" / f"{pid}.json"
            d = json.loads(mp.read_text(encoding="utf-8"))
            d["prompt"] = prompt
            d["dedup_status"] = "unique"
            d["safety_tier"] = "safe"
            d["pii_scrubbed"] = True
            mp.write_text(json.dumps(d), encoding="utf-8")

        # Gate returns False (no text) for pure green image (10,200,10) and True otherwise
        class _FakeGate:
            enabled = True

            def has_text(self, rgb_array):
                return not (rgb_array[0, 0, 1] > 150 and rgb_array[0, 0, 0] < 50)

        @dataclass
        class _FakeOCR:
            text_regions: list

            def model_dump(self):
                return {"text_regions": self.text_regions}

        calls: list[dict] = []

        async def _fake_batch_ocr(
            image_paths,
            max_tokens=None,
            *,
            pii_mode=False,
            max_dimension=768,
            image_payloads=None,
        ):
            calls.append({
                "paths": [p.name for p in image_paths],
                "max_tokens": max_tokens,
                "pii_mode": pii_mode,
                "max_dimension": max_dimension,
                "payload_count": sum(1 for pl in (image_payloads or []) if pl is not None),
            })
            if pii_mode:
                # Fail second item once to exercise fallback rescue path cleanly
                return [
                    _FakeOCR([{"text": "xoxb-123456789012-abcdef", "bbox": [0.0, 0.0, 0.5, 0.5]}]),
                    None,
                ]
            return [_FakeOCR([])]

        with (
            patch("data_forge.stages.s01_7_preference_pair_pii.TextPresenceGate", return_value=_FakeGate()),
            patch("data_forge.stages.s01_7_preference_pair_pii.OCREngine") as MockOCR,
        ):
            MockOCR.return_value.batch_extract_text = _fake_batch_ocr
            res = await PreferencePairPIIStage().run(manifest, config, [], engine=object())

        assert res.records_processed == 2
        assert res.records_failed == 0
        assert res.metadata["gate_skipped"] == 1
        assert res.metadata["ocr_retried"] == 1
        assert len(calls) == 2
        assert calls[0]["pii_mode"] is True
        assert calls[0]["max_dimension"] == 640
        assert calls[0]["payload_count"] == 2
        assert "g1_b.png" not in calls[0]["paths"]  # gated green image skipped before VLM
        assert calls[1]["pii_mode"] is False  # fallback rescue call

        g1 = json.loads((pref_root / "hpdv2" / "g1.json").read_text(encoding="utf-8"))
        assert "sk-proj-" not in g1["prompt"]
        assert "xoxb-" not in g1["prompt"]
        assert "slack_token" in g1["pii_detections"]

        # Verify TextPresenceGate fail-open and fallback behavior directly
        gate_auto = TextPresenceGate(mode="none")
        assert gate_auto.enabled is False
        assert gate_auto.has_text(__import__("numpy").zeros((8, 8, 3), dtype="uint8")) is True



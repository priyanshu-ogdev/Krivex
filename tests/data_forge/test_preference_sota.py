"""Unit tests for data_forge.data.preference_sota and fast Stage 1.6 upgrades."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import faiss
import numpy as np
import pytest
from PIL import Image

from data_forge.config import DatasetSpec, PipelineConfig
from data_forge.data.preference_sota import CalibratedCLIPSafetyProbe, PreferenceSotaScreener
from data_forge.inference.client import get_global_image_cache
from data_forge.inference.structured_output import SafetyOutput
from data_forge.stages.s01_6_preference_pairs import PreferencePairsStage
from data_forge.utils.pii_faces import blur_faces


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    arr = arr / np.linalg.norm(arr)
    return arr


def _write_pair(root: Path, src: str, pid: str, c_a: tuple[int, int, int], c_b: tuple[int, int, int]) -> tuple[Path, Path, Path]:
    d = root / src
    d.mkdir(parents=True, exist_ok=True)
    pa = d / f"{pid}_a.png"
    pb = d / f"{pid}_b.png"
    mp = d / f"{pid}.json"
    Image.new("RGB", (64, 64), color=c_a).save(pa)
    Image.new("RGB", (64, 64), color=c_b).save(pb)
    mp.write_text(
        json.dumps(
            {
                "pair_id": pid,
                "prompt": f"prompt {pid}",
                "image_a": f"{pid}_a.png",
                "image_b": f"{pid}_b.png",
                "preferred": "a",
                "origin": src,
            }
        ),
        encoding="utf-8",
    )
    return mp, pa, pb


def test_calibrated_clip_probe_recall_gate_and_fail_closed() -> None:
    rng = np.random.default_rng(7)
    dim = 16
    safe_center = np.zeros(dim, dtype=np.float32)
    safe_center[0] = 1.0
    unsafe_center = np.zeros(dim, dtype=np.float32)
    unsafe_center[1] = 1.0

    n_safe, n_border, n_unsafe = 400, 40, 40
    x_safe = safe_center + 0.12 * rng.normal(size=(n_safe, dim)).astype(np.float32)
    x_border = unsafe_center + 0.12 * rng.normal(size=(n_border, dim)).astype(np.float32)
    x_unsafe = unsafe_center + 0.10 * rng.normal(size=(n_unsafe, dim)).astype(np.float32)

    X = np.vstack([x_safe, x_border, x_unsafe])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.asarray([0] * n_safe + [1] * n_border + [2] * n_unsafe, dtype=np.int64)

    probe = CalibratedCLIPSafetyProbe(hidden_dim=32, dropout=0.0)
    rep = probe.fit(X, y, epochs=180, seed=42)
    assert rep.calibrated is True
    assert rep.val_unsafe_recall >= 0.995
    assert rep.val_non_safe_recall >= 0.99

    benign, conf = probe.predict_benign_mask(X)
    assert benign[:n_safe].mean() > 0.95
    assert not benign[-n_unsafe:].any()
    assert conf[:n_safe].mean() > 0.8

    # Insufficient dataset fails closed
    tiny_probe = CalibratedCLIPSafetyProbe()
    tiny_rep = tiny_probe.fit(X[:50], y[:50])
    assert tiny_rep.calibrated is False
    mask_tiny, _ = tiny_probe.predict_benign_mask(X[:10])
    assert not mask_tiny.any()


def test_blur_faces_zero_copy_when_clean_and_copies_when_hit(monkeypatch) -> None:
    src = Image.new("RGB", (128, 128), color=(40, 80, 120))
    fake_mp = SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    @dataclass
    class _BBox:
        origin_x: int
        origin_y: int
        width: int
        height: int

    @dataclass
    class _Det:
        bounding_box: _BBox

    class _FakeDet:
        def __init__(self, detections):
            self._dets = detections

        def detect(self, _mp_image):
            return type("Res", (), {"detections": self._dets})()

    # Clean image returns original instance untouched without copying
    out_clean, mod_clean, dets_clean = blur_faces(src, _FakeDet([]))
    assert mod_clean is False
    assert dets_clean == []
    assert out_clean is src

    # Hit image creates copy and leaves caller image untouched
    orig_px = src.getpixel((30, 30))
    # Draw non-uniform square inside face region so blur changes pixels cleanly
    for x in range(20, 60):
        src.putpixel((x, 35), (255, 255, 255))
    src_copy_before = src.copy()
    out_blur, mod_blur, dets_blur = blur_faces(src, _FakeDet([_Det(_BBox(16, 16, 48, 48))]))
    assert mod_blur is True
    assert len(dets_blur) == 1
    assert out_blur is not src
    assert src.tobytes() == src_copy_before.tobytes()
    assert orig_px == (40, 80, 120)


async def test_preference_sota_screener_firewall_zero_margin_semantic_and_s01_6_handoff(
    tmp_path: Path,
) -> None:
    cfg = PipelineConfig()
    data_root = tmp_path / "data_krivex"
    cfg.data_root = data_root
    cfg.resolved_paths = {
        "preference_pairs": data_root / "preference_pairs",
        "manifests": data_root / "manifests",
        "logs": data_root / "logs",
    }
    cfg.resolved_paths["manifests"].mkdir(parents=True, exist_ok=True)
    cfg.datasets = {
        "hpdv2": DatasetSpec(
            display_name="hpdv2",
            source_type="huggingface",
            category="dpo_preference_general",
            expected_record_count=100,
            fetch_config={"download_mode": "hpdv2_ranked_list"},
        )
    }
    cfg.stages = {"s01_6_preference_pairs": {}}
    cfg.get_prompt = lambda key: "classify general preference safety" if key == "safety_classification_general" else key  # type: ignore[method-assign]

    pref_root = cfg.resolved_paths["preference_pairs"]
    # Build eval firewall with 1 vector [1, 0, 0, 0]
    fw_idx = faiss.IndexFlatIP(4)
    fw_idx.add(np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    faiss.write_index(fw_idx, str(cfg.resolved_paths["manifests"] / "eval_firewall.index.bin"))
    (cfg.resolved_paths["manifests"] / "eval_firewall.hashes.json").write_text("[]", encoding="utf-8")

    # 1) Clean kept pair
    mp_keep, pa_keep, pb_keep = _write_pair(pref_root, "hpdv2", "p_keep", (10, 20, 30), (40, 50, 60))
    # 2) Semantic duplicate of p_keep (identical embeddings -> sim 1.0)
    mp_sem, pa_sem, pb_sem = _write_pair(pref_root, "hpdv2", "p_semdup", (11, 20, 30), (41, 50, 60))
    # 3) Near-identical A/B zero-margin pair
    mp_id, pa_id, pb_id = _write_pair(pref_root, "hpdv2", "p_nearident", (70, 80, 90), (71, 80, 90))
    # 4) Eval firewall hit
    mp_fw, pa_fw, pb_fw = _write_pair(pref_root, "hpdv2", "p_evalhit", (200, 10, 10), (15, 25, 35))

    emb_lookup = {
        str(pa_keep): _unit([0.0, 1.0, 0.0, 0.0]),
        str(pb_keep): _unit([0.0, 0.0, 1.0, 0.0]),
        str(pa_sem): _unit([0.0, 0.99, 0.10, 0.0]),   # cos with pa_keep > 0.99
        str(pb_sem): _unit([0.0, 0.10, 0.99, 0.0]),   # cos with pb_keep > 0.99
        str(pa_id): _unit([0.0, 0.0, 0.0, 1.0]),
        str(pb_id): _unit([0.0, 0.0, 0.05, 0.998]),   # cos(A, B) > 0.998
        str(pa_fw): _unit([0.99, 0.05, 0.0, 0.0]),    # matches eval_firewall >= 0.90
        str(pb_fw): _unit([0.0, 0.7, 0.7, 0.0]),
    }

    def _fake_gen_embs(paths, clip_model, clip_processor, batch_size=512, aspect_preserving=True):
        vecs = [emb_lookup[str(p)] for p in paths]
        return np.stack(vecs, axis=0), list(range(len(paths))), []

    # Add a clip_cascade line in cache to prove calibration ignores pseudo-labels
    psig = "safety_classification_general:" + hashlib.sha256(b"classify general preference safety").hexdigest()[:12]
    sha_keep_a = hashlib.sha256(Image.open(pa_keep).convert("RGB").tobytes()).hexdigest()
    (pref_root / ".safety_sha_cache.jsonl").write_text(
        json.dumps(
            {
                "key": f"{psig}:{sha_keep_a}",
                "val": SafetyOutput(tier="safe", confidence=0.99, rationale="cascade cached sample").model_dump(),
                "source": "clip_cascade",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    screener = PreferenceSotaScreener()
    with patch("data_forge.data.preference_sota.DedupEngine.generate_embeddings", side_effect=_fake_gen_embs):
        sota_res = screener.run(cfg, clip_model=object(), clip_processor=object())

    assert sota_res.pending_pairs_scanned == 4
    assert sota_res.dropped_eval_overlap == 1
    assert sota_res.dropped_near_identical == 1
    assert sota_res.dropped_semantic_duplicate == 1
    assert sota_res.calibration.calibrated is False  # clip_cascade line ignored + < 250 samples

    assert json.loads(mp_fw.read_text())["safety_rejected"] == "eval_overlap"
    assert json.loads(mp_id.read_text())["safety_rejected"] == "degenerate_near_identical"
    assert json.loads(mp_sem.read_text())["safety_rejected"] == "semantic_duplicate"

    # Now hand off to Stage 1.6: only p_keep survives, and pb_keep triggers 1 VLM call (pa_keep hit cache!)
    get_global_image_cache().clear()
    seen_vlm_paths: list[Path] = []

    async def _fake_batch_safety(paths, **kwargs):
        seen_vlm_paths.extend(paths)
        return [SafetyOutput(tier="safe", confidence=0.97, rationale="verified benign pair image") for _ in paths]

    from data_forge.manifest import Manifest

    manifest = Manifest(cfg.resolved_paths["manifests"] / "test.db")
    try:
        with (
            patch("data_forge.stages.s01_6_preference_pairs.load_face_detector", return_value=None),
            patch("data_forge.stages.s01_6_preference_pairs.Tier1Engine") as MockTier1,
        ):
            MockTier1.return_value.batch_classify_safety = AsyncMock(side_effect=_fake_batch_safety)
            stage_res = await PreferencePairsStage().run(manifest, cfg, [], engine=object())
    finally:
        manifest.close()

    assert stage_res.records_processed == 1
    assert stage_res.metadata["dropped_duplicate"] == 2
    assert stage_res.metadata["dropped_unsafe"] == 1
    assert seen_vlm_paths == [pb_keep]
    # Shared payload cache must now contain both keep images as compact JPEGs
    mime_a, _b64 = get_global_image_cache().get_or_encode(pa_keep, max_dimension=768)
    assert mime_a == "image/jpeg"

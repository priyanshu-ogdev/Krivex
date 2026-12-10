"""Tests for 2026 DiT / Qwen-Image evaluation standards, fail-closed gates, and spectral/edge metrics."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "scripts" / "eval"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import ingest_eval_results
import run_evaluation


def _make_ui_sample(path: Path, *, blur: bool = False, invert_interior: bool = False) -> None:
    im = Image.new("RGB", (128, 128), (240, 244, 248))
    d = ImageDraw.Draw(im)
    for x in range(8, 120, 12):
        d.line([(x, 8), (x, 120)], fill=(30, 50, 90), width=2)
    fill_c = (210, 40, 40) if invert_interior else (25, 110, 220)
    d.rectangle([32, 32, 96, 96], fill=fill_c, outline=(15, 25, 45), width=2)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(radius=3.0))
    im.save(path)


def test_eval_metrics_haar_exterior_bootstrap_and_target_lpips(tmp_path: Path) -> None:
    tgt = tmp_path / "target.png"
    gen_sharp = tmp_path / "gen_sharp.png"
    gen_blur = tmp_path / "gen_blur.png"
    wireframe = tmp_path / "wireframe.png"

    _make_ui_sample(tgt, blur=False, invert_interior=False)
    _make_ui_sample(gen_sharp, blur=False, invert_interior=False)
    _make_ui_sample(gen_blur, blur=True, invert_interior=False)

    wf = Image.new("RGB", (128, 128), (255, 255, 255))
    dw = ImageDraw.Draw(wf)
    dw.rectangle([32, 32, 96, 96], outline=(0, 0, 0), width=2)
    wf.save(wireframe)

    # 1. Haar HF energy ratio distinguishes sharp vs blurry DiT outputs
    sharp_hf = run_evaluation.compute_haar_hf_ratio([gen_sharp], [tgt])
    blur_hf = run_evaluation.compute_haar_hf_ratio([gen_blur], [tgt])
    assert sharp_hf["haar_hf_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert blur_hf["haar_hf_ratio"] is not None and blur_hf["haar_hf_ratio"] < 0.65

    # 2. Exterior preservation confirms zero unmasked background blur under interior edit
    gen_edit = tmp_path / "gen_edit.png"
    _make_ui_sample(gen_edit, blur=False, invert_interior=True)
    ext_crisp = run_evaluation.compute_exterior_preservation(
        [gen_edit], [tgt], region_boxes_list=[[[0.25, 0.25, 0.5, 0.5]]]
    )
    ext_blurred = run_evaluation.compute_exterior_preservation(
        [gen_blur], [tgt], region_boxes_list=[[[0.25, 0.25, 0.5, 0.5]]]
    )
    assert ext_crisp["exterior_psnr_db"] >= 59.0
    assert ext_crisp["exterior_edge_retention"] == pytest.approx(1.0, abs=1e-3)
    assert ext_blurred["exterior_edge_retention"] < 0.65

    # 3. Bootstrap CI bounds order cleanly
    ci = run_evaluation.compute_bootstrap_ci([0.80, 0.85, 0.90, 0.92, 0.88], n_boot=500, seed=42)
    assert ci["n"] == 5
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]

    # 4. Target LPIPS compares against target UI when torchmetrics/VGG weights are present locally
    if importlib.util.find_spec("torchmetrics") is not None:
        res_tgt = run_evaluation.compute_lpips([gen_sharp], [tgt], device="cpu", n_boot=100)
        res_wf = run_evaluation.compute_lpips([gen_sharp], [wireframe], device="cpu", n_boot=100)
        if res_tgt.get("lpips_mean") is not None and res_wf.get("lpips_mean") is not None:
            assert res_tgt["lpips_mean"] < 1e-4
            assert res_wf["lpips_mean"] > 0.1


def test_fail_closed_verifier_manifest_loader_and_ingest_gates(tmp_path: Path, monkeypatch) -> None:
    # 1. Heldout manifest loader rejects train split completely and extracts control_tokens geometry + text
    m_path = tmp_path / "manifest.jsonl"
    ct_dir = tmp_path / "control_tokens"
    ct_dir.mkdir()
    img_c = tmp_path / "c.png"
    img_t = tmp_path / "t.png"
    _make_ui_sample(img_c)
    _make_ui_sample(img_t)

    (ct_dir / "val_001.json").write_text(
        json.dumps({"elements": [{"bbox": [0.1, 0.1, 0.5, 0.2], "text": "Sign In"}]}),
        encoding="utf-8",
    )
    rows = [
        {"pair_id": "train_001", "split": "train", "condition_image": str(img_c), "target_image": str(img_t), "caption": "leak"},
        {"pair_id": "val_001", "split": "validation", "condition_image": str(img_c), "target_image": str(img_t), "caption": "hero login"},
    ]
    m_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    loaded = run_evaluation.load_heldout_manifest_records(m_path, ct_dir, limit=10)
    assert loaded["prompts"] == ["hero login"]
    assert loaded["expected_regions"] == [[{"bbox": [0.1, 0.1, 0.5, 0.2]}]]
    assert loaded["expected_texts"] == [["Sign In"]]

    # 2. Live verifier returns None on error/missing expected_regions (never fake 0.884)
    class _BrokenVerifierStack:
        def __init__(self) -> None:
            raise RuntimeError("mock GPU OOM")

    import krivex_inference.verifiers.verifier_stack as vs_mod

    monkeypatch.setattr(vs_mod, "VerifierStack", _BrokenVerifierStack)
    live_fail = run_evaluation.compute_verifier_scores([img_t], [img_c], ["hero login"], synthetic=False)
    assert live_fail["layout_iou"] is None
    assert live_fail["ocr_readability"] is None
    assert live_fail["aesthetic"] is None
    assert "verifier_error" in live_fail

    # 3. Live batch_generate rejects missing checkpoint cleanly when synthetic=False
    with pytest.raises(FileNotFoundError):
        run_evaluation.batch_generate(
            tmp_path / "missing_ckpt", [img_c], ["ui"], tmp_path / "out", n_generate=1, device="cpu", synthetic=False
        )

    # 4. Live latency returns None instead of sleeping 10ms when pipeline=None and synthetic=False
    lat = run_evaluation.measure_latency_profile(None, ["ui"], [img_c], step_counts=(6, 30), synthetic=False)
    assert lat["latency_p50_steps6"] is None
    assert lat["latency_p50_steps30"] is None

    # 5. ingest_eval_results rejects template / synthetic / PENDING sha256 / incomplete profiles
    tpl = ingest_eval_results.generate_evaluation_template()
    ok_tpl, _ = ingest_eval_results.verify_hypotheses(tpl)
    assert ok_tpl is False

    real_payload = {
        "metadata": {
            "checkpoint_sha256": "a" * 64,
            "synthetic": False,
            "synthetic_template": False,
        },
        "profiles": {
            "enterprise_a6000": {
                "layout_iou": 0.89,
                "overlap_pct": 0.0,
                "oob_pct": 0.0,
                "typographic_cer": 0.04,
                "typographic_wer": 0.06,
                "lock_retention": 1.0,
                "lpips": 0.14,
                "kid": 0.002,
                "aesthetic_score": 0.88,
            }
        },
    }
    ok_real, _ = ingest_eval_results.verify_hypotheses(real_payload)
    assert ok_real is True

    # Removing one required bound flips fail-closed gate to False
    del real_payload["profiles"]["enterprise_a6000"]["typographic_cer"]
    ok_missing, msgs = ingest_eval_results.verify_hypotheses(real_payload)
    assert ok_missing is False
    assert any("missing or null" in m for m in msgs)


def test_baseline_comparison_and_anti_degradation_gate(tmp_path: Path, monkeypatch) -> None:
    base = {
        "checkpoint": "Qwen/Qwen-Image-2.1 (zero-shot base)",
        "layout_iou": 0.78,
        "ocr_readability": 0.85,
        "typographic_cer": 0.09,
        "lpips_mean": 0.21,
        "kid_mean": 0.006,
        "haar_hf_ratio": 0.89,
    }
    better_ft = {
        "checkpoint": "checkpoints/qwen_image21_lora_a6000_max",
        "layout_iou": 0.91,
        "ocr_readability": 0.94,
        "typographic_cer": 0.04,
        "lpips_mean": 0.14,
        "kid_mean": 0.0025,
        "haar_hf_ratio": 0.97,
    }
    worse_ft = {
        "checkpoint": "checkpoints/bad_run",
        "layout_iou": 0.71,
        "ocr_readability": 0.84,
        "typographic_cer": 0.14,
        "lpips_mean": 0.26,
        "kid_mean": 0.009,
        "haar_hf_ratio": 0.78,
    }

    ok_cmp = run_evaluation.compute_baseline_comparison(better_ft, base)
    assert ok_cmp["regression_gate_passed"] is True
    assert ok_cmp["regressed_metrics"] == []
    assert ok_cmp["delta_vs_baseline"]["layout_iou"] == pytest.approx(0.13)
    assert ok_cmp["delta_vs_baseline"]["typographic_cer"] == pytest.approx(-0.05)

    bad_cmp = run_evaluation.compute_baseline_comparison(worse_ft, base)
    assert bad_cmp["regression_gate_passed"] is False
    assert {"layout_iou", "typographic_cer", "lpips_mean", "haar_hf_ratio"}.issubset(set(bad_cmp["regressed_metrics"]))

    out_dir = tmp_path / "eval_out"
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_evaluation.py",
            "--profile",
            "48gb",
            "--checkpoint",
            str(ckpt),
            "--baseline-checkpoint",
            "base",
            "--output-dir",
            str(out_dir),
            "--n-generate",
            "2",
            "--n-paired",
            "2",
            "--synthetic",
        ],
    )
    run_evaluation.main()
    ft_json = json.loads((out_dir / "eval_48gb.json").read_text(encoding="utf-8"))
    base_json = json.loads((out_dir / "eval_48gb_baseline.json").read_text(encoding="utf-8"))
    cmp_json = json.loads((out_dir / "eval_comparison.json").read_text(encoding="utf-8"))
    assert base_json["checkpoint"] == "Qwen/Qwen-Image-2.1 (zero-shot base)"
    assert ft_json["baseline_comparison"]["regression_gate_passed"] is True
    assert "48gb_baseline" in cmp_json["profiles"]


def test_external_benchmark_loaders_and_stage12_eval_mirror(tmp_path: Path) -> None:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from data_forge.stages.s12_model_data_export import _EVAL_ONLY_SOURCES

    assert {"taste", "partiprompts", "screenspot", "ui_vision", "magicbrush"}.issubset(set(_EVAL_ONLY_SOURCES))

    # 1. PartiPrompts TSV
    pp_dir = tmp_path / "partiprompts"
    pp_dir.mkdir()
    (pp_dir / "PartiPrompts.tsv").write_text(
        "Prompt\tCategory\tChallenge\tNote\n"
        "A dark SaaS analytics screen\tArtifacts\tBasic\tnone\n"
        "Mobile banking home view\tDesign\tBasic\tnone\n",
        encoding="utf-8",
    )
    pp = run_evaluation.load_external_benchmark_records("partiprompts", tmp_path, limit=5)
    assert pp["prompts"] == ["A dark SaaS analytics screen", "Mobile banking home view"]

    # 2. TASTE Parquet
    taste_dir = tmp_path / "taste"
    taste_dir.mkdir()
    pq.write_table(
        pa.table({"prompt_text": ["Poster with bold serif header", "Minimal card UI"]}),
        taste_dir / "prompts.parquet",
    )
    ts = run_evaluation.load_external_benchmark_records("taste", tmp_path, limit=5)
    assert ts["prompts"] == ["Poster with bold serif header", "Minimal card UI"]

    # 3. MagicBrush Parquet
    mb_dir = tmp_path / "magicbrush" / "data"
    mb_dir.mkdir(parents=True)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 40, 80)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    pq.write_table(
        pa.table(
            {
                "instruction": ["Make the header button blue"],
                "source_img": [{"bytes": img_bytes, "path": "src.png"}],
                "target_img": [{"bytes": img_bytes, "path": "tgt.png"}],
            }
        ),
        mb_dir / "test-00000-of-00001.parquet",
    )
    mb = run_evaluation.load_external_benchmark_records(
        "magicbrush", tmp_path, limit=5, work_dir=tmp_path / "mat"
    )
    assert mb["prompts"] == ["Make the header button blue"]
    assert len(mb["wireframes"]) == 1 and mb["wireframes"][0].is_file()
    assert len(mb["targets"]) == 1 and mb["targets"][0].is_file()

    # 4. UI-Vision image folder discovery
    uiv_dir = tmp_path / "ui_vision" / "images" / "element_grounding"
    uiv_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (240, 240, 240)).save(uiv_dir / "screen1.png")
    uiv = run_evaluation.load_external_benchmark_records("ui_vision", tmp_path, limit=5)
    assert len(uiv["targets"]) == 1 and "element grounding" in uiv["prompts"][0]

    # 5. Heldout loader resolves `record_id` before falling back to filename stem
    m_dir = tmp_path / "s12_export"
    (m_dir / "conditions").mkdir(parents=True)
    (m_dir / "targets").mkdir(parents=True)
    ct_dir = tmp_path / "ct"
    ct_dir.mkdir(parents=True)
    c_p = m_dir / "conditions" / "renamed_cond.png"
    t_p = m_dir / "targets" / "renamed_tgt.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(c_p)
    Image.new("RGB", (64, 64), (20, 40, 80)).save(t_p)
    (ct_dir / "real-uuid-123.json").write_text(
        json.dumps({"layout": {"elements": [{"type": "button", "bbox": [0.1, 0.2, 0.5, 0.4], "label": "Submit"}]}}),
        encoding="utf-8",
    )
    manifest_p = m_dir / "manifest.jsonl"
    manifest_p.write_text(
        json.dumps(
            {
                "record_id": "real-uuid-123",
                "split": "validation",
                "condition_image": "conditions/renamed_cond.png",
                "target_image": "targets/renamed_tgt.png",
                "caption": "Form screen",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = run_evaluation.load_heldout_manifest_records(manifest_p, ct_dir, limit=5)
    assert loaded["expected_texts"] == [["Submit"]]
    assert loaded["expected_regions"] == [[{"bbox": [0.1, 0.2, 0.4, 0.2], "coord_format": "xywh"}]]

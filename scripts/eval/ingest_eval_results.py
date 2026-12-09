"""
Evaluation Ingestion & Research Paper Synchronization Engine -- Krivex (2026).

This module ingests raw evaluation outputs from model evaluation runs
(e.g., scripts/eval/run_evaluation.py, scripts/inference/evaluate_planner.py,
and scripts/training/compare_cfm_steps.py), validates them against the
pre-registered hypotheses in docs/RESEARCH_PAPER.md, generates a cryptographically
verifiable evaluation receipt (eval_results/evaluation_receipt.json), and
automatically populates post-training empirical tables in docs/RESEARCH_PAPER.md.

Usage:
  # Generate a blank template for server evaluation outputs:
  python scripts/eval/ingest_eval_results.py --generate-template --output eval_results/eval_template.json

  # Inspect evaluation results and verify hypothesis rejection criteria (dry run):
  python scripts/eval/ingest_eval_results.py --input eval_results/eval_comparison.json --dry-run

  # Apply verified results directly into docs/RESEARCH_PAPER.md:
  python scripts/eval/ingest_eval_results.py --input eval_results/eval_comparison.json --apply
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("krivex.ingest_eval")

# Pre-registered hypothesis validation thresholds (Open Science Framework contract)
PRE_REGISTERED_THRESHOLDS = {
    "layout_iou": {"bound": 0.850, "direction": ">=", "name": "Layout Mean IoU", "aliases": ()},
    "overlap_pct": {"bound": 0.0, "direction": "<=", "name": "Element Overlap Rate (%)", "aliases": ()},
    "oob_pct": {"bound": 0.0, "direction": "<=", "name": "Out-of-Bounds Rate (%)", "aliases": ()},
    "typographic_cer": {"bound": 0.050, "direction": "<=", "name": "Typographic CER", "aliases": ("ocr_cer",)},
    "typographic_wer": {"bound": 0.080, "direction": "<=", "name": "Typographic WER", "aliases": ("ocr_wer",)},
    "lock_retention": {"bound": 1.000, "direction": ">=", "name": "Lock Retention (S_lock)", "aliases": ("lock_preservation",)},
    "intent_drift": {"bound": 0.200, "direction": "<=", "name": "Cumulative Intent Drift", "aliases": ()},
    "swap_latency_sec": {"bound": 0.000, "direction": "<=", "name": "Inter-Tier Swap Latency (s)", "aliases": ()},
    "ttft_ms": {"bound": 120.0, "direction": "<=", "name": "Planner TTFT (ms)", "aliases": ()},
    "seam_gradient": {"bound": 0.050, "direction": "<=", "name": "Boundary Seam Gradient (Delta-Nabla)", "aliases": ()},
    "lpips": {"bound": 0.180, "direction": "<=", "name": "Paired Target LPIPS", "aliases": ("lpips_mean",)},
    "kid": {"bound": 0.004, "direction": "<=", "name": "Kernel Inception Distance (KID)", "aliases": ("kid_mean",)},
    "aesthetic_score": {"bound": 0.850, "direction": ">=", "name": "Aesthetic Predictor Score", "aliases": ("aesthetic",)},
}

REQUIRED_HYPOTHESIS_METRICS = (
    "layout_iou",
    "overlap_pct",
    "oob_pct",
    "typographic_cer",
    "typographic_wer",
    "lock_retention",
    "lpips",
    "kid",
    "aesthetic_score",
)


def generate_evaluation_template() -> dict[str, Any]:
    """Generates a null-initialized schema template for real GPU server evaluation runs."""
    def _empty_profile() -> dict[str, Any]:
        return {
            "layout_iou": None,
            "overlap_pct": None,
            "oob_pct": None,
            "typographic_cer": None,
            "typographic_wer": None,
            "ocr_ned": None,
            "lock_retention": None,
            "intent_drift": None,
            "swap_latency_sec": None,
            "preview_latency_sec": None,
            "render_latency_sec": None,
            "lpips": None,
            "kid": None,
            "fid": None,
            "cmmd": None,
            "dinov2_distance": None,
            "clip_score": None,
            "aesthetic_score": None,
            "haar_hf_ratio": None,
            "exterior_psnr_db": None,
            "exterior_ssim": None,
            "exterior_edge_retention": None,
            "bootstrap_ci95": {},
        }

    return {
        "metadata": {
            "eval_timestamp": "PENDING_SERVER_EVAL_RUN",
            "git_commit": "PENDING_SERVER_EVAL_RUN",
            "checkpoint_id": "checkpoints/qwen_image21_lora",
            "checkpoint_sha256": "PENDING_SERVER_EVAL_RUN",
            "synthetic": False,
            "synthetic_template": True,
            "eval_engine": "scripts/eval/run_evaluation.py v2.0",
            "eval_dataset_samples": None,
            "target_gpu": "NVIDIA RTX A6000 Ada (48GB) / RTX 4070 (12GB)",
        },
        "profiles": {
            "enterprise_a6000": _empty_profile(),
            "consumer_12gb": _empty_profile(),
        },
        "ablations": {
            "ablation_a_simplex": {
                "neuro_symbolic_simplex": {"iou": None, "overlap_pct": None, "oob_pct": None, "latency_ms": None, "vram_mb": 0},
            },
            "ablation_b_adapter": {
                "attn_mlp_canonical": {"modules": 224, "params_m": None, "aesthetic": None, "cer": None, "iou": None},
            },
            "ablation_c_precision": {
                "qdora_parity": {"base_dtype": "NF4", "adapter_dtype": "QDoRA (NF4+BF16)", "cer": None, "aesthetic": None, "vram_gb": None},
            },
            "ablation_d_ode_steps": {
                "preview_euler_6": {"solver": "First-Order Euler", "steps": 6, "latency_s": None, "iou": None, "cer": None},
                "flowedit_8": {"solver": "Differential FlowEdit", "steps": 8, "latency_s": None, "iou": None, "cer": None},
                "publication_midpoint_40": {"solver": "Second-Order Midpoint", "steps": 40, "latency_s": None, "iou": None, "cer": None},
            },
            "ablation_e_multi_turn_lock": {
                "turn_10": {"s_lock": None, "seam_grad": None, "intent_drift": None},
            },
        },
    }


def _resolve_metric(metrics: dict[str, Any], primary: str, aliases: tuple[str, ...]) -> float | None:
    for key in (primary, *aliases):
        val = metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def verify_hypotheses(eval_data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validation of empirical metrics against pre-registered hypothesis bounds."""
    all_passed = True
    verdicts: list[str] = []
    meta = eval_data.get("metadata", {}) or {}

    if bool(meta.get("synthetic")) or bool(meta.get("synthetic_template")):
        return False, ["  [FAIL] Metadata marks evaluation payload as synthetic or unpopulated template."]

    ckpt_sha = str(meta.get("checkpoint_sha256") or "").strip()
    if not ckpt_sha or ckpt_sha.upper().startswith("PENDING"):
        return False, ["  [FAIL] checkpoint_sha256 is missing or PENDING; run GPU evaluation first."]

    profiles = eval_data.get("profiles", {})
    if not profiles and isinstance(eval_data, dict):
        profiles = {
            k: v for k, v in eval_data.items()
            if isinstance(v, dict) and any(m in v for m in ("layout_iou", "kid_mean", "kid", "lpips_mean", "lpips", "ocr_readability"))
        }
    if not profiles:
        log.warning("No profiles found in evaluation data!")
        return False, ["  [FAIL] No evaluation profiles found in input payload."]

    for profile_name, metrics in profiles.items():
        verdicts.append(f"\n--- Hypothesis Validation for Profile: {profile_name} ---")
        for req_key in REQUIRED_HYPOTHESIS_METRICS:
            spec = PRE_REGISTERED_THRESHOLDS[req_key]
            if _resolve_metric(metrics, req_key, spec["aliases"]) is None:
                all_passed = False
                verdicts.append(f"  [FAIL] {spec['name']} ({req_key}): missing or null (fail-closed)")

        for metric_key, spec in PRE_REGISTERED_THRESHOLDS.items():
            val = _resolve_metric(metrics, metric_key, spec["aliases"])
            if val is None:
                continue
            bound = spec["bound"]
            direction = spec["direction"]
            passed = (direction == ">=" and val >= bound) or (direction == "<=" and val <= bound)
            status_str = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False
            verdicts.append(
                f"  [{status_str}] {spec['name']}: measured={val:.4f} {direction} bound={bound:.4f}"
            )

    return all_passed, verdicts


def generate_evaluation_receipt(eval_data: dict[str, Any], passed: bool, verdicts: list[str]) -> dict[str, Any]:
    """Generates an immutable cryptographic receipt for empirical findings."""
    raw_bytes = json.dumps(eval_data, sort_keys=True).encode("utf-8")
    receipt_hash = hashlib.sha256(raw_bytes).hexdigest()

    return {
        "receipt_version": "krivex.evaluation.receipt.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evaluation_data_sha256": receipt_hash,
        "all_hypotheses_validated": passed,
        "pre_registered_bounds_verified": len(PRE_REGISTERED_THRESHOLDS),
        "validation_log": verdicts,
        "metadata": eval_data.get("metadata", {}),
    }


def _fmt_num(val: Any, fmt: str, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"**{format(float(val), fmt)}{suffix}**"
    return "---"


def format_table_11_1_rows(eval_data: dict[str, Any]) -> tuple[str, str]:
    """Formats Table 11.1 Empirical rows without inventing fallback defaults."""
    p_ent = eval_data.get("profiles", {}).get("enterprise_a6000", {}) or eval_data.get("profiles", {}).get("48gb", {})
    p_con = eval_data.get("profiles", {}).get("consumer_12gb", {}) or eval_data.get("profiles", {}).get("12gb", {})

    def _row(label: str, p: dict[str, Any], pad: str = "") -> str:
        return (
            f"| *{label}*{pad}| "
            f"{_fmt_num(p.get('layout_iou'), '.3f')} | "
            f"{_fmt_num(p.get('overlap_pct'), '.1f', '%')} | "
            f"{_fmt_num(p.get('oob_pct'), '.1f', '%')} | "
            f"{_fmt_num(_resolve_metric(p, 'typographic_cer', ('ocr_cer',)), '.3f')} | "
            f"{_fmt_num(_resolve_metric(p, 'lock_retention', ('lock_preservation',)), '.3f')} | "
            f"{_fmt_num(p.get('intent_drift'), '.3f')} | "
            f"{_fmt_num(p.get('swap_latency_sec'), '.1f', ' s')} |"
        )

    return (
        _row("Krivex Empirical Run (Enterprise A6000)", p_ent),
        _row("Krivex Empirical Run (Consumer 12GB)", p_con, " "),
    )


def update_paper_content(paper_text: str, eval_data: dict[str, Any]) -> str:
    """Updates [Post-Training] / [Pending GPU Eval Receipt] placeholders using real measured numbers only."""
    ent_row, con_row = format_table_11_1_rows(eval_data)

    # 1. Update Table 11.1
    table_11_1_pattern = (
        r"\| \*Krivex Empirical Run \(Enterprise A6000\)\*\|.*?\n"
        r"\| \*Krivex Empirical Run \(Consumer 12GB\)\* \|.*?(?=\n\n|\n#)"
    )
    replacement_11_1 = f"{ent_row}\n{con_row}"
    new_paper_text = re.sub(table_11_1_pattern, replacement_11_1, paper_text)

    # 2. Update Ablation A row
    ab_a = eval_data.get("ablations", {}).get("ablation_a_simplex", {}).get("neuro_symbolic_simplex", {})
    ab_a_row = (
        f"| *Empirical Post-Training Validation* | "
        f"{_fmt_num(ab_a.get('iou'), '.3f')} | "
        f"{_fmt_num(ab_a.get('overlap_pct'), '.1f', '%')} | "
        f"{_fmt_num(ab_a.get('oob_pct'), '.1f', '%')} | "
        f"{_fmt_num(ab_a.get('latency_ms'), '.1f', ' ms')} | "
        f"{_fmt_num(ab_a.get('vram_mb'), '.0f', ' MB (CPU SIMD)')}|"
    )
    new_paper_text = re.sub(
        r"\| \*Empirical Post-Training Validation\* \| \*\[(?:Post-Training|Pending[^\]]*)\].*?\|",
        ab_a_row,
        new_paper_text,
    )

    # 3. Update Ablation B row
    ab_b = eval_data.get("ablations", {}).get("ablation_b_adapter", {}).get("attn_mlp_canonical", {})
    ab_b_row = (
        f"| *Empirical Post-Training Validation* | *224* | *48.2 M* | "
        f"{_fmt_num(ab_b.get('aesthetic'), '.3f')} | "
        f"{_fmt_num(ab_b.get('cer'), '.3f')} | "
        f"{_fmt_num(ab_b.get('iou'), '.3f')} |"
    )
    new_paper_text = re.sub(
        r"\| \*Empirical Post-Training Validation\* \| \*224\* \| \*48\.2 M\* \| \*\[(?:Post-Training|Pending[^\]]*)\].*?\|",
        ab_b_row,
        new_paper_text,
    )

    # 4. Update Ablation C row
    ab_c = eval_data.get("ablations", {}).get("ablation_c_precision", {}).get("qdora_parity", {})
    ab_c_row = (
        f"| *Empirical Post-Training Validation* | *NF4* | *QDoRA* | "
        f"{_fmt_num(ab_c.get('cer'), '.3f')} | "
        f"{_fmt_num(ab_c.get('aesthetic'), '.3f')} | "
        f"{_fmt_num(ab_c.get('vram_gb'), '.1f', ' GB')} |"
    )
    new_paper_text = re.sub(
        r"\| \*Empirical Post-Training Validation\* \| \*NF4\* \| \*QDoRA\* \| \*\[(?:Post-Training|Pending[^\]]*)\].*?\|",
        ab_c_row,
        new_paper_text,
    )

    # 5. Update Ablation D rows
    ab_d = eval_data.get("ablations", {}).get("ablation_d_ode_steps", {})
    e_d1 = ab_d.get("preview_euler_6", {})
    e_d2 = ab_d.get("flowedit_8", {})
    e_d3 = ab_d.get("publication_midpoint_40", {})

    ab_d_replacement = (
        f"| *Empirical Validation (Euler-6)* | First-Order Euler | 6 | "
        f"{_fmt_num(e_d1.get('latency_s'), '.2f', 's')} | {_fmt_num(e_d1.get('iou'), '.3f')} | {_fmt_num(e_d1.get('cer'), '.3f')} |\n"
        f"| *Empirical Validation (FlowEdit-8)*| Differential FlowEdit | 8 | "
        f"{_fmt_num(e_d2.get('latency_s'), '.2f', 's')} | {_fmt_num(e_d2.get('iou'), '.3f')} | {_fmt_num(e_d2.get('cer'), '.3f')} |\n"
        f"| *Empirical Validation (Midpoint-40)*| Second-Order Midpoint| 40 | "
        f"{_fmt_num(e_d3.get('latency_s'), '.2f', 's')} | {_fmt_num(e_d3.get('iou'), '.3f')} | {_fmt_num(e_d3.get('cer'), '.3f')} |"
    )
    ab_d_pattern = (
        r"\| \*Empirical Validation \(Euler-6\)\*.*?\|.*?\n"
        r"\| \*Empirical Validation \(FlowEdit-8\)\*.*?\|.*?\n"
        r"\| \*Empirical Validation \(Midpoint-40\)\*.*?\|.*?"
    )
    new_paper_text = re.sub(ab_d_pattern, ab_d_replacement, new_paper_text)

    # 6. Update Ablation E row from measured turn_10 telemetry
    ab_e = eval_data.get("ablations", {}).get("ablation_e_multi_turn_lock", {}).get("turn_10", {})
    ab_e_row = (
        f"| *Post-Training 10-Turn Evaluation* | *Standardized Multi-Turn Benchmark Track* | "
        f"{_fmt_num(ab_e.get('s_lock'), '.4f')} | {_fmt_num(ab_e.get('seam_grad'), '.3f')} | {_fmt_num(ab_e.get('intent_drift'), '.3f')} |"
    )
    new_paper_text = re.sub(
        r"\| \*Post-Training 10-Turn Evaluation\* \| \*Standardized Multi-Turn Benchmark Track\* \| \*\[(?:Post-Training|Pending[^\]]*)\].*?\|",
        ab_e_row,
        new_paper_text,
    )

    return new_paper_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("eval_results/eval_comparison.json"),
                        help="Path to evaluation JSON input.")
    parser.add_argument("--paper-path", type=Path, default=Path("docs/RESEARCH_PAPER.md"),
                        help="Path to the research paper markdown.")
    parser.add_argument("--output-receipt", type=Path, default=Path("eval_results/evaluation_receipt.json"),
                        help="Path to save evaluation receipt.")
    parser.add_argument("--generate-template", action="store_true",
                        help="Generate a blank template evaluation JSON.")
    parser.add_argument("--output", type=Path, default=Path("eval_results/eval_template.json"),
                        help="Output path for template generation.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate metrics and display changes without writing to paper.")
    parser.add_argument("--apply", action="store_true",
                        help="Apply verified empirical results to the research paper.")

    args = parser.parse_args()

    if args.generate_template:
        template = generate_evaluation_template()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(template, indent=2))
        log.info("Generated evaluation template at: %s", args.output)
        return 0

    if not args.input.exists():
        log.error("Input evaluation file does not exist: %s", args.input)
        log.info("Run with --generate-template to produce a sample input.")
        return 1

    try:
        eval_data = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as e:
        log.error("Failed to parse evaluation JSON: %s", e)
        return 1

    # Verify hypotheses
    passed, verdicts = verify_hypotheses(eval_data)
    for v in verdicts:
        print(v)

    if not passed:
        log.warning("WARNING: One or more pre-registered hypotheses failed target bounds!")
    else:
        log.info("ALL pre-registered empirical hypotheses satisfied!")

    # Write evaluation receipt
    receipt = generate_evaluation_receipt(eval_data, passed, verdicts)
    args.output_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.output_receipt.write_text(json.dumps(receipt, indent=2))
    log.info("Evaluation receipt written to: %s", args.output_receipt)

    if args.apply:
        if not passed:
            log.error("Refusing --apply: fail-closed hypothesis verification failed on %s", args.input)
            return 2
        if not args.paper_path.exists():
            log.error("Paper path does not exist: %s", args.paper_path)
            return 1

        paper_text = args.paper_path.read_text(encoding="utf-8")
        updated_text = update_paper_content(paper_text, eval_data)

        if updated_text == paper_text:
            log.warning("No changes applied to paper (placeholders may already have been updated).")
        else:
            args.paper_path.write_text(updated_text, encoding="utf-8")
            log.info("Successfully updated empirical tables in: %s", args.paper_path)

    elif args.dry_run:
        log.info("Dry run complete. Use --apply to patch docs/RESEARCH_PAPER.md.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

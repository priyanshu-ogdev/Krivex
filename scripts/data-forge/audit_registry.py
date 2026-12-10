"""Produce a deterministic, read-only audit receipt for the Data-Forge registry.

This command never downloads data or changes the workspace. It is intended to
be run before a fetch and committed alongside a research run receipt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="data-forge/configs/datasets.yaml")
    parser.add_argument("--pipeline", default="data-forge/configs/pipeline.yaml")
    parser.add_argument("--models", default="data-forge/configs/models.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any policy, pin, stage-ordering, or schema integrity violation exists.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "data-forge" / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_forge.config import load_config
    from data_forge.orchestrator import validate_stage_ordering
    from data_forge.stages.s00_manifest_planning import _production_preflight
    from verify_schemas import MODELS, compare

    config = load_config(args.pipeline, args.models, args.datasets)
    enabled = {key: spec for key, spec in config.datasets.items() if spec.enabled}
    disabled = {key: spec for key, spec in config.datasets.items() if not spec.enabled}
    unpinned_enabled = sorted(
        key
        for key, spec in enabled.items()
        if spec.source_type in {"huggingface", "github"} and spec.immutable_revision() is None
    )
    eval_training_leakage = sorted(
        key for key, spec in enabled.items() if spec.eval_only and spec.training_eligible
    )
    stage_order_violations = validate_stage_ordering()
    schemas_dir = Path(args.pipeline).resolve().parent / "schemas"
    schema_mismatches: dict[str, list[str]] = {}
    for fname, model_cls in MODELS.items():
        sp = schemas_dir / fname
        if not sp.is_file():
            schema_mismatches[fname] = [f"missing schema file {sp}"]
            continue
        probs = compare(fname, json.loads(sp.read_text(encoding="utf-8")), model_cls.model_json_schema())
        if probs:
            schema_mismatches[fname] = probs

    policy_violations = config.training_policy_violations()
    registry_complete = bool(
        not policy_violations
        and not unpinned_enabled
        and not eval_training_leakage
        and not stage_order_violations
        and not schema_mismatches
    )
    receipt = {
        "datasets_config": str(Path(args.datasets)),
        "enabled_sources": sorted(enabled),
        "disabled_sources": sorted(disabled),
        "eval_only_sources": sorted(key for key, spec in enabled.items() if spec.eval_only),
        "training_eligible_sources": sorted(
            key for key, spec in enabled.items() if spec.training_eligible
        ),
        "policy_violations": policy_violations,
        "unpinned_enabled_sources": unpinned_enabled,
        "eval_training_leakage": eval_training_leakage,
        "stage_order_violations": stage_order_violations,
        "schema_mismatches": schema_mismatches,
        "effective_image_records": sum(
            spec.storage_relevant_record_count() for spec in enabled.values()
        ),
        "effective_preference_pairs": sum(
            spec.preference_pair_relevant_count() for spec in enabled.values()
        ),
        "preflight_blockers": _production_preflight(config),
        "network_fetch_allowed": bool(enabled),
        "training_export_ready": not policy_violations
        and any(spec.training_eligible for spec in enabled.values()),
        "registry_complete": registry_complete,
    }
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    if args.strict and (not registry_complete or not receipt["training_export_ready"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

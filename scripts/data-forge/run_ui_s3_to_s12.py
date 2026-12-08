"""Focused Stage 3 -> 12 UI/Design pipeline runner for the 48-hour SLA.

Pre-budgets strictly over-capped doclaynet records while preserving 100% of
seeclick_web (~21% Stage 3 pass rate) and scarce Mobile/Web/Desktop/Slides/Crello
records, then executes Stages 3 through 12 via Orchestrator(resume=True).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data-forge" / "src"))

from data_forge.config import load_config
from data_forge.data.prebudget import prebudget_deduped_sources
from data_forge.inference.engine import ModelEngine
from data_forge.logging_setup import setup_logging
from data_forge.manifest import Manifest
from data_forge.orchestrator import Orchestrator

UI_VLM_STAGES = [
    "s03_quality",
    "s03_5_pii_scrub",
    "s04_safety",
    "s04_5_escalation",
    "s05_recaption",
    "s05_ocr_enrichment",
    "s06_structure",
    "s05_5_pii_text_redact",
]

UI_EXPORT_STAGES = [
    "s07_routing",
    "s08_encoding",
    "s09_heldout",
    "s10_audit",
    "s12_model_data_export",
]

UI_PIPELINE_STAGES = UI_VLM_STAGES + UI_EXPORT_STAGES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--doclaynet-cap",
        type=int,
        default=11000,
        help="Max deduped doclaynet records to advance into Stage 3 (export_sample_cap=4500).",
    )
    parser.add_argument(
        "--seeclick-cap",
        type=int,
        default=0,
        help="Optional deduped cap for seeclick_web (0 keeps all deduped records).",
    )
    parser.add_argument(
        "--skip-prebudget",
        action="store_true",
        help="Skip pre-budgeting step and execute Stages 3..12 directly.",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> None:
    cfg = load_config(
        pipeline_yaml=REPO_ROOT / "data-forge" / "configs" / "pipeline.yaml",
        models_yaml=REPO_ROOT / "data-forge" / "configs" / "models.yaml",
        datasets_yaml=REPO_ROOT / "data-forge" / "configs" / "datasets.yaml",
    )
    setup_logging(cfg.resolved_paths["logs"])
    manifest = Manifest(cfg.data_root / "manifests" / "manifest.db")
    try:
        if not args.skip_prebudget:
            caps: dict[str, int] = {}
            if args.doclaynet_cap > 0:
                caps["doclaynet"] = args.doclaynet_cap
            if args.seeclick_cap > 0:
                caps["seeclick_web"] = args.seeclick_cap
            if caps:
                prebudget_summary = prebudget_deduped_sources(manifest, caps)
                print("PREBUDGET_SUMMARY:", json.dumps(prebudget_summary), flush=True)

        orchestrator = Orchestrator(cfg, manifest)
        # Keep Tier-1 VLM resident through Stage 5.5 (so Stage 4.5 attaches cleanly without 27B reload),
        # then release VRAM completely before Stage 8 VAE encoding and Stage 10 audit.
        async with ModelEngine.vllm_session(cfg, "tier1"):
            await orchestrator.execute_pipeline(stages_filter=UI_VLM_STAGES, resume=True)
        await orchestrator.execute_pipeline(stages_filter=UI_EXPORT_STAGES, resume=True)
    finally:
        manifest.close()


def main() -> None:
    args = parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()

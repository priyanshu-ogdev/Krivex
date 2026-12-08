"""Focused Stage 3 -> 12 UI/Design pipeline runner for the 48-hour SLA.

Pre-budgets strictly over-capped doclaynet/crello deduped records while preserving
100% of seeclick_web (~21% Stage 3 pass rate) and scarce Mobile/Web/Desktop/Slides
records, monitors live GPU/CPU/RAM telemetry every 30s, and runs Stages 3 through 12
via Orchestrator(resume=True).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import psutil
import subprocess
import sys
import threading
import time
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


def _start_telemetry_thread(stop_event: threading.Event, interval_s: float = 30.0) -> threading.Thread:
    smi_cands = glob.glob(r"C:\Windows\System32\DriverStore\FileRepository\nv*\nvidia-smi.exe")
    smi_exe = smi_cands[0] if smi_cands else "nvidia-smi"

    def _worker() -> None:
        psutil.cpu_percent(interval=None)
        while not stop_event.wait(interval_s):
            try:
                cpu = psutil.cpu_percent(interval=1.0)
                vm = psutil.virtual_memory()
                gpu_line = subprocess.run(
                    [
                        smi_exe,
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
                print(
                    f"[TELEMETRY] CPU={cpu:.1f}% RAM={vm.used/1e9:.1f}/{vm.total/1e9:.1f}GB ({vm.percent:.1f}%) GPU=[{gpu_line}]",
                    flush=True,
                )
            except Exception as exc:
                print(f"[TELEMETRY_ERR] {exc}", flush=True)

    t = threading.Thread(target=_worker, daemon=True, name="PipelineTelemetry")
    t.start()
    return t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--doclaynet-cap",
        type=int,
        default=7500,
        help="Max deduped doclaynet records to advance into Stage 3 (export_sample_cap=4500).",
    )
    parser.add_argument(
        "--crello-cap",
        type=int,
        default=5600,
        help="Max remaining deduped crello records to advance into Stage 3 (on top of already-scored crello rows; export_sample_cap=8500).",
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
    stop_mon = threading.Event()
    mon_t = _start_telemetry_thread(stop_mon)
    t0 = time.monotonic()
    try:
        if not args.skip_prebudget:
            caps: dict[str, int] = {}
            if args.doclaynet_cap > 0:
                caps["doclaynet"] = args.doclaynet_cap
            if args.crello_cap > 0:
                caps["crello"] = args.crello_cap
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
        stop_mon.set()
        mon_t.join(timeout=3.0)
        manifest.close()
        print(f"UI_PIPELINE_DONE elapsed={time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    args = parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()

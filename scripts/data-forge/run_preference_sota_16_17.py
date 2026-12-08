"""SOTA End-to-End Preference Pipeline Runner (Stages 1.6 -> 1.7 -> DPO Sync -> Stage 2 Repair).

Orchestrates the single-GPU memory lifecycle cleanly:
  1. Phase A (~49 GB free VRAM): Loads CLIP-ViT-L/14-336 via ModelEngine.clip_session(),
     runs PreferenceSotaScreener (external_eval firewall, near-identical pair pruning,
     symmetric semantic dedup, and CalibratedCLIPSafetyProbe calibrated strictly at
     >=99.5% unsafe recall on existing Qwen3.5-9B verdicts), then unloads CLIP.
  2. Phase B (44.3 GB VRAM): Starts Qwen/Qwen3.5-9B via ModelEngine.vllm_session(),
     executes PreferencePairsStage (Stage 1.6) with zero-barrier continuous batching and
     shared in-memory JPEG payloads, then reuses the warm VLM + cache directly for
     PreferencePairPIIStage (Stage 1.7), then unloads vLLM cleanly.
  3. Phase C (CPU): Runs sync_dpo_pairs to populate data/krivex_preference_pairs.db.
  4. Phase D (Optional Stage 2 Repair): Runs `run_ui_s3_to_s12.py --repair-stage2 --stage2-only`
     to align FAISS index vectors before Stage 3 resumes.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

if sys.platform != "win32":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("data-forge/src", "training/src", "inference/src"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_forge.config import load_config
from data_forge.data.preference_sota import PreferenceSotaScreener
from data_forge.inference.engine import ModelEngine
from data_forge.logging_setup import setup_logging
from data_forge.manifest import Manifest
from data_forge.stages.s01_6_preference_pairs import PreferencePairsStage
from data_forge.stages.s01_7_preference_pair_pii import PreferencePairPIIStage


def _summarize_preference_dir(pref_root: Path, label: str) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for ds in ("pickapic_v2", "hpdv2"):
        ds_dir = pref_root / ds
        if not ds_dir.is_dir():
            continue
        files = [Path(e.path) for e in os.scandir(ds_dir) if e.is_file() and e.name.endswith(".json")]
        c_dedup, c_safe, c_rej, c_pii, c_tpii = Counter(), Counter(), Counter(), Counter(), Counter()
        for fp in files:
            m = json.loads(fp.read_bytes())
            c_dedup[str(m.get("dedup_status"))] += 1
            c_safe[str(m.get("safety_tier"))] += 1
            if m.get("safety_rejected"):
                c_rej[str(m.get("safety_rejected"))] += 1
            c_pii[str(m.get("pii_scrubbed"))] += 1
            c_tpii[str(m.get("text_pii_scrubbed"))] += 1
        summary[ds] = {
            "total": len(files),
            "dedup": dict(c_dedup),
            "safety": dict(c_safe),
            "rejected": dict(c_rej),
            "face_pii": dict(c_pii),
            "text_pii": dict(c_tpii),
        }
        print(f"VALIDATION[{label}][{ds}]: {json.dumps(summary[ds])}", flush=True)
    return summary


async def _async_main(args: argparse.Namespace) -> None:
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        io_workers = min(48, max(24, (os.cpu_count() or 8) * 2))
        loop.set_default_executor(
            concurrent.futures.ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="krivex-pref-io")
        )

    cfg = load_config(
        pipeline_yaml=REPO_ROOT / "data-forge" / "configs" / "pipeline.yaml",
        models_yaml=REPO_ROOT / "data-forge" / "configs" / "models.yaml",
        datasets_yaml=REPO_ROOT / "data-forge" / "configs" / "datasets.yaml",
    )
    setup_logging(cfg.resolved_paths["logs"])
    t0 = time.monotonic()

    if not args.skip_clip_sota:
        print("=== PHASE A: CLIP SOTA SCREEN & CALIBRATED SAFETY CASCADE ===", flush=True)
        t_clip = time.monotonic()
        screener = PreferenceSotaScreener(
            eval_overlap_threshold=float(cfg.get_stage("s02_dedup").get("eval_overlap_threshold", 0.90)),
            embedding_batch_size=int(cfg.get_stage("s02_dedup").get("embedding_batch_size", 512)),
            aspect_preserving=bool(cfg.get_stage("s02_dedup").get("aspect_preserving", True)),
        )
        async with ModelEngine.clip_session(cfg) as clip_eng:
            sota_res = screener.run(
                cfg,
                clip_model=clip_eng.clip_model,
                clip_processor=clip_eng.clip_processor,
            )
        print(
            f"PHASE_A_SOTA_DONE elapsed={time.monotonic() - t_clip:.1f}s result={json.dumps({k: (v.__dict__ if hasattr(v, '__dict__') else v) for k, v in sota_res.__dict__.items() if k != 'rejected_files'})}",
            flush=True,
        )

    manifest = Manifest(cfg.resolved_paths["manifests"] / "manifest.db")
    try:
        async with ModelEngine.vllm_session(cfg, "tier1") as engine:
            print("=== PHASE B1: STAGE 1.6 (s01_6_preference_pairs) ===", flush=True)
            t16 = time.monotonic()
            res16 = await PreferencePairsStage().run(manifest, cfg, [], engine=engine)
            print(
                f"STAGE_1_6_DONE elapsed={time.monotonic() - t16:.1f}s processed={res16.records_processed} failed={res16.records_failed} excluded={res16.records_excluded} meta={json.dumps(res16.metadata)}",
                flush=True,
            )
            _summarize_preference_dir(cfg.resolved_paths["preference_pairs"], "post_s1_6")

            if not args.skip_s17:
                print("=== PHASE B2: STAGE 1.7 (s01_7_preference_pair_pii) ===", flush=True)
                t17 = time.monotonic()
                res17 = await PreferencePairPIIStage().run(manifest, cfg, [], engine=engine)
                print(
                    f"STAGE_1_7_DONE elapsed={time.monotonic() - t17:.1f}s processed={res17.records_processed} failed={res17.records_failed} meta={json.dumps(res17.metadata)}",
                    flush=True,
                )
                _summarize_preference_dir(cfg.resolved_paths["preference_pairs"], "post_s1_7")
    finally:
        manifest.close()

    if not args.skip_sync and not args.skip_s17:
        print("=== PHASE C: DPO TRAINING BRIDGE SYNC ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REPO_ROOT / "scripts" / "data-forge" / "sync_to_training.py"),
                "--no-polish",
                "--no-sketch-256",
                "--no-sketch-512",
            ],
            check=True,
        )

    if args.repair_stage2:
        print("=== PHASE D: STAGE 2 FAISS & EVAL FIREWALL REPAIR (--stage2-only) ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REPO_ROOT / "scripts" / "data-forge" / "run_ui_s3_to_s12.py"),
                "--repair-stage2",
                "--stage2-only",
            ],
            check=True,
        )

    print(f"PREFERENCE_SOTA_PIPELINE_COMPLETE total_elapsed={time.monotonic() - t0:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-clip-sota", action="store_true", help="Skip Phase A CLIP SOTA screening/cascade.")
    parser.add_argument("--skip-s17", action="store_true", help="Halt after Stage 1.6 without running Stage 1.7.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip syncing DPO pairs to training SQLite DB.")
    parser.add_argument(
        "--repair-stage2",
        action="store_true",
        help="Run Stage 2 FAISS index rebuild (--repair-stage2 --stage2-only) after vLLM unloads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(_async_main(parse_args()))

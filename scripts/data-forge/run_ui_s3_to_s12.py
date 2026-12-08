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

UI_PHASE2_STAGES = [
    "s03_quality",
    "s03_5_pii_scrub",
    "s04_safety",
]

UI_STAGE5_TO_6_STAGES = [
    "s05_recaption",
    "s06_structure",
    "s05_ocr_enrichment",
    "s05_5_pii_text_redact",
]

UI_VLM_STAGES = UI_PHASE2_STAGES + UI_STAGE5_TO_6_STAGES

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
        help="Skip pre-budgeting step and execute stages directly.",
    )
    parser.add_argument(
        "--phase2-only",
        action="store_true",
        help="Execute only streamlined Phase 2 (s03 -> s03_5 -> s04) and halt cleanly before Stage 5.",
    )
    parser.add_argument(
        "--from-stage5",
        action="store_true",
        help="Resume strictly from Stage 5 through Stage 12 export (s05..s12), skipping Phase 2.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Execute only downstream non-VLM stages (s07 -> s08 -> s09 -> s10 -> s12).",
    )
    parser.add_argument(
        "--with-escalation",
        action="store_true",
        help="Opt-in to include s04_5_escalation (Tier-2 review) when running Phase 2 or full VLM stages.",
    )
    parser.add_argument(
        "--skip-escalation",
        action="store_true",
        help="Legacy no-op alias (s04_5_escalation is now skipped by default unless --with-escalation is passed).",
    )
    parser.add_argument(
        "--rescue-false-excl",
        action="store_true",
        help="Reset non-banned doclaynet/crello rows falsely marked defect_non_design_content/legacy_design_era back to deduped before running.",
    )
    parser.add_argument(
        "--rescue-curated-ui",
        action="store_true",
        help="Reset figma2code rows with AR<=4.0 (excluded as extreme_aspect_ratio) and complete android_control placeholder/overlay screens back to deduped.",
    )
    parser.add_argument(
        "--expand-windows-desktop",
        action="store_true",
        help="Scan unpacked os_atlas_desktop_windows files up to configured sample_size, insert net-new rows, and run Stage 2 CLIP dedup.",
    )
    return parser.parse_args()


def _rescue_false_phase2_exclusions(manifest: Manifest) -> dict[str, int]:
    """Restore clean doclaynet (non-banned categories) & crello records mis-rejected before domain calibration."""
    cur = manifest._conn.cursor()
    res_doc = cur.execute(
        """
        UPDATE records
        SET status = 'deduped',
            exclusion_reason = NULL,
            aesthetic_score = NULL,
            quality_output_json = NULL,
            safety_tier = NULL,
            safety_output_json = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE source_dataset = 'doclaynet'
          AND status = 'excluded_low_quality'
          AND exclusion_reason IN ('defect_non_design_content', 'legacy_design_era')
          AND LOWER(COALESCE(source_caption, '')) NOT IN ('scientific_articles', 'patents', 'laws_and_regulations')
        """
    ).rowcount
    res_crello = cur.execute(
        """
        UPDATE records
        SET status = 'deduped',
            exclusion_reason = NULL,
            aesthetic_score = NULL,
            quality_output_json = NULL,
            safety_tier = NULL,
            safety_output_json = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE source_dataset = 'crello'
          AND status = 'excluded_low_quality'
          AND exclusion_reason IN ('defect_non_design_content', 'legacy_design_era')
        """
    ).rowcount
    manifest._conn.commit()
    return {"doclaynet_rescued": res_doc, "crello_rescued": res_crello}


def _rescue_curated_ui_exclusions(manifest: Manifest) -> dict[str, int]:
    """Restore clean vertical figma2code UIs (<=4:1) and complete android_control screens flagged only for overlay/placeholder."""
    cur = manifest._conn.cursor()
    res_figma = cur.execute(
        """
        UPDATE records
        SET status = 'deduped',
            exclusion_reason = NULL,
            aesthetic_score = NULL,
            quality_output_json = NULL,
            safety_tier = NULL,
            safety_output_json = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE source_dataset = 'figma2code'
          AND status = 'excluded_low_quality'
          AND exclusion_reason = 'extreme_aspect_ratio'
          AND COALESCE(image_width, 0) > 0
          AND COALESCE(image_height, 0) > 0
          AND (1.0 * MAX(image_width, image_height) / MAX(1, MIN(image_width, image_height))) <= 4.0
        """
    ).rowcount
    res_android = cur.execute(
        """
        UPDATE records
        SET status = 'deduped',
            exclusion_reason = NULL,
            aesthetic_score = NULL,
            quality_output_json = NULL,
            safety_tier = NULL,
            safety_output_json = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE source_dataset = 'android_control'
          AND status = 'excluded_low_quality'
          AND exclusion_reason = 'defect_broken_layout'
          AND COALESCE(aesthetic_score, 0.0) >= 0.55
          AND COALESCE(quality_output_json, '') NOT LIKE '%"is_complete_ui": false%'
          AND COALESCE(quality_output_json, '') NOT LIKE '%"is_complete_ui":false%'
          AND (
            LOWER(COALESCE(quality_output_json, '')) LIKE '%placeholder_content%'
            OR LOWER(COALESCE(quality_output_json, '')) LIKE '%unloaded_hero%'
            OR LOWER(COALESCE(quality_output_json, '')) LIKE '%system_overlay%'
          )
        """
    ).rowcount
    manifest._conn.commit()
    return {"figma2code_rescued": res_figma, "android_control_rescued": res_android}


async def _expand_local_windows_desktop(cfg: Any, manifest: Manifest, *, run_dedup: bool = True) -> dict[str, int]:
    """Ingest net-new unpacked os_atlas_desktop_windows files up to sample_size and dedup them via CLIP."""
    from data_forge.data.fetcher import DatasetFetcher
    from data_forge.stages.s02_dedup import DedupStage

    ds_key = "os_atlas_desktop_windows"
    spec = cfg.datasets.get(ds_key)
    if spec is None or not spec.enabled:
        return {"scanned": 0, "inserted": 0, "deduped": 0}

    dest = cfg.data_root / "raw" / ds_key
    fetcher = DatasetFetcher(cfg)
    if dest.is_dir() and any(dest.rglob("*.png")):
        scanned = fetcher._scan_downloaded_files(ds_key, dest, spec=spec)
    else:
        scanned = await fetcher.fetch_dataset(ds_key, spec)

    cur = manifest._conn.cursor()
    existing_files = {
        r[0] for r in cur.execute("SELECT source_file FROM records WHERE source_dataset=? AND source_file IS NOT NULL", (ds_key,)).fetchall()
    }
    existing_hashes = {
        r[0] for r in cur.execute("SELECT content_hash_sha256 FROM records WHERE source_dataset=? AND content_hash_sha256 IS NOT NULL", (ds_key,)).fetchall()
    }
    net_new: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for rec in scanned:
        sf = rec.get("source_file")
        sha = rec.get("content_hash_sha256")
        if sf and sf in existing_files:
            continue
        if sha and (sha in existing_hashes or sha in seen_hashes):
            continue
        if sha:
            seen_hashes.add(sha)
        net_new.append(rec)

    if not net_new:
        return {"scanned": len(scanned), "inserted": 0, "deduped": 0}

    manifest.bulk_create_records(net_new, source_dataset=ds_key, license_verified=True)
    rev = spec.immutable_revision() or spec.revision
    lic_json = json.dumps({
        "verified": True,
        "confidence": 1.0,
        "source_revision": rev,
        "provenance_url": spec.provenance_url,
        "license_url": spec.license_url,
        "rationale": f"Verified permissive dataset matching immutable datasets.yaml revision {rev}",
    })
    cur.execute(
        "UPDATE records SET license_output_json=? WHERE source_dataset=? AND license_output_json IS NULL",
        (lic_json, ds_key),
    )
    manifest._conn.commit()

    new_ids = [r[0] for r in cur.execute("SELECT id FROM records WHERE source_dataset=? AND status='fetched' ORDER BY id", (ds_key,)).fetchall()]
    deduped_cnt = 0
    if run_dedup and new_ids:
        async with ModelEngine.clip_session(cfg) as clip_eng:
            s2_res = await DedupStage().run(manifest, cfg, new_ids, engine=clip_eng)
            deduped_cnt = int((s2_res.metadata or {}).get("surviving_records", 0))
    return {"scanned": len(scanned), "inserted": len(new_ids), "deduped": deduped_cnt}


def _print_phase2_summary(manifest: Manifest) -> None:
    rows = manifest._conn.execute(
        """
        SELECT source_dataset, status, COUNT(*)
        FROM records
        WHERE status IN ('deduped', 'quality_scored', 'pii_scrubbed', 'safety_classified', 'excluded_low_quality', 'excluded_unsafe', 'excluded_pending_review')
        GROUP BY source_dataset, status
        ORDER BY source_dataset, COUNT(*) DESC
        """
    ).fetchall()
    summary: dict[str, dict[str, int]] = {}
    for ds, st, cnt in rows:
        summary.setdefault(ds, {})[st] = cnt
    print("PHASE2_SUMMARY:", json.dumps(summary, sort_keys=True), flush=True)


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
        if args.rescue_false_excl:
            rescue_summary = _rescue_false_phase2_exclusions(manifest)
            print("RESCUE_SUMMARY:", json.dumps(rescue_summary), flush=True)
        if args.rescue_curated_ui:
            curated_summary = _rescue_curated_ui_exclusions(manifest)
            print("RESCUE_CURATED_UI_SUMMARY:", json.dumps(curated_summary), flush=True)
        if args.expand_windows_desktop:
            win_summary = await _expand_local_windows_desktop(cfg, manifest, run_dedup=True)
            print("EXPAND_WINDOWS_SUMMARY:", json.dumps(win_summary), flush=True)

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
        use_escalation = bool(args.with_escalation and not args.skip_escalation)
        if args.phase2_only:
            p2_stages = list(UI_PHASE2_STAGES)
            if use_escalation:
                p2_stages.append("s04_5_escalation")
            async with ModelEngine.vllm_session(cfg, "tier1"):
                await orchestrator.execute_pipeline(stages_filter=p2_stages, resume=True)
            _print_phase2_summary(manifest)
            return

        if args.export_only:
            await orchestrator.execute_pipeline(stages_filter=UI_EXPORT_STAGES, resume=True)
            return

        if args.from_stage5:
            async with ModelEngine.vllm_session(cfg, "tier1"):
                await orchestrator.execute_pipeline(stages_filter=UI_STAGE5_TO_6_STAGES, resume=True)
            await orchestrator.execute_pipeline(stages_filter=UI_EXPORT_STAGES, resume=True)
            return

        # Keep Tier-1 VLM resident through Stage 5.5,
        # then release VRAM completely before Stage 8 VAE encoding and Stage 10 audit.
        vlm_stages = list(UI_PHASE2_STAGES) + (["s04_5_escalation"] if use_escalation else []) + list(UI_STAGE5_TO_6_STAGES)
        async with ModelEngine.vllm_session(cfg, "tier1"):
            await orchestrator.execute_pipeline(stages_filter=vlm_stages, resume=True)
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

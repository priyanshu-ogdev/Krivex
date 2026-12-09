"""Focused Stage 3 -> 12 UI/Design pipeline runner for the 48-hour SLA.

Pre-budgets strictly over-capped doclaynet/crello deduped records while preserving
100% of seeclick_web (~21% Stage 3 pass rate) and scarce Mobile/Web/Desktop/Slides
records, monitors live GPU/CPU/RAM telemetry every 30s, and runs Stages 3 through 12
via Orchestrator(resume=True).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import glob
import json
import os
import psutil
import subprocess
import sys
import threading
import time
from pathlib import Path

if sys.platform != "win32":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data-forge" / "src"))

from data_forge.config import load_config
from data_forge.data.prebudget import (
    prebudget_deduped_sources,
    prebudget_post_safety_sources,
)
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
        "--skip-post-s4-cap",
        action="store_true",
        help="Skip post-Stage-4 top-aesthetic trimming for datasets with export_sample_cap.",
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
    parser.add_argument(
        "--repair-stage2",
        action="store_true",
        help="Rescue cross-orientation/cross-AR false semantic_duplicates, rebuild FAISS index with aspect-preserving CLIP, and re-run Stage 2 dedup.",
    )
    parser.add_argument(
        "--stage2-only",
        action="store_true",
        help="Halt cleanly right after Stage 2 expansion/repair without launching Phase 2 VLM stages.",
    )
    parser.add_argument(
        "--rescue-false-borderline",
        action="store_true",
        help="Re-queue false borderline safety flags (demo financial/medical/social UI mockups & blurred-face warnings) plus doclaynet/figma2code false exclusions.",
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


def _rescue_false_borderline_and_docs(manifest: Manifest) -> dict[str, int]:
    """Re-queue false borderline safety triggers, figma2code placeholder/overlay mockups, and doclaynet void/artifact false positives."""
    cur = manifest._conn.cursor()
    res_fig_tags = cur.execute(
        """
        UPDATE records
        SET status = 'deduped',
            exclusion_reason = NULL,
            aesthetic_score = NULL,
            quality_output_json = NULL,
            safety_tier = NULL,
            safety_output_json = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE source_dataset IN ('figma2code', 'ui2app')
          AND status = 'excluded_low_quality'
          AND exclusion_reason = 'defect_broken_layout'
          AND COALESCE(aesthetic_score, 0.0) >= 0.65
          AND COALESCE(quality_output_json, '') NOT LIKE '%"is_complete_ui": false%'
          AND COALESCE(quality_output_json, '') NOT LIKE '%"is_complete_ui":false%'
          AND (
            LOWER(COALESCE(quality_output_json, '')) LIKE '%placeholder_content%'
            OR LOWER(COALESCE(quality_output_json, '')) LIKE '%unloaded_hero%'
            OR LOWER(COALESCE(quality_output_json, '')) LIKE '%system_overlay%'
          )
        """
    ).rowcount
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
          AND (
            (exclusion_reason = 'defect_empty_content' AND aesthetic_score IS NULL)
            OR (exclusion_reason = 'defect_broken_layout' AND LOWER(COALESCE(quality_output_json, '')) LIKE '%screenshot_artifact%')
          )
        """
    ).rowcount
    res_s4_border = cur.execute(
        """
        UPDATE records
        SET status = 'pii_scrubbed',
            safety_tier = NULL,
            safety_output_json = NULL,
            exclusion_reason = NULL,
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE status = 'safety_classified'
          AND safety_tier = 'borderline'
          AND (
            LOWER(COALESCE(safety_output_json, '')) LIKE '%"financial_data"%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%"medical_data"%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%"social_media%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%"political_content"%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%blurred face%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%face is blurred%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%paintball%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%greeting card%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%romantic%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%bare shoulders%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%shirtless%'
            OR LOWER(COALESCE(safety_output_json, '')) LIKE '%suggestive_content%'
          )
        """
    ).rowcount
    manifest._conn.commit()
    return {
        "figma_ui2app_mockups_rescued": res_fig_tags,
        "doclaynet_rescued": res_doc,
        "false_borderline_requeued": res_s4_border,
    }


def _finalize_unreviewed_borderline(manifest: Manifest) -> int:
    """Move unresolved Stage 4 borderline rows to excluded_pending_review when Tier-2 escalation is disabled."""
    cur = manifest._conn.cursor()
    moved = cur.execute(
        """
        UPDATE records
        SET status = 'excluded_pending_review',
            exclusion_reason = 'borderline_unreviewed_no_escalation',
            updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
        WHERE status = 'safety_classified'
          AND safety_tier = 'borderline'
        """
    ).rowcount
    if moved:
        manifest._conn.commit()
    return moved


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


async def _repair_stage2_and_rebuild(cfg: Any, manifest: Manifest) -> dict[str, int]:
    """Restore incompatible-AR semantic duplicates, re-verify eval firewall, rebuild active FAISS index cleanly, and re-run Stage 2."""
    import faiss
    import numpy as np
    from data_forge.data.dedup import DedupEngine, _aspect_ratios_compatible
    from data_forge.stages.s02_dedup import DedupStage, _cluster_dataset_groups, _load_or_build_eval_firewall

    s2_cfg = cfg.get_stage("s02_dedup")
    max_ar_diff = float(s2_cfg.get("max_aspect_ratio_diff", 1.35))
    aspect_preserving = bool(s2_cfg.get("aspect_preserving", True))
    batch_size = int(s2_cfg.get("embedding_batch_size", 512))
    eval_thresh = float(s2_cfg.get("eval_overlap_threshold", 0.90))
    group_thresh = float(s2_cfg.get("group_similarity_threshold", 0.88))

    cur = manifest._conn.cursor()
    dup_rows = cur.execute(
        """
        SELECT r1.id, r1.image_width, r1.image_height, r2.image_width, r2.image_height
        FROM records r1
        JOIN records r2 ON r1.duplicate_of = r2.id
        WHERE r1.status = 'excluded_duplicate'
          AND r1.exclusion_reason = 'semantic_duplicate'
          AND COALESCE(r1.image_width, 0) > 0 AND COALESCE(r1.image_height, 0) > 0
          AND COALESCE(r2.image_width, 0) > 0 AND COALESCE(r2.image_height, 0) > 0
        """
    ).fetchall()
    false_ids = [
        rid
        for rid, w1, h1, w2, h2 in dup_rows
        if not _aspect_ratios_compatible(w1 / h1, w2 / h2, max_ar_diff=max_ar_diff)
    ]
    for i in range(0, len(false_ids), 800):
        chunk = false_ids[i : i + 800]
        ph = ",".join("?" for _ in chunk)
        cur.execute(
            f"""
            UPDATE records
            SET status = 'fetched',
                duplicate_of = NULL,
                exclusion_reason = NULL,
                updated_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
            WHERE id IN ({ph})
            """,
            chunk,
        )
    if false_ids:
        manifest._conn.commit()

    # Rebuild FAISS index cleanly over active post-Stage-2 records and re-verify eval firewall
    active_rows = cur.execute(
        """
        SELECT id, image_path, content_hash_sha256
        FROM records
        WHERE status IN ('deduped', 'quality_scored', 'pii_scrubbed', 'safety_classified')
          AND image_path IS NOT NULL
        ORDER BY rowid ASC
        """
    ).fetchall()
    active_ids: list[str] = []
    active_paths: list[Path] = []
    active_hashes: list[str | None] = []
    for rid, rel_p, sha in active_rows:
        p = Path(str(rel_p).replace("\\", "/"))
        img_p = p if p.is_absolute() else (cfg.data_root / p)
        if img_p.is_file():
            active_ids.append(rid)
            active_paths.append(img_p)
            active_hashes.append(sha)

    manifests_dir = cfg.resolved_paths["manifests"]
    eval_root = cfg.resolved_paths["heldout"] / "external_eval"
    index_path = manifests_dir / "faiss_index.bin"
    eval_dupes_marked = 0
    groups_backfilled = 0
    clean_count = len(active_ids)

    async with ModelEngine.clip_session(cfg) as clip_eng:
        eval_hashes, eval_idx = _load_or_build_eval_firewall(
            eval_root,
            manifests_dir,
            clip_eng.clip_model,
            clip_eng.clip_processor,
            batch_size=min(batch_size, 256),
            aspect_preserving=aspect_preserving,
        )
        if active_paths:
            embs, valid_idx, _ = DedupEngine.generate_embeddings(
                image_paths=active_paths,
                clip_model=clip_eng.clip_model,
                clip_processor=clip_eng.clip_processor,
                batch_size=batch_size,
                aspect_preserving=aspect_preserving,
            )
            valid_ids = [active_ids[i] for i in valid_idx]
            valid_hashes = [active_hashes[i] for i in valid_idx]

            # Screen active records (especially rescued ones) against external_eval firewall
            eval_hit_indices: set[int] = set()
            eval_updates: list[dict[str, Any]] = []
            for pos, (rid, sha) in enumerate(zip(valid_ids, valid_hashes)):
                if sha and sha in eval_hashes:
                    eval_hit_indices.add(pos)
                    eval_updates.append({
                        "record_id": rid,
                        "duplicate_of": None,
                        "reason": "Exact SHA-256 overlap with heldout/external_eval",
                        "exclusion_reason": "external_eval_overlap",
                    })
            if eval_idx is not None and len(embs) > 0:
                q_eval = np.ascontiguousarray(embs, dtype=np.float32)
                faiss.normalize_L2(q_eval)
                eval_sims, _ = eval_idx.search(q_eval, 1)
                for pos, sim_val in enumerate(eval_sims[:, 0]):
                    if pos not in eval_hit_indices and float(sim_val) >= eval_thresh:
                        eval_hit_indices.add(pos)
                        eval_updates.append({
                            "record_id": valid_ids[pos],
                            "duplicate_of": None,
                            "reason": f"CLIP similarity {float(sim_val):.4f} to heldout/external_eval",
                            "exclusion_reason": "external_eval_overlap",
                        })
            if eval_updates:
                manifest.bulk_mark_duplicates(eval_updates, stage="dedup")
                eval_dupes_marked = len(eval_updates)
                keep_mask = [i for i in range(len(valid_ids)) if i not in eval_hit_indices]
                valid_ids = [valid_ids[i] for i in keep_mask]
                embs = embs[keep_mask]

            clean_count = len(valid_ids)
            de = DedupEngine(
                similarity_threshold=float(s2_cfg.get("similarity_threshold", 0.95)),
                index_type=s2_cfg.get("faiss_index_type", "Flat"),
                nprobe=int(s2_cfg.get("faiss_nprobe", 64)),
                max_aspect_ratio_diff=max_ar_diff,
            )
            de.build_index(embs, valid_ids)
            de.save_index(index_path)
            de.cleanup()

            # Backfill source_group_id on any active survivors still missing a cluster tag
            missing_group_ids = [
                r[0]
                for r in cur.execute(
                    "SELECT id FROM records WHERE status IN ('deduped','quality_scored','pii_scrubbed','safety_classified') AND source_group_id IS NULL"
                ).fetchall()
            ]
            if missing_group_ids:
                id_to_pos = {rid: idx for idx, rid in enumerate(valid_ids)}
                present = [(manifest.get_record(rid), id_to_pos[rid]) for rid in missing_group_ids if rid in id_to_pos]
                if present:
                    recs_to_grp = [r for r, _ in present if r is not None]
                    pos_to_grp = [pos for r, pos in present if r is not None]
                    if recs_to_grp:
                        grp_updates = _cluster_dataset_groups(recs_to_grp, embs[pos_to_grp], group_thresh)
                        if grp_updates:
                            manifest.bulk_update_records(grp_updates, stage="dedup")
                            groups_backfilled = len(grp_updates)

        fetched_ids = [r[0] for r in cur.execute("SELECT id FROM records WHERE status='fetched' ORDER BY rowid ASC").fetchall()]
        re_deduped = 0
        if fetched_ids:
            for i in range(0, len(fetched_ids), 10000):
                s2_res = await DedupStage().run(manifest, cfg, fetched_ids[i : i + 10000], engine=clip_eng)
                re_deduped += int((s2_res.metadata or {}).get("surviving_records", 0))

    return {
        "false_dupes_reset": len(false_ids),
        "eval_dupes_marked": eval_dupes_marked,
        "groups_backfilled": groups_backfilled,
        "index_rebuilt_vectors": clean_count,
        "re_deduped_survivors": re_deduped,
    }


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
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        io_workers = min(64, max(32, (os.cpu_count() or 8) * 2))
        loop.set_default_executor(
            concurrent.futures.ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="krivex-io")
        )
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
        if args.rescue_false_borderline:
            fb_summary = _rescue_false_borderline_and_docs(manifest)
            print("RESCUE_FALSE_BORDERLINE_SUMMARY:", json.dumps(fb_summary), flush=True)
        if args.expand_windows_desktop:
            win_summary = await _expand_local_windows_desktop(cfg, manifest, run_dedup=not args.repair_stage2)
            print("EXPAND_WINDOWS_SUMMARY:", json.dumps(win_summary), flush=True)
        if args.repair_stage2:
            s2_repair_summary = await _repair_stage2_and_rebuild(cfg, manifest)
            print("REPAIR_STAGE2_SUMMARY:", json.dumps(s2_repair_summary), flush=True)
        if args.stage2_only:
            return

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
            if not use_escalation and not cfg.get_stage("s04_5_escalation").enabled:
                b_closed = _finalize_unreviewed_borderline(manifest)
                if b_closed:
                    print("BORDERLINE_CLOSED:", json.dumps({"excluded_pending_review": b_closed}), flush=True)
            _print_phase2_summary(manifest)
            return

        if args.export_only:
            await orchestrator.execute_pipeline(stages_filter=UI_EXPORT_STAGES, resume=True)
            return

        def _apply_post_s4_budget() -> None:
            if args.skip_post_s4_cap:
                return
            post_s4_caps = {
                ds_k: int(spec.export_sample_cap)
                for ds_k, spec in getattr(cfg, "datasets", {}).items()
                if getattr(spec, "enabled", True) and getattr(spec, "export_sample_cap", None)
            }
            if post_s4_caps:
                p4_cap_summary = prebudget_post_safety_sources(manifest, post_s4_caps)
                print("POST_S4_PREBUDGET_SUMMARY:", json.dumps(p4_cap_summary), flush=True)

        if args.from_stage5:
            if not use_escalation and not cfg.get_stage("s04_5_escalation").enabled:
                b_closed = _finalize_unreviewed_borderline(manifest)
                if b_closed:
                    print("BORDERLINE_CLOSED:", json.dumps({"excluded_pending_review": b_closed}), flush=True)
            _apply_post_s4_budget()
            async with ModelEngine.vllm_session(cfg, "tier1"):
                await orchestrator.execute_pipeline(stages_filter=UI_STAGE5_TO_6_STAGES, resume=True)
            await orchestrator.execute_pipeline(stages_filter=UI_EXPORT_STAGES, resume=True)
            return

        # Keep Tier-1 VLM resident across Phase 2 -> borderline closure -> Stage 5.5,
        # then release VRAM completely before Stage 8 VAE encoding and Stage 10 audit.
        p2_stages = list(UI_PHASE2_STAGES) + (["s04_5_escalation"] if use_escalation else [])
        async with ModelEngine.vllm_session(cfg, "tier1"):
            await orchestrator.execute_pipeline(stages_filter=p2_stages, resume=True)
            if not use_escalation and not cfg.get_stage("s04_5_escalation").enabled:
                b_closed = _finalize_unreviewed_borderline(manifest)
                if b_closed:
                    print("BORDERLINE_CLOSED:", json.dumps({"excluded_pending_review": b_closed}), flush=True)
            _apply_post_s4_budget()
            await orchestrator.execute_pipeline(stages_filter=UI_STAGE5_TO_6_STAGES, resume=True)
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

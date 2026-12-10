"""Phase-2 Pillar Expansion & Quality Hardening Runner (Stages 1-4).

Safely expands Krivex's training corpus across under-represented pillars
without degrading quality or leaking external eval sets:
  - Hardens existing safety_classified records against newly discovered leaks
    (uniform border/void pages, Figma community license/readme artboards).
  - Incrementally fetches net-new shards for `android_control` (to 20k) and
    `seeclick_web` (to 45k), deduplicating against existing manifest rows.
  - Fetches and validates newly vetted pillar additions: `ui2app` (CC-BY-4.0),
    `omniact` (MIT train split), and `os_atlas_desktop` (Apache-2.0 macOS/Linux).
  - Runs Stage 2 (exact + CLIP semantic dedup + external_eval firewall),
    Stage 3 (hardened quality gate), Stage 3.5 (feathered face PII scrub),
    and Stage 4 (safety with automatic excluded_failed -> 0 retries).
  - Rebuilds unified FAISS index, backfills source_group_id clusters (>=0.88),
    and emits a 100% invariant audit + visual contact sheets.

Supports `--prefetch-only` to download/unpack raw assets into DATA_ROOT/raw
without opening manifest.db or touching the GPU (safe while another job runs).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data-forge" / "src"))

from data_forge.config import load_config
from data_forge.data.dedup import DedupEngine
from data_forge.data.domain_tagger import tag_domain
from data_forge.data.fetcher import DatasetFetcher
from data_forge.inference.engine import ModelEngine
from data_forge.inference.tier1 import Tier1Engine
from data_forge.manifest import Manifest
from data_forge.stages.s02_dedup import DedupStage
from data_forge.stages.s03_quality import QualityStage, _has_excessive_uniform_border
from data_forge.stages.s03_5_pii_scrub import PIIScrubStage
from data_forge.stages.s04_safety import SafetyStage
from data_forge.utils.path_safety import resolve_data_path

NEW_PILLAR_DATASETS = ("ui2app", "omniact", "os_atlas_desktop", "os_atlas_desktop_windows", "figma_slides")
INCREMENTAL_SHARD_DATASETS = ("android_control", "seeclick_web")
ALL_TARGET_DATASETS = NEW_PILLAR_DATASETS + INCREMENTAL_SHARD_DATASETS

_LICENSE_TEXT_MARKERS = (
    "personal use license",
    "personal use only",
    "non-commercial",
    "this asset is for personal",
    "hope it will be useful for you",
    "not allowed:",
)


def _load_pipeline_cfg():
    return load_config(
        pipeline_yaml=REPO_ROOT / "data-forge" / "configs" / "pipeline.yaml",
        models_yaml=REPO_ROOT / "data-forge" / "configs" / "models.yaml",
        datasets_yaml=REPO_ROOT / "data-forge" / "configs" / "datasets.yaml",
    )


async def prefetch_raw_datasets(cfg, dataset_keys: tuple[str, ...]) -> None:
    """Download and unpack raw datasets into DATA_ROOT/raw without touching manifest.db."""
    fetcher = DatasetFetcher(cfg)
    for ds_key in dataset_keys:
        spec = cfg.datasets.get(ds_key)
        if spec is None or not spec.enabled:
            print(f"[Prefetch] Skipping {ds_key}: missing or disabled in datasets.yaml", flush=True)
            continue
        print(f"[Prefetch] Fetching {ds_key} ({spec.repo_id} @ {str(spec.revision)[:10]})...", flush=True)
        recs = await fetcher.fetch_dataset(ds_key, spec)
        print(f"[Prefetch] Ready: {ds_key} -> {len(recs):,} local image records", flush=True)


def _harden_existing_void_borders(cur: sqlite3.Cursor, conn: sqlite3.Connection, data_root: Path) -> int:
    """Apply calibrated uniform border/void check to existing safety_classified rows."""
    rows = cur.execute(
        "SELECT id, scrubbed_image_path, image_path FROM records WHERE status='safety_classified'"
    ).fetchall()
    now_ts = datetime.now(timezone.utc).isoformat()
    to_exclude: list[tuple[str, str, str]] = []
    for rid, sp, rp in rows:
        p = resolve_data_path(data_root, sp or rp)
        if not p.is_file():
            continue
        try:
            is_void, bg_frac, bbox_area = _has_excessive_uniform_border(p)
        except Exception:
            continue
        if is_void:
            to_exclude.append(("defect_empty_content", now_ts, rid))
    if to_exclude:
        cur.executemany(
            "UPDATE records SET status='excluded_low_quality', exclusion_reason=?, updated_at=? WHERE id=?",
            to_exclude,
        )
        conn.commit()
    print(f"[Hardening] Border/void check excluded {len(to_exclude):,} / {len(rows):,} safety_classified rows.", flush=True)
    return len(to_exclude)


async def _harden_figma_license_splashes(
    cur: sqlite3.Cursor, conn: sqlite3.Connection, cfg, data_root: Path, vlm_eng
) -> int:
    """Re-verify Figma2Code safety_classified rows for license/readme artboard leaks."""
    rows = cur.execute(
        "SELECT id, scrubbed_image_path, image_path, source_metadata_json, source_structure_json, ocr_output_json "
        "FROM records WHERE source_dataset='figma2code' AND status='safety_classified'"
    ).fetchall()
    if not rows:
        return 0
    now_ts = datetime.now(timezone.utc).isoformat()
    keyword_hits: list[str] = []
    vlm_candidates: list[tuple[str, Path]] = []
    for rid, sp, rp, smeta, sstruct, ocr_j in rows:
        blob = " ".join(x for x in (smeta, sstruct, ocr_j) if x).lower()
        if any(m in blob for m in _LICENSE_TEXT_MARKERS):
            keyword_hits.append(rid)
            continue
        p = resolve_data_path(data_root, sp or rp)
        if p.is_file():
            vlm_candidates.append((rid, p))

    excluded_ids: list[tuple[str, str, str]] = [
        ("defect_non_design_content", now_ts, rid) for rid in keyword_hits
    ]
    if vlm_candidates and vlm_eng is not None:
        tier1 = Tier1Engine(vlm_eng, cfg)
        sem = asyncio.Semaphore(128)

        async def _check(rid: str, path: Path):
            async with sem:
                try:
                    q = await tier1.score_quality(path)
                except Exception:
                    return None
                if q is None:
                    return None
                issues_low = [i.lower() for i in (q.issues or [])]
                if any(k in iss for iss in issues_low for k in ("license_page", "readme_cover", "not_a_ui", "not_a_software_interface")):
                    return (rid, "defect_non_design_content")
                if q.is_complete_ui is False:
                    return (rid, "incomplete_ui_crop")
                return None

        results = await asyncio.gather(*[_check(rid, p) for rid, p in vlm_candidates])
        for item in results:
            if item is not None:
                excluded_ids.append((item[1], now_ts, item[0]))

    if excluded_ids:
        cur.executemany(
            "UPDATE records SET status='excluded_low_quality', exclusion_reason=?, updated_at=? WHERE id=?",
            excluded_ids,
        )
        conn.commit()
    print(f"[Hardening] Figma2Code license/incomplete-UI audit excluded {len(excluded_ids):,} / {len(rows):,} rows.", flush=True)
    return len(excluded_ids)


def _filter_against_existing_dataset(cur: sqlite3.Cursor, ds_key: str, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only records whose source_file and content_hash_sha256 are not yet in manifest.db."""
    existing_files = {
        r[0] for r in cur.execute("SELECT source_file FROM records WHERE source_dataset=? AND source_file IS NOT NULL", (ds_key,)).fetchall()
    }
    existing_hashes = {
        r[0] for r in cur.execute("SELECT content_hash_sha256 FROM records WHERE source_dataset=? AND content_hash_sha256 IS NOT NULL", (ds_key,)).fetchall()
    }
    net_new: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for r in recs:
        sf = r.get("source_file")
        sha = r.get("content_hash_sha256")
        if sf and sf in existing_files:
            continue
        if sha and (sha in existing_hashes or sha in seen_hashes):
            continue
        if sha:
            seen_hashes.add(sha)
        net_new.append(r)
    return net_new


def _backfill_group_ids(cur: sqlite3.Cursor, conn: sqlite3.Connection, idx_path: Path, ids_path: Path, datasets: tuple[str, ...]) -> None:
    import faiss
    import numpy as np

    index = faiss.read_index(str(idx_path))
    if hasattr(index, "make_direct_map"):
        index.make_direct_map()
    id_list = json.loads(ids_path.read_text(encoding="utf-8"))
    id_to_pos = {rid: i for i, rid in enumerate(id_list)}

    for ds_name in datasets:
        missing_rows = cur.execute(
            "SELECT id FROM records WHERE source_dataset=? AND status='safety_classified' AND (source_group_id IS NULL OR source_group_id='')",
            (ds_name,),
        ).fetchall()
        if not missing_rows:
            continue
        all_ds = cur.execute(
            "SELECT id FROM records WHERE source_dataset=? AND status='safety_classified'",
            (ds_name,),
        ).fetchall()
        ds_ids = [r[0] for r in all_ds]
        positions = [id_to_pos[rid] for rid in ds_ids if rid in id_to_pos]
        pos_rids = [rid for rid in ds_ids if rid in id_to_pos]

        vecs = (
            np.vstack([index.reconstruct(p) for p in positions]).astype("float32")
            if positions
            else np.zeros((0, 768), dtype="float32")
        )
        updates = []
        fam_count = 0
        sg_count = 0
        if len(vecs) > 0:
            faiss.normalize_L2(vecs)
            sub_index = faiss.IndexFlatIP(vecs.shape[1])
            sub_index.add(vecs)
            k = min(16, len(vecs))
            sims, nbrs = sub_index.search(vecs, k)

            parent = list(range(len(pos_rids)))

            def _find(x: int, parent: list[int] = parent) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int, parent: list[int] = parent, _find=_find) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            for i in range(len(pos_rids)):
                for j_idx in range(k):
                    nb = int(nbrs[i, j_idx])
                    if nb >= 0 and nb != i and float(sims[i, j_idx]) >= 0.88:
                        _union(i, nb)

            comp_members: dict[int, list[str]] = {}
            for i in range(len(pos_rids)):
                comp_members.setdefault(_find(i), []).append(pos_rids[i])

            for members in comp_members.values():
                if len(members) > 1:
                    fam_count += 1
                    gid = f"{ds_name}_fam_{fam_count:05d}"
                else:
                    sg_count += 1
                    gid = f"{ds_name}_sg_{members[0][:12]}"
                for rid in members:
                    updates.append((gid, gid, rid))

        in_faiss = set(pos_rids)
        for rid in ds_ids:
            if rid not in in_faiss:
                sg_count += 1
                gid = f"{ds_name}_sg_{rid[:12]}"
                updates.append((gid, gid, rid))

        if updates:
            cur.executemany("UPDATE records SET source_group_id=?, group_id=? WHERE id=?", updates)
            conn.commit()
        print(f"[Grouping] {ds_name}: total={len(ds_ids):,}, families={fam_count:,}, singletons={sg_count:,}", flush=True)


async def _run_safety_with_retries(manifest: Manifest, cfg, cur: sqlite3.Cursor, conn: sqlite3.Connection, target_ids: list[str], vlm_eng) -> None:
    if not target_ids:
        return
    rem = list(target_ids)
    for attempt in range(1, 3):
        if not rem:
            break
        print(f"[Stage 4] Safety pass attempt={attempt} on {len(rem):,} records...", flush=True)
        res = await SafetyStage().run(manifest, cfg, rem, engine=vlm_eng)
        print(f"[Stage 4] attempt={attempt} processed={res.records_processed:,}, excluded={res.records_excluded:,}, failed={res.records_failed:,}", flush=True)
        now_ts = datetime.now(timezone.utc).isoformat()
        b_rows = cur.execute(
            "SELECT id, safety_tier FROM records WHERE status='safety_classified' AND safety_tier != 'safe'"
        ).fetchall()
        if b_rows:
            for rid, st in b_rows:
                ns = "excluded_unsafe" if st == "unsafe" else "excluded_safety_borderline"
                cur.execute(
                    "UPDATE records SET status=?, exclusion_reason='safety_non_safe', updated_at=? WHERE id=?",
                    (ns, now_ts, rid),
                )
            conn.commit()

        failed_now = [r[0] for r in cur.execute("SELECT id FROM records WHERE status='excluded_failed'").fetchall()]
        if not failed_now:
            break
        if attempt == 1:
            cur.execute(
                "UPDATE records SET status='pii_scrubbed', exclusion_reason=NULL, safety_tier=NULL, safety_output_json=NULL "
                "WHERE status='excluded_failed'"
            )
            conn.commit()
            rem = failed_now


async def run_full_expansion(args: argparse.Namespace) -> None:
    t0 = time.time()
    cfg = _load_pipeline_cfg()
    if args.data_root:
        os.environ["DATA_ROOT"] = str(args.data_root)
        cfg = _load_pipeline_cfg()

    if args.prefetch_only:
        await prefetch_raw_datasets(cfg, ALL_TARGET_DATASETS if args.include_shard_expansions else NEW_PILLAR_DATASETS)
        return

    data_root = cfg.data_root
    db_path = data_root / "manifests" / "manifest.db"
    idx_path = data_root / "manifests" / "faiss_index.bin"
    ids_path = data_root / "manifests" / "faiss_index.ids.json"

    manifest = Manifest(db_path)
    conn = manifest._conn
    cur = conn.cursor()

    # Step 0: Deterministic border/void hardening across existing safety_classified
    if args.harden_existing:
        _harden_existing_void_borders(cur, conn, data_root)

    # Step 1: Incremental Stage 1 fetch for new pillars + expanded shards
    fetcher = DatasetFetcher(cfg)
    for ds_key in ALL_TARGET_DATASETS:
        spec = cfg.datasets.get(ds_key)
        if spec is None or not spec.enabled:
            continue
        existing_cnt = cur.execute("SELECT COUNT(*) FROM records WHERE source_dataset=?", (ds_key,)).fetchone()[0]
        if ds_key in NEW_PILLAR_DATASETS and existing_cnt > 0:
            print(f"[Stage 1] {ds_key} already has {existing_cnt:,} manifest rows; skipping re-fetch.", flush=True)
            continue
        if ds_key in INCREMENTAL_SHARD_DATASETS and existing_cnt >= int(spec.fetch_config.get("sample_size") or 0):
            print(f"[Stage 1] {ds_key} already at {existing_cnt:,} >= target sample_size; skipping.", flush=True)
            continue

        print(f"[Stage 1] Fetching {ds_key} ({spec.repo_id} @ {str(spec.revision)[:10]})...", flush=True)
        recs = await fetcher.fetch_dataset(ds_key, spec)
        net_new = _filter_against_existing_dataset(cur, ds_key, recs)
        print(f"[Stage 1] {ds_key}: fetched={len(recs):,}, net_new={len(net_new):,}", flush=True)
        if not net_new:
            continue

        lic_json = json.dumps({
            "verified": True,
            "confidence": 1.0,
            "source_revision": spec.revision,
            "provenance_url": spec.provenance_url,
            "license_url": spec.license_url,
            "rationale": f"Verified permissive dataset matching immutable datasets.yaml revision {spec.revision}",
        })
        inserted = manifest.bulk_create_records(net_new, source_dataset=ds_key, license_verified=True)
        cur.execute(
            "UPDATE records SET license_output_json=? WHERE source_dataset=? AND license_output_json IS NULL",
            (lic_json, ds_key),
        )
        conn.commit()
        print(f"[Stage 1] Inserted {inserted:,} net-new rows for {ds_key}", flush=True)

    # Step 2: Stage 2 Dedup (against existing safety_classified + intra-batch) + External Eval Firewall
    import faiss

    fetched_ids = [
        r[0]
        for r in cur.execute(
            "SELECT id FROM records WHERE source_dataset IN ({}) AND status='fetched' ORDER BY id".format(
                ",".join("?" for _ in ALL_TARGET_DATASETS)
            ),
            ALL_TARGET_DATASETS,
        ).fetchall()
    ]
    if fetched_ids:
        print(f"\n=== STEP 2: Stage 2 Dedup on {len(fetched_ids):,} fetched records ===", flush=True)
        async with ModelEngine.clip_session(cfg) as clip_eng:
            s2_res = await DedupStage().run(manifest, cfg, fetched_ids, engine=clip_eng)
            print(f"[Stage 2] Intra-batch dedup complete: {s2_res}", flush=True)

            deduped_rows = cur.execute(
                "SELECT id, source_dataset, image_path, content_hash_sha256 FROM records "
                "WHERE source_dataset IN ({}) AND status='deduped'".format(
                    ",".join("?" for _ in ALL_TARGET_DATASETS)
                ),
                ALL_TARGET_DATASETS,
            ).fetchall()

            eval_root = data_root / "heldout" / "external_eval"
            eval_imgs = [
                p for p in eval_root.rglob("*")
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            ]
            if eval_imgs and deduped_rows:
                eval_hashes = {}
                for ep in eval_imgs:
                    try:
                        eval_hashes[hashlib.sha256(ep.read_bytes()).hexdigest()] = ep.name
                    except Exception:
                        pass

                e_embs, _, _ = DedupEngine.generate_embeddings(
                    image_paths=eval_imgs,
                    clip_model=clip_eng.clip_model,
                    clip_processor=clip_eng.clip_processor,
                    batch_size=256,
                )
                faiss.normalize_L2(e_embs)
                eval_idx = faiss.IndexFlatIP(e_embs.shape[1])
                eval_idx.add(e_embs)

                d_paths = [resolve_data_path(data_root, r[2]) for r in deduped_rows]
                d_embs, d_vidx, _ = DedupEngine.generate_embeddings(
                    image_paths=d_paths,
                    clip_model=clip_eng.clip_model,
                    clip_processor=clip_eng.clip_processor,
                    batch_size=256,
                )
                faiss.normalize_L2(d_embs)
                sims, _ = eval_idx.search(d_embs, 1)

                now_ts = datetime.now(timezone.utc).isoformat()
                leak_updates = []
                for pos, orig_idx in enumerate(d_vidx):
                    rid, _, _, sha = deduped_rows[orig_idx]
                    max_sim = float(sims[pos, 0])
                    if sha in eval_hashes or max_sim >= 0.90:
                        leak_updates.append((now_ts, rid))
                if leak_updates:
                    cur.executemany(
                        "UPDATE records SET status='excluded_duplicate', exclusion_reason='external_eval_overlap', updated_at=? WHERE id=?",
                        leak_updates,
                    )
                    conn.commit()
                print(f"[Stage 2 Eval-Firewall] Blocked {len(leak_updates):,} external_eval overlapping records.", flush=True)

    # Step 3, 3.5, 4: VLM Quality + Hardening + Feathered Face Scrub + Safety
    async with ModelEngine.vllm_session(cfg, "tier1") as vlm_eng:
        if args.harden_existing:
            await _harden_figma_license_splashes(cur, conn, cfg, data_root, vlm_eng)

        deduped_ids = [
            r[0]
            for r in cur.execute(
                "SELECT id FROM records WHERE source_dataset IN ({}) AND status='deduped' ORDER BY id".format(
                    ",".join("?" for _ in ALL_TARGET_DATASETS)
                ),
                ALL_TARGET_DATASETS,
            ).fetchall()
        ]
        if deduped_ids:
            print(f"\n=== STEP 3: Stage 3 Quality on {len(deduped_ids):,} records ===", flush=True)
            s3_res = await QualityStage().run(manifest, cfg, deduped_ids, engine=vlm_eng)
            print(f"[Stage 3] Complete: {s3_res}", flush=True)

        qual_ids = [
            r[0]
            for r in cur.execute(
                "SELECT id FROM records WHERE source_dataset IN ({}) AND status='quality_scored' ORDER BY id".format(
                    ",".join("?" for _ in ALL_TARGET_DATASETS)
                ),
                ALL_TARGET_DATASETS,
            ).fetchall()
        ]
        if qual_ids:
            print(f"\n=== STEP 3.5: Feathered Face PII Scrub on {len(qual_ids):,} records ===", flush=True)
            s35_res = await PIIScrubStage().run(manifest, cfg, qual_ids)
            print(f"[Stage 3.5] Complete: {s35_res}", flush=True)

        pii_ids = [
            r[0]
            for r in cur.execute(
                "SELECT id FROM records WHERE source_dataset IN ({}) AND status='pii_scrubbed' ORDER BY id".format(
                    ",".join("?" for _ in ALL_TARGET_DATASETS)
                ),
                ALL_TARGET_DATASETS,
            ).fetchall()
        ]
        if pii_ids:
            print(f"\n=== STEP 4: Stage 4 Safety on {len(pii_ids):,} records ===", flush=True)
            await _run_safety_with_retries(manifest, cfg, cur, conn, pii_ids, vlm_eng)

    # Step 5: Rebuild Unified FAISS + Backfill source_group_id + Domain Tagging
    safe_rows = cur.execute(
        "SELECT id, source_dataset, scrubbed_image_path, image_path FROM records WHERE status='safety_classified' ORDER BY id"
    ).fetchall()
    print(f"\n=== STEP 5: Rebuilding Unified CLIP FAISS Index ({len(safe_rows):,} safe records) ===", flush=True)
    safe_ids = [r[0] for r in safe_rows]
    safe_paths = [resolve_data_path(data_root, r[2] or r[3]) for r in safe_rows]
    async with ModelEngine.clip_session(cfg) as clip_eng:
        all_embs, valid_idx, fail_idx = DedupEngine.generate_embeddings(
            image_paths=safe_paths,
            clip_model=clip_eng.clip_model,
            clip_processor=clip_eng.clip_processor,
            batch_size=512,
        )
    assert len(fail_idx) == 0, f"CLIP failed on {len(fail_idx)} safe records"
    kept_ids = [safe_ids[i] for i in valid_idx]
    dedup_eng = DedupEngine(similarity_threshold=0.95, index_type=cfg.get_stage("s02_dedup").get("faiss_index_type", "Flat"))
    dedup_eng.build_index(all_embs, kept_ids)
    dedup_eng.save_index(idx_path)
    dedup_eng.cleanup()

    _backfill_group_ids(cur, conn, idx_path, ids_path, ALL_TARGET_DATASETS)

    # Ensure deterministic domain tagging on all safety_classified rows
    all_safe_recs = manifest.query_by_status("safety_classified")
    dom_updates = [(tag_domain(r), r.id) for r in all_safe_recs]
    if dom_updates:
        cur.executemany("UPDATE records SET domain=? WHERE id=?", dom_updates)
        conn.commit()

    # Step 6: 100% Invariant Audit & Visual Samples
    audit_dir = REPO_ROOT / "scratch_pillar_expansion_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    inv: dict[str, Any] = {"failures": [], "counts_by_dataset_status": {}, "safe_totals": {}, "sample_files": []}
    for ds, st, cnt in cur.execute(
        "SELECT source_dataset, status, COUNT(*) FROM records GROUP BY source_dataset, status ORDER BY source_dataset, COUNT(*) DESC"
    ).fetchall():
        inv["counts_by_dataset_status"].setdefault(ds, {})[st] = cnt
        if st == "safety_classified":
            inv["safe_totals"][ds] = cnt

    excl_failed = cur.execute("SELECT COUNT(*) FROM records WHERE status='excluded_failed'").fetchone()[0]
    if excl_failed != 0:
        inv["failures"].append(f"excluded_failed={excl_failed} != 0")

    safe_detail = cur.execute(
        "SELECT id, source_dataset, image_width, image_height, aesthetic_score, safety_tier, "
        "license_verified, license_output_json, pii_scrubbed, source_group_id, domain, scrubbed_image_path, image_path "
        "FROM records WHERE status='safety_classified'"
    ).fetchall()
    rng = random.Random(42)
    by_ds: dict[str, list[tuple[str, str]]] = {}
    for rid, ds, w, h, aes, tier, lver, ljson, pii_s, sg, dom, sp, rp in safe_detail:
        min_d = min(w or 0, h or 0)
        ar = max(w or 1, h or 1) / max(1, min(w or 1, h or 1))
        if min_d < 400:
            inv["failures"].append(f"{rid} min_dim={min_d}<400")
        if ar > 2.5:
            inv["failures"].append(f"{rid} AR={ar:.2f}>2.5")
        if (aes or 0) < 0.70:
            inv["failures"].append(f"{rid} aes={aes}<0.70")
        if tier != "safe":
            inv["failures"].append(f"{rid} tier={tier}!=safe")
        if not lver or not ljson:
            inv["failures"].append(f"{rid} missing license proof")
        if pii_s != 1 or not sg or not dom:
            inv["failures"].append(f"{rid} pii/group/domain missing")
        if ds in ALL_TARGET_DATASETS:
            by_ds.setdefault(ds, []).append((rid, sp or rp))

    for ds, items in sorted(by_ds.items()):
        for idx_p, (rid, rel_p) in enumerate(rng.sample(items, min(4, len(items)))):
            src_p = resolve_data_path(data_root, rel_p)
            if src_p.is_file():
                dst = audit_dir / f"{ds}_{idx_p}_{rid[:8]}.png"
                shutil.copy2(src_p, dst)
                inv["sample_files"].append({"dataset": ds, "file": dst.name, "id": rid})

    inv["elapsed_sec"] = round(time.time() - t0, 1)
    (audit_dir / "pillar_expansion_audit.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    manifest.close()

    print("\n=== PILLAR EXPANSION STAGES 1-4 COMPLETE ===", flush=True)
    print("SAFE TOTALS:", inv["safe_totals"], flush=True)
    print("INVARIANT FAILURES:", len(inv["failures"]), inv["failures"][:10], flush=True)
    print(f"Elapsed: {inv['elapsed_sec']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-2 Pillar Expansion & Quality Hardening (Stages 1-4)")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--prefetch-only", action="store_true", help="Only download/unpack raw assets into DATA_ROOT/raw")
    parser.add_argument("--include-shard-expansions", action="store_true", help="Also prefetch expanded android_control/seeclick_web shards")
    parser.add_argument("--no-harden-existing", dest="harden_existing", action="store_false")
    parser.set_defaults(harden_existing=True)
    args = parser.parse_args()
    asyncio.run(run_full_expansion(args))


if __name__ == "__main__":
    main()

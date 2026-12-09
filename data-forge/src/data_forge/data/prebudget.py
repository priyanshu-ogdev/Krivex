"""Diversity-preserving pre-budget helper for over-fetched deduped sources.

Marks surplus ``status='deduped'`` rows in explicitly budgeted datasets as
``overflow_excluded`` before expensive Stage 3+ VLM inference, keeping up to one
top-resolution representative per ``source_group_id`` cluster first.
"""

from __future__ import annotations

from typing import Any

from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest, ManifestRecord

log = get_logger("data.prebudget")


def _quality_sort_key(rec: ManifestRecord) -> tuple[int, int, str]:
    w = rec.image_width or 0
    h = rec.image_height or 0
    return (-min(w, h), -(w * h), rec.id)


def prebudget_deduped_sources(
    manifest: Manifest,
    deduped_caps: dict[str, int],
    *,
    flush_batch: int = 2000,
) -> dict[str, dict[str, int]]:
    """Cap ``status='deduped'`` records per source dataset while preserving group diversity.

    Args:
        manifest: Open Manifest database handle.
        deduped_caps: Mapping of ``source_dataset -> max deduped records to retain``.
            Only datasets explicitly present in this dict are touched.
        flush_batch: SQLite bulk update chunk size.

    Returns:
        Per-dataset summary ``{dataset: {"before": N, "kept": K, "excluded": E}}``.
    """
    summary: dict[str, dict[str, int]] = {}
    for dataset, cap in deduped_caps.items():
        if cap < 0:
            raise ValueError(f"Pre-budget cap for {dataset!r} must be >= 0, got {cap}")

        records = manifest.query_by_status_and_dataset("deduped", dataset)
        total = len(records)
        if total <= cap:
            summary[dataset] = {"before": total, "kept": total, "excluded": 0}
            continue

        ranked = sorted(records, key=_quality_sort_key)
        kept_ids: set[str] = set()
        seen_groups: set[str] = set()
        leftovers: list[ManifestRecord] = []

        # Pass 1: maximize unique cluster coverage (1 top representative per group)
        for rec in ranked:
            if len(kept_ids) >= cap:
                leftovers.append(rec)
                continue
            gid = rec.source_group_id or rec.id
            if gid not in seen_groups:
                seen_groups.add(gid)
                kept_ids.add(rec.id)
            else:
                leftovers.append(rec)

        # Pass 2: fill remaining quota with next highest-resolution items
        for rec in leftovers:
            if len(kept_ids) >= cap:
                break
            kept_ids.add(rec.id)

        to_exclude = [rec for rec in ranked if rec.id not in kept_ids]
        updates: list[dict[str, Any]] = [
            {
                "id": rec.id,
                "new_status": "overflow_excluded",
                "reason": f"Pre-budgeted to {cap} deduped candidates before Stage 3",
                "exclusion_reason": "prebudget_excess",
            }
            for rec in to_exclude
        ]
        for start in range(0, len(updates), max(1, flush_batch)):
            manifest.bulk_update_records(updates[start : start + max(1, flush_batch)], stage="prebudget")

        summary[dataset] = {"before": total, "kept": len(kept_ids), "excluded": len(to_exclude)}
        log.info("prebudget_applied", dataset=dataset, before=total, kept=len(kept_ids), excluded=len(to_exclude))

    return summary


_POST_S4_ADVANCED_STATUSES = (
    "recaptioned",
    "structured",
    "routed",
    "encoded",
    "audited",
    "training_pool",
    "heldout",
)


def prebudget_post_safety_sources(
    manifest: Manifest,
    export_sample_caps: dict[str, int],
    *,
    headroom_multiplier: float = 1.15,
    extra_headroom: int = 250,
    flush_batch: int = 2000,
) -> dict[str, dict[str, int]]:
    """Trim excess safe ``safety_classified`` rows before Phase 4 VLM extraction.

    Retains top-scored safe candidates (ranked by cluster novelty first, then
    ``aesthetic_score DESC`` and native resolution) up to
    ``max(cap, int(cap * headroom_multiplier) + extra_headroom) - already_advanced``
    so Stage 9 heldout carving and Stage 12 ``export_sample_cap`` remain intact
    without burning Phase 4 VLM tokens on thousands of surplus records.
    """
    summary: dict[str, dict[str, int]] = {}
    for dataset, cap in export_sample_caps.items():
        if cap <= 0:
            continue
        all_safe = [
            r
            for r in manifest.query_by_status_and_dataset("safety_classified", dataset)
            if getattr(r, "safety_tier", None) == "safe"
        ]
        total_safe = len(all_safe)
        if total_safe == 0:
            summary[dataset] = {"before": 0, "kept": 0, "excluded": 0, "already_advanced": 0}
            continue

        already_advanced = 0
        if hasattr(manifest, "_conn") and manifest._conn is not None:
            placeholders = ",".join("?" for _ in _POST_S4_ADVANCED_STATUSES)
            row = manifest._conn.execute(
                f"SELECT COUNT(*) FROM records WHERE source_dataset = ? AND status IN ({placeholders})",
                [dataset, *_POST_S4_ADVANCED_STATUSES],
            ).fetchone()
            already_advanced = int(row[0]) if row else 0

        target_total = max(cap, round(cap * headroom_multiplier) + max(0, int(extra_headroom)))
        remaining_quota = max(0, target_total - already_advanced)
        if total_safe <= remaining_quota:
            summary[dataset] = {
                "before": total_safe,
                "kept": total_safe,
                "excluded": 0,
                "already_advanced": already_advanced,
            }
            continue

        def _post_s4_sort_key(rec: ManifestRecord) -> tuple[float, int, int, str]:
            score = float(getattr(rec, "aesthetic_score", 0.0) or 0.0)
            w = rec.image_width or 0
            h = rec.image_height or 0
            return (-score, -min(w, h), -(w * h), rec.id)

        ranked = sorted(all_safe, key=_post_s4_sort_key)
        kept_ids: set[str] = set()
        seen_groups: set[str] = set()
        leftovers: list[ManifestRecord] = []

        for rec in ranked:
            if len(kept_ids) >= remaining_quota:
                leftovers.append(rec)
                continue
            gid = rec.source_group_id or rec.id
            if gid not in seen_groups:
                seen_groups.add(gid)
                kept_ids.add(rec.id)
            else:
                leftovers.append(rec)

        for rec in leftovers:
            if len(kept_ids) >= remaining_quota:
                break
            kept_ids.add(rec.id)

        to_exclude = [rec for rec in ranked if rec.id not in kept_ids]
        updates: list[dict[str, Any]] = [
            {
                "id": rec.id,
                "new_status": "overflow_excluded",
                "reason": (
                    f"Post-Stage-4 top-aesthetic cap to {target_total} "
                    f"(export_sample_cap={cap}, already_advanced={already_advanced})"
                ),
                "exclusion_reason": "prebudget_excess",
            }
            for rec in to_exclude
        ]
        for start in range(0, len(updates), max(1, flush_batch)):
            manifest.bulk_update_records(updates[start : start + max(1, flush_batch)], stage="prebudget")

        summary[dataset] = {
            "before": total_safe,
            "kept": len(kept_ids),
            "excluded": len(to_exclude),
            "already_advanced": already_advanced,
        }
        log.info(
            "post_s4_prebudget_applied",
            dataset=dataset,
            before=total_safe,
            kept=len(kept_ids),
            excluded=len(to_exclude),
            already_advanced=already_advanced,
            target_total=target_total,
        )

    return summary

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

"""Stage 7: Routing — domain tagging and ratio-enforced shard assignment."""

from __future__ import annotations

from typing import Any, ClassVar

from data_forge.config import PipelineConfig
from data_forge.data.domain_tagger import tag_domain
from data_forge.data.shard_router import ShardRouter
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult

log = get_logger("stages.s07")


@register_stage("s07_routing")
class RoutingStage(Stage):
    name = "s07_routing"
    requires: ClassVar[tuple[str, ...]] = ("s06_structure",)

    async def run(self, manifest: Manifest, config: PipelineConfig,
                  record_ids: list[str], engine: Any | None = None) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s07_routing")

        ratio = stage_cfg.get("ui_first_ratio", 0.70)
        overflow = stage_cfg.get("overflow_action", "exclude")
        shard_size = stage_cfg.get("records_per_shard", 5000)
        routed = excluded = 0
        ui_routed = general_routed = 0
        updates: list[dict[str, Any]] = []

        # Collect all eligible records cleanly first, round-robin interleave across datasets
        # so global shards receive balanced multi-pillar representation instead of contiguous blocks.
        from collections import defaultdict, deque

        target_ids = record_ids
        if hasattr(manifest, "_conn") and manifest._conn is not None and len(record_ids) > 1000:
            try:
                allowed_set = set(record_ids)
                candidate_rows = manifest._conn.execute(
                    "SELECT id FROM records WHERE status IN ('structured', 'recaptioned')"
                ).fetchall()
                target_ids = [row[0] for row in candidate_rows if row[0] in allowed_set]
            except Exception:
                target_ids = record_ids

        pii_stage_enabled = bool(config.get_stage("s03_5_pii_scrub").enabled)
        enforce_pii_scrubbed = bool(getattr(config, "strict_vlm_no_fallback", False) and pii_stage_enabled)

        eligible_records = []
        for start in range(0, len(target_ids), 5000):
            batch = manifest.get_records_by_ids(target_ids[start : start + 5000])
            eligible_records.extend(
                r for r in batch
                if r.status in ("structured", "recaptioned")
                and getattr(r, "safety_tier", None) not in ("unsafe", "borderline")
                and (not enforce_pii_scrubbed or getattr(r, "pii_scrubbed", None) is True)
            )

        existing_routed = 0
        if hasattr(manifest, "_conn") and manifest._conn is not None:
            try:
                max_row = manifest._conn.execute(
                    "SELECT MAX(CAST(SUBSTR(shard_id, 7) AS INTEGER)) FROM records WHERE shard_id LIKE 'shard_%'"
                ).fetchone()
                if max_row and max_row[0] is not None:
                    # Advance strictly past any occupied shard slot even on non-unit shard_size resumes.
                    existing_routed = (int(max_row[0]) + 1) * shard_size
                else:
                    existing_routed = int(
                        manifest._conn.execute(
                            "SELECT COUNT(*) FROM records WHERE shard_id IS NOT NULL AND shard_id != ''"
                        ).fetchone()[0]
                    )
            except Exception:
                existing_routed = 0

        if eligible_records:
            by_ds_queues: dict[str, deque[Any]] = defaultdict(deque)
            for rec in sorted(eligible_records, key=lambda r: r.id):
                domain = tag_domain(rec)
                rec.domain = domain
                by_ds_queues[rec.source_dataset].append(rec)

            interleaved: list[Any] = []
            ds_keys = sorted(by_ds_queues.keys())
            while ds_keys:
                next_keys = []
                for k in ds_keys:
                    q = by_ds_queues[k]
                    if q:
                        interleaved.append(q.popleft())
                    if q:
                        next_keys.append(k)
                ds_keys = next_keys

            domain_map = {rec.id: rec.domain for rec in interleaved}
            router = ShardRouter(
                ui_first_ratio=ratio,
                overflow_action=overflow,
                records_per_shard=shard_size,
            )
            assignments = router.route(interleaved)

            for assignment in assignments:
                rec_id = assignment["record_id"]
                status = assignment["status"]
                item: dict[str, Any] = {
                    "id": rec_id,
                    "new_status": status,
                    "domain": domain_map[rec_id],
                }
                if status == "routed":
                    global_idx = existing_routed + routed
                    global_shard = global_idx // shard_size
                    assigned_shard = assignment.get("shard_id")
                    item["shard_id"] = (
                        assigned_shard
                        if (existing_routed == 0 and isinstance(assigned_shard, str) and assigned_shard)
                        else f"shard_{global_shard:04d}"
                    )
                    routed += 1
                    if domain_map[rec_id] == "ui_first":
                        ui_routed += 1
                    else:
                        general_routed += 1
                else:
                    excluded += 1
                updates.append(item)

                if len(updates) >= 500:
                    manifest.bulk_update_records(updates, stage="routing")
                    updates.clear()

        if updates:
            manifest.bulk_update_records(updates, stage="routing")
        result.records_processed = routed
        result.records_excluded = excluded
        result.metadata = {
            "ui_routed": ui_routed,
            "general_routed": general_routed,
            "actual_ui_ratio": ui_routed / routed if routed else 0.0,
            "target_ui_ratio_for_training": ratio,
            "records_per_shard": shard_size,
        }
        return result

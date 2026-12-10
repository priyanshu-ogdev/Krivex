"""Stage 9: Heldout Carve — stratified sampling for eval set."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, ClassVar

from data_forge.config import PipelineConfig
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.stages.split_identity import source_split_identity
from data_forge.utils.completeness import is_encoding_complete, missing_artifacts

log = get_logger("stages.s09")


@register_stage("s09_heldout")
class HeldoutStage(Stage):
    name = "s09_heldout"
    requires: ClassVar[tuple[str, ...]] = ("s08_encoding",)

    async def run(self, manifest: Manifest, config: PipelineConfig,
                  record_ids: list[str], engine: Any | None = None) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s09_heldout")
        fraction = stage_cfg.get("heldout_fraction", 0.05)
        stratify_by = [
            "source_dataset" if field == "source" else field
            for field in stage_cfg.get("stratify_by", ["domain", "source_dataset"])
        ]
        source_disjoint = bool(stage_cfg.get("source_disjoint", True))

        records = manifest.get_records_by_ids(record_ids)
        candidates = [r for r in records if r.status in ("encoded", "training_pool", "heldout")]
        if not candidates:
            return result

        # BUG FIX / COMPLETENESS GAP: status == "encoded" only means Stage
        # 8 produced AT LEAST ONE artifact for this record (see
        # s08_encoding.py's own "don't silently produce zero-artifact
        # records" rule) — not that every artifact its domain actually
        # requires is present. Without this check, a record missing (say)
        # its Qwen-Image-Edit-2511 latent due to a transient encode
        # failure would still flow into training_pool/heldout as if fully
        # processed, silently degrading whichever model's training loop
        # expects that artifact to exist. Uses the domain-aware predicate
        # in utils/completeness.py. As of the maskgit_vq removal (sync
        # audit item #1), ui_first and general_design records require the
        # same artifact set — there is no longer a domain-specific extra
        # to exclude anyone for lacking.
        encoded = []
        incomplete_count = 0
        incomplete_updates: list[dict[str, Any]] = []
        for rec in candidates:
            if is_encoding_complete(rec, config=config):
                encoded.append(rec)
            else:
                incomplete_count += 1
                incomplete_updates.append({
                    "id": rec.id,
                    "new_status": "excluded_failed",
                    "reason": f"Incomplete encoding artifacts: missing {sorted(missing_artifacts(rec, config=config))}",
                    "exclusion_reason": "encoding_incomplete",
                })
        if incomplete_updates:
            manifest.bulk_update_records(incomplete_updates, stage="heldout")
        if incomplete_count:
            log.warning("heldout_excluded_incomplete", count=incomplete_count)
        if not encoded:
            return result

        # Source-disjoint splitting is the default for model-training data.
        # Sampling individual records from each source would put the same
        # upstream identity in both train and held-out sets, making leakage
        # possible even when the random seed is fixed.  Keep the legacy
        # record-level stratification as an explicit opt-out for experiments
        # that do not claim a source-disjoint evaluation split.
        strata: dict[str, list] = defaultdict(list)
        for rec in encoded:
            key_parts = []
            for field in stratify_by:
                val = getattr(rec, field, None) or "unknown"
                if field == "quality_score_bucket" and rec.aesthetic_score is not None:
                    val = f"q{int(rec.aesthetic_score * 10)}"
                key_parts.append(str(val))
            key = "|".join(key_parts)
            strata[key].append(rec)

        seed = stage_cfg.get("random_seed", 42)
        rng = random.Random(seed)
        heldout_ids: set[str] = set()
        heldout_source_identities: list[str] = []
        if source_disjoint:
            by_source: dict[str, list] = defaultdict(list)
            ds_to_groups: dict[str, list[str]] = defaultdict(list)
            for rec in encoded:
                source_identity = source_split_identity(rec)
                if source_identity not in by_source:
                    ds_to_groups[str(rec.source_dataset or "unknown")].append(source_identity)
                by_source[source_identity].append(rec)

            # Query DB-wide committed split identities so chunked/resumed Stage 9 runs
            # never assign the same source_group_id into opposite splits across chunks.
            existing_splits: dict[str, str] = {}
            if hasattr(manifest, "_conn") and manifest._conn is not None:
                try:
                    from types import SimpleNamespace

                    rows = manifest._conn.execute(
                        "SELECT id, source_dataset, source_group_id, status "
                        "FROM records WHERE status IN ('heldout', 'training_pool', 'audited')"
                    ).fetchall()
                    for row in rows:
                        gid = source_split_identity(
                            SimpleNamespace(
                                id=row["id"],
                                source_dataset=row["source_dataset"],
                                source_group_id=row["source_group_id"],
                            )
                        )
                        st = row["status"]
                        if st == "heldout":
                            existing_splits[gid] = "heldout"
                        elif gid not in existing_splits:
                            existing_splits[gid] = "training_pool"
                except Exception:
                    existing_splits = {}

            for g, recs_in_g in by_source.items():
                statuses = {r.status for r in recs_in_g}
                if "heldout" in statuses:
                    existing_splits[g] = "heldout"
                elif ("training_pool" in statuses or "audited" in statuses) and g not in existing_splits:
                    existing_splits[g] = "training_pool"

            target_count = max(1, int(len(encoded) * fraction))
            selected_count = 0
            has_multi_group_ds = any(len(groups) >= 2 for groups in ds_to_groups.values())

            if not has_multi_group_ds:
                for g in sorted(by_source):
                    if existing_splits.get(g) == "heldout":
                        heldout_source_identities.append(g)
                        heldout_ids.update(rec.id for rec in by_source[g])
                        selected_count += len(by_source[g])
                if selected_count < target_count:
                    source_order = [g for g in sorted(by_source) if g not in existing_splits]
                    rng.shuffle(source_order)
                    for source_identity in source_order:
                        heldout_source_identities.append(source_identity)
                        selected_count += len(by_source[source_identity])
                        heldout_ids.update(rec.id for rec in by_source[source_identity])
                        if selected_count >= target_count:
                            break
            else:
                # Preserve existing heldout/training_pool commitments per source_identity on resume
                for g, split_name in existing_splits.items():
                    if split_name == "heldout" and g in by_source:
                        heldout_source_identities.append(g)
                        heldout_ids.update(rec.id for rec in by_source[g])
                        selected_count += len(by_source[g])

                # Stratified group carving across multi-group datasets: keep at least
                # 1 group per multi-group dataset in training_pool and carve ~fraction
                # proportionally without leaking any upstream source_group_id.
                leftover_multi: list[str] = []
                leftover_single: list[str] = []
                reserved_for_train: set[str] = {
                    g for g, sname in existing_splits.items() if sname == "training_pool"
                }

                for ds_key in sorted(ds_to_groups):
                    groups = [g for g in sorted(ds_to_groups[ds_key]) if g not in existing_splits]
                    rng.shuffle(groups)
                    if not groups:
                        continue
                    has_train_group = any(
                        g in reserved_for_train for g in ds_to_groups[ds_key]
                    )
                    if len(groups) < 2 and not has_train_group:
                        leftover_single.extend(groups)
                        continue
                    if not has_train_group:
                        reserved_for_train.add(groups[-1])
                        pickable = groups[:-1]
                    else:
                        pickable = groups
                    ds_total = sum(len(by_source[g]) for g in ds_to_groups[ds_key])
                    existing_ds_heldout = sum(
                        len(by_source[g]) for g in ds_to_groups[ds_key]
                        if existing_splits.get(g) == "heldout"
                    )
                    ds_target = max(1, int(round(ds_total * fraction)))
                    ds_picked = existing_ds_heldout
                    if ds_picked >= ds_target:
                        leftover_multi.extend(pickable)
                        continue
                    for g in pickable:
                        grp_len = len(by_source[g])
                        # Avoid taking a huge single group unless needed or reasonably sized
                        if ds_picked == 0 or (ds_picked + grp_len) <= ds_target:
                            heldout_source_identities.append(g)
                            heldout_ids.update(rec.id for rec in by_source[g])
                            ds_picked += grp_len
                            selected_count += grp_len
                        else:
                            leftover_multi.append(g)
                        if ds_picked >= ds_target:
                            idx_g = pickable.index(g)
                            leftover_multi.extend(pickable[idx_g + 1 :])
                            break

                # If global quota still unmet (e.g., many small datasets), draw from leftover groups
                if selected_count < target_count:
                    rng.shuffle(leftover_multi)
                    for g in leftover_multi:
                        if g in heldout_source_identities or g in reserved_for_train:
                            continue
                        heldout_source_identities.append(g)
                        heldout_ids.update(rec.id for rec in by_source[g])
                        selected_count += len(by_source[g])
                        if selected_count >= target_count:
                            break
                if selected_count < target_count:
                    rng.shuffle(leftover_single)
                    for g in leftover_single:
                        if g in heldout_source_identities:
                            continue
                        heldout_source_identities.append(g)
                        heldout_ids.update(rec.id for rec in by_source[g])
                        selected_count += len(by_source[g])
                        if selected_count >= target_count:
                            break
        else:
            for _key, stratum in strata.items():
                already_held = [r for r in stratum if r.status == "heldout"]
                already_train = [r for r in stratum if r.status == "training_pool"]
                fresh = [r for r in stratum if r.status == "encoded"]
                for r in already_held:
                    heldout_ids.add(r.id)
                target_h = max(1, int(len(stratum) * fraction))
                need_h = max(0, target_h - len(already_held))
                if not already_held and not already_train and fresh:
                    n_heldout = max(1, int(len(fresh) * fraction))
                    selected = rng.sample(fresh, min(n_heldout, len(fresh)))
                elif need_h > 0 and fresh:
                    selected = rng.sample(fresh, min(need_h, len(fresh)))
                else:
                    selected = []
                for rec in selected:
                    heldout_ids.add(rec.id)

        # Update manifest only for records whose split assignment actually changed
        # so re-running Stage 9 on already-split pools does not rewrite updated_at
        # and invalidate Stage 10 audit training_pool_fingerprint.
        training = heldout = 0
        split_updates: list[dict[str, Any]] = []
        for rec in encoded:
            target_status = "heldout" if rec.id in heldout_ids else "training_pool"
            if target_status == "heldout":
                heldout += 1
            else:
                training += 1
            if rec.status != target_status:
                split_updates.append({"id": rec.id, "new_status": target_status})

        if split_updates:
            manifest.bulk_update_records(split_updates, stage="heldout")

        result.records_processed = training + heldout
        result.metadata = {"training_pool": training, "heldout": heldout,
                           "strata_count": len(strata),
                           "source_disjoint": source_disjoint,
                           "heldout_source_identities": heldout_source_identities}
        log.info("heldout_complete", training=training, heldout=heldout,
                 strata=len(strata), fraction=fraction,
                 source_disjoint=source_disjoint,
                 heldout_source_identities=heldout_source_identities)
        return result

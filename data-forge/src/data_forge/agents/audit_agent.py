"""Automated Audit Agent — replaces manual spot-check (v12 Stage 10).

Runs every sampled record through a fixed rubric:
- Does the caption match the image?
- Does the structural JSON match the image?
- Any quality/safety issues the earlier gates might have missed?

Implements ensemble disagreement escalation to Tier-2.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

from data_forge.config import PipelineConfig
from data_forge.inference.client import accepts_explicit_kwarg, get_global_image_cache
from data_forge.inference.structured_output import AuditOutput
from data_forge.logging_setup import get_logger
from data_forge.manifest import ManifestRecord
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("agents.audit")


class AuditAgent:
    """Automated audit pass with ensemble disagreement escalation."""

    def __init__(
        self,
        config: PipelineConfig,
        sample_rate: float = 0.03,
        min_samples: int = 200,
        pass_rate_threshold: float = 0.95,
        random_seed: int = 42,
    ) -> None:
        self._config = config
        self._sample_rate = sample_rate
        self._min_samples = min_samples
        self._pass_threshold = pass_rate_threshold
        self._random_seed = random_seed

    def select_audit_sample(
        self, records: list[ManifestRecord]
    ) -> list[ManifestRecord]:
        """Select stratified audit sample proportional to source_dataset so every pillar is covered."""
        target = max(
            int(len(records) * self._sample_rate),
            min(self._min_samples, len(records)),
        )
        if target >= len(records):
            return list(records)
        rng = random.Random(self._random_seed)
        by_ds: dict[str, list[ManifestRecord]] = {}
        for r in sorted(records, key=lambda item: item.id):
            by_ds.setdefault(getattr(r, "source_dataset", "unknown") or "unknown", []).append(r)
        if len(by_ds) <= 1:
            return rng.sample(records, target)

        selected: list[ManifestRecord] = []
        remaining: list[ManifestRecord] = []
        by_ds_selected: list[list[ManifestRecord]] = []
        for ds in sorted(by_ds):
            bucket = by_ds[ds]
            quot = max(1 if target >= len(by_ds) else 0, int(round(len(bucket) * target / len(records))))
            take = min(len(bucket), quot)
            chosen = rng.sample(bucket, take) if take else []
            chosen_ids = {x.id for x in chosen}
            by_ds_selected.append(chosen)
            selected.extend(chosen)
            remaining.extend(r for r in bucket if r.id not in chosen_ids)
        while len(selected) > target:
            # Trim overflow from the most-sampled dataset so minor pillars keep >=1 slot
            largest = max(by_ds_selected, key=len)
            if not largest:
                break
            dropped = largest.pop()
            selected.remove(dropped)
        if len(selected) < target and remaining:
            selected.extend(rng.sample(remaining, min(len(remaining), target - len(selected))))
        return selected

    async def audit_record(
        self,
        record: ManifestRecord,
        tier1_engine: Any,
        data_root: Path,
    ) -> AuditOutput | None:
        raw_path = record.scrubbed_image_path or record.image_path
        if not raw_path:
            log.warning("audit_image_missing", record_id=record.id)
            return None
        try:
            image_path = resolve_data_path(data_root, raw_path)
        except (OSError, ValueError):
            log.warning("audit_image_missing", record_id=record.id, path=str(raw_path))
            return None

        caption = record.caption or ""
        structure_json = (
            json.dumps(record.structure_output, separators=(",", ":"))
            if record.structure_output
            else "{}"
        )

        supports_payload = accepts_explicit_kwarg(tier1_engine.audit_record, "image_payload")
        supports_source_ds = accepts_explicit_kwarg(tier1_engine.audit_record, "source_dataset")
        supports_retry_tuning = (
            accepts_explicit_kwarg(tier1_engine.audit_record, "temperature")
            and accepts_explicit_kwarg(tier1_engine.audit_record, "extra_body")
        )
        cached_payload: tuple[str, str] | None = None
        if supports_payload:
            exists_ok, cached_payload = await asyncio.to_thread(
                get_global_image_cache().stat_and_get_payload, image_path, max_dimension=768
            )
            if not exists_ok:
                log.warning("audit_image_missing", record_id=record.id, path=str(image_path))
                return None

        for attempt in range(2):
            audit_kw: dict[str, Any] = {
                "image_path": image_path,
                "caption": caption,
                "structure_json": structure_json,
            }
            if supports_source_ds:
                audit_kw["source_dataset"] = getattr(record, "source_dataset", None)
            if supports_payload and cached_payload is not None:
                audit_kw["image_payload"] = cached_payload
            if attempt > 0 and supports_retry_tuning:
                audit_kw["temperature"] = 0.0
                audit_kw["extra_body"] = {"repetition_penalty": 1.08}
            try:
                result = await tier1_engine.audit_record(**audit_kw)
            except Exception as exc:
                log.warning(
                    "audit_attempt_failed",
                    record_id=record.id,
                    attempt=attempt,
                    error=str(exc),
                )
                if attempt == 0:
                    continue
                raise
            if result is not None:
                return result
        return None

    def check_ensemble_disagreement(
        self,
        record: ManifestRecord,
        audit_result: AuditOutput,
    ) -> bool:
        """Check if the audit result disagrees with earlier pipeline stages.

        Returns True if there's a disagreement that needs Tier-2 escalation.
        """
        disagreements = []

        # Audit says caption doesn't match but Stage 5 produced it with high confidence
        if not audit_result.caption_matches_image:
            if record.caption_output:
                stage5_conf = record.caption_output.get("confidence", 0)
                if stage5_conf > 0.8:
                    disagreements.append("caption_confidence_mismatch")

        # Audit says structure doesn't match but Stage 6 produced it
        if not audit_result.structure_matches_image:
            if record.structure_output:
                disagreements.append("structure_mismatch")

        # Audit found safety issues but Stage 4 said "safe"
        if audit_result.safety_issues and record.safety_tier == "safe":
            disagreements.append("safety_mismatch")

        if disagreements:
            log.info(
                "ensemble_disagreement",
                record_id=record.id,
                disagreements=disagreements,
            )
            return True

        return False

    def compute_audit_stats(
        self, results: list[tuple[str, AuditOutput | None]]
    ) -> dict[str, Any]:
        """Compute aggregate audit statistics.

        Returns stats dict and whether the pipeline passes the threshold.
        """
        total = len(results)
        passed = sum(
            1 for _, r in results if r is not None and r.overall_pass
        )
        failed = sum(
            1 for _, r in results if r is not None and not r.overall_pass
        )
        errored = sum(1 for _, r in results if r is None)

        pass_rate = passed / total if total > 0 else 0.0

        stats = {
            "total_audited": total,
            "passed": passed,
            "failed": failed,
            "errored": errored,
            "pass_rate": round(pass_rate, 4),
            "threshold": self._pass_threshold,
            "pipeline_passes": pass_rate >= self._pass_threshold,
        }

        if not stats["pipeline_passes"]:
            log.error(
                "audit_threshold_failed",
                pass_rate=stats["pass_rate"],
                threshold=self._pass_threshold,
            )
        else:
            log.info("audit_passed", **stats)

        return stats

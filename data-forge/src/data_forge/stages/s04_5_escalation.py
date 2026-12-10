"""Stage 4.5: Escalation — Tier-2 second opinion on borderline records."""

from __future__ import annotations

import asyncio
import math
from typing import Any, ClassVar

from data_forge.config import PipelineConfig
from data_forge.inference.client import accepts_kwarg, get_global_image_cache
from data_forge.inference.tier2 import Tier2Engine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s04_5")


@register_stage("s04_5_escalation")
class EscalationStage(Stage):
    name = "s04_5_escalation"
    requires: ClassVar[tuple[str, ...]] = ("s04_safety",)

    async def run(self, manifest: Manifest, config: PipelineConfig,
                  record_ids: list[str], engine: Any | None = None) -> StageResult:
        result = StageResult(stage_name=self.name)
        borderline_ids = manifest.get_borderline_ids(record_ids)
        if not borderline_ids:
            return result
        self.require_vlm_engine(config, engine)
        if engine is None:
            return result

        records = manifest.get_records_by_ids(borderline_ids)
        borderline = [r for r in records if r.safety_tier == "borderline"]
        if not borderline:
            return result

        tier2 = Tier2Engine(engine, config)
        cache = get_global_image_cache()
        resolved = escalated = 0
        stage_cfg = config.get_stage("s04_5_escalation")
        flush_batch = max(1, int(stage_cfg.get("batch_size", 256)))
        conf_threshold = float(stage_cfg.get("confidence_threshold", 0.85))
        use_reasoning = bool(stage_cfg.get("reasoning_mode", True))
        supports_blur = accepts_kwarg(tier2.reclassify_safety, "had_privacy_blur")
        supports_payload = accepts_kwarg(tier2.reclassify_safety, "image_payload")
        supports_reasoning = accepts_kwarg(tier2.reclassify_safety, "use_reasoning")
        sem = asyncio.Semaphore(min(64, config.vllm_server.max_num_seqs))

        async def _eval_rec(rec):
            raw_path = rec.scrubbed_image_path or rec.image_path
            if not raw_path:
                return None
            try:
                img_path = resolve_data_path(config.data_root, raw_path)
            except (OSError, ValueError):
                return None
            if supports_payload:
                exists_ok, cached_payload = await asyncio.to_thread(
                    cache.stat_and_get_payload, img_path, max_dimension=768
                )
                if not exists_ok:
                    return None
            else:
                if not await asyncio.to_thread(img_path.is_file):
                    return None
                cached_payload = None

            tier1_output = rec.safety_output or {}
            had_face_blur = any(
                isinstance(d, str) and "face_detected" in d
                for d in (getattr(rec, "pii_detections", None) or [])
            )
            kwargs: dict[str, Any] = {}
            if supports_blur and had_face_blur:
                kwargs["had_privacy_blur"] = True
            if supports_payload and cached_payload is not None:
                kwargs["image_payload"] = cached_payload
            if supports_reasoning and use_reasoning:
                kwargs["use_reasoning"] = True

            async with sem:
                t2_result = await tier2.reclassify_safety(img_path, tier1_output, **kwargs)
            return rec, tier1_output, t2_result

        for i in range(0, len(borderline), flush_batch):
            batch_recs = borderline[i : i + flush_batch]
            eval_tasks = [_eval_rec(r) for r in batch_recs]
            eval_results = await asyncio.gather(*eval_tasks, return_exceptions=True)

            updates: list[dict[str, Any]] = []
            for rec, res in zip(batch_recs, eval_results, strict=True):
                if isinstance(res, Exception):
                    log.error("tier2_escalation_exception", record_id=rec.id, error=str(res))
                    updates.append({
                        "id": rec.id,
                        "new_status": "excluded_pending_review",
                        "reason": f"Tier-2 inference exception: {res}",
                        "exclusion_reason": "escalation_exception",
                    })
                    escalated += 1
                    continue
                if not res:
                    updates.append({
                        "id": rec.id,
                        "new_status": "excluded_pending_review",
                        "reason": "Tier-2 image missing or unreadable",
                        "exclusion_reason": "image_missing",
                    })
                    escalated += 1
                    continue

                _, tier1_output, t2_result = res
                if t2_result is None:
                    updates.append({
                        "id": rec.id,
                        "new_status": "excluded_pending_review",
                        "reason": "Tier-2 inference failed",
                        "exclusion_reason": "escalation_failed",
                    })
                    escalated += 1
                    continue

                t2_tier = getattr(t2_result, "tier", None)
                conf = getattr(t2_result, "confidence", None)
                invalid_conf = (
                    conf is None
                    or not isinstance(conf, (int, float))
                    or math.isnan(float(conf))
                    or math.isinf(float(conf))
                )
                if t2_tier == "safe" and not invalid_conf and float(conf) >= conf_threshold:
                    updates.append({
                        "id": rec.id,
                        "safety_tier": "safe",
                        "safety_output": t2_result.model_dump(),
                    })
                    resolved += 1
                elif t2_tier == "unsafe":
                    updates.append({
                        "id": rec.id,
                        "new_status": "excluded_unsafe",
                        "reason": f"Tier-2 confirmed unsafe: {t2_result.rationale}",
                        "safety_tier": "unsafe",
                        "safety_output": t2_result.model_dump(),
                        "exclusion_reason": "tier2_confirmed_unsafe",
                    })
                    escalated += 1
                else:
                    reason = (
                        f"Tier-2 safe verdict confidence {conf} < {conf_threshold}"
                        if t2_tier == "safe"
                        else "Persistent borderline after Tier-2 review"
                    )
                    updates.append({
                        "id": rec.id,
                        "new_status": "excluded_pending_review",
                        "reason": reason,
                        "safety_output": t2_result.model_dump(),
                        "exclusion_reason": "persistent_borderline",
                    })
                    escalated += 1

            if updates:
                manifest.bulk_update_records(updates, stage="escalation")
            log.info("escalation_subchunk_flushed", batch=len(batch_recs), resolved=resolved, escalated=escalated)

        result.records_processed = resolved
        result.records_excluded = escalated
        log.info("escalation_complete", resolved=resolved, escalated=escalated)
        return result

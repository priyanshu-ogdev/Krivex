"""Stage 4: Safety — NSFW/harmful content classification via Tier-1."""

from __future__ import annotations

import asyncio
import math
from typing import Any, ClassVar

from data_forge.config import PipelineConfig
from data_forge.inference.client import accepts_kwarg, get_global_image_cache
from data_forge.inference.tier1 import Tier1Engine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s04")


@register_stage("s04_safety")
class SafetyStage(Stage):
    name = "s04_safety"
    requires: ClassVar[tuple[str, ...]] = ("s03_5_pii_scrub",)

    async def run(self, manifest: Manifest, config: PipelineConfig,
                  record_ids: list[str], engine: Any | None = None) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s04_safety")
        conf_threshold = stage_cfg.get("confidence_threshold", 0.8)

        records = manifest.get_records_by_ids(record_ids)
        records = [r for r in records if r.status == "pii_scrubbed"]
        if not records:
            return result
        self.require_vlm_engine(config, engine)
        if engine is None:
            return result

        tier1 = Tier1Engine(engine, config)
        supports_blur_hint = True
        supports_payload_arg = accepts_kwarg(tier1.classify_safety, "image_payload")
        cache = get_global_image_cache()
        processed = excluded = failed = 0

        async def _process(rec):
            nonlocal supports_blur_hint, supports_payload_arg
            raw_path = rec.scrubbed_image_path or rec.image_path
            if not raw_path:
                return {"id": rec.id, "status": "excluded_failed", "reason": "No image path specified", "exclusion_reason": "image_missing"}
            try:
                img_path = resolve_data_path(config.data_root, raw_path)
            except (OSError, ValueError):
                return {"id": rec.id, "status": "excluded_failed", "reason": "Invalid image path", "exclusion_reason": "image_missing"}
            if supports_payload_arg:
                exists_ok, cached_payload = await asyncio.to_thread(
                    cache.stat_and_get_payload, img_path, max_dimension=768
                )
                if not exists_ok:
                    return {"id": rec.id, "status": "excluded_failed", "reason": "Image missing", "exclusion_reason": "image_missing"}
            else:
                if not await asyncio.to_thread(img_path.is_file):
                    return {"id": rec.id, "status": "excluded_failed", "reason": "Image missing", "exclusion_reason": "image_missing"}
                cached_payload = None

            had_face_blur = any(
                isinstance(d, str) and "face_detected" in d
                for d in (getattr(rec, "pii_detections", None) or [])
            )
            max_retries = stage_cfg.get("max_retries_on_schema_fail", 1)
            safety_out = None
            for attempt in range(max_retries + 1):
                try:
                    if supports_blur_hint and had_face_blur:
                        try:
                            if supports_payload_arg and cached_payload is not None:
                                try:
                                    safety_out = await tier1.classify_safety(
                                        img_path, had_privacy_blur=True, image_payload=cached_payload
                                    )
                                except TypeError:
                                    supports_payload_arg = False
                                    safety_out = await tier1.classify_safety(img_path, had_privacy_blur=True)
                            else:
                                safety_out = await tier1.classify_safety(img_path, had_privacy_blur=True)
                        except TypeError:
                            supports_blur_hint = False
                            safety_out = await tier1.classify_safety(img_path)
                    else:
                        if supports_payload_arg and cached_payload is not None:
                            try:
                                safety_out = await tier1.classify_safety(img_path, image_payload=cached_payload)
                            except TypeError:
                                supports_payload_arg = False
                                safety_out = await tier1.classify_safety(img_path)
                        else:
                            safety_out = await tier1.classify_safety(img_path)
                    if safety_out is not None:
                        break
                except Exception as e:
                    log.warning("safety_extraction_error", record_id=rec.id, attempt=attempt, error=str(e))
                    safety_out = None

            if safety_out is None:
                return {"id": rec.id, "status": "excluded_failed", "reason": "Safety inference failed after retries", "exclusion_reason": "inference_failed"}

            out_dict = safety_out.model_dump()
            conf = safety_out.confidence
            invalid_conf = (
                conf is None
                or not isinstance(conf, (int, float))
                or math.isnan(float(conf))
                or math.isinf(float(conf))
            )

            if safety_out.tier == "unsafe":
                return {"id": rec.id, "status": "excluded_unsafe", "reason": safety_out.rationale, "tier": "unsafe", "out": out_dict, "exclusion_reason": "unsafe_content"}
            elif safety_out.tier != "safe" or invalid_conf or float(conf) < conf_threshold:
                return {"id": rec.id, "status": "safety_classified", "tier": "borderline", "out": out_dict}
            else:
                return {"id": rec.id, "status": "safety_classified", "tier": "safe", "out": out_dict}

        batch_concurrency = max(1, int(stage_cfg.get("batch_size", 512)))
        flush_batch = min(max(batch_concurrency, 256), 1024)
        worker_count = min(batch_concurrency, len(records))
        done_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max(64, batch_concurrency * 2))
        rec_iter = iter(records)

        async def _worker() -> None:
            while True:
                rec = next(rec_iter, None)
                if rec is None:
                    return
                try:
                    res_item = await _process(rec)
                except Exception as exc:
                    res_item = {
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": f"Safety unexpected error: {exc}",
                        "exclusion_reason": "inference_failed",
                    }
                await done_queue.put(res_item)

        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        updates: list[dict[str, Any]] = []

        def _flush_updates() -> None:
            if not updates:
                return
            flushed_count = len(updates)
            manifest.bulk_update_records(updates, stage="safety")
            updates.clear()
            log.info(
                "safety_subchunk_flushed",
                chunk_processed=flushed_count,
                total_processed=processed,
                total_excluded=excluded,
                total_failed=failed,
            )

        try:
            for _ in range(len(records)):
                res = await done_queue.get()
                status = res["status"]
                update_item: dict[str, Any] = {
                    "id": res["id"],
                    "new_status": status,
                    "safety_tier": res.get("tier"),
                    "safety_output": res.get("out"),
                }
                if status == "safety_classified":
                    processed += 1
                else:
                    update_item["reason"] = res.get("reason")
                    update_item["exclusion_reason"] = res.get("exclusion_reason")
                    if status == "excluded_failed":
                        failed += 1
                    else:
                        excluded += 1
                updates.append(update_item)

                if len(updates) >= flush_batch:
                    _flush_updates()

            _flush_updates()
        finally:
            await asyncio.gather(*workers, return_exceptions=True)

        result.records_processed = processed
        result.records_excluded = excluded
        result.records_failed = failed
        return result

"""Stage 5-OCR: OCR text extraction specialist stage."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from data_forge.config import PipelineConfig
from data_forge.data.schema_validator import SchemaValidator
from data_forge.inference.client import accepts_explicit_kwarg, get_global_image_cache
from data_forge.inference.ocr import OCREngine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s05_ocr")


@register_stage("s05_ocr_enrichment")
class OCREnrichmentStage(Stage):
    """Sub-stage: OCR text extraction (runs in a separate model swap phase)."""

    name = "s05_ocr_enrichment"
    requires: ClassVar[tuple[str, ...]] = ("s06_structure",)

    async def run(
        self,
        manifest: Manifest,
        config: PipelineConfig,
        record_ids: list[str],
        engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        records = manifest.get_records_by_ids(record_ids)
        # By the time this phase runs, Stage 6 (Structure) has normally advanced records
        # to "structured" — or "recaptioned" if structure extraction was skipped/disabled.
        records = [r for r in records if r.status in ("structured", "recaptioned")]
        if not records:
            return result
        if hasattr(manifest, "_conn") and manifest._conn is not None:
            try:
                already_redacted: set[str] = set()
                id_list = [r.id for r in records]
                for b_start in range(0, len(id_list), 900):
                    batch = id_list[b_start : b_start + 900]
                    q = (
                        "SELECT record_id, "
                        "MAX(CASE WHEN stage = 'pii_text_redact' THEN timestamp END) AS last_redact, "
                        "MAX(CASE WHEN stage IN ('recaption', 'structure', 'ocr_enrichment', 'vlm_unified_phase4') THEN timestamp END) AS last_extract "
                        f"FROM stage_history WHERE record_id IN ({','.join('?' for _ in batch)}) "
                        "GROUP BY record_id "
                        "HAVING last_redact IS NOT NULL AND (last_extract IS NULL OR last_redact >= last_extract)"
                    )
                    already_redacted.update(row[0] for row in manifest._conn.execute(q, batch).fetchall())
                if already_redacted:
                    records = [r for r in records if r.id not in already_redacted]
                    log.info("ocr_skipped_already_pii_redacted", skipped=len(already_redacted), remaining=len(records))
            except Exception as e:
                log.warning("ocr_pii_history_check_failed", error=str(e))
        if not records:
            return result
        self.require_vlm_engine(config, engine)
        from data_forge.data.domain_tagger import _GENERAL_DESIGN_SOURCES

        needs_ocr = config.strict_vlm_no_fallback or any(
            not (r.domain == "general_design" or r.source_dataset in _GENERAL_DESIGN_SOURCES)
            for r in records
        )
        if needs_ocr and engine is None:
            updates = [{
                "id": rec.id,
                "new_status": "excluded_failed",
                "reason": "OCR inference engine unavailable; refusing unscanned text",
                "exclusion_reason": "ocr_engine_unavailable",
            } for rec in records if not (rec.domain == "general_design" or rec.source_dataset in _GENERAL_DESIGN_SOURCES)]
            manifest.bulk_update_records(updates, stage="ocr_enrichment")
            result.records_failed = len(updates)
            records = [r for r in records if (r.domain == "general_design" or r.source_dataset in _GENERAL_DESIGN_SOURCES)]
            if not records:
                return result

        ocr = OCREngine(engine, config) if (needs_ocr and engine is not None) else None
        cache = get_global_image_cache()
        supports_payload = ocr is not None and accepts_explicit_kwarg(ocr.extract_text, "image_payload")
        supports_retry_tuning = (
            ocr is not None
            and accepts_explicit_kwarg(ocr.extract_text, "temperature")
            and accepts_explicit_kwarg(ocr.extract_text, "extra_body")
        )
        processed = failed = 0

        async def _process(rec):
            # Bypass OCR extraction for non-UI general visual datasets (e.g. pd12m, cc12m)
            from data_forge.data.domain_tagger import _GENERAL_DESIGN_SOURCES
            if not config.strict_vlm_no_fallback and (
                rec.domain == "general_design" or rec.source_dataset in _GENERAL_DESIGN_SOURCES
            ):
                from data_forge.inference.structured_output import OCROutput
                empty_ocr = OCROutput(
                    text_regions=[],
                    primary_language="en",
                    total_text_regions=0,
                    confidence=1.0,
                )
                return rec.id, rec.status, empty_ocr, None
            ocr_out = None
            last_err = None
            try:
                raw_path = rec.scrubbed_image_path or rec.image_path
                if not raw_path:
                    return rec.id, rec.status, None, "Image path is missing"
                img_path = resolve_data_path(config.data_root, raw_path)
            except Exception as e:
                return rec.id, rec.status, None, f"Image path resolution failed: {e}"

            cached_payload: tuple[str, str] | None = None
            if supports_payload:
                exists_ok, cached_payload = await asyncio.to_thread(
                    cache.stat_and_get_payload, img_path, max_dimension=1024
                )
                if not exists_ok:
                    return rec.id, rec.status, None, "Image missing"

            for attempt in range(3):
                try:
                    ocr_kw: dict[str, Any] = {}
                    if supports_payload and cached_payload is not None:
                        ocr_kw["image_payload"] = cached_payload
                    if attempt > 0 and supports_retry_tuning:
                        ocr_kw["temperature"] = 0.0
                        ocr_kw["extra_body"] = {"repetition_penalty": 1.08}
                    ocr_out = await ocr.extract_text(img_path, **ocr_kw)  # type: ignore[union-attr]
                    if ocr_out is not None:
                        break
                except Exception as e:
                    last_err = str(e)
                    log.warning("ocr_inference_error", record_id=rec.id, attempt=attempt, error=last_err)
                    if attempt < 2:
                        await asyncio.sleep(0.5 * (attempt + 1))

            if ocr_out:
                return rec.id, rec.status, ocr_out, None
            return rec.id, rec.status, None, f"OCR inference failed: {last_err or 'no structured result'}"

        stage_cfg = config.get_stage("s05_ocr_enrichment")
        batch_concurrency = max(1, int(stage_cfg.get("batch_size", 320)))
        worker_count = min(batch_concurrency, len(records))
        done_queue: asyncio.Queue[tuple[str, str, Any, str | None]] = asyncio.Queue(
            maxsize=max(64, batch_concurrency * 2)
        )
        rec_iter = iter(records)

        async def _worker() -> None:
            while True:
                rec = next(rec_iter, None)
                if rec is None:
                    return
                try:
                    item = await _process(rec)
                except Exception as exc:
                    item = (rec.id, rec.status, None, f"OCR unexpected error: {exc}")
                await done_queue.put(item)

        validator = SchemaValidator(config.schemas_dir)
        FLUSH_SIZE = 128
        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        updates: list[dict[str, Any]] = []
        try:
            for _ in range(len(records)):
                rec_id, current_status, ocr_out, error = await done_queue.get()
                if error:
                    log.warning("ocr_extraction_failed", record_id=rec_id, error=error)
                    updates.append({
                        "id": rec_id,
                        "new_status": "excluded_failed",
                        "reason": error,
                        "exclusion_reason": "ocr_failed",
                    })
                    failed += 1
                elif ocr_out is not None:
                    ocr_payload = ocr_out.model_dump() if hasattr(ocr_out, "model_dump") else ocr_out
                    valid_ocr, ocr_errors = validator.validate_ocr(ocr_payload) if isinstance(ocr_payload, dict) else (False, ["Non-dict OCR payload"])
                    if not valid_ocr:
                        log.warning("ocr_schema_validation_failed", record_id=rec_id, errors=ocr_errors[:3])
                        updates.append({
                            "id": rec_id,
                            "new_status": "excluded_failed",
                            "reason": f"OCR schema invalid: {ocr_errors[:2]}",
                            "exclusion_reason": "ocr_schema_invalid",
                        })
                        failed += 1
                    else:
                        updates.append({
                            "id": rec_id,
                            "new_status": current_status,
                            "ocr_output": ocr_payload,
                        })
                        processed += 1
                if len(updates) >= FLUSH_SIZE:
                    manifest.bulk_update_records(updates, stage="ocr_enrichment")
                    updates.clear()

            if updates:
                manifest.bulk_update_records(updates, stage="ocr_enrichment")
                updates.clear()
        finally:
            await asyncio.gather(*workers, return_exceptions=True)

        result.records_processed = processed
        result.records_failed = failed
        return result

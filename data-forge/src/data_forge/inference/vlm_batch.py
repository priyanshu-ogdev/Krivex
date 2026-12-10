"""VLM Unified Batch Processing & Pipeline Extraction Coordinator.

Provides high-performance data structures and concurrent record extraction
to eliminate redundant sequential barrier passes over the manifest, redundant
disk I/O, base64 encoding cycles, and Vision Transformer prefill recomputations.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_forge.config import PipelineConfig
from data_forge.data.schema_validator import SchemaValidator
from data_forge.inference.client import (
    ImagePayloadCache,
    InferenceClient,
    accepts_explicit_kwarg,
    get_global_image_cache,
)
from data_forge.inference.ocr import OCREngine
from data_forge.inference.structured_output import CaptionOutput, StructureOutput
from data_forge.inference.tier1 import Tier1Engine
from data_forge.logging_setup import get_logger
from data_forge.manifest import ManifestRecord
from data_forge.stages.s05_5_pii_text_redact import contains_sensitive_pii
from data_forge.utils.caption_hygiene import (
    clean_training_caption,
    has_privacy_blur_commentary,
    is_degenerate_or_refusal_caption,
)
from data_forge.utils.caption_hints import resolve_caption_hint
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("inference.vlm_batch")


def is_refusal_caption(text: str | None) -> bool:
    """Reject boilerplate VLM refusals and repetition collapse so recaption retries."""
    rejected, _reason = is_degenerate_or_refusal_caption(text)
    return rejected


def _build_ocr_layout_hint(
    base_hint: str | None,
    structure_res: StructureOutput | Any | None,
    ocr_res: Any | None,
) -> str | None:
    """Fuse extracted layout_type, theme, and PII-sanitized OCR visible labels into a caption hint."""
    parts: list[str] = []
    if base_hint:
        parts.append(base_hint)
    if structure_res is not None:
        ltype = (
            structure_res.get("layout_type")
            if isinstance(structure_res, dict)
            else getattr(structure_res, "layout_type", None)
        )
        elems = (
            structure_res.get("elements")
            if isinstance(structure_res, dict)
            else getattr(structure_res, "elements", None)
        ) or []
        bg_style = (
            structure_res.get("background_style")
            if isinstance(structure_res, dict)
            else getattr(structure_res, "background_style", None)
        )
        if ltype and ltype != "freeform":
            parts.append(f"Layout pattern: {ltype} (~{len(elems)} primary blocks)")
        if bg_style:
            parts.append(f"Theme: {bg_style}")
    if ocr_res is not None:
        regions = (
            ocr_res.get("text_regions")
            if isinstance(ocr_res, dict)
            else getattr(ocr_res, "text_regions", None)
        ) or []
        seen_txt: set[str] = set()
        snippets: list[str] = []
        for reg in regions:
            raw_txt = reg.get("text") if isinstance(reg, dict) else getattr(reg, "text", None)
            txt = (raw_txt or "").strip()
            if not txt or len(txt) > 48 or contains_sensitive_pii(txt):
                continue
            low = txt.lower()
            if low in seen_txt:
                continue
            seen_txt.add(low)
            role = reg.get("role") if isinstance(reg, dict) else getattr(reg, "role", None)
            if role in ("heading", "button_label", "tab_label", "menu_item"):
                snippets.append(f"{role}:{txt}")
            else:
                snippets.append(txt)
            if len(snippets) >= 12:
                break
        if snippets:
            parts.append("Visible OCR labels: " + " | ".join(snippets))
    return "; ".join(parts) if parts else None


@dataclass
class VLMRecordContext:
    """In-memory data structure for a record passing through VLM processing stages.

    Caches the loaded image payload and coordinates multi-stage VLM outputs
    (recaption, structural JSON, OCR) to eliminate redundant disk I/O, base64
    encoding, and ViT patch prefill recalculations.
    """

    record_id: str
    manifest_record: ManifestRecord
    image_path: Path | None = None
    source_caption: str | None = None

    # Cached encoded image payload (mime_type, base64_str)
    image_payload: tuple[str, str] | None = None

    # Stage outputs
    caption_output: CaptionOutput | None = None
    structure_output: StructureOutput | None = None
    ocr_output: Any | None = None

    # Execution state
    status: str = "pending"
    exclusion_reason: str | None = None
    failure_reason: str | None = None


class VLMUnifiedPassCoordinator:
    """Coordinates high-throughput, concurrent VLM extractions for record batches."""

    def __init__(
        self,
        config: PipelineConfig,
        tier1_engine: Tier1Engine,
        ocr_engine: OCREngine | None = None,
        image_cache: ImagePayloadCache | None = None,
    ) -> None:
        self.config = config
        self.tier1 = tier1_engine
        if ocr_engine is not None:
            self.ocr = ocr_engine
        elif hasattr(tier1_engine, "_engine") and tier1_engine._engine is not None:
            shared_sem = getattr(getattr(tier1_engine, "_client", None), "_semaphore", None)
            self.ocr = OCREngine(tier1_engine._engine, config, semaphore=shared_sem)
        else:
            self.ocr = None
        self.image_cache = image_cache or get_global_image_cache()
        self.validator = SchemaValidator(config.schemas_dir)

        structure_cfg = config.get_stage("s06_structure")
        self.max_structure_retries = structure_cfg.get("max_retries_on_schema_fail", 1)

    async def _extract_structure_with_retry(
        self,
        ctx: VLMRecordContext,
        structure_payload: tuple[str, str] | None = None,
    ) -> StructureOutput | None:
        """Extract UI structure with schema validation and retry loop."""
        if ctx.image_path is None:
            return None

        payload_to_use = ctx.image_payload if structure_payload is None else structure_payload
        supports_retry_tuning = (
            accepts_explicit_kwarg(self.tier1.extract_structure, "temperature")
            and accepts_explicit_kwarg(self.tier1.extract_structure, "extra_body")
        )
        structure_out = None
        for attempt in range(self.max_structure_retries + 1):
            try:
                struct_kw: dict[str, Any] = {"image_payload": payload_to_use}
                if attempt > 0 and supports_retry_tuning:
                    struct_kw["temperature"] = 0.0
                    struct_kw["extra_body"] = {"repetition_penalty": 1.08}
                structure_out = await self.tier1.extract_structure(
                    ctx.image_path,
                    **struct_kw,
                )
                if structure_out is not None:
                    out_dict = structure_out.model_dump()
                    valid, errors = self.validator.validate_structure(out_dict)
                    if valid:
                        return structure_out
                    log.warning(
                        "structure_schema_invalid",
                        record_id=ctx.record_id,
                        attempt=attempt,
                        errors=errors[:3],
                    )
                    structure_out = None
            except Exception as e:
                log.warning(
                    "structure_extraction_error",
                    record_id=ctx.record_id,
                    attempt=attempt,
                    error=str(e),
                )
                structure_out = None
        return None

    async def process_record(
        self,
        ctx: VLMRecordContext,
        run_recaption: bool = True,
        run_structure: bool = True,
        run_ocr: bool = True,
    ) -> VLMRecordContext:
        """Process a single record concurrently across requested VLM stages."""
        rec = ctx.manifest_record
        raw_path = rec.scrubbed_image_path or rec.image_path
        if not raw_path:
            ctx.status = "excluded_failed"
            ctx.failure_reason = "No image path specified"
            ctx.exclusion_reason = "image_missing"
            return ctx

        try:
            ctx.image_path = resolve_data_path(self.config.data_root, raw_path)
            if not ctx.image_path.is_file():
                ctx.status = "excluded_failed"
                ctx.failure_reason = "Image missing"
                ctx.exclusion_reason = "image_missing"
                return ctx
        except Exception as e:
            ctx.status = "excluded_failed"
            ctx.failure_reason = f"Image path resolution failed: {e}"
            ctx.exclusion_reason = "image_missing"
            return ctx

        # When talking to a local loopback server, pass file paths instead of 512px JPEG base64 so
        # the server uses task-native resolution (640px/768px) and hits RAM_IMAGE_CACHE across calls.
        tier1_client = getattr(self.tier1, "_client", None)
        use_local_path = isinstance(tier1_client, InferenceClient) and tier1_client.is_local
        struct_payload: tuple[str, str] | None = None
        ocr_payload: tuple[str, str] | None = None
        if use_local_path:
            try:
                if ctx.image_path.stat().st_size <= 0:
                    raise ValueError(f"Empty image file: {ctx.image_path}")
            except Exception as e:
                ctx.status = "excluded_failed"
                ctx.failure_reason = f"Image verification failed: {e}"
                ctx.exclusion_reason = "image_corrupt"
                return ctx
            ctx.image_payload = None
        else:
            # Remote/vLLM host: pre-encode task-calibrated sizes when source dims > 768px
            # (keeps small <=768px / synthetic test inputs sharing a single 768px payload cleanly).
            ds = getattr(rec, "source_dataset", None)
            nw = int(getattr(rec, "image_width", 0) or 0)
            nh = int(getattr(rec, "image_height", 0) or 0)
            max_native = max(nw, nh)
            ar_native = (max(nw, nh) / max(1, min(nw, nh))) if (nw > 0 and nh > 0) else 1.0
            try:
                high_res_dim = (
                    1024
                    if (
                        ar_native >= 2.0
                        or ds in ("figma2code", "omniact", "os_atlas_desktop_windows", "os_atlas_desktop")
                    )
                    else 896
                )
                if max_native > 768 and (run_structure or run_ocr):
                    shared_hi_res = await asyncio.to_thread(
                        self.image_cache.get_or_encode, ctx.image_path, max_dimension=high_res_dim
                    )
                    struct_payload = shared_hi_res if run_structure else None
                    ocr_payload = shared_hi_res if run_ocr else None
                    # Reuse 896px hi-res payload for Caption too so CPU encoding halves and MM cache
                    # hits across Structure/OCR/Caption on mobile/896px UIs; keep 768px for 1024px+ dense UIs.
                    if high_res_dim <= 896:
                        ctx.image_payload = shared_hi_res
                    else:
                        ctx.image_payload = (
                            await asyncio.to_thread(
                                self.image_cache.get_or_encode, ctx.image_path, max_dimension=768
                            )
                            if run_recaption
                            else shared_hi_res
                        )
                else:
                    ctx.image_payload = await asyncio.to_thread(
                        self.image_cache.get_or_encode, ctx.image_path, max_dimension=768
                    )
                    struct_payload = ctx.image_payload
                    ocr_payload = ctx.image_payload
            except Exception as e:
                ctx.status = "excluded_failed"
                ctx.failure_reason = f"Image read/encode failed: {e}"
                ctx.exclusion_reason = "image_corrupt"
                return ctx

        # Agent trajectory / grounding datasets store user commands rather than visual screen descriptions.
        ds = getattr(rec, "source_dataset", None)
        ctx.source_caption = resolve_caption_hint(ds, rec.source_caption)

        # Build concurrent tasks
        cap_retry_tuning = (
            accepts_explicit_kwarg(self.tier1.generate_caption, "temperature")
            and accepts_explicit_kwarg(self.tier1.generate_caption, "extra_body")
        )
        async def _caption_task(hint_override: str | None = None) -> CaptionOutput | None:
            if not run_recaption:
                return None
            eff_hint = ctx.source_caption if hint_override is None else hint_override
            for attempt in range(3):
                try:
                    cap_kw: dict[str, Any] = {
                        "source_caption_hint": eff_hint,
                        "image_payload": ctx.image_payload,
                    }
                    if attempt > 0 and cap_retry_tuning:
                        cap_kw["temperature"] = 0.0
                        cap_kw["extra_body"] = {"repetition_penalty": 1.08}
                    res = await self.tier1.generate_caption(
                        ctx.image_path,  # type: ignore[arg-type]
                        **cap_kw,
                    )
                    if res is not None:
                        raw_cap = getattr(res, "caption", None)
                        if has_privacy_blur_commentary(raw_cap):
                            if attempt == 0 and cap_retry_tuning:
                                log.info("caption_retry_blur_commentary", record_id=ctx.record_id)
                                continue
                            cleaned_cap = clean_training_caption(raw_cap)
                            if cleaned_cap and not is_refusal_caption(cleaned_cap):
                                res = res.model_copy(update={"caption": cleaned_cap})
                                return res
                        if not is_refusal_caption(raw_cap):
                            return res
                except Exception as e:
                    log.warning("caption_task_failed", record_id=ctx.record_id, attempt=attempt, error=str(e))
                if attempt < 2:
                    await asyncio.sleep(0.3 * (attempt + 1))
            return None

        def _source_structure_orientation_ok() -> bool:
            rw = int(getattr(rec, "image_width", 0) or 0)
            rh = int(getattr(rec, "image_height", 0) or 0)
            if rw <= 0 or rh <= 0 or rw == rh or ctx.image_path is None:
                return True
            try:
                from PIL import Image as _PILImage

                with _PILImage.open(ctx.image_path) as _im:
                    aw, ah = _im.size
                if aw > 0 and ah > 0 and (rw > rh) != (aw > ah):
                    return False
            except Exception:
                return True
            return True

        async def _structure_task() -> StructureOutput | None:
            if not run_structure:
                return None
            if (
                not self.config.strict_vlm_no_fallback
                and isinstance(rec.source_structure, dict)
                and {"elements", "layout_type", "hierarchy_depth"}.issubset(rec.source_structure)
                and isinstance(rec.source_structure.get("elements"), list)
                and bool(rec.source_structure.get("elements"))
                and _source_structure_orientation_ok()
            ):
                valid_source, source_errors = self.validator.validate_structure(rec.source_structure)
                if valid_source:
                    try:
                        return StructureOutput.model_validate(rec.source_structure)
                    except Exception:
                        pass
                else:
                    log.info("source_structure_not_canonical", record_id=ctx.record_id, errors=source_errors[:2])
            from data_forge.data.domain_tagger import _GENERAL_DESIGN_SOURCES
            if rec.domain == "general_design" or rec.source_dataset in _GENERAL_DESIGN_SOURCES:
                return StructureOutput(
                    elements=[],
                    layout_type="freeform",
                    hierarchy_depth=0,
                    background_style="image",
                )
            return await self._extract_structure_with_retry(ctx, structure_payload=struct_payload)

        async def _ocr_task() -> Any | None:
            if not run_ocr or self.ocr is None:
                return None
            from data_forge.data.domain_tagger import _GENERAL_DESIGN_SOURCES
            if rec.domain == "general_design" or rec.source_dataset in _GENERAL_DESIGN_SOURCES:
                from data_forge.inference.structured_output import OCROutput
                return OCROutput(
                    text_regions=[],
                    primary_language="en",
                    total_text_regions=0,
                    confidence=1.0,
                )
            ocr_retry_tuning = (
                accepts_explicit_kwarg(self.ocr.extract_text, "temperature")
                and accepts_explicit_kwarg(self.ocr.extract_text, "extra_body")
            )
            for attempt in range(3):
                try:
                    ocr_kw: dict[str, Any] = {"image_payload": ocr_payload}
                    if attempt > 0 and ocr_retry_tuning:
                        ocr_kw["temperature"] = 0.0
                        ocr_kw["extra_body"] = {"repetition_penalty": 1.08}
                    res = await self.ocr.extract_text(
                        ctx.image_path,  # type: ignore[arg-type]
                        **ocr_kw,
                    )
                    if res is not None:
                        return res
                except Exception as e:
                    log.warning("ocr_task_failed", record_id=ctx.record_id, attempt=attempt, error=str(e))
                if attempt < 2:
                    await asyncio.sleep(0.3 * (attempt + 1))
            return None

        ground_with_ocr = bool(self.config.get_stage("s05_recaption").get("ground_with_ocr", False))
        if ground_with_ocr and run_recaption and (run_ocr or run_structure):
            structure_res, ocr_res = await asyncio.gather(
                _structure_task(),
                _ocr_task(),
            )
            grounded_hint = _build_ocr_layout_hint(ctx.source_caption, structure_res, ocr_res)
            caption_res = await _caption_task(grounded_hint)
        else:
            # Execute VLM queries concurrently so vLLM groups them in continuous batch
            # and achieves prefix cache hits on identical vision tokens.
            caption_res, structure_res, ocr_res = await asyncio.gather(
                _caption_task(),
                _structure_task(),
                _ocr_task(),
            )

        # Validate stage outputs — fail record cleanly instead of fabricating fallback output
        if run_recaption and caption_res is None:
            ctx.status = "excluded_failed"
            ctx.failure_reason = "Caption inference failed"
            ctx.exclusion_reason = "inference_failed"
            return ctx

        if run_structure and structure_res is None:
            ctx.status = "excluded_failed"
            ctx.failure_reason = "Structure extraction failed after retries or timeout"
            ctx.exclusion_reason = "structure_extraction_failed"
            return ctx

        if run_ocr and ocr_res is None:
            ctx.status = "excluded_failed"
            ctx.failure_reason = "OCR returned no structured result"
            ctx.exclusion_reason = "ocr_failed"
            return ctx

        ctx.caption_output = caption_res
        ctx.structure_output = structure_res
        ctx.ocr_output = ocr_res
        if run_structure:
            ctx.status = "structured"
        elif run_recaption:
            ctx.status = "recaptioned"
        else:
            ctx.status = "success"
        return ctx

    async def process_subchunk(
        self,
        records: list[ManifestRecord],
        run_recaption: bool = True,
        run_structure: bool = True,
        run_ocr: bool = True,
        concurrency: int | None = None,
        *,
        on_flush: Callable[[list[VLMRecordContext]], None] | None = None,
        flush_every: int = 128,
    ) -> list[VLMRecordContext]:
        """Process a subchunk of records with bounded concurrency and optional incremental flushing."""
        if concurrency is None:
            concurrency = (
                self.config.get_stage("s05_recaption").get("batch_size")
                or self.config.get_stage("s06_structure").get("batch_size")
                or 128
            )

        contexts = [
            VLMRecordContext(
                record_id=r.id,
                manifest_record=r,
            )
            for r in records
        ]
        if not contexts:
            return []

        results: list[VLMRecordContext | None] = [None] * len(contexts)
        idx_iter = iter(range(len(contexts)))
        worker_count = min(max(1, int(concurrency)), len(contexts))
        done_queue: asyncio.Queue[tuple[int, VLMRecordContext]] = asyncio.Queue()

        async def _worker() -> None:
            while True:
                idx = next(idx_iter, None)
                if idx is None:
                    return
                res_ctx = await self.process_record(
                    contexts[idx],
                    run_recaption=run_recaption,
                    run_structure=run_structure,
                    run_ocr=run_ocr,
                )
                await done_queue.put((idx, res_ctx))

        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        pending_flush: list[VLMRecordContext] = []
        flush_thresh = max(1, int(flush_every))
        try:
            for _ in range(len(contexts)):
                idx, res_ctx = await done_queue.get()
                results[idx] = res_ctx
                if on_flush is not None:
                    pending_flush.append(res_ctx)
                    if len(pending_flush) >= flush_thresh:
                        on_flush(list(pending_flush))
                        pending_flush.clear()
            if on_flush is not None and pending_flush:
                on_flush(list(pending_flush))
                pending_flush.clear()
        finally:
            await asyncio.gather(*workers, return_exceptions=True)

        return [c for c in results if c is not None]

    @staticmethod
    def to_manifest_updates(
        contexts: list[VLMRecordContext],
        run_recaption: bool = True,
        run_structure: bool = True,
        run_ocr: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert processed contexts into manifest bulk update dictionaries."""
        updates: list[dict[str, Any]] = []
        for ctx in contexts:
            item: dict[str, Any] = {
                "id": ctx.record_id,
            }
            if ctx.status in ("structured", "recaptioned", "success"):
                if run_structure:
                    item["new_status"] = "structured"
                elif run_recaption:
                    item["new_status"] = "recaptioned"

                if run_recaption and ctx.caption_output:
                    item["caption"] = ctx.caption_output.caption
                    item["caption_output"] = ctx.caption_output.model_dump()
                if run_structure and ctx.structure_output:
                    item["structure_output"] = ctx.structure_output.model_dump()
                if run_ocr and ctx.ocr_output:
                    item["ocr_output"] = (
                        ctx.ocr_output.model_dump()
                        if hasattr(ctx.ocr_output, "model_dump")
                        else ctx.ocr_output
                    )
            else:
                item["new_status"] = "excluded_failed"
                item["reason"] = ctx.failure_reason
                item["exclusion_reason"] = ctx.exclusion_reason

            updates.append(item)
        return updates

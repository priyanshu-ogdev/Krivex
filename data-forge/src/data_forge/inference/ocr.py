"""Dedicated OCR engine — DeepSeek-OCR-2.

Specialized text-in-image extraction, separate from the general reasoning model.
2026 benchmarks show dedicated OCR models outperform general VLMs on layout/OCR
precision — this is why we don't reuse Tier-1 for OCR.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from data_forge.config import PipelineConfig
from data_forge.inference.client import InferenceClient
from data_forge.inference.engine import ModelEngine
from data_forge.inference.structured_output import OCROutput, OCRPIIOutput
from data_forge.logging_setup import get_logger

log = get_logger("inference.ocr")


class OCREngine:
    """High-level API for dedicated OCR extraction."""

    def __init__(
        self,
        engine: ModelEngine,
        config: PipelineConfig,
        *,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._engine = engine
        self._config = config
        self._client = InferenceClient(
            http_client=engine.vllm_client,
            model_id=config.models["ocr"].model_id,
            max_concurrent=config.vllm_server.max_num_seqs,
            extra_body=config.models["ocr"].chat_template_kwargs,
            semaphore=semaphore,
        )

    async def extract_text(
        self,
        image_path: Path,
        image_payload: tuple[str, str] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> OCROutput | None:
        """Extract all visible text from a UI screenshot."""
        prompt = self._config.get_prompt("ocr_extraction")
        max_tokens = self._config.get_stage("s05_ocr_enrichment").get("max_ocr_tokens", 4096)
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image_path": image_path,
            "image_payload": image_payload,
            "schema": OCROutput,
            "max_tokens": max_tokens,  # OCR can produce long output for text-heavy UIs
            "max_dimension": 1024,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        result = await self._client.complete(**kwargs)
        return result if isinstance(result, OCROutput) else None

    async def batch_extract_text(
        self,
        image_paths: list[Path],
        max_tokens: int | None = None,
        *,
        pii_mode: bool = False,
        max_dimension: int = 768,
        image_payloads: list[tuple[str, str] | None] | None = None,
        retry_on_validation_error: int = 1,
        temperature: float | None = None,
    ) -> list[OCROutput | OCRPIIOutput | None]:
        """Batch OCR extraction supporting full UI schema or lean PII-redaction schema."""
        schema_cls: type[OCROutput] | type[OCRPIIOutput] = OCROutput
        prompt = self._config.get_prompt("ocr_extraction")
        if pii_mode:
            try:
                prompt = self._config.get_prompt("ocr_extraction_pii")
                schema_cls = OCRPIIOutput
            except Exception:
                schema_cls = OCRPIIOutput
        resolved_max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else int(self._config.get_stage("s05_ocr_enrichment").get("max_ocr_tokens", 4096))
        )
        resolved_temp = (0.0 if pii_mode else 0.1) if temperature is None else float(temperature)
        items: list[dict[str, Any]] = []
        for idx, p in enumerate(image_paths):
            itm: dict[str, Any] = {"_image_path": str(p), "_id": str(p)}
            if image_payloads is not None and idx < len(image_payloads) and image_payloads[idx] is not None:
                itm["_image_payload"] = image_payloads[idx]
            items.append(itm)
        results = await self._client.complete_batch(
            items=items,
            prompt_template=prompt,
            schema=schema_cls,
            max_tokens=resolved_max_tokens,
            temperature=resolved_temp,
            max_dimension=max_dimension,
            retry_on_validation_error=retry_on_validation_error,
        )
        return [r if isinstance(r, (OCROutput, OCRPIIOutput)) else None for r in results]

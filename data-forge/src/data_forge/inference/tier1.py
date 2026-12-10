"""Tier-1 bulk pipeline engine — Qwen3.6-35B-A3B.

Handles: recaptioning, structural extraction, aesthetic scoring,
safety classification (first pass), license text parsing, audit pass.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from data_forge.config import PipelineConfig
from data_forge.inference.client import InferenceClient
from data_forge.inference.engine import ModelEngine
from data_forge.inference.structured_output import (
    AuditOutput,
    CaptionOutput,
    LicenseOutput,
    QualityOutput,
    SafetyOutput,
    StructureOutput,
)
from data_forge.logging_setup import get_logger

log = get_logger("inference.tier1")


_QUALITY_DOMAIN_CONTEXT: dict[str, str] = {
    "crello": (
        "Domain context: Marketing graphic / social banner design — evaluate composition, typography, "
        "visual balance, and contrast; do NOT penalize for lacking app chrome or interactive widgets."
    ),
    "pku_poster": (
        "Domain context: Promotional graphic poster — evaluate hierarchy, focal imagery, typography, "
        "and contrast; do NOT penalize for lacking app chrome or interactive widgets."
    ),
    "doclaynet": (
        "Domain context: Structured editorial document / report / manual layout — evaluate multi-column alignment, "
        "table grid clarity, and typography legibility; clean grayscale print pages should NOT be penalized as legacy software UI or tagged not_a_ui."
    ),
    "figma_slides": (
        "Domain context: Presentation slide layout — evaluate graphic composition, headline/body hierarchy, "
        "and intentional whitespace; clean minimalist hero slides are intentional."
    ),
}

_AUDIT_STRUCTURE_DOMAIN_CONTEXT: dict[str, str] = {
    "crello": (
        "Domain note: Graphic/social banner design (`crello`). `layout_type: \"freeform\"` with sparse container "
        "elements is intentional when text overlays are captured via OCR rather than interactive widget DOMs."
    ),
    "pku_poster": (
        "Domain note: Promotional graphic poster. `layout_type: \"freeform\"` with minimal container nodes is valid."
    ),
    "doclaynet": (
        "Domain note: Printed editorial/financial document page (`doclaynet`) — evaluate multi-column text/table/heading blocks cleanly."
    ),
    "figma_slides": (
        "Domain note: Presentation slide layout (`figma_slides`) — evaluate slide regions cleanly without requiring interactive web chrome."
    ),
}


def _compact_structure_for_audit(structure_json: str, max_chars: int = 9000) -> str:
    """Keep dense structure trees compact and safely inside max_model_len."""
    if len(structure_json) <= max_chars:
        return structure_json
    try:
        parsed = json.loads(structure_json)
    except Exception:
        return structure_json[:max_chars]
    if not isinstance(parsed, dict):
        return structure_json[:max_chars]
    compact = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
    if len(compact) <= max_chars:
        return compact
    elems = parsed.get("elements")
    if isinstance(elems, list) and len(elems) > 12:
        total_elems = len(elems)
        for keep in (48, 32, 20, 12, 6):
            candidate_obj = {
                **parsed,
                "elements": elems[:keep],
                "elements_truncated": True,
                "total_elements": total_elems,
            }
            candidate = json.dumps(candidate_obj, separators=(",", ":"), ensure_ascii=False)
            if len(candidate) <= max_chars:
                return candidate
    return compact[:max_chars]


class Tier1Engine:
    """High-level API for Tier-1 model inference tasks."""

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
            model_id=config.models["tier1"].model_id,
            max_concurrent=config.vllm_server.max_num_seqs,
            extra_body=config.models["tier1"].chat_template_kwargs,
            semaphore=semaphore,
        )

    async def score_quality(
        self,
        image_path: Path,
        source_dataset: str | None = None,
        image_payload: tuple[str, str] | None = None,
    ) -> QualityOutput | None:
        prompt = self._config.get_prompt("aesthetic_scoring")
        ctx_note = _QUALITY_DOMAIN_CONTEXT.get(source_dataset or "")
        if ctx_note:
            prompt = f"{prompt}\n\n{ctx_note}"
        result = await self._client.complete(
            prompt=prompt,
            image_path=image_path,
            image_payload=image_payload,
            schema=QualityOutput,
            max_tokens=112,
        )
        return result if isinstance(result, QualityOutput) else None

    async def classify_safety(
        self,
        image_path: Path,
        had_privacy_blur: bool = False,
        image_payload: tuple[str, str] | None = None,
    ) -> SafetyOutput | None:
        prompt = self._config.get_prompt("safety_classification")
        if had_privacy_blur:
            prompt = (
                f"{prompt}\n\n"
                "Privacy note: Any elliptical blur over a face in this image was applied intentionally "
                "for PII protection and is NOT evidence of unsafe or censored content."
            )
        result = await self._client.complete(
            prompt=prompt,
            image_path=image_path,
            image_payload=image_payload,
            schema=SafetyOutput,
            max_tokens=120,
        )
        return result if isinstance(result, SafetyOutput) else None

    async def generate_caption(
        self,
        image_path: Path,
        source_caption_hint: str | None = None,
        image_payload: tuple[str, str] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CaptionOutput | None:
        prompt = self._config.get_prompt("recaption")
        # New: fold in the source dataset's own caption/label (e.g.
        # Screen2Words, PD12M/CC12M metadata) as a prior when one exists —
        # previously captured on ingestion but never actually reached this
        # call at all (see manifest.py's `source_caption` column, added
        # this revision). Explicitly a *hint*, not a ground truth to copy
        # verbatim — the VLM is still expected to produce its own dense,
        # structured caption; the hint just gives it a head start and a
        # sanity check against the source dataset's own label.
        if source_caption_hint:
            prompt = (
                f"{prompt}\n\nThe source dataset provides this original "
                f"label/caption for reference (verify and expand on it, "
                f"don't just repeat it verbatim): \"{source_caption_hint}\""
            )
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image_path": image_path,
            "image_payload": image_payload,
            "schema": CaptionOutput,
            "max_tokens": self._config.get_stage("s05_recaption").get(
                "max_caption_tokens", 512
            ),
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        merged_extra: dict[str, Any] = {"repetition_penalty": 1.03}
        if extra_body is not None:
            merged_extra.update(extra_body)
        kwargs["extra_body"] = merged_extra
        result = await self._client.complete(**kwargs)
        return result if isinstance(result, CaptionOutput) else None

    async def extract_structure(
        self,
        image_path: Path,
        image_payload: tuple[str, str] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> StructureOutput | None:
        prompt = self._config.get_prompt("structural_extraction")
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image_path": image_path,
            "image_payload": image_payload,
            "schema": StructureOutput,
            "max_tokens": self._config.get_stage("s06_structure").get(
                "max_structure_tokens", 2048
            ),
            "max_dimension": 896,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        merged_extra: dict[str, Any] = {"repetition_penalty": 1.03}
        if extra_body is not None:
            merged_extra.update(extra_body)
        kwargs["extra_body"] = merged_extra
        result = await self._client.complete(**kwargs)
        return result if isinstance(result, StructureOutput) else None

    async def verify_license(
        self, license_text: str, source_url: str
    ) -> LicenseOutput | None:
        prompt_template = self._config.get_prompt("license_verification")
        prompt = (
            f"{prompt_template}\n\n"
            f"## Source URL\n{source_url}\n\n"
            f"## License Page Content\n{license_text}"
        )
        result = await self._client.complete(
            prompt=prompt,
            schema=LicenseOutput,
            max_tokens=1024,
        )
        return result if isinstance(result, LicenseOutput) else None

    async def audit_record(
        self,
        image_path: Path,
        caption: str,
        structure_json: str,
        image_payload: tuple[str, str] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        source_dataset: str | None = None,
    ) -> AuditOutput | None:
        from data_forge.inference.structured_output import AuditCaptionOutput, AuditStructureOutput

        caption_prompt = self._config.get_prompt("audit_caption")
        caption_full_prompt = f"{caption_prompt}\n\n## Caption to Verify\n{caption}"

        structure_prompt = self._config.get_prompt("audit_structure")
        domain_note = _AUDIT_STRUCTURE_DOMAIN_CONTEXT.get(source_dataset or "")
        if domain_note:
            structure_prompt = f"{structure_prompt}\n\n{domain_note}"
        bounded_structure = _compact_structure_for_audit(structure_json)
        structure_full_prompt = f"{structure_prompt}\n\n## Structure to Verify\n{bounded_structure}"

        merged_extra: dict[str, Any] = {"repetition_penalty": 1.03}
        if extra_body is not None:
            merged_extra.update(extra_body)

        extra_kw: dict[str, Any] = {"extra_body": merged_extra}
        if image_payload is not None:
            extra_kw["image_payload"] = image_payload
        if temperature is not None:
            extra_kw["temperature"] = temperature

        caption_result, structure_result = await asyncio.gather(
            self._client.complete(
                prompt=caption_full_prompt,
                image_path=image_path,
                schema=AuditCaptionOutput,
                max_tokens=512,
                **extra_kw,
            ),
            self._client.complete(
                prompt=structure_full_prompt,
                image_path=image_path,
                schema=AuditStructureOutput,
                max_tokens=512,
                **extra_kw,
            ),
            return_exceptions=True,
        )

        if isinstance(caption_result, BaseException):
            log.warning("audit_caption_subcall_failed", error=str(caption_result))
        if isinstance(structure_result, BaseException):
            log.warning("audit_structure_subcall_failed", error=str(structure_result))

        if not isinstance(caption_result, AuditCaptionOutput) or not isinstance(structure_result, AuditStructureOutput):
            return None

        return AuditOutput(
            caption_matches_image=caption_result.caption_matches_image,
            structure_matches_image=structure_result.structure_matches_image,
            quality_issues=[],
            safety_issues=[],
            accuracy_issues=caption_result.accuracy_issues,
            hallucination_issues=caption_result.hallucination_issues,
            overall_pass=caption_result.overall_pass and structure_result.overall_pass,
            confidence=min(caption_result.confidence, structure_result.confidence),
            rationale=f"Caption: {caption_result.rationale} Structure: {structure_result.rationale}",
        )

    async def batch_score_quality(
        self, image_paths: list[Path]
    ) -> list[QualityOutput | None]:
        prompt = self._config.get_prompt("aesthetic_scoring")
        items = [{"_image_path": str(p), "_id": str(p)} for p in image_paths]
        results = await self._client.complete_batch(
            items=items,
            prompt_template=prompt,
            schema=QualityOutput,
            max_tokens=512,
        )
        return [r if isinstance(r, QualityOutput) else None for r in results]

    async def batch_classify_safety(
        self,
        image_paths: list[Path],
        prompt_key: str = "safety_classification",
        max_tokens: int = 512,
    ) -> list[SafetyOutput | None]:
        prompt = self._config.get_prompt(prompt_key)
        items = [{"_image_path": str(p), "_id": str(p)} for p in image_paths]
        results = await self._client.complete_batch(
            items=items,
            prompt_template=prompt,
            schema=SafetyOutput,
            max_tokens=max_tokens,
        )
        return [r if isinstance(r, SafetyOutput) else None for r in results]

    # REMOVED: synthesize_conversation(). It generated the planner's
    # synthetic SFT training conversations for the now-removed
    # s01_6_planner_synthesis.py. The planner ships frozen now (RAG over
    # UICrit's real critique text + constrained JSON decoding, no
    # fine-tune) — see the PRD's no-RLHF-loop revision — so nothing in
    # this pipeline generates synthetic conversational content anymore.

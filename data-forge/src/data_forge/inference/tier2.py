"""Tier-2 escalation engine — Qwen3.6-27B dense.

Handles: borderline safety re-evaluation, ambiguous license classification,
and cross-check on Tier-1 audit disagreements. Only invoked for escalated cases.
"""

from __future__ import annotations

from pathlib import Path

from data_forge.config import PipelineConfig
from data_forge.inference.client import InferenceClient
from data_forge.inference.engine import ModelEngine
from data_forge.inference.structured_output import (
    AuditOutput,
    LicenseOutput,
    SafetyOutput,
)
from data_forge.logging_setup import get_logger

log = get_logger("inference.tier2")


class Tier2Engine:
    """High-level API for Tier-2 escalation inference.

    Tier-2 provides a higher-capability second opinion on borderline cases.
    Volume is small by design (only escalated records).
    """

    def __init__(self, engine: ModelEngine, config: PipelineConfig) -> None:
        self._engine = engine
        self._config = config
        loaded_key = getattr(engine, "_current_model", None)
        if isinstance(loaded_key, str) and loaded_key in config.models:
            active_spec = config.models[loaded_key]
        else:
            active_spec = config.models.get("tier2") or config.models.get("tier1")
        if active_spec is None:
            raise ValueError("Neither 'tier2' nor 'tier1' model is configured in models.yaml")
        self._client = InferenceClient(
            http_client=engine.vllm_client,
            model_id=active_spec.model_id,
            max_concurrent=min(64, config.vllm_server.max_num_seqs),
            extra_body=active_spec.chat_template_kwargs,
        )

    async def reclassify_safety(
        self,
        image_path: Path,
        tier1_output: dict,
        *,
        had_privacy_blur: bool = False,
        image_payload: tuple[str, str] | None = None,
        use_reasoning: bool = False,
    ) -> SafetyOutput | None:
        """Re-evaluate a borderline safety classification with Tier-2.

        Includes Tier-1's original assessment in the prompt so Tier-2
        can make an informed second opinion.
        """
        prompt = self._config.get_prompt("safety_classification")
        blur_note = (
            "\n\nPrivacy note: Any elliptical blur over a face in this image was applied intentionally "
            "for PII protection and is NOT evidence of unsafe or censored content."
            if had_privacy_blur
            else ""
        )
        enhanced_prompt = (
            f"{prompt}{blur_note}\n\n"
            f"## Context: Tier-1 Assessment (for reference)\n"
            f"The initial classifier marked this as 'borderline' with the "
            f"following rationale: {tier1_output.get('rationale', 'N/A')}\n"
            f"Flags: {tier1_output.get('flags', [])}\n\n"
            f"Please provide your independent assessment. Verify strictly against the visible image whether any flagged concerns actually exist or if the initial assessment was a false positive. Do not assume the initial flags are correct."
        )
        req_extra = {"chat_template_kwargs": {"enable_thinking": True}} if use_reasoning else None
        result = await self._client.complete(
            prompt=enhanced_prompt,
            image_path=image_path,
            image_payload=image_payload,
            schema=SafetyOutput,
            max_tokens=512 if use_reasoning else 160,
            temperature=0.05,  # Very low temp for escalation decisions
            extra_body=req_extra,
        )
        return result if isinstance(result, SafetyOutput) else None

    async def reclassify_license(
        self, license_text: str, source_url: str, tier1_output: dict
    ) -> LicenseOutput | None:
        """Re-evaluate an ambiguous license classification with Tier-2."""
        prompt = self._config.get_prompt("license_verification")
        enhanced_prompt = (
            f"{prompt}\n\n"
            f"## Context: Initial Assessment (for reference)\n"
            f"The initial classifier returned confidence "
            f"{tier1_output.get('confidence', 'N/A')} with classification: "
            f"{tier1_output.get('license_type', 'N/A')}\n"
            f"Summary: {tier1_output.get('summary', 'N/A')}\n\n"
            f"## Source URL\n{source_url}\n\n"
            f"## License Page Content\n{license_text}\n\n"
            f"Please provide your independent assessment."
        )
        result = await self._client.complete(
            prompt=enhanced_prompt,
            schema=LicenseOutput,
            max_tokens=1024,
            temperature=0.05,
        )
        return result if isinstance(result, LicenseOutput) else None

    async def re_audit(
        self,
        image_path: Path,
        caption: str,
        structure_json: str,
        tier1_audit: dict,
    ) -> AuditOutput | None:
        """Re-audit a record where Tier-1 audit disagreed with earlier stages."""
        caption_prompt = self._config.get_prompt("audit_caption")
        structure_prompt = self._config.get_prompt("audit_structure")

        enhanced_prompt = (
            f"{caption_prompt}\n\n"
            f"## Caption to Verify\n{caption}\n\n"
            f"---\n\n"
            f"{structure_prompt}\n\n"
            f"## Structural JSON to Verify\n{structure_json}\n\n"
            f"---\n\n"
            f"## Context: Initial Audit Assessment\n"
            f"The first audit returned: overall_pass={tier1_audit.get('overall_pass')}, "
            f"confidence={tier1_audit.get('confidence')}\n"
            f"Rationale: {tier1_audit.get('rationale', 'N/A')}\n"
            f"Issues: {tier1_audit.get('accuracy_issues', [])}\n\n"
            f"Please provide your independent assessment. Carefully inspect the image to determine whether the reported issues are genuinely present or if the first audit hallucinated an error. Base your verdict strictly on the actual image."
        )
        result = await self._client.complete(
            prompt=enhanced_prompt,
            image_path=image_path,
            schema=AuditOutput,
            max_tokens=1024,
            temperature=0.05,
        )
        return result if isinstance(result, AuditOutput) else None

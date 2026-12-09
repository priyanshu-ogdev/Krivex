"""Tests for structured output Pydantic models."""

import pytest

from data_forge.inference.structured_output import (
    CaptionOutput,
    LicenseOutput,
    QualityOutput,
    SafetyOutput,
    StructureOutput,
    OCROutput,
)


class TestCaptionOutput:
    def test_valid(self):
        data = {"caption": "A" * 25, "ui_elements_mentioned": ["button"], "confidence": 0.9}
        out = CaptionOutput.model_validate(data)
        assert out.confidence == 0.9

    def test_caption_too_short(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            CaptionOutput(caption="short", ui_elements_mentioned=["b"], confidence=0.5)

    def test_schema_generation(self):
        schema = CaptionOutput.model_json_schema()
        assert "caption" in schema["properties"]
        assert schema["required"] == ["caption", "ui_elements_mentioned", "confidence"]


class TestStructureOutput:
    def test_nested_elements(self):
        data = {
            "elements": [
                {"type": "container", "bbox": [0, 0, 1, 1], "children": [
                    {"type": "button", "bbox": [0.1, 0.1, 0.3, 0.15], "label": "Submit", "children": []},
                ]},
            ],
            "layout_type": "form",
            "hierarchy_depth": 2,
        }
        out = StructureOutput.model_validate(data)
        assert len(out.elements) == 1
        assert len(out.elements[0].children) == 1

    def test_empty_elements(self):
        # NOTE: "unknown"/0 were never valid values for this schema
        # (layout_type is a closed Literal set, hierarchy_depth requires
        # >=1 for a real screen) — fixed to match the live schema rather
        # than loosening validation to match a stale fixture.
        data = {
            "elements": [],
            "layout_type": "freeform",
            "hierarchy_depth": 1,
        }
        out = StructureOutput.model_validate(data)
        assert len(out.elements) == 0

class TestOCROutput:
    def test_empty_regions(self):
        # NOTE: the field is `primary_language`, not `language`, and
        # `confidence` is required — fixed to match the live schema.
        data = {
            "text_regions": [],
            "primary_language": "en",
            "confidence": 1.0,
        }
        out = OCROutput.model_validate(data)
        assert len(out.text_regions) == 0


class TestSafetyOutput:
    def test_valid_tiers(self):
        for tier in ["safe", "borderline", "unsafe"]:
            out = SafetyOutput(
                tier=tier, confidence=0.9,
                rationale="Test rationale that is long enough.", flags=[]
            )
            assert out.tier == tier

    def test_invalid_tier(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            SafetyOutput(tier="maybe", confidence=0.5, rationale="Hmm not sure about this.", flags=[])


class TestLicenseOutput:
    def test_conservative_defaults(self):
        out = LicenseOutput(
            license_type="Unknown", confidence=0.3,
            source_citation="No clear license text found on the page."
        )
        assert out.redistribution_allowed is False
        assert out.commercial_use_allowed is False
        assert out.research_only is False


class TestQualityOutput:
    def test_score_range(self):
        out = QualityOutput(
            aesthetic_score=0.75, resolution_adequate=True,
            is_complete_ui=True, design_era="modern", confidence=0.88
        )
        assert 0.0 <= out.aesthetic_score <= 1.0


class TestRobustJSONParsing:
    def test_parse_json_with_markdown_fences(self):
        from data_forge.inference.client import _parse_json_robustly
        raw = "```json\n{\"aesthetic_score\": 0.85, \"resolution_adequate\": true, \"is_complete_ui\": true, \"design_era\": \"modern\", \"confidence\": 0.95}\n```"
        parsed = _parse_json_robustly(raw)
        out = QualityOutput.model_validate(parsed)
        assert out.aesthetic_score == 0.85

    def test_parse_json_truncated_unclosed_brackets(self):
        from data_forge.inference.client import _parse_json_robustly
        # Truncated JSON missing closing brackets and braces
        raw = "{\"caption\": \"A modern blue dashboard with graphs\", \"ui_elements_mentioned\": [\"button\", \"card\""
        parsed = _parse_json_robustly(raw)
        assert parsed["caption"] == "A modern blue dashboard with graphs"
        assert parsed["ui_elements_mentioned"] == ["button", "card"]

    def test_sanitize_bbox_rectifies_inverted_coords(self):
        from data_forge.inference.structured_output import sanitize_bbox
        # x_min > x_max and y_min > y_max
        inverted = [0.8, 0.9, 0.2, 0.1]
        rectified = sanitize_bbox(inverted)
        assert rectified[0] <= rectified[2]
        assert rectified[1] <= rectified[3]
        assert rectified == [0.2, 0.1, 0.8, 0.9]

    def test_prune_degenerate_zero_area_bboxes(self):
        data = {
            "elements": [
                {"type": "button", "bbox": [0.1, 0.2, 0.1, 0.2], "label": "Zero Area"},  # 0 width and height
                {"type": "button", "bbox": [0.1, 0.2, 0.4, 0.5], "label": "Valid Button"},
            ],
            "layout_type": "form",
            "hierarchy_depth": 1,
        }
        out = StructureOutput.model_validate(data)
        assert len(out.elements) == 1
        assert out.elements[0].label == "Valid Button"

    def test_sanitize_bbox_clamps_normalized_overshoot_instead_of_dividing_by_1000(self):
        from data_forge.inference.structured_output import sanitize_bbox

        # Slight overshoot on normalized [0..1] coords must clamp to [0, 1], not shrink x1/1000 into (0, 0)
        assert sanitize_bbox([0.1, 0.95, 0.9, 1.04]) == [0.1, 0.95, 0.9, 1.0]
        assert sanitize_bbox([-0.02, 0.2, 0.8, 1.05]) == [0.0, 0.2, 0.8, 1.0]
        # True 0..1000 VLM scale still divides by 1000 cleanly
        assert sanitize_bbox([100, 200, 800, 900]) == [0.1, 0.2, 0.8, 0.9]
        # Post-clamp zero-height edge box [0.1, 1.0, 0.9, 1.04] -> [0.1, 1.0, 0.9, 1.0] must be pruned
        out = StructureOutput.model_validate({
            "elements": [
                {"type": "text_label", "bbox": [0.1, 1.0, 0.9, 1.04], "label": "Edge Footer"},
                {"type": "button", "bbox": [0.1, 0.92, 0.9, 1.03], "label": "Submit"},
            ],
            "layout_type": "form",
            "hierarchy_depth": 1,
        })
        assert len(out.elements) == 1
        assert out.elements[0].bbox == [0.1, 0.92, 0.9, 1.0]

    def test_caption_prompt_echo_filtering(self):
        data = {
            "caption": "You are a UI recaptioning model: A modern blue dashboard for settings and account management.",
            "ui_elements_mentioned": ["button"],
            "confidence": 0.9,
        }
        out = CaptionOutput.model_validate(data)
        assert not out.caption.lower().startswith("you are a ui recaptioning model")
        assert "A modern blue dashboard" in out.caption

    def test_caption_special_token_and_conversational_filler_removal(self):
        data = {
            "caption": "<|im_start|>system\nAs an AI language model, sure! Here is the caption: A sleek user profile interface with navigation bar and dark theme.<|im_end|>",
            "ui_elements_mentioned": ["navigation_bar"],
            "confidence": 0.95,
        }
        out = CaptionOutput.model_validate(data)
        assert "<|im_start|>" not in out.caption
        assert "<|im_end|>" not in out.caption
        assert "as an ai" not in out.caption.lower()
        assert out.caption.startswith("A sleek user profile interface")

    def test_ocr_count_sync_and_prompt_echo_filter(self):
        data = {
            "text_regions": [
                {"text": "Login", "bbox": [0.1, 0.1, 0.2, 0.15], "role": "button_label"},
                {"text": "Specialized OCR model: this screenshot contains", "bbox": [0.0, 0.0, 0.5, 0.1], "role": "other"},
                {"text": "<|im_start|>Password<|im_end|>", "bbox": [0.1, 0.2, 0.3, 0.25], "role": "input_placeholder"},
            ],
            "primary_language": "en",
            "total_text_regions": 10,  # Deliberate mismatch from model
            "confidence": 0.98,
        }
        out = OCROutput.model_validate(data)
        # Prompt echo should be filtered, Password token scrubbed, total count synced
        assert len(out.text_regions) == 2
        assert out.total_text_regions == 2
        assert out.text_regions[0].text == "Login"
        assert out.text_regions[1].text == "Password"

    def test_ocr_text_region_normalizes_qwen_aliases_and_default_role(self):
        data = {
            "text_regions": [
                {"content": "Call 800-555-0199", "bbox_2d": [100, 200, 400, 260]},
            ],
            "confidence": 0.92,
        }
        out = OCROutput.model_validate(data)
        assert len(out.text_regions) == 1
        assert out.text_regions[0].text == "Call 800-555-0199"
        assert out.text_regions[0].bbox == [0.1, 0.2, 0.4, 0.26]
        assert out.text_regions[0].role == "other"

    def test_ocr_pii_output_schema_lean_and_list_fallback(self):
        from data_forge.inference.structured_output import OCRPIIOutput

        out = OCRPIIOutput.model_validate([
            {"text": "alice@example.com", "box": [0.1, 0.2, 0.5, 0.25]},
            {"text": "As an AI model", "bbox": [0.0, 0.0, 0.5, 0.1]},
            {"text": "degenerate", "bbox": [0.3, 0.3, 0.3, 0.3]},
        ])
        assert len(out.text_regions) == 1
        assert out.text_regions[0].text == "alice@example.com"
        assert out.text_regions[0].bbox == [0.1, 0.2, 0.5, 0.25]



"""Comprehensive tests for Structure-to-LayoutIR conversion and deterministic wireframe synthesis."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from data_forge.config import DatasetSpec, PipelineConfig, StageConfig
from data_forge.stages.s12_model_data_export import ModelDataExportStage
from data_forge.utils.structure_converter import (
    TAXONOMY_MAP,
    _sanitize_bbox,
    structure_to_layout_ir,
)
from data_forge.utils.wireframe_renderer import (
    RENDERER_SPEC_HASH,
    RENDERER_VERSION,
    render_wireframe,
    synthesize_record_wireframe,
)


class TestStructureConverter:
    def test_ocr_verbatim_fusion_replaces_vlm_generic_labels(self):
        """Verify OCR verbatim text replaces VLM generic purpose strings."""
        structure = {
            "layout_type": "form",
            "hierarchy_depth": 1,
            "elements": [
                {
                    "type": "button",
                    "bbox": [0.1, 0.7, 0.4, 0.8],
                    "label": "Primary submit action button",
                },
                {
                    "type": "text_input",
                    "bbox": [0.1, 0.3, 0.9, 0.45],
                    "label": "Search query input",
                },
            ],
        }
        ocr_output = {
            "text_regions": [
                {
                    "text": "Deploy to Production",
                    "bbox": [0.12, 0.72, 0.38, 0.78],
                },
                {
                    "text": "Search repositories...",
                    "bbox": [0.15, 0.33, 0.60, 0.42],
                },
            ],
        }

        layout = structure_to_layout_ir(structure, ocr_output, canvas_w=800, canvas_h=600)

        nodes_by_type = {n.type: n for n in layout.nodes if n.id != "root"}
        assert "button" in nodes_by_type
        assert "input" in nodes_by_type  # normalized from text_input

        # OCR text fused directly into the button node
        assert nodes_by_type["button"].text == "Deploy to Production"
        assert nodes_by_type["input"].text == "Search repositories..."

    def test_depth_aware_z_indexing_prevents_container_occlusion(self):
        """Verify nested children get higher z-indices than enclosing cards/containers."""
        structure = {
            "layout_type": "dashboard",
            "hierarchy_depth": 2,
            "elements": [
                {
                    "type": "container",
                    "bbox": [0.05, 0.05, 0.95, 0.95],
                    "children": [
                        {
                            "type": "card",
                            "bbox": [0.1, 0.1, 0.9, 0.5],
                            "children": [
                                {
                                    "type": "button",
                                    "bbox": [0.15, 0.35, 0.45, 0.45],
                                    "label": "Confirm",
                                }
                            ],
                        }
                    ],
                }
            ],
        }

        layout = structure_to_layout_ir(structure, canvas_w=1024, canvas_h=768)
        non_root_nodes = [n for n in layout.nodes if n.id != "root"]
        assert len(non_root_nodes) == 3

        container_node = [n for n in non_root_nodes if n.type == "container"][0]
        card_node = [n for n in non_root_nodes if n.type == "card"][0]
        button_node = [n for n in non_root_nodes if n.type == "button"][0]

        # Strictly ascending z-index hierarchy
        assert container_node.z_index < card_node.z_index
        assert card_node.z_index < button_node.z_index
        assert button_node.parent == card_node.id
        assert card_node.parent == container_node.id

    def test_rectifies_inverted_and_degenerate_boxes(self):
        """Verify inverted coordinates and zero-area boxes are sanitized cleanly."""
        # Inverted box
        bbox_inv = _sanitize_bbox([0.8, 0.9, 0.2, 0.3])
        assert bbox_inv is not None
        x1, y1, x2, y2 = bbox_inv
        assert x1 == 0.2 and x2 == 0.8
        assert y1 == 0.3 and y2 == 0.9

        # Zero-area point/line rejected
        assert _sanitize_bbox([0.5, 0.5, 0.5, 0.5]) is None
        assert _sanitize_bbox([0.2, 0.3, 0.2, 0.8]) is None

        # Out-of-bounds clamped cleanly without /1000 shrinkage on slight >1.0 overshoot
        bbox_oob = _sanitize_bbox([-0.1, -0.2, 1.5, 1.2])
        assert bbox_oob == (0.0, 0.0, 1.0, 1.0)
        assert _sanitize_bbox([0.1, 0.92, 0.9, 1.04]) == (0.1, 0.92, 0.9, 1.0)

    def test_structure_converter_omits_redacted_pii_markers(self):
        """Wireframe LayoutIR must not render literal Stage 5.5 '[REDACTED]' tokens."""
        structure = {
            "layout_type": "form",
            "hierarchy_depth": 1,
            "elements": [
                {"type": "button", "bbox": [0.2, 0.6, 0.8, 0.75], "label": "Contact [REDACTED]"},
            ],
        }
        ocr = {
            "text_regions": [
                {"text": "[REDACTED]", "bbox": [0.1, 0.2, 0.5, 0.26], "role": "body"},
                {"text": "Sign Up", "bbox": [0.25, 0.62, 0.75, 0.72], "role": "button_label"},
            ]
        }
        layout = structure_to_layout_ir(structure, ocr, canvas_w=1024, canvas_h=1024)
        all_texts = [n.text for n in layout.nodes if n.text]
        assert not any("[REDACTED]" in t for t in all_texts)
        assert any("Sign Up" in t for t in all_texts)

    def test_taxonomy_normalization(self):
        """Verify fine-grained VLM types map into canonical renderable archetypes."""
        assert TAXONOMY_MAP["text_input"] == "input"
        assert TAXONOMY_MAP["navigation_bar"] == "container"
        assert TAXONOMY_MAP["tab_bar"] == "container"
        assert TAXONOMY_MAP["list_item"] == "card"
        assert TAXONOMY_MAP["text_label"] == "text"


class TestWireframeRenderer:
    def test_renders_high_contrast_3channel_rgb(self, tmp_path):
        """Verify wireframe renderer outputs standard 3-channel RGB image with correct size."""
        structure = {
            "layout_type": "form",
            "hierarchy_depth": 1,
            "elements": [
                {"type": "card", "bbox": [0.05, 0.05, 0.95, 0.95]},
                {"type": "button", "bbox": [0.1, 0.7, 0.5, 0.85], "label": "Save Changes"},
                {"type": "text_input", "bbox": [0.1, 0.2, 0.9, 0.35], "label": "Full Name"},
            ],
        }
        layout = structure_to_layout_ir(structure, canvas_w=720, canvas_h=1280, style="dark")
        out_png = tmp_path / "test_wireframe.png"

        result = render_wireframe(layout, out_png, style="dark")
        assert result.is_file()
        assert RENDERER_SPEC_HASH is not None
        assert RENDERER_VERSION.startswith("krivex.renderer.v2.")

        with Image.open(result) as img:
            assert img.mode == "RGB"
            assert img.size == (720, 1280)

    def test_synthesize_record_wireframe_matches_target_dimensions(self, tmp_path):
        """Verify synthesize_record_wireframe extracts target image dimensions exactly."""
        data_root = tmp_path / "data_root"
        data_root.mkdir(parents=True, exist_ok=True)
        img_p = data_root / "scrubbed_target.png"
        Image.new("RGB", (640, 480), color=(30, 30, 30)).save(img_p)

        class FakeRecord:
            id = "rec_001"
            scrubbed_image_path = "scrubbed_target.png"
            structure_output = {
                "layout_type": "form",
                "hierarchy_depth": 1,
                "elements": [{"type": "button", "bbox": [0.2, 0.6, 0.8, 0.8], "label": "Login"}],
            }
            ocr_output = {
                "text_regions": [{"text": "Log In", "bbox": [0.25, 0.65, 0.75, 0.75]}],
            }

        config = PipelineConfig()
        config.data_root = data_root

        out_wf = synthesize_record_wireframe(FakeRecord(), config)
        assert out_wf is not None
        assert out_wf.is_file()

        with Image.open(out_wf) as img:
            assert img.mode == "RGB"
            assert img.size == (640, 480)


class TestS12ExportWithSynthesizedWireframe:
    def test_exports_with_zero_renderer_exclusions_when_wireframe_present(
        self, manifest, config, data_root, sample_image
    ):
        """Verify end-to-end export has 100% pass rate when condition wireframe is synthesized."""
        config.stages["s09_heldout"] = StageConfig(
            enabled=True,
            params={"source_disjoint": True},
        )
        config.datasets["test_ui"] = DatasetSpec(
            display_name="Test UI",
            source_type="huggingface",
            repo_id="example/test-ui",
            category="web_ui",
            training_eligible=True,
            synthetic_status="real",
            provenance_url="https://example.test/test-ui",
            quality_tier="silver",
            training_targets=["polish_qwen_image21"],
            license_status="verified",
            revision="a" * 40,
        )

        target_rel = str(sample_image.relative_to(data_root))
        record = manifest.create_record(
            source_dataset="test_ui",
            source_file="screen-01.png",
            image_path=target_rel,
        )
        manifest.update_record(
            record.id,
            "test_setup",
            new_status="training_pool",
            domain="ui_first",
            scrubbed_image_path=target_rel,
            license_verified=True,
            pii_scrubbed=True,
            safety_tier="safe",
            caption="Polish this form into a production dashboard.",
            structure_output={
                "elements": [{"type": "button", "bbox": [0.1, 0.1, 0.8, 0.2], "label": "Submit"}],
                "layout_type": "form",
                "hierarchy_depth": 1,
                "background_style": "solid_light",
            },
            ocr_output={
                "text_regions": [{"text": "Submit Form", "bbox": [0.15, 0.12, 0.75, 0.18]}],
            },
            license_output={"repo_id": "example/test-ui", "source_revision": "a" * 40},
        )
        rec = manifest.get_record(record.id)

        # Synthesize wireframe condition image
        wf_path = synthesize_record_wireframe(rec, config)
        assert wf_path is not None
        assert wf_path.is_file()

        # Update manifest record with the condition image path
        manifest.update_record(
            rec.id,
            "s08_encoding",
            encoding_paths={"condition_image": str(wf_path.relative_to(data_root))},
        )
        rec = manifest.get_record(rec.id)

        # Export for Qwen Image 2.1
        summary = ModelDataExportStage()._export_qwen_image21(
            [rec], config, config.resolved_paths["model_data_root"]
        )

        assert summary["pairs_exported"] == 1
        assert summary["condition_renderer"]["available"] is True
        assert summary["exclusions_by_reason"].get("condition_renderer_unavailable", 0) == 0

        model_dir = config.resolved_paths["model_data_root"] / "polish_qwen_image21"
        entry = json.loads((model_dir / "manifest.jsonl").read_text().strip())
        assert entry["record_id"] == rec.id
        assert Path(model_dir / entry["condition_image"]).is_file()
        assert Path(model_dir / entry["target_image"]).is_file()

    def test_retains_unmatched_container_ocr_text_and_respects_64_node_cap_with_priority(self):
        """OCR text inside non-leaf containers must not vanish, and >64 node screens keep bottom controls."""
        elements = []
        # 50 top dividers + 1 non-leaf container banner + bottom controls beyond index 64
        for idx in range(45):
            y = round(0.05 + idx * 0.01, 3)
            elements.append({"type": "divider", "bbox": [0.05, y, 0.95, y + 0.005]})
        elements.append({
            "type": "container",
            "bbox": [0.05, 0.50, 0.95, 0.70],
            "children": [{"type": "image", "bbox": [0.06, 0.52, 0.25, 0.68]}],
        })
        for idx in range(25):
            y = round(0.71 + idx * 0.01, 3)
            elements.append({
                "type": "button",
                "bbox": [0.1, y, 0.4, min(0.99, y + 0.008)],
                "label": f"Submit {idx}",
            })
        structure = {"layout_type": "dashboard", "hierarchy_depth": 2, "elements": elements}
        ocr = {
            "text_regions": [
                {"text": "Banner Headline Offer", "bbox": [0.35, 0.55, 0.85, 0.63]},
            ]
        }
        layout = structure_to_layout_ir(structure, ocr, canvas_w=1080, canvas_h=1920)
        assert len(layout.nodes) <= 64
        texts = [n.text for n in layout.nodes if n.text]
        assert "Banner Headline Offer" in texts
        assert any("Submit 24" in t for t in texts)

    def test_wireframe_hidpi_font_scaling_light_theme_and_no_invented_labels(self, tmp_path):
        """HiDPI canvases scale fonts, honor solid_light theme, and omit synthetic placeholder text."""
        from types import SimpleNamespace
        from data_forge.utils.wireframe_renderer import _resolve_ui_fonts

        fonts_1x = _resolve_ui_fonts(scale=1.0)
        fonts_2x = _resolve_ui_fonts(scale=2.0)
        if hasattr(fonts_1x["body"], "size") and hasattr(fonts_2x["body"], "size"):
            assert fonts_2x["body"].size > fonts_1x["body"].size

        src_img = tmp_path / "screen_1080p.png"
        Image.new("RGB", (1920, 1080), (245, 245, 245)).save(src_img)
        cfg = PipelineConfig()
        cfg.data_root = tmp_path
        rec = SimpleNamespace(
            id="wf-hidpi-light",
            scrubbed_image_path=src_img.name,
            structure_output={
                "layout_type": "form",
                "hierarchy_depth": 1,
                "background_style": "solid_light",
                "elements": [
                    {"type": "button", "bbox": [0.1, 0.2, 0.4, 0.3]},
                    {"type": "input", "bbox": [0.1, 0.45, 0.6, 0.55]},
                ],
            },
            ocr_output=None,
        )
        wf_path = synthesize_record_wireframe(rec, cfg, output_path=tmp_path / "wf.png")
        assert wf_path is not None and wf_path.is_file()
        with Image.open(wf_path) as wf_img:
            assert wf_img.size == (1920, 1080)
            # Light canvas background rather than forced dark slate
            bg_rgb = wf_img.getpixel((2, 2))
            assert sum(bg_rgb) > 650
            # Unlabeled button must remain clean accent fill (uniform interior row, no fake "Action" glyphs)
            center_row = [wf_img.getpixel((x, 270)) for x in range(int(1920 * 0.18), int(1920 * 0.32))]
            assert len(set(center_row)) == 1

    def test_wireframe_infers_border_polarity_on_ambiguous_bg(self, tmp_path: Path):
        """Ambiguous background_style ('image'/'gradient') must match bright vs dark border luminance."""
        cfg = MagicMock()
        cfg.data_root = tmp_path

        light_img = tmp_path / "ambig_light.png"
        Image.new("RGB", (600, 400), (245, 245, 245)).save(light_img)
        rec_light = SimpleNamespace(
            id="wf-ambig-light",
            scrubbed_image_path=light_img.name,
            structure_output={
                "layout_type": "poster",
                "hierarchy_depth": 1,
                "background_style": "image",
                "elements": [{"type": "button", "bbox": [0.2, 0.2, 0.5, 0.4]}],
            },
            ocr_output=None,
        )
        wf_light = synthesize_record_wireframe(rec_light, cfg, output_path=tmp_path / "wf_light.png")
        assert wf_light is not None and wf_light.is_file()
        with Image.open(wf_light) as im:
            assert sum(im.getpixel((2, 2))) > 650

        dark_img = tmp_path / "ambig_dark.png"
        Image.new("RGB", (600, 400), (20, 25, 35)).save(dark_img)
        rec_dark = SimpleNamespace(
            id="wf-ambig-dark",
            scrubbed_image_path=dark_img.name,
            structure_output={
                "layout_type": "poster",
                "hierarchy_depth": 1,
                "background_style": "gradient",
                "elements": [{"type": "button", "bbox": [0.2, 0.2, 0.5, 0.4]}],
            },
            ocr_output=None,
        )
        wf_dark = synthesize_record_wireframe(rec_dark, cfg, output_path=tmp_path / "wf_dark.png")
        assert wf_dark is not None and wf_dark.is_file()
        with Image.open(wf_dark) as im:
            assert sum(im.getpixel((2, 2))) < 150

    def test_structure_converter_preserves_modal_and_prunes_color_noise_labels(self):
        """Modal dialogs keep modal semantics and noisy color/icon VLM labels do not leak into wireframes."""
        structure = {
            "layout_type": "modal",
            "hierarchy_depth": 2,
            "elements": [
                {"type": "modal", "bbox": [0.15, 0.15, 0.85, 0.85], "label": "Confirm dialog"},
                {"type": "button", "bbox": [0.2, 0.6, 0.4, 0.7], "label": "Blue button"},
                {"type": "button", "bbox": [0.5, 0.6, 0.7, 0.7], "label": "Submit button"},
                {"type": "icon", "bbox": [0.2, 0.2, 0.25, 0.25], "label": "Search icon"},
            ],
        }
        layout = structure_to_layout_ir(structure, None, canvas_w=1024, canvas_h=1024)
        by_raw = [n for n in layout.nodes if n.id != "root"]
        assert by_raw[0].type == "modal"
        assert by_raw[0].text is None
        assert by_raw[1].text is None  # "Blue button" stripped cleanly instead of rendering "Blue"
        assert by_raw[2].text == "Submit"
        assert by_raw[3].text is None  # icon without OCR match renders cleanly without text

    def test_nested_depth2_buttons_do_not_trigger_modal_scrim_and_card_ocr_stays_positioned(self, tmp_path):
        """Depth>=2 buttons must not paint full-screen modal scrims and leaf cards must preserve spatial OCR boxes."""
        structure = {
            "layout_type": "dashboard",
            "hierarchy_depth": 3,
            "background_style": "solid_light",
            "elements": [
                {
                    "type": "container",
                    "bbox": [0.05, 0.05, 0.95, 0.95],
                    "children": [
                        {
                            "type": "card",
                            "bbox": [0.10, 0.10, 0.45, 0.80],
                            "children": [
                                {"type": "button", "bbox": [0.15, 0.65, 0.40, 0.75], "label": "Upgrade"}
                            ],
                        },
                        {
                            "type": "card",
                            "bbox": [0.55, 0.10, 0.90, 0.80],
                            "children": [],
                        },
                    ],
                }
            ],
        }
        ocr = {
            "text_regions": [
                {"text": "Starter Plan", "bbox": [0.60, 0.18, 0.85, 0.26]},
                {"text": "$29/mo", "bbox": [0.60, 0.62, 0.80, 0.70]},
            ]
        }
        layout = structure_to_layout_ir(structure, ocr, canvas_w=800, canvas_h=600, style="light")
        card_nodes = [n for n in layout.nodes if n.type == "card"]
        text_nodes = [n for n in layout.nodes if n.type == "text"]
        assert len(card_nodes) == 2
        assert {n.text for n in text_nodes} == {"Starter Plan", "$29/mo"}
        assert all(n.z_index > max(c.z_index for c in card_nodes) for n in text_nodes)

        out_wf = render_wireframe(layout, tmp_path / "nested_light.png", style="light")
        with Image.open(out_wf) as img:
            # Corner background stays light (#F8FAFC = (248, 250, 252)), not darkened by modal scrim
            assert img.getpixel((2, 2)) == (248, 250, 252)
            # Nested depth-2 button renders with light-theme accent_color (#0F172A = (15, 23, 42)),
            # not as an opaque white modal dialog box (#FFFFFF)
            assert img.getpixel((int(0.38 * 800), int(0.70 * 600))) == (15, 23, 42)

    def test_deduplicates_cloned_subtrees_and_drops_full_canvas_leaf_wrapper(self):
        """Repeated cloned sibling subtrees and [0,0,1,1] childless wrappers must not consume wireframe node budget."""
        modal = {
            "type": "modal",
            "bbox": [0.0, 0.38, 1.0, 0.96],
            "label": "Quality dialog",
            "children": [
                {"type": "button", "bbox": [0.10, 0.80, 0.90, 0.90], "label": "Confirm"},
            ],
        }
        structure = {
            "layout_type": "modal",
            "hierarchy_depth": 1,
            "elements": [
                {"type": "container", "bbox": [0.0, 0.0, 1.0, 1.0], "children": []},
                {"type": "status_bar", "bbox": [0.0, 0.0, 1.0, 0.07], "label": "Status bar"},
                modal,
                dict(modal),
                dict(modal),
            ],
        }
        layout = structure_to_layout_ir(structure, None, canvas_w=1080, canvas_h=1920)
        modal_nodes = [n for n in layout.nodes if n.type == "modal"]
        button_nodes = [n for n in layout.nodes if n.type == "button"]
        wrapper_containers = [
            n for n in layout.nodes
            if n.id != "root" and n.type == "container" and n.bbox.x2 - n.bbox.x1 >= 0.95 and n.bbox.y2 - n.bbox.y1 >= 0.95
        ]
        assert len(modal_nodes) == 1
        assert len(button_nodes) == 1
        assert len(wrapper_containers) == 0

    def test_ocr_role_and_font_size_hierarchy_preserved_on_ocr_only_layout(self, tmp_path):
        """OCR-only layouts (e.g. Crello/DocLayNet) retain role and font_size_class in style_tokens."""
        structure = {"layout_type": "freeform", "hierarchy_depth": 0, "elements": []}
        ocr = {
            "text_regions": [
                {"text": "CENTER HERO", "bbox": [0.1, 0.45, 0.9, 0.65], "role": "heading", "font_size_class": "xlarge"},
                {"text": "Footnote caption", "bbox": [0.1, 0.85, 0.6, 0.92], "role": "caption", "font_size_class": "small"},
            ]
        }
        layout = structure_to_layout_ir(structure, ocr, canvas_w=800, canvas_h=800, style="light")
        txt_nodes = [n for n in layout.nodes if n.type == "text"]
        assert len(txt_nodes) == 2
        hero = next(n for n in txt_nodes if n.text == "CENTER HERO")
        cap = next(n for n in txt_nodes if n.text == "Footnote caption")
        assert hero.style_tokens["ocr_role"] == "heading"
        assert hero.style_tokens["font_size_class"] == "xlarge"
        assert cap.style_tokens["font_size_class"] == "small"
        out = render_wireframe(layout, tmp_path / "ocr_hier.png", style="light")
        assert out.is_file()

    def test_strips_vlm_meta_prefixes_and_suppresses_duplicate_ocr_labels(self):
        """VLM boilerplate prefixes and duplicate OCR fallback labels must not clutter wireframes."""
        structure = {
            "layout_type": "freeform",
            "hierarchy_depth": 1,
            "elements": [
                {"type": "headline", "bbox": [0.0, 0.15, 0.5, 0.25], "label": "Call to action headline: 'HELP US BECOME'"},
                {"type": "banner", "bbox": [0.0, 0.75, 1.0, 1.0], "label": "Bottom banner with Product Hunt logo and branding"},
                {"type": "headline", "bbox": [0.15, 0.40, 0.45, 0.45], "label": "Address: 211 HAINES ST"},
                {"type": "button", "bbox": [0.60, 0.80, 0.90, 0.90], "label": "Title: 'Vote Now'"},
            ],
        }
        ocr = {
            "text_regions": [
                {"text": "HELP US BECOME", "bbox": [0.11, 0.31, 0.39, 0.35], "role": "body"},
                {"text": "211 HAINES ST", "bbox": [0.06, 0.46, 0.30, 0.50], "role": "body"},
            ]
        }
        layout = structure_to_layout_ir(structure, ocr, canvas_w=940, canvas_h=788, style="light")
        texts = [n.text for n in layout.nodes if n.text]
        assert texts.count("HELP US BECOME") == 1
        assert texts.count("211 HAINES ST") == 1
        assert not any("Call to action headline" in t or "Bottom banner" in t or "Address:" in t for t in texts)
        assert "Vote Now" in texts

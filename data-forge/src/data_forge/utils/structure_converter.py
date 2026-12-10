"""Structure-to-LayoutIR Converter and OCR Fusion Bridge.

Converts DataForge `StructureOutput` (recursive UI element tree) and optional
`OCROutput` (verbatim text regions) into a canonical `LayoutIR` suitable for
deterministic wireframe rendering.

Key Architectural Guarantees:
1. OCR Verbatim Fusion: Replaces generic VLM descriptive labels (e.g. "Submit button")
   with exact pixel-level OCR text (e.g. "Deploy Cluster") using spatial containment.
2. Depth-Aware Z-Indexing: Top-level containers render at z=0, nested cards at z=10,
   inner buttons/inputs at z=20, preventing surface fill occlusion.
3. Coordinate Rectification: Clamps boxes to [0.0, 1.0], swaps inverted bounds, and
   enforces minimum width/height >= 0.005.
4. Taxonomy Normalization: Maps fine-grained VLM types (e.g. "text_input", "tab_bar")
   into canonical wireframe archetypes ("input", "container", etc.).
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Canonical Schema Definitions (Portable Fallback) ─────────────────────────
try:
    from krivex_inference.layout_ir import BBox, LayoutIR, LayoutNode, SceneArchetype
except ImportError:
    from enum import Enum

    class SceneArchetype(str, Enum):
        UI_LAYOUT = "ui_layout"
        GRAPHIC_POSTER = "graphic_poster"
        E_COMMERCE = "e_commerce"
        PORTRAIT_CHARACTER = "portrait_character"
        LANDSCAPE_SCENE = "landscape_scene"
        FREEFORM_ART = "freeform_art"

    class BBox(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x1: float = Field(ge=0.0, le=1.0)
        y1: float = Field(ge=0.0, le=1.0)
        x2: float = Field(ge=0.0, le=1.0)
        y2: float = Field(ge=0.0, le=1.0)

        @field_validator("x2")
        @classmethod
        def x_order(cls, value: float, info):
            x1 = info.data.get("x1")
            if x1 is not None and value <= x1:
                raise ValueError("x2 must be greater than x1")
            return value

        @field_validator("y2")
        @classmethod
        def y_order(cls, value: float, info):
            y1 = info.data.get("y1")
            if y1 is not None and value <= y1:
                raise ValueError("y2 must be greater than y1")
            return value

    class LayoutNode(BaseModel):
        model_config = ConfigDict(extra="forbid")
        id: str = Field(min_length=1, max_length=128)
        type: str
        bbox: BBox
        parent: str | None = None
        z_index: int = 0
        style_tokens: dict[str, Any] = Field(default_factory=dict)
        text: str | None = Field(default=None, max_length=4096)
        content_ref: str | None = None
        locked: bool = False
        is_focal_subject: bool = False
        facial_landmarks: dict[str, Any] | None = None
        identity_lock: bool = False
        source_asset_id: str | None = None

    class LayoutIR(BaseModel):
        model_config = ConfigDict(extra="forbid")
        version: str = "krivex.layout.v1"
        scene_archetype: str = "ui_layout"
        canvas_width: int = Field(default=1024, ge=1, le=8192)
        canvas_height: int = Field(default=1024, ge=1, le=8192)
        nodes: list[LayoutNode] = Field(default_factory=list, max_length=64)


# ── Taxonomy Mapping ─────────────────────────────────────────────────────────

TAXONOMY_MAP: dict[str, str] = {
    # Functional Inputs
    "text_input": "input",
    "search_input": "input",
    "text_field": "input",
    "textarea": "input",
    "input": "input",
    "search": "input",
    "dropdown": "input",
    "select": "input",
    "slider": "input",
    # Buttons & Interactive Actions
    "button": "button",
    "btn": "button",
    "submit_button": "button",
    "action_button": "button",
    "toggle": "button",
    "checkbox": "button",
    "radio_button": "button",
    "switch": "button",
    "icon_button": "button",
    "fab": "button",
    # Promotional Badges & Tags
    "badge": "badge",
    "banner": "banner",
    "tag": "badge",
    "chip": "badge",
    "pill": "badge",
    "status": "badge",
    # Structural Layout Containers
    "navigation_bar": "container",
    "navbar": "container",
    "tab_bar": "container",
    "toolbar": "container",
    "status_bar": "container",
    "container": "container",
    "modal": "modal",
    "dialog": "modal",
    "popup": "modal",
    "overlay": "modal",
    "drawer": "container",
    "sheet": "container",
    "sidebar": "container",
    "header": "container",
    "footer": "container",
    "region": "region",
    # Cards & Content Lists
    "card": "card",
    "list_item": "card",
    "table_row": "card",
    "tile": "card",
    "cell": "card",
    "list": "list",
    "table": "table",
    "divider": "divider",
    "separator": "divider",
    # Typography & Text Labels
    "text_label": "text",
    "text": "text",
    "label": "text",
    "heading": "headline",
    "headline": "headline",
    "title": "headline",
    "subhead": "subhead",
    "subtitle": "subhead",
    "body": "body_text",
    "body_text": "body_text",
    "paragraph": "body_text",
    "caption": "caption",
    "quote": "quote",
    # Media & Visual Assets
    "image": "image",
    "avatar": "product",
    "user_avatar": "product",
    "profile_pic": "product",
    "icon": "icon",
    "logo": "logo",
    "graphic": "shape",
    "shape": "shape",
    "illustration": "illustration",
    "photo": "image",
    "product": "product",
    "hero_image": "focal_subject",
}


_TEXT_BEARING_FALLBACK_TYPES = frozenset({
    "button",
    "input",
    "badge",
    "banner",
    "headline",
    "subhead",
    "body_text",
    "text",
    "caption",
    "quote",
})


_VLM_PREFIX_RE = re.compile(
    r"^(?:call\s+to\s+action\s+headline|main\s+headline|sub[- ]?headline|supporting\s+text|"
    r"event\s+(?:title|description)|contact\s+(?:instruction|details)|"
    r"address|venue|headline|title|subtitle|description|text\s+label|label)\s*:\s*",
    re.IGNORECASE,
)

_VLM_META_DESC_RE = re.compile(
    r"^(?:introductory\s+paragraph\s+text|email\s+address\s+text|phone\s+number\s+text|"
    r"location\s+text|date\s+text|footer\s+text|header\s+text|"
    r"(?:main|top|bottom|left|right|header|footer)\s+(?:banner|section|container|panel)\s+with\b.*|"
    r".*\bsection\s+header\b.*|.*\blogo\s+with\b.*|.*\bhorizontal\s+stripes\b.*|"
    r"(?:image|photograph|photo)\s+of\b.*)$",
    re.IGNORECASE,
)


def _strip_redaction_markers(text: str) -> str:
    """Remove Stage 5.5 '[REDACTED]' tokens so masked PII is not drawn verbatim onto wireframes."""
    if not text:
        return ""
    cleaned = re.sub(r"\[REDACTED\]", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _clean_vlm_label(label: str | None, node_type: str) -> str | None:
    """Sanitize descriptive VLM labels when OCR verbatim text is unavailable."""
    if node_type not in _TEXT_BEARING_FALLBACK_TYPES:
        return None
    if not label or not label.strip():
        return None
    text = _strip_redaction_markers(label.strip())
    if not text:
        return None

    # Suppress pure layout/visual descriptions before attempting prefix stripping
    if _VLM_META_DESC_RE.match(text):
        return None

    # Strip VLM explanatory prefixes (e.g. "Call to action headline: 'HELP US BECOME'") and outer quotes
    stripped_prefix = _VLM_PREFIX_RE.sub("", text).strip()
    if len(stripped_prefix) >= 2 and (
        (stripped_prefix[0] == "'" and stripped_prefix[-1] == "'")
        or (stripped_prefix[0] == '"' and stripped_prefix[-1] == '"')
    ):
        stripped_prefix = stripped_prefix[1:-1].strip()
    if not stripped_prefix or _VLM_META_DESC_RE.match(stripped_prefix):
        return None

    # Strip leading article + generic color/component adjectives before falling back
    stripped = re.sub(
        r"^(?:a|an|the)\s+",
        "",
        stripped_prefix,
        flags=re.IGNORECASE,
    ).strip()
    stripped = re.sub(
        r"^(?:(?:blue|green|red|white|black|gray|grey|dark|light|primary|secondary|main|action|cta|round|rounded)\s+)+"
        r"(?:button|input|field|badge|banner|link|icon)\b(?:\s+for\s+)?",
        "",
        stripped,
        flags=re.IGNORECASE,
    ).strip()

    patterns = [
        r"^(?:button|search\s*input(?:\s*field)?|user\s*avatar|(?:navigation|status|tab)\s*bar)$",
        r"^(?:[\w\s]{1,24})\s+(?:button|input|field|avatar|icon|bar)$",
    ]
    for pat in patterns:
        if re.match(pat, stripped, flags=re.IGNORECASE):
            clean = re.sub(
                r"\s*\b(?:button|input|field|avatar|icon|bar|blue|green|red|primary|secondary|action)\b",
                "",
                stripped,
                flags=re.IGNORECASE,
            ).strip()
            stripped = clean
            break

    if not stripped or len(stripped) <= 1:
        return None
    max_len = 36 if node_type == "button" else (60 if node_type == "input" else 120)
    return stripped[:max_len].strip()


def _sanitize_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    """Validate, sort, and clamp bounding box to [0.0, 1.0]."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        coords = [float(c) for c in raw_bbox]
    except (ValueError, TypeError):
        return None

    # Handle coordinates normalized to 0-1000 scale without collapsing slight [0..1] overshoot
    max_val = max(coords)
    min_val = min(coords)
    if max_val > 1.0:
        if min_val < 0.0 or max_val <= 2.0:
            coords = [max(0.0, min(1.0, c)) for c in coords]
        else:
            divisor = 1000.0 if max_val <= 1000.0 else max_val
            coords = [c / divisor for c in coords]

    x1, y1, x2, y2 = coords
    # Swap inverted coordinates
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    # Discard zero-area degenerate points/lines before padding
    if abs(x2 - x1) <= 0.001 or abs(y2 - y1) <= 0.001:
        return None

    # Clamp to unit interval with strict positive span
    x1 = round(max(0.0, min(0.99, x1)), 4)
    y1 = round(max(0.0, min(0.99, y1)), 4)
    x2 = round(max(x1 + 0.005, min(1.0, x2)), 4)
    y2 = round(max(y1 + 0.005, min(1.0, y2)), 4)

    return (x1, y1, x2, y2)


def structure_to_layout_ir(
    structure: dict[str, Any] | Any,
    ocr_output: dict[str, Any] | Any | None = None,
    canvas_w: int = 1024,
    canvas_h: int = 1024,
    style: str = "dark",
) -> LayoutIR:
    """Convert DataForge StructureOutput and OCROutput into canonical LayoutIR."""
    struct_dict = structure.model_dump() if hasattr(structure, "model_dump") else (structure or {})
    ocr_dict = ocr_output.model_dump() if hasattr(ocr_output, "model_dump") else (ocr_output or {})

    # Extract raw elements tree
    elements = struct_dict.get("elements", []) if isinstance(struct_dict, dict) else []
    background_style = struct_dict.get("background_style", "solid_dark" if style == "dark" else "solid_light")

    # Step 1: Extract and validate OCR text regions
    ocr_regions: list[dict[str, Any]] = []
    for r in (ocr_dict.get("text_regions", []) if isinstance(ocr_dict, dict) else []):
        r_dict = r if isinstance(r, dict) else (r.model_dump() if hasattr(r, "model_dump") else {})
        t = _strip_redaction_markers(str(r_dict.get("text", "")).strip())
        bb = _sanitize_bbox(r_dict.get("bbox"))
        if t and bb:
            role_val = str(r_dict.get("role") or "").strip().lower()
            size_val = str(r_dict.get("font_size_class") or "").strip().lower()
            ocr_regions.append({
                "text": t,
                "bbox": bb,
                "cx": (bb[0] + bb[2]) / 2.0,
                "cy": (bb[1] + bb[3]) / 2.0,
                "area": (bb[2] - bb[0]) * (bb[3] - bb[1]),
                "role": role_val,
                "font_size_class": size_val,
            })

    # Step 2: Recursively flatten structure tree with depth-aware z-indexing,
    # deduplicating identical repeated sibling subtrees before the 64-node cap.
    flat_nodes: list[dict[str, Any]] = []
    node_counter = 0

    def _raw_subtree_sig(raw_el: dict[str, Any]) -> tuple[Any, ...]:
        raw_t = str(raw_el.get("type", "container")).strip().lower()
        bb_t = _sanitize_bbox(raw_el.get("bbox"))
        bb_key = tuple(round(c, 3) for c in bb_t) if bb_t else ()
        lbl_t = str(raw_el.get("label") or "").strip().lower()
        ch_t = raw_el.get("children") or []
        return (
            raw_t,
            bb_key,
            lbl_t,
            tuple(_raw_subtree_sig(c) for c in ch_t if isinstance(c, dict)),
        )

    def _traverse(raw_el: dict[str, Any], parent_id: str | None, depth: int):
        nonlocal node_counter
        if not isinstance(raw_el, dict):
            return

        raw_type = str(raw_el.get("type", "container")).strip().lower()
        norm_type = TAXONOMY_MAP.get(raw_type, "container")
        bb = _sanitize_bbox(raw_el.get("bbox"))
        if not bb:
            return

        node_id = f"node_{node_counter}"
        node_counter += 1

        children = raw_el.get("children", [])
        is_leaf = not bool(children)

        # Depth-aware z-index prevents parent container fills from occluding children
        z_index = depth * 10
        if norm_type in ("button", "badge"):
            z_index += 5  # elevate buttons above flat card backgrounds

        flat_nodes.append({
            "id": node_id,
            "type": norm_type,
            "raw_type": raw_type,
            "bbox": bb,
            "parent": parent_id,
            "z_index": z_index,
            "raw_label": raw_el.get("label"),
            "depth": depth,
            "is_leaf": is_leaf,
            "area": (bb[2] - bb[0]) * (bb[3] - bb[1]),
            "matched_texts": [],
        })

        seen_child_sigs: set[tuple[Any, ...]] = set()
        for child in children:
            if not isinstance(child, dict):
                continue
            sig = _raw_subtree_sig(child)
            if sig in seen_child_sigs:
                continue
            seen_child_sigs.add(sig)
            _traverse(child, node_id, depth + 1)

    deduped_root_els: list[dict[str, Any]] = []
    seen_root_sigs: set[tuple[Any, ...]] = set()
    for el in elements:
        if not isinstance(el, dict):
            continue
        sig = _raw_subtree_sig(el)
        if sig in seen_root_sigs:
            continue
        seen_root_sigs.add(sig)
        deduped_root_els.append(el)

    if len(deduped_root_els) > 1:
        non_wrappers = []
        for el in deduped_root_els:
            bb_w = _sanitize_bbox(el.get("bbox"))
            has_ch = bool(el.get("children"))
            if has_ch or not bb_w or (bb_w[2] - bb_w[0]) < 0.95 or (bb_w[3] - bb_w[1]) < 0.95:
                non_wrappers.append(el)
        if non_wrappers:
            deduped_root_els = non_wrappers

    for el in deduped_root_els:
        _traverse(el, "root", depth=0)

    # Fallback: if no structural elements were extracted (e.g. freeform poster or dense document),
    # synthesize text layout blocks directly from OCR text regions so wireframe conditioning stays populated.
    seeded_from_ocr = False
    if not flat_nodes and ocr_regions:
        seeded_from_ocr = True
        for region in ocr_regions[:60]:
            node_id = f"ocr_node_{node_counter}"
            node_counter += 1
            flat_nodes.append({
                "id": node_id,
                "type": "text",
                "raw_type": "text_label",
                "bbox": region["bbox"],
                "parent": "root",
                "z_index": 10,
                "raw_label": region["text"],
                "depth": 1,
                "is_leaf": True,
                "area": region["area"],
                "matched_texts": [(region["cy"], region["cx"], region["text"])],
                "ocr_role": region.get("role", ""),
                "font_size_class": region.get("font_size_class", ""),
            })

    # Step 3: Verbatim OCR Spatial Fusion
    # Match each OCR text region to the smallest enclosing text-bearing widget; keep OCR
    # regions inside containers/cards/lists/tables/images as exact-bbox spatial text nodes
    # layered strictly above enclosing backgrounds.
    unmatched_ocr_nodes: list[dict[str, Any]] = []
    for region in ([] if seeded_from_ocr else ocr_regions):
        cx, cy = region["cx"], region["cy"]
        best_candidate: dict[str, Any] | None = None
        smallest_area = float("inf")
        max_enclosing_z = 14

        for node in flat_nodes:
            x1, y1, x2, y2 = node["bbox"]
            # Check center point containment with subtle tolerance
            tol = 0.015
            if (x1 - tol) <= cx <= (x2 + tol) and (y1 - tol) <= cy <= (y2 + tol):
                if int(node["z_index"]) > max_enclosing_z:
                    max_enclosing_z = int(node["z_index"])
                if node["type"] not in _TEXT_BEARING_FALLBACK_TYPES:
                    continue
                if node["area"] < smallest_area:
                    smallest_area = node["area"]
                    best_candidate = node

        if best_candidate is not None:
            best_candidate["matched_texts"].append((region["cy"], region["cx"], region["text"]))
            if region.get("role") and not best_candidate.get("ocr_role"):
                best_candidate["ocr_role"] = region["role"]
            if region.get("font_size_class") and not best_candidate.get("font_size_class"):
                best_candidate["font_size_class"] = region["font_size_class"]
        else:
            node_id = f"ocr_fallback_{node_counter}"
            node_counter += 1
            unmatched_ocr_nodes.append({
                "id": node_id,
                "type": "text",
                "raw_type": "text_label",
                "bbox": region["bbox"],
                "parent": "root",
                "z_index": max_enclosing_z + 1,
                "raw_label": region["text"],
                "depth": 1,
                "is_leaf": True,
                "area": region["area"],
                "matched_texts": [(region["cy"], region["cx"], region["text"])],
                "ocr_role": region.get("role", ""),
                "font_size_class": region.get("font_size_class", ""),
            })

    if unmatched_ocr_nodes:
        flat_nodes.extend(unmatched_ocr_nodes)

    # Step 4: Construct LayoutNode objects
    layout_nodes: list[LayoutNode] = []

    # Add root background node with palette tokens
    root_style_tokens = {
        "style": style,
        "background_style": background_style,
        "palette": ["#0F172A", "#38BDF8", "#818CF8"] if style == "dark" else ["#F8FAFC", "#4F46E5", "#0F172A"],
    }
    layout_nodes.append(
        LayoutNode(
            id="root",
            type="container",
            bbox=BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0),
            parent=None,
            z_index=-1,
            style_tokens=root_style_tokens,
            text=None,
        )
    )

    ocr_norms: list[tuple[str, float, float]] = [
        (re.sub(r"\W+", "", str(r["text"]).lower()), float(r["cx"]), float(r["cy"]))
        for r in ocr_regions
        if str(r.get("text", "")).strip()
    ]

    def _duplicates_ocr(cand: str, bbox: tuple[float, float, float, float]) -> bool:
        c_norm = re.sub(r"\W+", "", cand.lower())
        if len(c_norm) < 4 or not ocr_norms:
            return False
        nx = 0.5 * (bbox[0] + bbox[2])
        ny = 0.5 * (bbox[1] + bbox[3])
        for o_norm, ox, oy in ocr_norms:
            if not o_norm:
                continue
            if c_norm == o_norm:
                return True
            if len(c_norm) >= 5 and len(o_norm) >= 5 and (c_norm in o_norm or o_norm in c_norm):
                if abs(nx - ox) <= 0.35 and abs(ny - oy) <= 0.25:
                    return True
        return False

    for node in flat_nodes:
        x1, y1, x2, y2 = node["bbox"]

        # Final verbatim text selection
        if node["matched_texts"]:
            # Sort multiple matched lines in reading order (top-to-bottom, left-to-right)
            node["matched_texts"].sort(key=lambda item: (item[0], item[1]))
            final_text = " ".join(item[2] for item in node["matched_texts"]).strip()
        else:
            # Don't draw text on pure containers or dividers
            if node["type"] in ("container", "divider", "region"):
                final_text = None
            else:
                cand_label = _clean_vlm_label(node["raw_label"], node["type"])
                final_text = None if (cand_label and _duplicates_ocr(cand_label, (x1, y1, x2, y2))) else cand_label

        # Truncate to Pydantic limit
        if final_text and len(final_text) > 4000:
            final_text = final_text[:4000]

        tokens: dict[str, Any] = {"depth": node["depth"]}
        if node.get("ocr_role"):
            tokens["ocr_role"] = node["ocr_role"]
        if node.get("font_size_class"):
            tokens["font_size_class"] = node["font_size_class"]

        layout_nodes.append(
            LayoutNode(
                id=node["id"],
                type=node["type"],
                bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                parent=node["parent"],
                z_index=node["z_index"],
                text=final_text if final_text else None,
                style_tokens=tokens,
            )
        )

    # Preserve up to 64 nodes per LayoutIR contract, prioritizing leaf UI controls/text
    # over dividers/deeply nested structural wrappers when dense pages exceed 64 nodes.
    if len(layout_nodes) > 64:
        root_node = layout_nodes[0]
        rest = layout_nodes[1:]
        node_by_id = {n.id: n for n in layout_nodes}

        def _priority_key(n: LayoutNode) -> tuple[int, float]:
            has_txt = 0 if n.text else 1
            is_prim = 0 if n.type in ("button", "input", "text", "headline", "subhead", "body_text", "badge", "banner", "modal") else (1 if n.type != "divider" else 2)
            return (is_prim * 2 + has_txt, n.bbox.y1)

        chosen = sorted(rest, key=_priority_key)[:63]
        chosen_ids = {n.id for n in chosen} | {"root"}
        safe_chosen = [
            n if (n.parent is None or n.parent in chosen_ids) else n.model_copy(update={"parent": "root"})
            for n in chosen
        ]
        # Keep deterministic top-to-bottom / original relative ordering among chosen nodes
        order_idx = {n.id: i for i, n in enumerate(rest)}
        safe_chosen.sort(key=lambda n: order_idx.get(n.id, 0))
        layout_nodes = [root_node, *safe_chosen]
        del node_by_id

    return LayoutIR(
        version="krivex.layout.v1",
        scene_archetype="ui_layout",
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        nodes=layout_nodes[:64],
    )

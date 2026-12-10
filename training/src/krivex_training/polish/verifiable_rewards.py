"""Deterministic PRD §6-compliant verifiable UI rewards for post-SFT alignment.

Scores generated UI images objectively against expected layout regions, expected
OCR text literals, wireframe/target edge sharpness, and seam continuity without
relying on AI-judge self-distillation labels.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

log = logging.getLogger("krivex_training.polish.verifiable_rewards")

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _edit_distance(left: str, right: str) -> int:
    prev = list(range(len(right) + 1))
    for i, lc in enumerate(left, 1):
        curr = [i]
        for j, rc in enumerate(right, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (lc != rc)))
        prev = curr
    return prev[-1]


def _box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = b
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def _region_to_xywh(reg: Any) -> list[float] | None:
    """Extract normalized `[x, y, w, h]` box from `expected_regions` entry."""
    if not isinstance(reg, dict):
        return None
    bbox = reg.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        vals = [float(v) for v in bbox[:4]]
        fmt = str(reg.get("coord_format") or "xywh").strip().lower()
        if fmt == "xyxy":
            x1, y1, x2, y2 = vals
            return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
        return vals
    if all(k in reg for k in ("x", "y", "w", "h")):
        return [float(reg["x"]), float(reg["y"]), float(reg["w"]), float(reg["h"])]
    return None


def build_default_ocr_callable() -> Callable[[np.ndarray], list[tuple[str, float]]] | None:
    """Initialize RapidOCR (`rapidocr_onnxruntime`) cleanly when available."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()

        def _run(arr_rgb: np.ndarray) -> list[tuple[str, float]]:
            res, _ = engine(arr_rgb)
            out: list[tuple[str, float]] = []
            for item in res or []:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    out.append((str(item[1]), float(item[2])))
            return out

        return _run
    except ImportError:
        return None


def score_ocr_exactness(
    image: Image.Image,
    expected_texts: list[str] | None = None,
    *,
    ocr_fn: Callable[[np.ndarray], list[tuple[str, float]]] | None = None,
    min_confidence: float = 0.35,
) -> float:
    """Measure rendered UI legibility + normalized `1 - CER` against expected literals."""
    if ocr_fn is None:
        return 0.5 if not expected_texts else 0.0

    arr = np.asarray(image.convert("RGB"))
    hits = ocr_fn(arr)
    expected = [str(t).strip() for t in (expected_texts or []) if str(t).strip()]
    if not hits:
        return 0.0 if expected else 1.0

    legible = []
    rec_texts = []
    for txt, conf in hits:
        clean = txt.strip()
        if not clean:
            continue
        alnum_ratio = sum(1 for c in clean if _ALNUM_RE.match(c)) / max(1, len(clean))
        is_ok = float(conf) >= min_confidence and alnum_ratio >= 0.30
        legible.append(1.0 if is_ok else 0.0)
        if float(conf) >= 0.20:
            rec_texts.append(clean.lower())

    legibility = sum(legible) / len(legible) if legible else 0.0
    if not expected:
        return float(legibility)

    # Order-invariant per-widget matching + global CER so reordered RapidOCR boxes never over-penalize
    expected_lower = [t.lower() for t in expected]
    matched_scores: list[float] = []
    for exp_item in expected_lower:
        best_sim = max(
            (1.0 - min(1.0, _edit_distance(exp_item, rec_item) / max(1, len(exp_item))) for rec_item in rec_texts),
            default=0.0,
        )
        matched_scores.append(best_sim)
    matched_acc = sum(matched_scores) / len(matched_scores)

    exp_str = " ".join(expected_lower)
    rec_str = " ".join(rec_texts)
    cer = min(1.0, _edit_distance(exp_str, rec_str) / max(1, len(exp_str)))
    return float(max(0.0, min(1.0, matched_acc * 0.45 + (1.0 - cer) * 0.25 + legibility * 0.30)))


def _extract_contour_boxes(arr_gray: np.ndarray) -> list[list[float]]:
    h, w = arr_gray.shape[:2]
    try:
        import cv2

        edges = cv2.Canny(arr_gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[list[float]] = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if (cw * ch) / max(1, w * h) >= 0.005:
                boxes.append([x / w, y / h, cw / w, ch / h])
        return boxes
    except ImportError:
        # Pure-NumPy gradient connected proxy fallback when OpenCV is absent
        gx = np.abs(np.diff(arr_gray.astype(np.float32), axis=1, prepend=arr_gray[:, :1]))
        gy = np.abs(np.diff(arr_gray.astype(np.float32), axis=0, prepend=arr_gray[:1, :]))
        edge_mask = (gx + gy) > 40.0
        ys, xs = np.nonzero(edge_mask)
        if len(xs) == 0:
            return []
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return [[x0 / w, y0 / h, max(1, x1 - x0) / w, max(1, y1 - y0) / h]]


def score_layout_and_wireframe_adherence(
    rendered: Image.Image,
    cond_image: Image.Image | None = None,
    expected_regions: list[dict[str, Any]] | None = None,
) -> tuple[float, float]:
    """Return `(layout_iou_score, wireframe_edge_alignment_score)` in `[0, 1]`."""
    gray_r = np.asarray(rendered.convert("L"), dtype=np.uint8)
    iou_score = 1.0
    if expected_regions:
        detected = _extract_contour_boxes(gray_r)
        if not detected:
            iou_score = 0.0
        else:
            ious: list[float] = []
            for reg in expected_regions:
                exp = _region_to_xywh(reg)
                if exp is None:
                    continue
                ious.append(max((_box_iou(exp, d) for d in detected), default=0.0))
            iou_score = sum(ious) / len(ious) if ious else 1.0

    edge_align = 0.75
    if cond_image is not None:
        c_fit = cond_image.convert("L").resize(rendered.size, Image.Resampling.BILINEAR)
        c_arr = np.asarray(c_fit, dtype=np.float32)
        # Extract polarity-invariant structural wireframe edges so dark-mode (#0F172A) and
        # light-mode (#F8FAFC / white Canny) wireframes isolate stroke/text boundaries equally.
        c_dx = np.abs(np.diff(c_arr, axis=1, prepend=c_arr[:, :1]))
        c_dy = np.abs(np.diff(c_arr, axis=0, prepend=c_arr[:1, :]))
        wire_bin = ((c_dx + c_dy) > 10.0).astype(np.float32)
        r_f = gray_r.astype(np.float32)
        gx = np.abs(np.diff(r_f, axis=1, prepend=r_f[:, :1]))
        gy = np.abs(np.diff(r_f, axis=0, prepend=r_f[:1, :]))
        r_edges = np.clip((gx + gy) / 60.0, 0.0, 1.0)
        # Dilate render edges slightly (+/-2px) via simple 5x5 max shift
        pad = np.pad(r_edges, 2, mode="edge")
        dilated = np.maximum.reduce(
            [pad[dy : dy + r_edges.shape[0], dx : dx + r_edges.shape[1]] for dy in range(5) for dx in range(5)]
        )
        wire_mass = float(wire_bin.sum())
        if wire_mass > 10.0:
            edge_align = float((dilated * wire_bin).sum() / wire_mass)
            edge_align = max(0.0, min(1.0, edge_align))
    return float(iou_score), float(edge_align)


def score_sharpness_and_seam_integrity(
    rendered: Image.Image,
    target_image: Image.Image | None = None,
) -> float:
    """Penalize soft/blurry generations and extreme histogram clipping relative to target UI."""
    arr = np.asarray(rendered.convert("RGB"), dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_energy = float(np.percentile(gx + gy, 95))
    # Healthy sharp UI edge 95th-pct gradient ~ 35..120; < 12 indicates mush/blur
    sharp_score = min(1.0, max(0.0, (grad_energy - 8.0) / 48.0))

    std_score = min(1.0, max(0.0, float(gray.std()) / 45.0))
    tone_match = 1.0
    if target_image is not None:
        t_fit = target_image.convert("RGB").resize(rendered.size, Image.Resampling.BILINEAR)
        t_arr = np.asarray(t_fit, dtype=np.float32)
        mean_diff = float(np.abs(arr.mean(axis=(0, 1)) - t_arr.mean(axis=(0, 1))).mean()) / 255.0
        tone_match = max(0.0, min(1.0, 1.0 - mean_diff * 2.5))

    return float(max(0.0, min(1.0, 0.50 * sharp_score + 0.25 * std_score + 0.25 * tone_match)))


@dataclass
class VerifiableRewardBreakdown:
    total_reward: float
    ocr_score: float
    layout_iou: float
    wireframe_edge_align: float
    sharpness_score: float


class VerifiableRewardEngine:
    """Deterministic multi-axis UI scorer cleanly supporting offline and live RL rollouts."""

    def __init__(
        self,
        *,
        ocr_fn: Callable[[np.ndarray], list[tuple[str, float]]] | None = None,
        auto_init_ocr: bool = True,
        w_ocr: float = 0.40,
        w_layout: float = 0.30,
        w_visual: float = 0.30,
    ) -> None:
        self.ocr_fn = ocr_fn if ocr_fn is not None else (build_default_ocr_callable() if auto_init_ocr else None)
        self.w_ocr = float(w_ocr)
        self.w_layout = float(w_layout)
        self.w_visual = float(w_visual)

    def score(
        self,
        rendered: Image.Image,
        *,
        cond_image: Image.Image | None = None,
        target_image: Image.Image | None = None,
        expected_texts: list[str] | None = None,
        expected_regions: list[dict[str, Any]] | None = None,
    ) -> VerifiableRewardBreakdown:
        ocr_s = score_ocr_exactness(rendered, expected_texts, ocr_fn=self.ocr_fn)
        iou_s, edge_s = score_layout_and_wireframe_adherence(
            rendered, cond_image=cond_image, expected_regions=expected_regions
        )
        layout_combined = 0.55 * iou_s + 0.45 * edge_s if expected_regions else edge_s
        sharp_s = score_sharpness_and_seam_integrity(rendered, target_image=target_image)

        total = self.w_ocr * ocr_s + self.w_layout * layout_combined + self.w_visual * sharp_s
        total = max(0.0, min(1.0, total))
        return VerifiableRewardBreakdown(
            total_reward=round(total, 6),
            ocr_score=round(ocr_s, 6),
            layout_iou=round(iou_s, 6),
            wireframe_edge_align=round(edge_s, 6),
            sharpness_score=round(sharp_s, 6),
        )

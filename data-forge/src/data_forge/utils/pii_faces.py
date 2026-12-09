"""Shared face-detection/blur helper.

Extracted from s03_5_pii_scrub.py so the same face-blur behavior (and the
same MediaPipe availability handling) can be reused by
s01_6_preference_pairs.py without duplicating the detector setup and blur
logic in two places that could silently drift apart.
"""

from __future__ import annotations

import numpy as np
from PIL import ImageFilter
from typing import Any


from data_forge.logging_setup import get_logger

log = get_logger("utils.pii_faces")


def load_face_detector(min_confidence: float = 0.72) -> Any | None:
    """Return a MediaPipe FaceDetection or FaceDetector instance, or None if unavailable.

    Callers must call `.close()` on the returned detector when done.
    """
    # 1. Modern MediaPipe 1.x Tasks API
    try:
        from pathlib import Path
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_candidates = [
            Path(__file__).resolve().parents[3] / "configs" / "models" / "blaze_face_short_range.tflite",
            Path("data-forge/configs/models/blaze_face_short_range.tflite"),
            Path.cwd() / "configs" / "models" / "blaze_face_short_range.tflite",
        ]
        model_path = next((p for p in model_candidates if p.exists()), None)
        if model_path:
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=min_confidence)
            return vision.FaceDetector.create_from_options(options)
    except Exception as exc:
        log.warning("mediapipe_tasks_face_detector_failed", error=str(exc))

    # 2. Legacy MediaPipe solutions API
    try:
        import mediapipe as mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            return mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=min_confidence
            )
    except (ImportError, AttributeError):
        pass

    return None


def _apply_feathered_face_blur(img: Any, x1: int, y1: int, x2: int, y2: int, blur_kernel_size: int) -> None:
    """Apply padded elliptical Gaussian blur blended smoothly without sharp grey square artifacts."""
    from PIL import Image, ImageDraw

    w_img, h_img = img.size
    bw, bh = x2 - x1, y2 - y1
    pad = max(12, int(max(bw, bh) * 0.25))
    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(w_img, x2 + pad)
    ry2 = min(h_img, y2 + pad)

    roi = img.crop((rx1, ry1, rx2, ry2))
    radius = max(6, min(blur_kernel_size // 2, max(bw, bh) // 3))
    blurred_roi = roi.filter(ImageFilter.GaussianBlur(radius=radius))

    mask = Image.new("L", roi.size, 0)
    draw = ImageDraw.Draw(mask)
    mx1, my1 = x1 - rx1, y1 - ry1
    mx2, my2 = x2 - rx1, y2 - ry1
    draw.ellipse((mx1, my1, mx2, my2), fill=255)
    feather = max(3, min(bw, bh) // 6)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))

    composited = Image.composite(blurred_roi, roi, mask)
    img.paste(composited, (rx1, ry1))


def _is_plausible_face_box(bw: int, bh: int) -> bool:
    """Reject tiny circular UI icon false positives and implausible aspect boxes."""
    if bw < 24 or bh < 24:
        return False
    ar = bw / max(bh, 1)
    return 0.55 <= ar <= 1.65


def _merge_overlapping_boxes(boxes: list[tuple[int, int, int, int]], iou_thresh: float = 0.35) -> list[tuple[int, int, int, int]]:
    """Merge duplicate face detections produced across multi-scale / tiled scans."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    merged: list[tuple[int, int, int, int]] = []
    for box in ordered:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        matched_idx = -1
        for idx, (mx1, my1, mx2, my2) in enumerate(merged):
            ix1 = max(x1, mx1)
            iy1 = max(y1, my1)
            ix2 = min(x2, mx2)
            iy2 = min(y2, my2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            marea = (mx2 - mx1) * (my2 - my1)
            union = area + marea - inter
            if (inter / max(union, 1)) >= iou_thresh or (inter / max(min(area, marea), 1)) >= 0.70:
                matched_idx = idx
                break
        if matched_idx >= 0:
            mx1, my1, mx2, my2 = merged[matched_idx]
            merged[matched_idx] = (min(x1, mx1), min(y1, my1), max(x2, mx2), max(y2, my2))
        else:
            merged.append(box)
    return merged


def _detect_boxes_on_array(
    img_array: np.ndarray,
    face_detector: Any,
    *,
    orig_w: int,
    orig_h: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Run MediaPipe (or compatible test stub) on an RGB numpy array and map boxes back cleanly."""
    sh, sw = img_array.shape[:2]
    scale_x = orig_w / max(sw, 1)
    scale_y = orig_h / max(sh, 1)
    out: list[tuple[int, int, int, int]] = []

    if hasattr(face_detector, "detect"):
        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_array))
        results = face_detector.detect(mp_image)
        detections = getattr(results, "detections", None) or []
        for detection in detections:
            bbox = detection.bounding_box
            ox = getattr(bbox, "origin_x", getattr(bbox, "left", 0))
            oy = getattr(bbox, "origin_y", getattr(bbox, "top", 0))
            bw_raw = getattr(bbox, "width", None)
            if bw_raw is None:
                bw_raw = getattr(bbox, "right", ox) - ox
            bh_raw = getattr(bbox, "height", None)
            if bh_raw is None:
                bh_raw = getattr(bbox, "bottom", oy) - oy
            x1 = offset_x + int(round(float(ox) * scale_x))
            y1 = offset_y + int(round(float(oy) * scale_y))
            x2 = offset_x + int(round(float(ox + bw_raw) * scale_x))
            y2 = offset_y + int(round(float(oy + bh_raw) * scale_y))
            out.append((x1, y1, x2, y2))
        return out

    if hasattr(face_detector, "process"):
        mp_results = face_detector.process(img_array)
        detections = getattr(mp_results, "detections", None) or []
        for detection in detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = offset_x + int(round(float(bbox.xmin) * orig_w))
            y1 = offset_y + int(round(float(bbox.ymin) * orig_h))
            x2 = offset_x + int(round(float(bbox.xmin + bbox.width) * orig_w))
            y2 = offset_y + int(round(float(bbox.ymin + bbox.height) * orig_h))
            out.append((x1, y1, x2, y2))
        return out

    return out


def _plan_scan_tiles(w_img: int, h_img: int, *, max_tiles: int = 6) -> list[tuple[int, int, int, int]]:
    """Compute overlapping square tiles along the long axis for wide/tall/4K UI screenshots."""
    short_dim = min(w_img, h_img)
    long_dim = max(w_img, h_img)
    if long_dim <= 1280 and (long_dim / max(short_dim, 1)) < 1.75:
        return []
    tile_size = min(long_dim, max(short_dim, 768))
    stride = max(256, int(tile_size * 0.80))

    def _axis_starts(total: int) -> list[int]:
        if total <= tile_size:
            return [0]
        starts = list(range(0, max(1, total - tile_size + 1), stride))
        if starts[-1] + tile_size < total:
            starts.append(total - tile_size)
        return starts

    xs = _axis_starts(w_img)
    ys = _axis_starts(h_img)
    tiles: list[tuple[int, int, int, int]] = []
    for ty in ys:
        for tx in xs:
            tiles.append((tx, ty, min(w_img, tx + tile_size), min(h_img, ty + tile_size)))
            if len(tiles) >= max_tiles:
                return tiles
    return tiles


def blur_faces(
    image: Any,
    face_detector: Any,
    blur_kernel_size: int = 99,
    *,
    max_scan_dim: int = 1024,
    multiscale_tiles: bool = True,
) -> tuple[Any, bool, list[str]]:
    """Blur any detected faces in a PIL Image (lazily copying only if a face is blurred).

    Uses a scale-capped global scan plus overlapping square tiles on tall/wide/high-res
    screenshots so small UI avatars and portraits are not lost to single-shot downscaling.
    Returns (image_or_blurred_copy, whether anything was blurred, list of
    detection descriptors for the manifest's `pii_detections` field).
    """
    if face_detector is None:
        return image, False, []
    if not (hasattr(face_detector, "detect") or hasattr(face_detector, "process")):
        return image, False, []

    from PIL import Image

    w_img, h_img = image.size
    raw_boxes: list[tuple[int, int, int, int]] = []
    scan_src = image if image.mode == "RGB" else image.convert("RGB")
    try:
        # 1. Global pass (capped at max_scan_dim to avoid 25MB+ contiguous copies on 4K inputs)
        if max_scan_dim > 0 and max(w_img, h_img) > max_scan_dim:
            scale = float(max_scan_dim) / float(max(w_img, h_img))
            scan_im = scan_src.resize(
                (max(1, int(round(w_img * scale))), max(1, int(round(h_img * scale)))),
                Image.Resampling.BILINEAR,
            )
            try:
                raw_boxes.extend(
                    _detect_boxes_on_array(
                        np.asarray(scan_im),
                        face_detector,
                        orig_w=w_img,
                        orig_h=h_img,
                    )
                )
            finally:
                scan_im.close()
        else:
            raw_boxes.extend(
                _detect_boxes_on_array(
                    np.asarray(scan_src),
                    face_detector,
                    orig_w=w_img,
                    orig_h=h_img,
                )
            )

        # 2. Multi-scale overlapping tile pass for tall/wide or >1280px screens
        if multiscale_tiles:
            for tx1, ty1, tx2, ty2 in _plan_scan_tiles(w_img, h_img):
                tw, th = tx2 - tx1, ty2 - ty1
                crop = scan_src.crop((tx1, ty1, tx2, ty2))
                try:
                    if max(tw, th) > 768:
                        tscale = 768.0 / float(max(tw, th))
                        t_scan = crop.resize(
                            (max(1, int(round(tw * tscale))), max(1, int(round(th * tscale)))),
                            Image.Resampling.BILINEAR,
                        )
                        try:
                            t_arr = np.asarray(t_scan)
                        finally:
                            t_scan.close()
                    else:
                        t_arr = np.asarray(crop)
                finally:
                    crop.close()
                raw_boxes.extend(
                    _detect_boxes_on_array(
                        t_arr,
                        face_detector,
                        orig_w=tw,
                        orig_h=th,
                        offset_x=tx1,
                        offset_y=ty1,
                    )
                )
    finally:
        if scan_src is not image:
            scan_src.close()

    if not raw_boxes:
        return image, False, []

    valid_boxes: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in raw_boxes:
        cx1 = max(0, min(w_img, x1))
        cy1 = max(0, min(h_img, y1))
        cx2 = max(0, min(w_img, x2))
        cy2 = max(0, min(h_img, y2))
        if cx2 <= cx1 or cy2 <= cy1 or not _is_plausible_face_box(cx2 - cx1, cy2 - cy1):
            continue
        valid_boxes.append((cx1, cy1, cx2, cy2))

    merged_boxes = _merge_overlapping_boxes(valid_boxes)
    if not merged_boxes:
        return image, False, []

    img = image.copy()
    detections: list[str] = []
    for x1, y1, x2, y2 in merged_boxes:
        _apply_feathered_face_blur(img, x1, y1, x2, y2, blur_kernel_size)
        detections.append(f"face_detected_at_{x1}_{y1}_{x2}_{y2}")

    return img, True, detections

    return image, False, detections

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


def blur_faces(image: Any, face_detector: Any, blur_kernel_size: int = 99) -> tuple[Any, bool, list[str]]:
    """Blur any detected faces in a PIL Image (lazily copying only if a face is blurred).

    Returns (image_or_blurred_copy, whether anything was blurred, list of
    detection descriptors for the manifest's `pii_detections` field).
    """
    if face_detector is None:
        return image, False, []

    detections: list[str] = []
    modified = False
    img: Any = None
    img_array = np.asarray(image)

    # Modern MediaPipe 1.x Tasks FaceDetector
    if hasattr(face_detector, "detect"):
        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_array))
        results = face_detector.detect(mp_image)
        if not results.detections:
            return image, False, detections

        h_img, w_img = img_array.shape[:2]
        for detection in results.detections:
            bbox = detection.bounding_box
            origin_x = getattr(bbox, "origin_x", getattr(bbox, "left", 0))
            origin_y = getattr(bbox, "origin_y", getattr(bbox, "top", 0))
            width = getattr(bbox, "width", None)
            if width is None:
                right = getattr(bbox, "right", origin_x)
                width = right - origin_x
            height = getattr(bbox, "height", None)
            if height is None:
                bottom = getattr(bbox, "bottom", origin_y)
                height = bottom - origin_y

            x1 = max(0, int(origin_x))
            y1 = max(0, int(origin_y))
            x2 = min(w_img, int(origin_x + width))
            y2 = min(h_img, int(origin_y + height))
            if x2 <= x1 or y2 <= y1 or not _is_plausible_face_box(x2 - x1, y2 - y1):
                continue

            if img is None:
                img = image.copy()
            _apply_feathered_face_blur(img, x1, y1, x2, y2, blur_kernel_size)
            modified = True
            detections.append(f"face_detected_at_{x1}_{y1}")

        return (img if img is not None else image), modified, detections

    # Legacy MediaPipe solutions FaceDetection
    if hasattr(face_detector, "process"):
        mp_results = face_detector.process(img_array)
        if not mp_results.detections:
            return image, False, detections

        h_img, w_img = img_array.shape[:2]
        for detection in mp_results.detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = max(0, int(bbox.xmin * w_img))
            y1 = max(0, int(bbox.ymin * h_img))
            x2 = min(w_img, int((bbox.xmin + bbox.width) * w_img))
            y2 = min(h_img, int((bbox.ymin + bbox.height) * h_img))
            if x2 <= x1 or y2 <= y1 or not _is_plausible_face_box(x2 - x1, y2 - y1):
                continue

            if img is None:
                img = image.copy()
            _apply_feathered_face_blur(img, x1, y1, x2, y2, blur_kernel_size)
            modified = True
            detections.append(f"face_detected_at_{x1}_{y1}")

        return (img if img is not None else image), modified, detections

    return image, False, detections

"""Lightweight CPU text-presence pre-gate for Stage 1.7 PII OCR acceleration.

Uses RapidOCR's PP-OCRv4 DBNet detector (or detection + recognition confidence)
across thread-local ONNXRuntime sessions to skip blank/text-free images before
invoking the 9B VLM, reducing Stage 1.7 VLM volume without requiring GPU VRAM.
"""

from __future__ import annotations

import importlib.util
import threading
from typing import Any

import numpy as np

from data_forge.logging_setup import get_logger

log = get_logger("utils.text_gate")


class TextPresenceGate:
    """Thread-safe RapidOCR DBNet text-presence detector."""

    def __init__(
        self,
        *,
        mode: str = "none",
        det_box_thresh: float = 0.45,
        det_thresh: float = 0.25,
        det_limit_side_len: int = 736,
        min_rec_conf: float = 0.0,
        min_alnum_chars: int = 1,
    ) -> None:
        self.mode = mode.strip().lower() if isinstance(mode, str) else "none"
        self.det_box_thresh = float(det_box_thresh)
        self.det_thresh = float(det_thresh)
        self.det_limit_side_len = max(256, int(det_limit_side_len))
        self.min_rec_conf = max(0.0, float(min_rec_conf))
        self.min_alnum_chars = max(0, int(min_alnum_chars))
        self._thread_local = threading.local()
        self._rapidocr_cls = self._resolve_backend()
        self._enabled = self._rapidocr_cls is not None and self.mode in {"auto", "rapidocr"}

    @property
    def enabled(self) -> bool:
        """Whether an active text-presence backend is enabled."""
        return self._enabled

    def _resolve_backend(self) -> Any | None:
        if self.mode not in {"auto", "rapidocr"}:
            return None
        for mod_name in ("rapidocr_onnxruntime", "rapidocr"):
            if importlib.util.find_spec(mod_name) is not None:
                mod = __import__(mod_name, fromlist=["RapidOCR"])
                return getattr(mod, "RapidOCR", None)
        if self.mode == "rapidocr":
            raise RuntimeError(
                "text_presence_gate='rapidocr' requested, but neither 'rapidocr_onnxruntime' nor 'rapidocr' is installed."
            )
        log.warning("rapidocr_unavailable_falling_back_to_vlm", gate_mode=self.mode)
        return None

    def _get_worker_detector(self) -> Any:
        det = getattr(self._thread_local, "detector", None)
        if det is None:
            kwargs: dict[str, Any] = {
                "det_box_thresh": self.det_box_thresh,
                "det_thresh": self.det_thresh,
                "det_limit_side_len": self.det_limit_side_len,
                "intra_op_num_threads": 1,
                "inter_op_num_threads": 1,
            }
            if self.min_rec_conf > 0.0:
                kwargs["text_score"] = min(0.05, self.min_rec_conf)
            try:
                det = self._rapidocr_cls(**kwargs)
            except TypeError:
                det = self._rapidocr_cls()
            self._thread_local.detector = det
        return det

    def has_text(self, rgb_array: np.ndarray) -> bool:
        """Return True if an RGB uint8 HxWx3 image appears to contain readable text.

        Fails open (returns True) on any unexpected detector error so PII redaction
        safety is never compromised.
        """
        if not self._enabled:
            return True
        try:
            detector = self._get_worker_detector()
            use_rec = self.min_rec_conf > 0.0
            # RapidOCR / OpenCV expect BGR ordering.
            bgr = rgb_array[:, :, ::-1]
            res, _ = detector(bgr, use_det=True, use_cls=False, use_rec=use_rec)
            if not res:
                return False
            if not use_rec:
                return True
            for item in res:
                if not isinstance(item, (list, tuple)) or len(item) < 3:
                    return True
                text = str(item[1] or "")
                try:
                    conf = float(item[2])
                except (TypeError, ValueError):
                    return True
                alnum_count = sum(1 for ch in text if ch.isalnum())
                if conf >= self.min_rec_conf and alnum_count >= self.min_alnum_chars:
                    return True
            return False
        except Exception as exc:
            log.debug("text_gate_error_fail_open", error=str(exc))
            return True

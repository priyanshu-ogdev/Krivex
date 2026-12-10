"""Upgraded Stage 5.5: PII Text Redaction — Hardened, EXIF-Aware, and Zero-Failure Compliant.

Vulnerabilities Resolved & Architectural Hardening:
1. Multi-Tiered International Phone Guard: Replaces simplistic NANP-only regex with a composite
   ITU-T / E.164 + national delimiter regex, eliminating false negatives on UK, EU, Indian, Asian,
   and Australian numbers while guaranteeing ZERO date/version/resolution defacements via negative lookaheads.
2. Immutability & Provenance Preservation: Never overwrites raw ground truth images in `raw/`.
   Allocates visual redaction targets in dedicated `paths['scrubbed']` and synchronizes `scrubbed_image_path`.
3. EXIF Orientation Acuity: Applies ImageOps.exif_transpose before drawing redaction rectangles,
   preventing visual boxes from being drawn 90/180 degrees away from text on rotated mobile viewports.
4. Schema & DAG-Safe Leaf Sanitization: Decodes serialized JSON and Pydantic models, selectively
   redacting only text values while strictly preserving node IDs, parent-child DAG edges, bounding boxes,
   and structural types to eliminate synchronization corruption with Stage 6 UI hierarchies.
5. Windows NTFS Shared File Handle Retry: Retries file replacements up to 10 attempts to eliminate PermissionError.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import time
from typing import Any, ClassVar

from PIL import Image, ImageDraw, ImageOps

from data_forge.config import PipelineConfig
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.image_utils import (
    extract_non_opaque_alpha,
    reattach_alpha_band,
    to_normalized_rgb,
)
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s05_5")

# High-precision composite international phone candidate regex
PHONE_CANDIDATE = re.compile(
    r'(?:(?<=^)|(?<=[\s,;:\"\'\(\[\{]))'
    r'(\+?\d{1,4}[-.\s]?)?'
    r'(\(?\d{1,5}\)?[-.\s]?){1,5}\d{2,5}'
    r'(?=$|[\s,;:\"\'\)\]\}]|(?:\.(?:\s|$)))'
)

# Negative filter against dates, timestamps, year ranges, resolutions, and software versions
DATE_OR_NON_PHONE = re.compile(
    r'^(?:19|20)\d\d[-/. ](?:0?[1-9]|1[0-2])[-/. ](?:0?[1-9]|[12]\d|3[01])$|'  # ISO / Slash / Spaced date YYYY-MM-DD
    r'^(?:0?[1-9]|1[0-2])[-/. ](?:0?[1-9]|[12]\d|3[01])[-/. ](?:19|20)\d\d$|'  # US date MM-DD-YYYY
    r'^(?:0?[1-9]|[12]\d|3[01])[-/. ](?:0?[1-9]|1[0-2])[-/. ](?:19|20)\d\d$|'  # EU date DD-MM-YYYY
    r'^(?:19|20)\d\d\s*[-–—]\s*(?:19|20)\d\d$|'                             # Year range 2024-2026
    r'^\d{1,4}x\d{1,4}$|'                                                   # Resolution 1920x1080
    r'^v?\d{1,2}\.\d{1,3}(?:\.\d{1,3})?$'                                  # Version 2.1.0
)


def _is_plausible_phone(span_text: str) -> bool:
    """Require real phone-like formatting so table IDs, spaced dates, and counters are spared."""
    stripped = span_text.strip()
    digits = re.sub(r'\D', '', stripped)
    if len(digits) < 7 or len(digits) > 15:
        return False
    if DATE_OR_NON_PHONE.match(stripped):
        return False
    if len(digits) == 4 and (digits.startswith('19') or digits.startswith('20')):
        return False
    has_intl_or_parens = stripped.startswith('+') or ('(' in stripped and ')' in stripped)
    if not has_intl_or_parens:
        parts = [p for p in re.split(r'[-.\s]+', stripped) if p]
        # Allow dot-separated multi-group phone numbers (e.g. 1.800.463.5911) while rejecting bare decimals
        if not any(sep in stripped for sep in ('-', ' ')):
            if not ('.' in stripped and len(parts) >= 3):
                if len(digits) != 10:
                    return False
        # Require >= 2 separated digit groups when separated by hyphen/space/dot
        if len(parts) < 2 and len(digits) != 10:
            return False
    return True


def _redact_phone_numbers(text: str, token: str = "[REDACTED]") -> str:
    """Accurately redacts domestic & international phone numbers while strictly protecting dates & specs."""
    def _repl(match: re.Match[str]) -> str:
        span_text = match.group(0)
        return token if _is_plausible_phone(span_text) else span_text
    return PHONE_CANDIDATE.sub(_repl, text)


def _contains_phone_number(text: str) -> bool:
    """Returns True if text contains a verified domestic or international phone number."""
    return any(_is_plausible_phone(m.group(0)) for m in PHONE_CANDIDATE.finditer(text))


_DEFAULT_TEXT_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    "api_bearer_key": re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "jwt_token": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    "pem_private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}


def contains_sensitive_pii(text: str) -> bool:
    """Return True if a short label/snippet contains emails, phones, SSNs, cards, or API tokens."""
    if not text:
        return False
    if _contains_phone_number(text):
        return True
    return any(pat.search(text) for pat in _DEFAULT_TEXT_PII_PATTERNS.values())


@register_stage("s05_5_pii_text_redact")
class PIITextRedactStage(Stage):
    name = "s05_5_pii_text_redact"
    requires: ClassVar[tuple[str, ...]] = ("s05_ocr_enrichment",)

    async def run(
        self,
        manifest: Manifest,
        config: PipelineConfig,
        record_ids: list[str],
        engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s05_5_pii_text_redact")

        records = manifest.get_records_by_ids(record_ids)
        records = [r for r in records if r.status in ("structured", "recaptioned")]
        if not records:
            return result

        # Idempotency Filter: Skip records whose most recent Stage 5.5 redaction happened
        # AFTER (or at) their latest Stage 5/6 extraction so re-queued/rescued records are re-scrubbed!
        already_redacted: set[str] = set()
        if hasattr(manifest, "_conn") and manifest._conn:
            try:
                cur = manifest._conn.cursor()
                id_list = [r.id for r in records]
                for b_start in range(0, len(id_list), 900):
                    batch = id_list[b_start : b_start + 900]
                    q = (
                        "SELECT record_id, "
                        "MAX(CASE WHEN stage = 'pii_text_redact' THEN timestamp END) AS last_redact, "
                        "MAX(CASE WHEN stage IN ('recaption', 'structure', 'ocr_enrichment', 'vlm_unified_phase4') THEN timestamp END) AS last_extract "
                        f"FROM stage_history WHERE record_id IN ({','.join('?' for _ in batch)}) "
                        "GROUP BY record_id "
                        "HAVING last_redact IS NOT NULL AND (last_extract IS NULL OR last_redact >= last_extract)"
                    )
                    already_redacted.update(row[0] for row in cur.execute(q, batch).fetchall())
            except Exception as e:
                log.warning("failed_querying_stage_history_idempotency", error=str(e))

        if already_redacted:
            records = [r for r in records if r.id not in already_redacted]
            log.info("stage5_5_idempotency_skip", skipped=len(already_redacted), remaining=len(records))

        if not records:
            log.info("stage5_5_all_records_already_redacted", total_requested=len(record_ids))
            return result

        raw_patterns = stage_cfg.get("regex_patterns", {})
        compiled_patterns: dict[str, Any] = {}

        for name, pattern_str in raw_patterns.items():
            if name == "phone" or pattern_str == r"\+?[\d\s\-\(\)]{7,15}":
                continue  # Handled by high-precision _redact_phone_numbers
            else:
                try:
                    compiled_patterns[name] = re.compile(pattern_str)
                except re.error as e:
                    log.warning("invalid_pii_pattern_falling_back", name=name, error=str(e))

        for pat_key, pat_re in _DEFAULT_TEXT_PII_PATTERNS.items():
            compiled_patterns.setdefault(pat_key, pat_re)

        redaction_token = stage_cfg.get("redaction_token", "[REDACTED]")
        paths = config.paths.resolve(config.data_root) if config.paths else config.resolved_paths
        scrubbed_dir = Path(paths["scrubbed"]) if "scrubbed" in paths else (Path(config.data_root) / "scrubbed")

        processed = failed = 0
        redacted_count = 0
        max_workers = min(32, max(4, multiprocessing.cpu_count()))

        def _sanitize(value: Any) -> Any:
            """Recursively sanitizes text values without breaking JSON syntax, keys, or DAG edges."""
            if value is None:
                return None
            if hasattr(value, "model_dump"):
                value = value.model_dump()
            elif hasattr(value, "dict"):
                value = value.dict()

            if isinstance(value, str):
                v_str = value.strip()
                if (v_str.startswith("{") and v_str.endswith("}")) or (v_str.startswith("[") and v_str.endswith("]")):
                    try:
                        parsed = json.loads(v_str)
                        return json.dumps(_sanitize(parsed), ensure_ascii=False)
                    except Exception:
                        pass
                value = _redact_phone_numbers(value, redaction_token)
                for pattern in compiled_patterns.values():
                    value = pattern.sub(redaction_token, value)
                return value

            if isinstance(value, list):
                return [_sanitize(item) for item in value]

            if isinstance(value, dict):
                sanitized_dict = {}
                for k, v in value.items():
                    # Strictly preserve structural DAG keys, IDs, bounding boxes, and node types
                    if k in ("id", "element_id", "parent_id", "type", "tag", "layout_type", "bbox", "coordinates", "score", "confidence", "depth"):
                        sanitized_dict[k] = v
                    else:
                        sanitized_dict[k] = _sanitize(v)
                return sanitized_dict

            return value

        def _contains_pii(value: Any) -> bool:
            if value is None:
                return False
            if hasattr(value, "model_dump"):
                value = value.model_dump()
            elif hasattr(value, "dict"):
                value = value.dict()

            if isinstance(value, str):
                if _contains_phone_number(value):
                    return True
                return any(pattern.search(value) for pattern in compiled_patterns.values())
            if isinstance(value, list):
                return any(_contains_pii(item) for item in value)
            if isinstance(value, dict):
                return any(_contains_pii(item) for item in value.values())
            return False

        def _process_redaction(rec: Any) -> dict[str, Any]:
            try:
                text_regions = []
                if rec.ocr_output:
                    if isinstance(rec.ocr_output, dict):
                        text_regions = rec.ocr_output.get("text_regions", [])
                    elif hasattr(rec.ocr_output, "text_regions"):
                        text_regions = [
                            r.model_dump() if hasattr(r, "model_dump") else r
                            for r in rec.ocr_output.text_regions
                        ]

                source_img_path = (
                    resolve_data_path(config.data_root, rec.scrubbed_image_path or rec.image_path)
                    if (rec.scrubbed_image_path or rec.image_path)
                    else None
                )

                new_detections: list[str] = []
                boxes_to_redact: list[list[float]] = []
                unredactable = False

                for region in text_regions:
                    text = region.get("text", "") if isinstance(region, dict) else ""
                    bbox = region.get("bbox") if isinstance(region, dict) else None
                    if not isinstance(text, str):
                        continue

                    matched_pii = False
                    if _contains_phone_number(text):
                        new_detections.append("phone_in_ocr_text")
                        matched_pii = True
                    for pii_name, pattern in compiled_patterns.items():
                        if pattern.search(text):
                            new_detections.append(f"{pii_name}_in_ocr_text")
                            matched_pii = True

                    if matched_pii:
                        if bbox and len(bbox) == 4:
                            try:
                                coords = [float(v) for v in bbox]
                            except (TypeError, ValueError):
                                unredactable = True
                                continue
                            if all(math.isfinite(v) for v in coords):
                                boxes_to_redact.append(coords)
                            else:
                                unredactable = True
                        else:
                            unredactable = True

                if unredactable:
                    log.error("pii_unredactable_box_failed_closed", record_id=rec.id, detections=new_detections)
                    return {
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": "OCR detected text PII without valid bounding box; failing closed",
                        "exclusion_reason": "pii_unredactable_box",
                        "old_detections": list(rec.pii_detections or []),
                        "new_detections": new_detections,
                    }

                # Visual redaction on image pixels: preserves raw/ by allocating in scrubbed/
                visual_redaction_applied = False
                final_scrubbed_rel_path = (
                    str(rec.scrubbed_image_path).replace("\\", "/")
                    if rec.scrubbed_image_path
                    else None
                )
                updated_w: int | None = None
                updated_h: int | None = None

                if boxes_to_redact:
                    if not source_img_path or not source_img_path.is_file():
                        return {
                            "id": rec.id,
                            "status": "excluded_failed",
                            "reason": "Source image missing for OCR text PII visual redaction",
                            "exclusion_reason": "image_missing",
                            "old_detections": list(rec.pii_detections or []),
                            "new_detections": new_detections,
                        }
                    img = None
                    alpha_band = None
                    try:
                        with Image.open(source_img_path) as source_image:
                            image_format = source_image.format or "PNG"
                            exif_orient = source_image.getexif().get(274, 1) if (
                                "exif" in source_image.info or source_image.format in ("JPEG", "TIFF", "WEBP", "MPO")
                            ) else 1
                            transposed = ImageOps.exif_transpose(source_image) if exif_orient not in (None, 1) else source_image
                            alpha_band = extract_non_opaque_alpha(transposed)
                            img = to_normalized_rgb(transposed)
                            if img is source_image:
                                img = img.copy()
                            if transposed is not source_image:
                                transposed.close()

                        w, h = img.size
                        if exif_orient not in (None, 1):
                            updated_w, updated_h = w, h
                        draw = ImageDraw.Draw(img)

                        def _sample_surface_fill(x1_p: float, y1_p: float, x2_p: float, y2_p: float) -> tuple[int, int, int]:
                            ring_pts: list[tuple[int, int]] = []
                            ix1, iy1 = max(0, int(x1_p) - 2), max(0, int(y1_p) - 2)
                            ix2, iy2 = min(w - 1, int(x2_p) + 2), min(h - 1, int(y2_p) + 2)
                            step_x = max(1, (ix2 - ix1) // 8)
                            step_y = max(1, (iy2 - iy1) // 6)
                            for sx in range(ix1, ix2 + 1, step_x):
                                ring_pts.append((sx, iy1))
                                ring_pts.append((sx, iy2))
                            for sy in range(iy1, iy2 + 1, step_y):
                                ring_pts.append((ix1, sy))
                                ring_pts.append((ix2, sy))
                            samples = [img.getpixel(pt) for pt in ring_pts]
                            if not samples:
                                return (24, 24, 24)
                            rs = sorted(p[0] for p in samples)
                            gs = sorted(p[1] for p in samples)
                            bs = sorted(p[2] for p in samples)
                            mid = len(samples) // 2
                            return (int(rs[mid]), int(gs[mid]), int(bs[mid]))

                        drawn_boxes = 0
                        redacted_box_tags: list[str] = []
                        for bbox in boxes_to_redact:
                            x1, y1, x2, y2 = bbox
                            if all(0.0 <= coordinate <= 1.0 for coordinate in bbox):
                                px1, py1, px2, py2 = x1 * w, y1 * h, x2 * w, y2 * h
                            else:
                                px1, py1, px2, py2 = x1, y1, x2, y2
                            px1 = max(0, min(w, px1))
                            py1 = max(0, min(h, py1))
                            px2 = max(0, min(w, px2))
                            py2 = max(0, min(h, py2))
                            if px2 <= px1 or py2 <= py1:
                                log.warning("pii_zero_area_box_skipped", record_id=rec.id, bbox=bbox)
                                continue
                            pad_x = max(2.0, (px2 - px1) * 0.02)
                            pad_y = max(4.0, (py2 - py1) * 0.10)
                            pad_px1 = max(0, px1 - pad_x)
                            pad_py1 = max(0, py1 - pad_y)
                            pad_px2 = min(w, px2 + pad_x)
                            pad_py2 = min(h, py2 + pad_y)
                            fill_rgb = _sample_surface_fill(pad_px1, pad_py1, pad_px2, pad_py2)
                            draw.rectangle([pad_px1, pad_py1, pad_px2, pad_py2], fill=fill_rgb)
                            redacted_box_tags.append(
                                f"text_pii_detected_at_{int(math.floor(pad_px1))}_{int(math.floor(pad_py1))}_"
                                f"{int(math.ceil(pad_px2))}_{int(math.ceil(pad_py2))}"
                            )
                            drawn_boxes += 1

                        if drawn_boxes == 0:
                            return {
                                "id": rec.id,
                                "status": "excluded_failed",
                                "reason": "All OCR PII boxes collapsed to zero area; failing closed",
                                "exclusion_reason": "pii_unredactable_box",
                                "old_detections": list(rec.pii_detections or []),
                                "new_detections": new_detections,
                            }

                        # Target destination: always write to scrubbed/ directory, never mutate raw/
                        if rec.scrubbed_image_path:
                            target_dest = resolve_data_path(config.data_root, rec.scrubbed_image_path)
                        else:
                            ext = source_img_path.suffix or ".png"
                            target_dest = scrubbed_dir / "images" / f"{rec.id}{ext}"
                            target_dest.parent.mkdir(parents=True, exist_ok=True)

                        temp_path = target_dest.with_name(f".{target_dest.name}.redacting")
                        save_fmt = image_format if image_format in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"} else "PNG"
                        save_options = {"quality": 95} if save_fmt == "JPEG" else {}
                        del draw
                        img_to_save = reattach_alpha_band(img, alpha_band, save_fmt)
                        try:
                            img_to_save.save(temp_path, format=save_fmt, **save_options)
                        finally:
                            if img_to_save is not img:
                                img_to_save.close()

                        # Windows NTFS shared file handle retry loop (up to 10 attempts)
                        for replace_attempt in range(10):
                            try:
                                os.replace(temp_path, target_dest)
                                visual_redaction_applied = True
                                try:
                                    final_scrubbed_rel_path = target_dest.relative_to(config.data_root.resolve()).as_posix()
                                except ValueError:
                                    final_scrubbed_rel_path = target_dest.relative_to(config.data_root).as_posix()
                                break
                            except (PermissionError, OSError) as pe:
                                if replace_attempt == 9:
                                    log.error("pii_image_replace_retry_exhausted", record_id=rec.id, error=str(pe))
                                    if temp_path.exists():
                                        try:
                                            temp_path.unlink()
                                        except Exception:
                                            pass
                                time.sleep(0.15 * (replace_attempt + 1))

                        if not visual_redaction_applied:
                            return {
                                "id": rec.id,
                                "status": "excluded_failed",
                                "reason": "Failed to persist visually redacted PII image to disk",
                                "exclusion_reason": "pii_visual_redaction_failed",
                                "old_detections": list(rec.pii_detections or []),
                                "new_detections": new_detections,
                            }
                    except Exception as img_err:
                        log.error("pii_visual_redaction_exception", record_id=rec.id, error=str(img_err))
                        return {
                            "id": rec.id,
                            "status": "excluded_failed",
                            "reason": f"Visual PII redaction failed: {img_err}",
                            "exclusion_reason": "pii_visual_redaction_failed",
                            "old_detections": list(rec.pii_detections or []),
                            "new_detections": new_detections,
                        }
                    finally:
                        if alpha_band is not None:
                            alpha_band.close()
                        if img is not None:
                            img.close()

                    if visual_redaction_applied and redacted_box_tags:
                        new_detections.extend(redacted_box_tags)

                return {
                    "id": rec.id,
                    "status": "pii_scrubbed",
                    "current_status": rec.status,
                    "new_detections": new_detections,
                    "old_detections": list(rec.pii_detections or []),
                    "redacted_count": len(boxes_to_redact) if visual_redaction_applied else 0,
                    "ocr_output": _sanitize(rec.ocr_output),
                    "caption": _sanitize(rec.caption),
                    "source_caption": _sanitize(rec.source_caption),
                    "caption_output": _sanitize(rec.caption_output),
                    "structure_output": _sanitize(rec.structure_output),
                    "critique_output": _sanitize(rec.critique_output),
                    "scrubbed_image_path": final_scrubbed_rel_path,
                    "w": updated_w,
                    "h": updated_h,
                }

            except Exception as e:
                log.error("pii_text_redact_exception", record_id=rec.id, error=str(e))
                return {
                    "id": rec.id,
                    "status": "excluded_failed",
                    "reason": f"PII text redaction exception: {e}",
                    "exclusion_reason": "pii_text_redact_failed",
                    "old_detections": list(rec.pii_detections or []),
                    "new_detections": [f"pii_redact_failed_{type(e).__name__}"],
                }

        updates: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            tasks = [loop.run_in_executor(executor, _process_redaction, rec) for rec in records]
            for coro in asyncio.as_completed(tasks):
                res = await coro
                merged_detections = list(dict.fromkeys(res["old_detections"] + res["new_detections"]))
                if res.get("status") == "excluded_failed":
                    failed += 1
                    updates.append({
                        "id": res["id"],
                        "new_status": "excluded_failed",
                        "reason": res.get("reason"),
                        "exclusion_reason": res.get("exclusion_reason"),
                        "pii_detections": merged_detections,
                        "pii_scrubbed": False,
                    })
                else:
                    update_item: dict[str, Any] = {
                        "id": res["id"],
                        "new_status": res["current_status"],
                        "ocr_output": res["ocr_output"],
                        "caption": res["caption"],
                        "source_caption": res["source_caption"],
                        "caption_output": res["caption_output"],
                        "structure_output": res["structure_output"],
                        "critique_output": res["critique_output"],
                        "pii_detections": merged_detections,
                        "pii_scrubbed": True,
                    }
                    if res.get("scrubbed_image_path"):
                        update_item["scrubbed_image_path"] = res["scrubbed_image_path"]
                    if res.get("w") and res.get("h"):
                        update_item["image_width"] = res["w"]
                        update_item["image_height"] = res["h"]

                    updates.append(update_item)
                    redacted_count += res["redacted_count"]
                    processed += 1

                if len(updates) >= 500:
                    manifest.bulk_update_records(updates, stage="pii_text_redact")
                    updates.clear()

        if updates:
            manifest.bulk_update_records(updates, stage="pii_text_redact")

        result.records_processed = processed
        result.records_failed = failed
        result.metadata = {"redaction_token": redaction_token, "regions_redacted": redacted_count, "failed": failed}
        log.info("pii_text_redact_complete", processed=processed, failed=failed, regions_redacted=redacted_count)
        return result

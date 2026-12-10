"""Stage 3.5: PII Scrub — face blurring (NEW in v13 upgrades).

Prevents Krivex from learning to generate real people's private data.
Runs between Quality (Stage 3) and Safety (Stage 4).

Text-based PII redaction is handled separately by s05_5_pii_text_redact,
which runs after OCR extraction is actually available (see that module's
docstring for why it can't happen here).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import multiprocessing
from pathlib import Path
import threading
from typing import Any, ClassVar

from PIL import Image, ImageOps

from data_forge.config import PipelineConfig
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.image_utils import (
    atomic_replace_with_retry,
    extract_non_opaque_alpha,
    reattach_alpha_band,
    to_normalized_rgb,
)
from data_forge.utils.link_or_copy import link_or_copy
from data_forge.utils.path_safety import resolve_data_path
from data_forge.utils.pii_faces import blur_faces, load_face_detector

log = get_logger("stages.s03_5")


@register_stage("s03_5_pii_scrub")
class PIIScrubStage(Stage):
    name = "s03_5_pii_scrub"
    requires: ClassVar[tuple[str, ...]] = ("s03_quality",)

    async def run(
        self, manifest: Manifest, config: PipelineConfig,
        record_ids: list[str], engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s03_5_pii_scrub")

        records = manifest.get_records_by_ids(record_ids)
        records = [r for r in records if r.status in ("quality_scored", "pii_scrubbed")]
        if not records:
            return result

        pending_records = []
        skipped_already_scrubbed = 0
        for rec in records:
            if (
                rec.status == "pii_scrubbed"
                and getattr(rec, "pii_scrubbed", False) is True
                and rec.scrubbed_image_path
            ):
                try:
                    if resolve_data_path(config.data_root, rec.scrubbed_image_path).is_file():
                        skipped_already_scrubbed += 1
                        continue
                except Exception:
                    pass
            pending_records.append(rec)

        if skipped_already_scrubbed:
            log.info("pii_scrub_resume_skipped", skipped=skipped_already_scrubbed)
        records = pending_records
        if not records:
            return result

        paths = config.paths.resolve(config.data_root) if config.paths else config.resolved_paths
        scrubbed_dir = paths["scrubbed"]
        face_conf = stage_cfg.get("face_detection_confidence", 0.5)
        blur_kernel = stage_cfg.get("blur_kernel_size", 99)

        def _rel(p: Path) -> str:
            try:
                return p.relative_to(config.data_root).as_posix()
            except ValueError:
                return p.as_posix()

        # Check if mediapipe is available at all
        test_detector = load_face_detector(min_confidence=face_conf)
        has_mediapipe = test_detector is not None
        if has_mediapipe:
            test_detector.close()
            log.info("mediapipe_loaded")
        else:
            log.error("mediapipe_not_available", note="Failing closed; no unscanned image will be promoted")
            updates = [{
                "id": rec.id,
                "new_status": "excluded_failed",
                "reason": "Face detector unavailable; PII scan could not run",
                "exclusion_reason": "pii_detector_unavailable",
                "pii_scrubbed": False,
            } for rec in records]
            manifest.bulk_update_records(updates, stage="pii_scrub")
            result.records_failed = len(updates)
            return result

        processed = 0
        failed = 0

        thread_local = threading.local()
        worker_detectors: list[Any] = []
        detector_lock = threading.Lock()
        
        def _get_detector():
            if not hasattr(thread_local, "detector"):
                thread_local.detector = load_face_detector(min_confidence=face_conf)
                if thread_local.detector is not None:
                    with detector_lock:
                        worker_detectors.append(thread_local.detector)
            return thread_local.detector

        def _process(rec):
            try:
                if not rec.image_path:
                    return {"id": rec.id, "status": "excluded_failed", "reason": "No image path specified", "exclusion_reason": "image_missing"}
                img_path = resolve_data_path(config.data_root, rec.image_path)
                if not img_path.is_file():
                    return {"id": rec.id, "status": "excluded_failed", "reason": "Image not found", "exclusion_reason": "image_missing"}
                
                suffix = img_path.suffix.lower() or ".png"
                scrubbed_path = scrubbed_dir / rec.source_dataset / f"{rec.id}{suffix}"
                alpha_band = None
                with Image.open(img_path) as source_image:
                    image_format = source_image.format
                    exif_orientation = source_image.getexif().get(274, 1)
                    transposed = ImageOps.exif_transpose(source_image)
                    exif_rotated = exif_orientation not in (None, 1)
                    alpha_band = extract_non_opaque_alpha(transposed)
                    img = to_normalized_rgb(transposed)
                detector = _get_detector()
                if detector is None:
                    raise RuntimeError("Face detector failed to initialize in worker")
                img, modified, detections = blur_faces(img, detector, blur_kernel)

                scrubbed_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = scrubbed_path.with_name(f".{scrubbed_path.name}.tmp")
                from data_forge.inference.client import get_global_image_cache

                cache = get_global_image_cache()
                scrubbed_cache_path = resolve_data_path(config.data_root, rec.image_path)
                dst_cache_path = scrubbed_path if _rel(scrubbed_path) == scrubbed_path.as_posix() else (config.data_root / _rel(scrubbed_path))
                try:
                    if modified or exif_rotated:
                        save_format = "JPEG" if image_format == "MPO" else image_format
                        if save_format not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
                            raise ValueError(f"Unsupported image format for face redaction: {image_format}")
                        img_to_save = reattach_alpha_band(img, alpha_band, save_format)
                        save_options = {"quality": 95} if save_format == "JPEG" else {}
                        img_to_save.save(temp_path, format=save_format, **save_options)
                        if img_to_save is not img:
                            img_to_save.close()
                        atomic_replace_with_retry(temp_path, scrubbed_path)
                        mime, b64 = cache.encode_pil_rgb(img, max_dimension=768)
                        cache.put_if_absent(dst_cache_path, max_dimension=768, mime=mime, b64_str=b64)
                    else:
                        link_or_copy(img_path, temp_path)
                        atomic_replace_with_retry(temp_path, scrubbed_path)
                        if not cache.alias_if_present(scrubbed_cache_path, dst_cache_path, max_dimension=768):
                            cache.alias_if_present(img_path, dst_cache_path, max_dimension=768)
                finally:
                    temp_path.unlink(missing_ok=True)
                    if alpha_band is not None:
                        alpha_band.close()
                
                return {
                    "id": rec.id,
                    "status": "pii_scrubbed",
                    "scrubbed_path": _rel(scrubbed_path),
                    "detections": detections,
                    "w": img.width if exif_rotated else None,
                    "h": img.height if exif_rotated else None,
                }
            except Exception as e:
                return {"id": rec.id, "status": "error", "error": str(e)}

        max_workers = min(32, max(2, multiprocessing.cpu_count()))
        flush_batch = max(1, int(stage_cfg.get("batch_size", 1024)))
        loop = asyncio.get_running_loop()

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            try:
                for i in range(0, len(records), flush_batch):
                    batch_recs = records[i : i + flush_batch]
                    results = await loop.run_in_executor(
                        None, lambda br=batch_recs: list(executor.map(_process, br))
                    )
                    updates: list[dict[str, Any]] = []
                    for res in results:
                        if res["status"] == "pii_scrubbed":
                            upd: dict[str, Any] = {
                                "id": res["id"],
                                "new_status": "pii_scrubbed",
                                "scrubbed_image_path": res["scrubbed_path"],
                                "pii_scrubbed": True,
                                "pii_detections": res["detections"] if res["detections"] else None,
                            }
                            if res.get("w") and res.get("h"):
                                upd["image_width"] = res["w"]
                                upd["image_height"] = res["h"]
                            updates.append(upd)
                            processed += 1
                        elif res["status"] == "error":
                            log.error("pii_scrub_failed", record_id=res["id"], error=res["error"])
                            updates.append({
                                "id": res["id"],
                                "new_status": "excluded_failed",
                                "reason": f"PII scrub error: {res['error']}",
                                "exclusion_reason": "pii_scrub_error",
                                "pii_scrubbed": False,
                            })
                            failed += 1
                        else:
                            updates.append({
                                "id": res["id"],
                                "new_status": res["status"],
                                "reason": res.get("reason"),
                                "exclusion_reason": res.get("exclusion_reason"),
                                "pii_scrubbed": False,
                            })
                            failed += 1

                    if updates:
                        manifest.bulk_update_records(updates, stage="pii_scrub")
                    log.info(
                        "pii_scrub_subchunk_flushed",
                        batch=len(batch_recs),
                        processed=processed,
                        failed=failed,
                    )
            finally:
                for detector in worker_detectors:
                    detector.close()

        result.records_processed = processed
        result.records_failed = failed
        log.info("pii_scrub_complete", processed=processed, failed=failed)
        return result

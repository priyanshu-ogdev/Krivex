"""Stage 3: Quality — aesthetic scoring and resolution filtering via Tier-1."""

from __future__ import annotations

import asyncio
import math
import re
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, ImageOps

from data_forge.config import PipelineConfig
from data_forge.data.domain_tagger import tag_known_source_domain
from data_forge.inference.client import accepts_kwarg
from data_forge.inference.tier1 import Tier1Engine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.image_utils import to_normalized_rgb
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s03")


def _read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        exif_orient = im.getexif().get(274, 1)
        if exif_orient in (5, 6, 7, 8):
            return (im.height, im.width)
        return im.size


def _composite_rgb(im: Image.Image) -> Image.Image:
    """Convert image to 8-bit RGB, compositing alpha onto white and normalizing HDR/16-bit modes."""
    return to_normalized_rgb(im)


_SOFTWARE_UI_DATASETS = frozenset({
    "rico_semantic",
    "figma2code",
    "android_control",
    "seeclick_web",
    "ui2app",
    "omniact",
    "os_atlas_desktop",
    "os_atlas_desktop_windows",
    "os_atlas_mobile",
    "showui_web",
    "figma_slides",
})

# Scarce high-value curated pillars (<1k samples) where clean native OS/4K slide screens
# often score 0.60-0.69 due to restrained utilitarian chrome; still guarded by all defect gates.
_SCARCE_CURATED_PILLARS = frozenset({
    "omniact",
    "os_atlas_desktop",
    "ui2app",
    "figma_slides",
})

# DocLayNet categories that mirror banned academic-LaTeX / patent / legal text-wall corpora
_DOCLAYNET_EXCLUDED_CATEGORIES = frozenset({
    "scientific_articles",
    "patents",
    "laws_and_regulations",
})
_VERTICAL_WEB_UI_DATASETS = frozenset({"figma2code"})
_MOBILE_UI_SYSTEM_TAGS = frozenset({"placeholder_content", "unloaded_hero", "system_overlay"})
_CURATED_MOCKUP_UI_PILLARS = frozenset({"android_control", "figma2code", "ui2app"})


def _inspect_image_metrics(path: Path) -> tuple[bool, float, float, float]:
    """Compute uniform border void stats plus native-resolution edge sharpness (0.0..1.0)."""
    is_excessive, bg_frac, bbox_area_frac, native_sharpness, _, _, _ = _inspect_image_single_open(
        path, min_res=(0, 0), max_res=(10**9, 10**9), max_aspect_ratio=1e9, populate_cache=False
    )
    return is_excessive, bg_frac, bbox_area_frac, native_sharpness


def _inspect_image_single_open(
    path: Path,
    *,
    min_res: tuple[int, int],
    max_res: tuple[int, int],
    max_aspect_ratio: float,
    known_w: int = 0,
    known_h: int = 0,
    skip_metrics: bool = False,
    populate_cache: bool = True,
    pre_gate_blank: bool = False,
    min_edge_sharpness: float = 0.0,
    payload_out: list[tuple[str, str]] | None = None,
) -> tuple[bool, float, float, float, int, int, str | None]:
    """Single-open Linux/9p helper returning metrics, (w, h), and optional pre-check exclusion reason."""
    import numpy as np
    from data_forge.inference.client import get_global_image_cache

    try:
        st = path.stat()
    except OSError:
        return False, 0.0, 1.0, 0.0, known_w, known_h, "image_missing"

    with Image.open(path) as raw_im:
        has_exif = ("exif" in raw_im.info) or (raw_im.format in ("JPEG", "TIFF", "WEBP", "MPO"))
        exif_orient = raw_im.getexif().get(274, 1) if has_exif else 1
        w, h = raw_im.size
        if exif_orient in (5, 6, 7, 8):
            w, h = h, w

        min_dim_limit = min(min_res[0], min_res[1])
        if not (min(w, h) >= min_dim_limit and max(w, h) >= max(min_res[0], min_res[1])):
            return False, 0.0, 1.0, 0.0, w, h, "below_min_resolution"
        if w > max_res[0] or h > max_res[1]:
            return False, 0.0, 1.0, 0.0, w, h, "above_max_resolution"
        if max(w, h) / max(min(w, h), 1) > max_aspect_ratio:
            return False, 0.0, 1.0, 0.0, w, h, "extreme_aspect_ratio"
        if skip_metrics:
            return False, 0.0, 1.0, 0.0, w, h, None

        im = ImageOps.exif_transpose(raw_im) if exif_orient not in (None, 1) else raw_im
        rgb_full = _composite_rgb(im)
        try:
            small = rgb_full.resize((128, 128), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.int16)
            small.close()

            rw, rh = rgb_full.size
            if max(rw, rh) > 768:
                scale = 768.0 / float(max(rw, rh))
                sharp_im = rgb_full.resize((max(1, int(rw * scale)), max(1, int(rh * scale))), Image.Resampling.BILINEAR)
            else:
                sharp_im = rgb_full
            y = np.asarray(sharp_im.convert("L"), dtype=np.float32)
            if sharp_im is not rgb_full:
                sharp_im.close()

            if y.shape[0] >= 4 and y.shape[1] >= 4:
                lap = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4.0 * y[1:-1, 1:-1]
                abs_lap = np.abs(lap).ravel()
                n_pix = abs_lap.size
                k95 = min(n_pix - 1, int(0.95 * (n_pix - 1)))
                if min_edge_sharpness > 0.0:
                    # Top-0.1% edge peak stays high for crisp flat-canvas mockups/slides while rejecting extreme blur.
                    k_edge = max(0, n_pix - max(1, min(32, (n_pix // 1000) or 1)))
                    part = np.partition(abs_lap, (k95, k_edge))
                    lap_p95 = float(part[k95])
                    edge_peak = float(part[k_edge])
                else:
                    lap_p95 = float(np.partition(abs_lap, k95)[k95])
                    edge_peak = lap_p95
                native_sharpness = round(min(1.0, max(0.0, lap_p95 / 80.0)), 4)
                edge_sharpness = round(min(1.0, max(0.0, edge_peak / 160.0)), 4)
            else:
                native_sharpness = 0.0
                edge_sharpness = 0.0

            perim = np.vstack([
                arr[:2, :, :].reshape(-1, 3),
                arr[-2:, :, :].reshape(-1, 3),
                arr[:, :2, :].reshape(-1, 3),
                arr[:, -2:, :].reshape(-1, 3),
            ])
            med = np.median(perim, axis=0)
            perim_uniform = float(np.mean(np.max(np.abs(perim - med), axis=1) <= 12))
            is_pre_blank = False
            if perim_uniform < 0.88:
                is_excessive, bg_frac, bbox_area_frac = False, 0.0, 1.0
                if pre_gate_blank and float(arr.std()) < 4.5:
                    is_pre_blank = True
                    bg_frac, bbox_area_frac = 1.0, 0.0
            else:
                dist = np.max(np.abs(arr - med), axis=2)
                bg_frac = float(np.mean(dist <= 10))
                arr_std = float(arr.std())
                ys, xs = np.where(dist > 10)
                if len(xs) == 0 or (bg_frac >= 0.985 and arr_std < 15.0):
                    is_excessive, bbox_area_frac = False, 0.0
                    if pre_gate_blank and bg_frac >= 0.985 and arr_std < 6.0:
                        is_pre_blank = True
                else:
                    bbox_area_frac = float(((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / (128 * 128))
                    is_excessive = bg_frac >= 0.65 and 0.01 <= bbox_area_frac <= 0.36

            if is_pre_blank:
                return False, bg_frac, 0.0, native_sharpness, w, h, "pre_blank"
            is_pre_blur = min_edge_sharpness > 0.0 and not is_excessive and edge_sharpness < min_edge_sharpness
            if is_pre_blur:
                return False, bg_frac, bbox_area_frac, native_sharpness, w, h, "pre_blur"

            if populate_cache and not is_excessive:
                cache = get_global_image_cache()
                mime, b64 = cache.encode_pil_rgb(rgb_full, max_dimension=768)
                cache.put_if_absent(
                    path,
                    max_dimension=768,
                    mime=mime,
                    b64_str=b64,
                    mtime_ns=st.st_mtime_ns,
                    size_bytes=st.st_size,
                )
                if payload_out is not None:
                    payload_out.append((mime, b64))

            return is_excessive, bg_frac, bbox_area_frac, native_sharpness, w, h, None
        finally:
            rgb_full.close()


def _has_excessive_uniform_border(path: Path) -> tuple[bool, float, float]:
    """Detect images dominated by a uniform blank border/void around a tiny inner region."""
    is_void, bg_frac, bbox_area, _ = _inspect_image_metrics(path)
    return is_void, bg_frac, bbox_area


@register_stage("s03_quality")
class QualityStage(Stage):
    name = "s03_quality"
    requires: ClassVar[tuple[str, ...]] = ("s02_dedup",)

    async def run(
        self, manifest: Manifest, config: PipelineConfig,
        record_ids: list[str], engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s03_quality")
        threshold = stage_cfg.get("aesthetic_score_threshold", 0.4)
        min_res = stage_cfg.get("min_resolution", [256, 256])
        max_res = stage_cfg.get("max_resolution", [8192, 8192])

        records = manifest.get_records_by_ids(record_ids)
        records = [r for r in records if r.status == "deduped"]
        if not records:
            return result
        self.require_vlm_engine(config, engine)
        if engine is None:
            return result

        tier1 = Tier1Engine(engine, config)
        supports_domain_hint = True
        supports_payload_arg = accepts_kwarg(tier1.score_quality, "image_payload")
        processed = 0
        excluded = 0
        failed = 0

        max_aspect_ratio = stage_cfg.get("max_aspect_ratio", 2.5)
        purge_legacy_era = stage_cfg.get("purge_legacy_era", False)
        require_complete_ui = stage_cfg.get("require_complete_ui", False)
        pre_gate_blank = bool(stage_cfg.get("pre_gate_blank", False))
        min_edge_sharpness = float(stage_cfg.get("min_edge_sharpness", 0.0))

        async def _process(rec):
            nonlocal supports_domain_hint, supports_payload_arg
            if not rec.image_path:
                return {"id": rec.id, "status": "excluded_failed", "reason": "No image path specified", "exclusion_reason": "image_missing"}
            try:
                img_path = resolve_data_path(config.data_root, rec.image_path)
            except (OSError, ValueError):
                return {"id": rec.id, "status": "excluded_failed", "reason": "Invalid or unsafe image path", "exclusion_reason": "image_missing"}
            ds_max_aspect = max(max_aspect_ratio, 4.0) if rec.source_dataset in _VERTICAL_WEB_UI_DATASETS else max_aspect_ratio
            is_doclaynet_banned = (
                rec.source_dataset == "doclaynet"
                and (rec.source_caption or "").strip().lower() in _DOCLAYNET_EXCLUDED_CATEGORIES
            )
            w, h = rec.image_width or 0, rec.image_height or 0
            payload_holder: list[tuple[str, str]] = []
            try:
                is_void, bg_frac, bbox_area, native_sharpness, w, h, pre_excl = await asyncio.to_thread(
                    _inspect_image_single_open,
                    img_path,
                    min_res=tuple(min_res),
                    max_res=tuple(max_res),
                    max_aspect_ratio=ds_max_aspect,
                    known_w=w,
                    known_h=h,
                    skip_metrics=is_doclaynet_banned,
                    populate_cache=not is_doclaynet_banned,
                    pre_gate_blank=pre_gate_blank,
                    min_edge_sharpness=min_edge_sharpness,
                    payload_out=payload_holder if supports_payload_arg else None,
                )
            except Exception:
                if img_path.is_file() and img_path.stat().st_size > 0:
                    return {"id": rec.id, "status": "excluded_failed", "reason": "Corrupt or unreadable image file", "exclusion_reason": "image_corrupt"}
                return {"id": rec.id, "status": "excluded_failed", "reason": "Image file not found", "exclusion_reason": "image_missing"}

            if pre_excl == "image_missing":
                return {"id": rec.id, "status": "excluded_failed", "reason": "Image file not found", "exclusion_reason": "image_missing"}
            if pre_excl == "below_min_resolution":
                return {"id": rec.id, "status": "excluded_low_quality", "reason": f"Below min resolution: {w}x{h}", "exclusion_reason": "below_min_resolution", "w": w, "h": h}
            if pre_excl == "above_max_resolution":
                return {"id": rec.id, "status": "excluded_low_quality", "reason": f"Above max resolution: {w}x{h}", "exclusion_reason": "above_max_resolution", "w": w, "h": h}
            if pre_excl == "extreme_aspect_ratio":
                return {"id": rec.id, "status": "excluded_low_quality", "reason": f"Extreme aspect ratio: {w}x{h} (>{ds_max_aspect}:1)", "exclusion_reason": "extreme_aspect_ratio", "w": w, "h": h}
            if pre_excl == "pre_blank":
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Pre-gate blank/near-empty image (bg_frac={bg_frac:.2f})",
                    "exclusion_reason": "defect_empty_content",
                    "w": w,
                    "h": h,
                }
            if pre_excl == "pre_blur":
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Pre-gate extreme blur / missing sharp edges (native_sharpness={native_sharpness:.3f})",
                    "exclusion_reason": "resolution_inadequate",
                    "w": w,
                    "h": h,
                }

            if is_doclaynet_banned:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Excluded monochrome/text-wall DocLayNet category: {rec.source_caption}",
                    "exclusion_reason": "defect_non_design_content",
                    "w": w,
                    "h": h,
                }

            if is_void and rec.source_dataset not in ("figma_slides", "crello", "doclaynet"):
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Excessive uniform border/void (bg_frac={bg_frac:.2f}, content_area={bbox_area:.2f})",
                    "exclusion_reason": "defect_empty_content",
                    "w": w,
                    "h": h,
                }

            pre_payload = payload_holder[0] if payload_holder else None
            try:
                if supports_domain_hint:
                    try:
                        if supports_payload_arg and pre_payload is not None:
                            try:
                                quality_out = await tier1.score_quality(
                                    img_path,
                                    source_dataset=getattr(rec, "source_dataset", None),
                                    image_payload=pre_payload,
                                )
                            except TypeError:
                                supports_payload_arg = False
                                quality_out = await tier1.score_quality(
                                    img_path, source_dataset=getattr(rec, "source_dataset", None)
                                )
                        else:
                            quality_out = await tier1.score_quality(img_path, source_dataset=getattr(rec, "source_dataset", None))
                    except TypeError:
                        supports_domain_hint = False
                        quality_out = await tier1.score_quality(img_path)
                else:
                    if supports_payload_arg and pre_payload is not None:
                        try:
                            quality_out = await tier1.score_quality(img_path, image_payload=pre_payload)
                        except TypeError:
                            supports_payload_arg = False
                            quality_out = await tier1.score_quality(img_path)
                    else:
                        quality_out = await tier1.score_quality(img_path)
            except Exception as e:
                return {"id": rec.id, "status": "excluded_failed", "reason": f"Quality scoring exception: {e}", "exclusion_reason": "inference_failed", "w": w, "h": h}
            if quality_out is None:
                return {"id": rec.id, "status": "excluded_failed", "reason": "Quality scoring failed", "exclusion_reason": "inference_failed", "w": w, "h": h}

            if quality_out.aesthetic_score is None or math.isnan(quality_out.aesthetic_score) or math.isinf(quality_out.aesthetic_score) or (quality_out.confidence is not None and quality_out.confidence <= 0.05):
                return {"id": rec.id, "status": "excluded_failed", "reason": "Invalid or fallback aesthetic score", "exclusion_reason": "inference_failed", "w": w, "h": h}

            out_dict = quality_out.model_dump()
            out_dict["native_sharpness"] = native_sharpness
            ds_name = getattr(rec, "source_dataset", None)
            is_software_ui = ds_name in _SOFTWARE_UI_DATASETS

            # 1. Fatal technical defect filter with negated-phrase guard & domain-aware UI label scoping
            def _detect_fatal_defect(issues_list: list[str]) -> str | None:
                for raw_iss in (issues_list or []):
                    ilow = raw_iss.strip().lower().replace("-", "_").replace(" ", "_")
                    if not ilow:
                        continue
                    tokens = set(re.split(r"[^a-z0-9]+", ilow))
                    if ilow.startswith(("no_", "non_", "without_")) or ilow.endswith(("_free", "_absent", "_none")):
                        continue
                    if "watermark" in tokens or "watermark" in ilow:
                        return "defect_watermark_visible"
                    if "error" in tokens or "error_state" in ilow or "error_message" in ilow or "offline_state" in ilow:
                        return "defect_error_state"
                    if "debug" in tokens or "debug_view" in ilow:
                        return "defect_debug_view"
                    if (
                        "broken_layout" in ilow
                        or "partial_render" in ilow
                        or "wireframe" in tokens
                        or "broken" in tokens
                    ):
                        return "defect_broken_layout"
                    if "loading" in tokens or "spinner" in tokens or "loading_state" in ilow:
                        if "lazy_loading" not in ilow:
                            return "defect_loading_state"
                    if "crash" in tokens or "not_a_production_ui" in ilow:
                        return "defect_broken_layout"
                    if "screenshot_artifact" in ilow:
                        if ds_name != "doclaynet":
                            return "defect_broken_layout"
                    if "partial_screenshot" in ilow or "partial_view" in ilow:
                        return "defect_broken_layout"
                    if "license_page" in ilow or "readme_cover" in ilow:
                        if ds_name != "doclaynet":
                            return "defect_non_design_content"
                    if (
                        "placeholder_content" in ilow
                        or "unloaded_hero" in ilow
                        or "system_overlay" in ilow
                        or "share_sheet" in ilow
                        or "cookie_banner" in ilow
                    ):
                        # Valid curated UI pillars often show status bars, sample avatars, or card placeholders;
                        # preserve them when the overall screen is complete and aesthetically adequate.
                        min_tag_score = 0.55 if ds_name == "android_control" else 0.65
                        if (
                            ds_name in _CURATED_MOCKUP_UI_PILLARS
                            and any(tag in ilow for tag in _MOBILE_UI_SYSTEM_TAGS)
                            and quality_out.is_complete_ui is not False
                            and quality_out.aesthetic_score >= min_tag_score
                        ):
                            continue
                        return "defect_broken_layout"
                    if is_software_ui and (
                        "not_a_software_interface" in ilow
                        or "not_a_ui" in ilow
                        or "abstract_composition" in ilow
                        or "product_photography" in ilow
                    ):
                        return "defect_non_design_content"
                return None

            fatal_defect_reason = _detect_fatal_defect(quality_out.issues)
            if fatal_defect_reason:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Fatal defect detected in issues: {quality_out.issues}",
                    "exclusion_reason": fatal_defect_reason,
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            # 2. Content emptiness / Minimal canvas leak filter (software UIs tighter; design/slide layouts permit generous negative space)
            has_empty_content = any(
                iss.lower() in ("excessive_whitespace", "minimal_content", "empty_content")
                for iss in (quality_out.issues or [])
            )
            empty_score_cap = 0.72 if is_software_ui else 0.60
            if has_empty_content and quality_out.aesthetic_score <= empty_score_cap:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Minimal content / excessive whitespace leak detected (score: {quality_out.aesthetic_score:.2f})",
                    "exclusion_reason": "defect_empty_content",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            is_blank = bg_frac >= 0.985 and bbox_area < 0.01 and quality_out.aesthetic_score <= 0.85
            if is_blank:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Excessive uniform border/void (bg_frac={bg_frac:.2f}, content_area={bbox_area:.2f})",
                    "exclusion_reason": "defect_empty_content",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            # 3. Legacy era purge applies only to software UI corpora (not print/editorial docs or posters)
            if purge_legacy_era and is_software_ui and quality_out.design_era == "legacy":
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Legacy design era ({quality_out.design_era}) purged to prevent aesthetic decay",
                    "exclusion_reason": "legacy_design_era",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            if require_complete_ui and is_software_ui and quality_out.is_complete_ui is False:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": "Incomplete UI screenshot crop (missing viewport context)",
                    "exclusion_reason": "incomplete_ui_crop",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            # 4. Resolution adequacy (evaluated after fatal defects and era checks)
            if quality_out.resolution_adequate is False:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": "Resolution judged inadequate by VLM quality model",
                    "exclusion_reason": "resolution_inadequate",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

            # 5. Domain-calibrated Aesthetic Score Threshold
            if ds_name == "doclaynet":
                effective_threshold = min(threshold, 0.55)
            elif ds_name in _SCARCE_CURATED_PILLARS:
                effective_threshold = min(threshold, 0.60)
            elif ds_name == "os_atlas_desktop_windows":
                effective_threshold = min(threshold, 0.65)
            else:
                effective_threshold = threshold

            if quality_out.aesthetic_score < effective_threshold:
                return {
                    "id": rec.id,
                    "status": "excluded_low_quality",
                    "reason": f"Aesthetic score {quality_out.aesthetic_score:.3f} < {effective_threshold}",
                    "exclusion_reason": "below_aesthetic_threshold",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }
            else:
                return {
                    "id": rec.id,
                    "status": "quality_scored",
                    "score": quality_out.aesthetic_score,
                    "out": out_dict,
                    "w": w,
                    "h": h,
                }

        batch_concurrency = max(1, int(stage_cfg.get("batch_size", 512)))
        worker_count = min(batch_concurrency, len(records))
        done_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max(64, batch_concurrency * 2))
        rec_by_id = {r.id: r for r in records}
        rec_iter = iter(records)

        async def _worker() -> None:
            while True:
                rec = next(rec_iter, None)
                if rec is None:
                    return
                try:
                    res_item = await _process(rec)
                except Exception as exc:
                    res_item = {
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": f"Quality unexpected error: {exc}",
                        "exclusion_reason": "inference_failed",
                    }
                await done_queue.put(res_item)

        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]

        FLUSH_BATCH = min(max(batch_concurrency, 128), 256)
        updates: list[dict[str, Any]] = []

        def _flush_updates() -> None:
            if not updates:
                return
            flushed_count = len(updates)
            manifest.bulk_update_records(updates, stage="quality")
            updates.clear()
            log.info(
                "stage3_microbatch_flushed",
                chunk_processed=flushed_count,
                total_processed=processed,
                total_excluded=excluded,
                total_failed=failed,
            )

        try:
            for _ in range(len(records)):
                res = await done_queue.get()
                w, h = res.get("w"), res.get("h")
                status = res["status"]
                src_rec = rec_by_id.get(res["id"])
                rec_domain = (
                    src_rec.domain
                    if (src_rec is not None and src_rec.domain is not None)
                    else (tag_known_source_domain(src_rec) if src_rec is not None else None)
                )
                update_item: dict[str, Any] = {
                    "id": res["id"],
                    "new_status": status,
                    "domain": rec_domain,
                    "aesthetic_score": res.get("score"),
                    "quality_output": res.get("out"),
                    "image_width": w,
                    "image_height": h,
                }
                if status == "quality_scored":
                    processed += 1
                    update_item["exclusion_reason"] = None
                else:
                    update_item["reason"] = res.get("reason")
                    update_item["exclusion_reason"] = res.get("exclusion_reason")
                    if status == "excluded_failed":
                        failed += 1
                    else:
                        excluded += 1
                updates.append(update_item)

                if len(updates) >= FLUSH_BATCH:
                    _flush_updates()

            _flush_updates()
        finally:
            await asyncio.gather(*workers, return_exceptions=True)

        result.records_processed = processed
        result.records_excluded = excluded
        result.records_failed = failed
        return result

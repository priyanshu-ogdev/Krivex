"""OCR and text-PII redaction for preference-pair images."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from data_forge.config import PipelineConfig
from data_forge.inference.client import ImagePayloadCache
from data_forge.inference.ocr import OCREngine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.stages.s05_5_pii_text_redact import (
    _DEFAULT_TEXT_PII_PATTERNS,
    _contains_phone_number,
    _redact_phone_numbers,
)
from data_forge.utils.image_utils import to_normalized_rgb
from data_forge.utils.text_gate import TextPresenceGate

log = get_logger("stages.s01_7")


def _redact_image(path: Path, regions: list[dict[str, Any]], patterns: dict[str, re.Pattern]) -> tuple[bool, list[str]]:
    matched: list[str] = []
    boxes: list[list[float]] = []
    for region in regions:
        text = region.get("text", "")
        if not isinstance(text, str):
            continue
        region_hits: list[str] = []
        for name, pattern in patterns.items():
            has_match = _contains_phone_number(text) if name == "phone" else bool(pattern.search(text))
            if has_match:
                region_hits.append(name)
        if not region_hits:
            continue
        matched.extend(region_hits)
        bbox = region.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return False, matched
        try:
            coordinates = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return False, matched
        if not all(math.isfinite(value) for value in coordinates):
            return False, matched
        boxes.append(coordinates)

    if not boxes:
        return True, matched

    with Image.open(path) as source:
        image_format = source.format
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image_format not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
        return False, matched

    width, height = image.size
    draw = ImageDraw.Draw(image)
    for x1, y1, x2, y2 in boxes:
        if all(0.0 <= coordinate <= 1.0 for coordinate in (x1, y1, x2, y2)):
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            return False, matched
        draw.rectangle((x1, y1, x2, y2), fill=(0, 0, 0))
        matched.append(
            f"text_pii_detected_at_{int(math.floor(x1))}_{int(math.floor(y1))}_"
            f"{int(math.ceil(x2))}_{int(math.ceil(y2))}"
        )

    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.redacting")
    try:
        image.save(temp_path, format=image_format, **({"quality": 95} if image_format == "JPEG" else {}))
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return True, matched


def _inspect_pair_image_bytes(
    raw: bytes,
    *,
    min_res: int,
    min_std: float,
    min_edge_sharpness: float,
    text_gate: TextPresenceGate | None = None,
    encode_payload: bool = False,
    max_ocr_dimension: int = 768,
) -> tuple[str | None, bool, tuple[str, str] | None]:
    """Validate DPO candidate image bytes and optionally run text-gate + zero-copy JPEG encoding."""
    rgb_im: Image.Image | None = None
    try:
        with Image.open(io.BytesIO(raw)) as raw_im:
            exif_orient = raw_im.getexif().get(274, 1)
            w, h = raw_im.size
            if exif_orient in (5, 6, 7, 8):
                w, h = h, w
            if min_res > 0 and min(w, h) < min_res:
                return f"below_min_resolution:{w}x{h}", True, None

            need_gate = text_gate is not None and text_gate.enabled
            if min_std <= 0.0 and min_edge_sharpness <= 0.0 and not need_gate and not encode_payload:
                raw_im.load()
                return None, True, None

            if need_gate or encode_payload:
                rgb_im = to_normalized_rgb(ImageOps.exif_transpose(raw_im))
                gray = rgb_im.convert("L") if (min_std > 0.0 or min_edge_sharpness > 0.0) else None
            else:
                gray = raw_im.convert("L")

            if gray is not None:
                try:
                    gw, gh = gray.size
                    if max(gw, gh) > 512:
                        scale = 512.0 / float(max(gw, gh))
                        resized = gray.resize((max(1, int(gw * scale)), max(1, int(gh * scale))), Image.Resampling.BILINEAR)
                        arr = np.asarray(resized, dtype=np.float32)
                        resized.close()
                    else:
                        arr = np.asarray(gray, dtype=np.float32)
                finally:
                    gray.close()
            else:
                arr = None
    except Exception:
        if rgb_im is not None:
            rgb_im.close()
        return "corrupt_image", True, None

    try:
        if arr is not None:
            if min_std > 0.0 and float(arr.std()) < min_std:
                return "blank_or_uniform_image", True, None

            if min_edge_sharpness > 0.0 and arr.shape[0] >= 4 and arr.shape[1] >= 4:
                lap = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4.0 * arr[1:-1, 1:-1]
                abs_lap = np.abs(lap).ravel()
                n_pix = abs_lap.size
                k_edge = max(0, n_pix - max(1, min(32, (n_pix // 1000) or 1)))
                edge_peak = float(np.partition(abs_lap, k_edge)[k_edge])
                if (edge_peak / 160.0) < min_edge_sharpness:
                    return "extreme_blur", True, None

        gate_has_text = True
        if text_gate is not None and text_gate.enabled and rgb_im is not None:
            gate_has_text = text_gate.has_text(np.asarray(rgb_im, dtype=np.uint8))

        payload: tuple[str, str] | None = None
        if gate_has_text and encode_payload and rgb_im is not None:
            payload = ImagePayloadCache.encode_pil_rgb(rgb_im, max_dimension=max_ocr_dimension)

        return None, gate_has_text, payload
    finally:
        if rgb_im is not None:
            rgb_im.close()


@register_stage("s01_7_preference_pair_pii")
class PreferencePairPIIStage(Stage):
    name = "s01_7_preference_pair_pii"
    requires: ClassVar[tuple[str, ...]] = ("s01_6_preference_pairs",)

    async def run(
        self,
        manifest: Manifest,
        config: PipelineConfig,
        record_ids: list[str],
        engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        self.require_vlm_engine(config, engine)
        if engine is None:
            raise RuntimeError("Preference-pair PII scrub requires the dedicated OCR engine")

        root = config.resolved_paths["preference_pairs"]
        stage_cfg = config.get_stage("s01_7_preference_pair_pii")
        token = config.get_stage("s05_5_pii_text_redact").get("redaction_token", "[REDACTED]")
        raw_patterns = dict(config.get_stage("s05_5_pii_text_redact").get("regex_patterns", {}) or {})
        if not raw_patterns:
            raise ValueError("Preference-pair PII scrub requires at least one configured detection pattern")
        for secret_name, secret_pat in _DEFAULT_TEXT_PII_PATTERNS.items():
            if secret_name in {
                "aws_access_key",
                "github_token",
                "api_bearer_key",
                "slack_token",
                "google_api_key",
                "jwt_token",
                "pem_private_key",
            }:
                raw_patterns.setdefault(secret_name, secret_pat.pattern)
        patterns: dict[str, re.Pattern] = {}
        for name, pattern in raw_patterns.items():
            try:
                patterns[name] = re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid configured PII pattern {name!r}: {error}") from error

        ocr = OCREngine(engine, config)
        ocr_params = inspect.signature(ocr.batch_extract_text).parameters
        supports_max_tokens = "max_tokens" in ocr_params
        supports_pii_mode = "pii_mode" in ocr_params
        supports_max_dimension = "max_dimension" in ocr_params
        supports_image_payloads = "image_payloads" in ocr_params

        batch_size = max(128, int(stage_cfg.get("batch_size", 512)))
        ocr_sub_batch = max(16, int(stage_cfg.get("ocr_sub_batch_size", batch_size)))
        max_ocr_tokens = int(stage_cfg.get("max_ocr_tokens", 1024))
        max_ocr_dimension = max(256, int(stage_cfg.get("max_ocr_dimension", 768)))
        lean_pii_prompt = bool(stage_cfg.get("lean_pii_prompt", True))

        text_gate = TextPresenceGate(
            mode=str(stage_cfg.get("text_presence_gate", "none")),
            det_box_thresh=float(stage_cfg.get("text_gate_det_box_thresh", 0.45)),
            det_thresh=float(stage_cfg.get("text_gate_det_thresh", 0.25)),
            det_limit_side_len=int(stage_cfg.get("text_gate_det_limit_side_len", 736)),
            min_rec_conf=float(stage_cfg.get("text_gate_min_rec_conf", 0.0)),
            min_alnum_chars=int(stage_cfg.get("text_gate_min_alnum_chars", 1)),
        )

        cache_path = root / ".ocr_sha_cache.jsonl"
        ocr_cache: dict[str, list[dict[str, Any]]] = {}
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if isinstance(entry.get("sha"), str) and isinstance(entry.get("text_regions"), list):
                        ocr_cache[entry["sha"]] = entry["text_regions"]
                except Exception:
                    continue

        import threading

        processed = failed = excluded = gate_skipped = ocr_requests = ocr_retried = 0
        min_image_resolution = max(0, int(stage_cfg.get("min_image_resolution", 0)))
        min_image_std = max(0.0, float(stage_cfg.get("min_image_std", 0.0)))
        min_edge_sharpness = max(0.0, float(stage_cfg.get("min_edge_sharpness", 0.0)))
        check_image_quality = (
            min_image_resolution > 0 or min_image_std > 0.0 or min_edge_sharpness > 0.0
        )
        state_lock = threading.Lock()
        img_quality_cache: dict[str, str | None] = {}

        def _safe_path(directory: Path, name: str) -> Path | None:
            if (
                not isinstance(name, str)
                or not name
                or name in {".", ".."}
                or Path(name).is_absolute()
                or Path(name).name != name
                or "\\" in name
            ):
                return None
            try:
                base = directory.resolve()
                path = (directory / name).resolve(strict=True)
            except OSError:
                return None
            return path if path.parent == base and path.is_file() else None

        def _sanitize(value: Any) -> Any:
            if isinstance(value, str):
                for name, pattern in patterns.items():
                    if name == "phone":
                        value = _redact_phone_numbers(value, token)
                    else:
                        value = pattern.sub(token, value)
                return value
            if isinstance(value, list):
                return [_sanitize(item) for item in value]
            if isinstance(value, dict):
                return {key: _sanitize(item) for key, item in value.items()}
            return value

        def _inspect_cached_or_live(
            raw: bytes,
            sha: str,
        ) -> tuple[str | None, bool, tuple[str, str] | None]:
            with state_lock:
                already_ocr_cached = sha in ocr_cache
                q_cached = img_quality_cache.get(sha, "__MISS__") if check_image_quality else None
            need_gate_or_encode = not already_ocr_cached
            if q_cached != "__MISS__" and q_cached is not None:
                return q_cached, True, None
            if q_cached == "__MISS__" or need_gate_or_encode:
                q_err, gate_has_text, payload = _inspect_pair_image_bytes(
                    raw,
                    min_res=min_image_resolution if q_cached == "__MISS__" else 0,
                    min_std=min_image_std if q_cached == "__MISS__" else 0.0,
                    min_edge_sharpness=min_edge_sharpness if q_cached == "__MISS__" else 0.0,
                    text_gate=text_gate if need_gate_or_encode else None,
                    encode_payload=need_gate_or_encode and supports_image_payloads,
                    max_ocr_dimension=max_ocr_dimension,
                )
                if check_image_quality and q_cached == "__MISS__":
                    with state_lock:
                        img_quality_cache[sha] = q_err
                return q_err, gate_has_text, payload
            return None, True, None

        def _prepare_pair_chunk(
            meta_path: Path,
        ) -> tuple[
            str,
            Path,
            dict[str, Any] | None,
            Path | None,
            Path | None,
            str | None,
            str | None,
            str | None,
            bool,
            bool,
            tuple[str, str] | None,
            tuple[str, str] | None,
        ]:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("text_pii_scrubbed") is True
                    or bool(meta.get("quality_rejected"))
                    or bool(meta.get("safety_rejected"))
                    or meta.get("dedup_status") != "unique"
                    or meta.get("safety_tier") != "safe"
                    or meta.get("pii_scrubbed") is not True
                    or not isinstance(meta.get("prompt"), str)
                    or not meta["prompt"].strip()
                ):
                    return "skip", meta_path, None, None, None, None, None, None, True, True, None, None
                pa = _safe_path(meta_path.parent, meta.get("image_a"))
                pb = _safe_path(meta_path.parent, meta.get("image_b"))
                if pa is None or pb is None:
                    return (
                        "err",
                        meta_path,
                        meta,
                        None,
                        None,
                        None,
                        None,
                        "Preference pair image path is missing or unsafe",
                        True,
                        True,
                        None,
                        None,
                    )
                raw_a = pa.read_bytes()
                ha = hashlib.sha256(raw_a).hexdigest()
                q_err_a, gate_a, payload_a = _inspect_cached_or_live(raw_a, ha)
                if q_err_a is not None:
                    return "reject", meta_path, meta, None, None, None, None, f"image_a:{q_err_a}", True, True, None, None

                if pa == pb:
                    hb, gate_b, payload_b = ha, gate_a, payload_a
                else:
                    raw_b = pb.read_bytes()
                    hb = hashlib.sha256(raw_b).hexdigest()
                    q_err_b, gate_b, payload_b = _inspect_cached_or_live(raw_b, hb)
                    if q_err_b is not None:
                        return "reject", meta_path, meta, None, None, None, None, f"image_b:{q_err_b}", True, True, None, None
                return "ok", meta_path, meta, pa, pb, ha, hb, None, gate_a, gate_b, payload_a, payload_b
            except Exception as err:
                return "err", meta_path, None, None, None, None, None, str(err), True, True, None, None

        def _write_meta_atomic(meta_path: Path, meta: dict[str, Any]) -> None:
            temp_meta = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                temp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                os.replace(temp_meta, meta_path)
            finally:
                if temp_meta.exists():
                    temp_meta.unlink()

        def _finalize_pair(
            meta_path: Path,
            meta: dict[str, Any],
            pa: Path,
            pb: Path,
            regions_a: list[dict[str, Any]],
            regions_b: list[dict[str, Any]],
        ) -> tuple[bool, str | None]:
            try:
                detections: list[str] = []
                preserved_pii = [str(x) for x in (meta.get("pii_detections") or []) if str(x)]
                found_a: list[str] = []
                found_b: list[str] = []
                if pa == pb:
                    success, found = _redact_image(pa, regions_a, patterns)
                    if not success:
                        raise RuntimeError("PII was detected without a valid redaction region")
                    found_a = found
                    found_b = list(found)
                    detections.extend(found)
                else:
                    for side_label, image_path, regs in (("a", pa, regions_a), ("b", pb, regions_b)):
                        success, found = _redact_image(image_path, regs, patterns)
                        if not success:
                            raise RuntimeError("PII was detected without a valid redaction region")
                        if side_label == "a":
                            found_a = found
                        else:
                            found_b = found
                        detections.extend(found)
                sanitized = _sanitize(meta)
                if found_a:
                    sanitized["text_pii_detections_a"] = sorted(set(found_a))
                if found_b:
                    sanitized["text_pii_detections_b"] = sorted(set(found_b))
                sanitized["pii_detections"] = sorted(set(preserved_pii + detections))
                sanitized["text_pii_scrubbed"] = True
                _write_meta_atomic(meta_path, sanitized)
                return True, None
            except Exception as error:
                log.error("preference_pair_pii_failed", metadata=str(meta_path), error=str(error))
                try:
                    failed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    failed_meta["text_pii_scrubbed"] = False
                    _write_meta_atomic(meta_path, failed_meta)
                except Exception as write_error:
                    log.error("preference_pair_pii_status_write_failed", metadata=str(meta_path), error=str(write_error))
                return False, str(error)

        async def _call_batch_ocr(
            paths: list[Path],
            payloads: list[tuple[str, str] | None],
            *,
            use_pii_mode: bool,
            tokens_cap: int,
        ) -> list[Any]:
            kwargs: dict[str, Any] = {}
            if supports_max_tokens:
                kwargs["max_tokens"] = tokens_cap
            if supports_pii_mode:
                kwargs["pii_mode"] = use_pii_mode
            if supports_max_dimension:
                kwargs["max_dimension"] = max_ocr_dimension
            if supports_image_payloads:
                kwargs["image_payloads"] = payloads
            return await ocr.batch_extract_text(paths, **kwargs)

        import concurrent.futures

        disabled_sources = {
            name for name, spec in getattr(config, "datasets", {}).items()
            if getattr(spec, "enabled", True) is False
        }
        meta_paths: list[Path] = []
        if root.is_dir():
            for src_entry in sorted(os.scandir(root), key=lambda e: e.name):
                if not src_entry.is_dir() or src_entry.name in disabled_sources:
                    continue
                for file_entry in sorted(os.scandir(src_entry.path), key=lambda e: e.name):
                    if file_entry.is_file() and file_entry.name.endswith(".json"):
                        meta_paths.append(Path(file_entry.path))
        max_workers = min(24, max(4, os.cpu_count() or 4))
        loop = asyncio.get_running_loop()

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            pending_prep = None
            pending_fin: Any = None
            for start in range(0, len(meta_paths), batch_size):
                chunk = meta_paths[start : start + batch_size]
                if pending_prep is None:
                    prep = await loop.run_in_executor(None, lambda c: list(executor.map(_prepare_pair_chunk, c)), chunk)
                else:
                    prep = await pending_prep

                # Drain prior chunk's atomic image replacements before starting next_chunk reads
                if pending_fin is not None:
                    for was_processed, _err in await pending_fin:
                        if was_processed:
                            processed += 1
                        else:
                            failed += 1
                    pending_fin = None

                next_chunk = meta_paths[start + batch_size : start + 2 * batch_size]
                pending_prep = (
                    loop.run_in_executor(None, lambda c: list(executor.map(_prepare_pair_chunk, c)), next_chunk)
                    if next_chunk
                    else None
                )

                unique_ocr_needed: dict[str, tuple[Path, tuple[str, str] | None]] = {}
                ready_pairs: list[tuple[Path, dict[str, Any], Path, Path, str, str]] = []
                new_lines: list[str] = []
                for status, m_path, meta, pa, pb, ha, hb, err, gate_a, gate_b, payload_a, payload_b in prep:
                    if status == "skip":
                        continue
                    if status == "reject":
                        excluded += 1
                        if meta is not None:
                            try:
                                meta["quality_rejected"] = True
                                meta["quality_rejection_reason"] = err
                                meta["text_pii_scrubbed"] = False
                                await loop.run_in_executor(executor, _write_meta_atomic, m_path, meta)
                            except Exception:
                                pass
                        continue
                    if status == "err":
                        failed += 1
                        log.error("preference_pair_pii_failed", metadata=str(m_path), error=err)
                        if meta is not None:
                            try:
                                meta["text_pii_scrubbed"] = False
                                await loop.run_in_executor(executor, _write_meta_atomic, m_path, meta)
                            except Exception:
                                pass
                        continue
                    for img_hash, img_path, gate_hit, payload in (
                        (ha, pa, gate_a, payload_a),
                        (hb, pb, gate_b, payload_b),
                    ):
                        assert img_hash is not None and img_path is not None
                        with state_lock:
                            cached_hit = img_hash in ocr_cache
                        if cached_hit or img_hash in unique_ocr_needed:
                            continue
                        if not gate_hit:
                            gate_skipped += 1
                            with state_lock:
                                ocr_cache[img_hash] = []
                            new_lines.append(json.dumps({"sha": img_hash, "text_regions": [], "gate": "clean"}, ensure_ascii=False))
                        else:
                            unique_ocr_needed[img_hash] = (img_path, payload)
                    ready_pairs.append((m_path, meta, pa, pb, ha, hb))

                if unique_ocr_needed:
                    ocr_items = list(unique_ocr_needed.items())
                    outs: list[Any] = []
                    for sb_start in range(0, len(ocr_items), ocr_sub_batch):
                        sub_items = ocr_items[sb_start : sb_start + ocr_sub_batch]
                        sub_paths = [p for _, (p, _) in sub_items]
                        sub_payloads = [pl for _, (_, pl) in sub_items]
                        ocr_requests += len(sub_paths)
                        try:
                            sub_outs = await _call_batch_ocr(
                                sub_paths,
                                sub_payloads,
                                use_pii_mode=lean_pii_prompt,
                                tokens_cap=max_ocr_tokens,
                            )
                        except Exception:
                            sub_outs = [None] * len(sub_items)
                        outs.extend(sub_outs)

                    if supports_pii_mode and lean_pii_prompt:
                        retry_indices = [idx for idx, out in enumerate(outs) if out is None]
                        if retry_indices:
                            retry_paths = [ocr_items[idx][1][0] for idx in retry_indices]
                            retry_payloads = [ocr_items[idx][1][1] for idx in retry_indices]
                            ocr_retried += len(retry_indices)
                            try:
                                retry_outs = await _call_batch_ocr(
                                    retry_paths,
                                    retry_payloads,
                                    use_pii_mode=False,
                                    tokens_cap=max(max_ocr_tokens, 512),
                                )
                            except Exception:
                                retry_outs = [None] * len(retry_indices)
                            for idx, r_out in zip(retry_indices, retry_outs, strict=True):
                                if r_out is not None:
                                    outs[idx] = r_out

                    for (sha, _), out in zip(ocr_items, outs, strict=True):
                        if out is not None:
                            regs = out.model_dump().get("text_regions", [])
                            with state_lock:
                                ocr_cache[sha] = regs
                            new_lines.append(json.dumps({"sha": sha, "text_regions": regs}, ensure_ascii=False))

                if new_lines:
                    def _append_cache(lines=new_lines):
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with cache_path.open("a", encoding="utf-8") as cf:
                            cf.write("\n".join(lines) + "\n")
                    await loop.run_in_executor(executor, _append_cache)

                to_finalize = []
                for m_path, meta, pa, pb, ha, hb in ready_pairs:
                    res_a = ocr_cache.get(ha)
                    res_b = ocr_cache.get(hb)
                    if res_a is None or res_b is None:
                        failed += 1
                        log.error("preference_pair_pii_failed", metadata=str(m_path), error="OCR returned no structured result")
                        meta["text_pii_scrubbed"] = False
                        await loop.run_in_executor(executor, _write_meta_atomic, m_path, meta)
                        continue
                    to_finalize.append((m_path, meta, pa, pb, res_a, res_b))

                if to_finalize:
                    pending_fin = loop.run_in_executor(
                        None,
                        lambda items: list(executor.map(lambda it: _finalize_pair(*it), items)),
                        to_finalize,
                    )

            if pending_fin is not None:
                for was_processed, _err in await pending_fin:
                    if was_processed:
                        processed += 1
                    else:
                        failed += 1

        result.records_processed = processed
        result.records_excluded = excluded
        result.records_failed = failed
        result.metadata = {
            "text_pii_scrubbed": processed,
            "quality_rejected": excluded,
            "failed": failed,
            "gate_skipped": gate_skipped,
            "ocr_requests": ocr_requests,
            "ocr_retried": ocr_retried,
        }
        return result

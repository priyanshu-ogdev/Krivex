"""OCR and text-PII redaction for preference-pair images."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import uuid
from typing import Any, ClassVar

from PIL import Image, ImageDraw, ImageOps

from data_forge.config import PipelineConfig
from data_forge.inference.ocr import OCREngine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.stages.s05_5_pii_text_redact import _contains_phone_number, _redact_phone_numbers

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

    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.redacting")
    try:
        image.save(temp_path, format=image_format, **({"quality": 95} if image_format == "JPEG" else {}))
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return True, matched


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
        for secret_name, secret_regex in (
            ("aws_access_key", r"\bAKIA[0-9A-Z]{16}\b"),
            ("github_token", r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
            ("api_bearer_key", r"\bsk-[A-Za-z0-9]{20,}\b"),
        ):
            raw_patterns.setdefault(secret_name, secret_regex)
        patterns: dict[str, re.Pattern] = {}
        for name, pattern in raw_patterns.items():
            try:
                patterns[name] = re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid configured PII pattern {name!r}: {error}") from error

        ocr = OCREngine(engine, config)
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
        processed = failed = 0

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

        def _prepare_pair_chunk(meta_path: Path) -> tuple[str, Path, dict[str, Any] | None, Path | None, Path | None, str | None, str | None, str | None]:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("text_pii_scrubbed") is True
                    or bool(meta.get("safety_rejected"))
                    or meta.get("dedup_status") != "unique"
                    or meta.get("safety_tier") != "safe"
                    or meta.get("pii_scrubbed") is not True
                    or not isinstance(meta.get("prompt"), str)
                    or not meta["prompt"].strip()
                ):
                    return "skip", meta_path, None, None, None, None, None, None
                pa = _safe_path(meta_path.parent, meta.get("image_a"))
                pb = _safe_path(meta_path.parent, meta.get("image_b"))
                if pa is None or pb is None:
                    return "err", meta_path, meta, None, None, None, None, "Preference pair image path is missing or unsafe"
                ha = hashlib.sha256(pa.read_bytes()).hexdigest()
                hb = ha if pa == pb else hashlib.sha256(pb.read_bytes()).hexdigest()
                return "ok", meta_path, meta, pa, pb, ha, hb, None
            except Exception as err:
                return "err", meta_path, None, None, None, None, None, str(err)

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
                for image_path, regs in ((pa, regions_a), (pb, regions_b)):
                    success, found = _redact_image(image_path, regs, patterns)
                    if not success:
                        raise RuntimeError("PII was detected without a valid redaction region")
                    detections.extend(found)
                sanitized = _sanitize(meta)
                sanitized["pii_detections"] = sorted(set(detections))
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

        import concurrent.futures

        batch_size = max(128, int(stage_cfg.get("batch_size", 512)))
        ocr_sub_batch = max(16, int(stage_cfg.get("ocr_sub_batch_size", 64)))
        ocr_concurrency = max(4, int(stage_cfg.get("ocr_concurrency", 8)))
        max_ocr_tokens = int(stage_cfg.get("max_ocr_tokens", 1024))
        supports_max_tokens = "max_tokens" in inspect.signature(ocr.batch_extract_text).parameters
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
            for start in range(0, len(meta_paths), batch_size):
                chunk = meta_paths[start : start + batch_size]
                if pending_prep is None:
                    prep = await loop.run_in_executor(None, lambda c: list(executor.map(_prepare_pair_chunk, c)), chunk)
                else:
                    prep = await pending_prep

                next_chunk = meta_paths[start + batch_size : start + 2 * batch_size]
                pending_prep = (
                    loop.run_in_executor(None, lambda c: list(executor.map(_prepare_pair_chunk, c)), next_chunk)
                    if next_chunk
                    else None
                )

                unique_ocr_needed: dict[str, Path] = {}
                ready_pairs: list[tuple[Path, dict[str, Any], Path, Path, str, str]] = []
                for status, m_path, meta, pa, pb, ha, hb, err in prep:
                    if status == "skip":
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
                    if ha not in ocr_cache and ha not in unique_ocr_needed:
                        unique_ocr_needed[ha] = pa
                    if hb not in ocr_cache and hb not in unique_ocr_needed:
                        unique_ocr_needed[hb] = pb
                    ready_pairs.append((m_path, meta, pa, pb, ha, hb))

                if unique_ocr_needed:
                    ocr_items = list(unique_ocr_needed.items())
                    sem = asyncio.Semaphore(ocr_concurrency)

                    async def _run_ocr_sub(sub: list[tuple[str, Path]]) -> None:
                        async with sem:
                            paths = [p for _, p in sub]
                            try:
                                outs = (
                                    await ocr.batch_extract_text(paths, max_tokens=max_ocr_tokens)
                                    if supports_max_tokens
                                    else await ocr.batch_extract_text(paths)
                                )
                            except Exception:
                                outs = [None] * len(sub)
                            new_lines: list[str] = []
                            for (sha, _), out in zip(sub, outs):
                                if out is not None:
                                    regs = out.model_dump().get("text_regions", [])
                                    ocr_cache[sha] = regs
                                    new_lines.append(json.dumps({"sha": sha, "text_regions": regs}, ensure_ascii=False))
                            if new_lines:
                                def _append_cache(lines=new_lines):
                                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                                    with cache_path.open("a", encoding="utf-8") as cf:
                                        cf.write("\n".join(lines) + "\n")
                                await loop.run_in_executor(executor, _append_cache)

                    await asyncio.gather(*(
                        _run_ocr_sub(ocr_items[i : i + ocr_sub_batch])
                        for i in range(0, len(ocr_items), ocr_sub_batch)
                    ))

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
                    to_finalize.append((
                        m_path, meta, pa, pb,
                        res_a,
                        res_b,
                    ))

                if to_finalize:
                    fin_results = await loop.run_in_executor(
                        None,
                        lambda items: list(executor.map(lambda it: _finalize_pair(*it), items)),
                        to_finalize,
                    )
                    for was_processed, _err in fin_results:
                        if was_processed:
                            processed += 1
                        else:
                            failed += 1

        result.records_processed = processed
        result.records_failed = failed
        result.metadata = {"text_pii_scrubbed": processed, "failed": failed}
        return result

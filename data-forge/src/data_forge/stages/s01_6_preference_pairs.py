"""Stage 1.6: Preference-Pair Post-Processing (replaces the old synthetic
planner-conversation-synthesis stage).

Runs once, globally, after every preference-pair dataset (Pick-a-Pic v2,
HPDv2, DesignSense-10k, DesignPref — download_mode `"preference_pair"` or
HPDv2's dedicated `"hpdv2_ranked_list"`, see
fetcher.py::_fetch_huggingface_preference_pairs and
::_fetch_hpdv2_ranked_pairs) has written its raw (prompt, image_a,
image_b, preferred) triples into preference_pairs/{key}/.

Why this exists as its own stage rather than folding dedup/PII/safety into
the fetcher: the fetcher already does a *cheap* within-source exact-hash
guard inline (see `_fetch_huggingface_preference_pairs`'s `seen_hashes`
set), but three real gaps remain that need the same care the main image
pipeline gives every other record:

  1. Cross-source duplicates. Pick-a-Pic and HPDv2 both draw candidate
     images from overlapping public T2I-model output pools; the same
     generated image can legitimately appear in both datasets' pair
     sets. Left alone, that image's "quality" would be represented
     twice in the DPO training pool with no signal that it happened.
  2. PII. These are model-generated images, but T2I models can and do
     render photorealistic faces. The PRD's "never let un-blurred faces
     reach training encodings" rule (see s03_5_pii_scrub.py) is not
     specific to real photographs — it applies here too, via the same
     shared face-blur helper (utils/pii_faces.py) the main image
     pipeline uses, not a separate, drift-prone reimplementation.
  3. Content safety. BUG FIX (previously missing entirely): an earlier
     revision of this stage ran with no engine and never classified
     preference-pair images for NSFW/harmful content at all — a real
     gap, since these are T2I-model outputs, not manifest-vetted
     content, and nothing else in this pipeline screens them before
     they'd reach s08_5_dpo_encoding. Now uses the same Tier-1
     `classify_safety` path s04_safety.py uses for the main manifest.
     Any pair with either image at safety tier "unsafe" is dropped
     entirely (never marked `dedup_status: "unique"`, so
     s08_5_dpo_encoding's "only encode unique pairs" guard skips it too
     — no separate exclusion list to keep in sync). "borderline" pairs
     are kept but flagged (`safety_tier` in the metadata) rather than
     routed through a full Tier-2 escalation pass — this stage
     deliberately doesn't duplicate s04_5_escalation.py's machinery for
     what is, in practice, a much smaller and already largely-curated
     preference-pair volume; audit borderline pairs before a production
     DPO run rather than assuming this stage cleared them.

No AI-judge *labeling* happens here — these are real, already-published
human comparisons (see the removed s10_5_critic_preference.py and the
PRD's no-RLHF-loop revision). Content-safety classification is a
different, non-optional check that applies regardless of who labeled the
preference, not a step toward generating synthetic preference data.

If TASTE/PartiPrompts-style eval-only sources ever accidentally show up in
preference_pairs/ (they shouldn't — see fetcher.py::_fetch_eval_reference,
which never writes here), this stage's `eval_only` guard drops them
rather than silently processing eval data as if it were training data.
"""

import asyncio
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import threading
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, UnidentifiedImageError

from data_forge.config import DatasetSpec, PipelineConfig
from data_forge.inference.client import get_global_image_cache
from data_forge.inference.tier1 import Tier1Engine
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.pii_faces import blur_faces, load_face_detector

log = get_logger("stages.s01_6")


def _write_json_file(path: Path, data: dict[str, Any]) -> None:
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp_path.replace(path)


@register_stage("s01_6_preference_pairs")
class PreferencePairsStage(Stage):
    name = "s01_6_preference_pairs"
    requires: ClassVar[tuple[str, ...]] = ("s01_fetch",)

    async def run(
        self,
        manifest: Manifest,
        config: PipelineConfig,
        record_ids: list[str],
        engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s01_6_preference_pairs")
        face_conf = stage_cfg.get("face_detection_confidence", 0.5)
        blur_kernel = stage_cfg.get("blur_kernel_size", 99)
        safety_conf_threshold = stage_cfg.get("safety_confidence_threshold", 0.8)

        pref_root = config.resolved_paths["preference_pairs"]
        if not pref_root.exists():
            log.info("preference_pairs_root_missing", path=str(pref_root))
            return result

        preference_sources = {
            key: spec for key, spec in config.datasets.items()
            # BUG FIX: previously only matched "preference_pair" — see
            # DatasetSpec.PREFERENCE_PAIR_DOWNLOAD_MODES in config.py for
            # why this is now the single, centralized set (avoids this
            # filter and the storage-projection methods in config.py
            # silently drifting apart again the next time a new
            # dedicated adapter mode is added).
            if spec.enabled
            and spec.fetch_config.get("download_mode") in DatasetSpec.PREFERENCE_PAIR_DOWNLOAD_MODES
        }
        if not preference_sources:
            log.info("no_preference_pair_sources_configured")
            return result

        self.require_vlm_engine(config, engine)
        if engine is None:
            raise RuntimeError(
                "s01_6_preference_pairs requires an active Tier-1 engine for NSFW/safety classification"
            )
        tier1 = Tier1Engine(engine, config)

        face_detector = load_face_detector(min_confidence=face_conf)
        if face_detector is not None:
            log.info("mediapipe_loaded_for_preference_pairs")
        else:
            log.warning(
                "mediapipe_not_available",
                note="Preference-pair images will not be face-blurred this run.",
            )

        seen_pair_hashes: set[str] = set()
        safety_cache: dict[str, Any] = {}
        safety_cache_path = pref_root / ".safety_sha_cache.jsonl"
        safety_prompt_sigs: dict[str, str] = {}
        for _pk in ("safety_classification", "safety_classification_general"):
            try:
                _ptxt = config.get_prompt(_pk)
            except Exception:
                _ptxt = _pk
            safety_prompt_sigs[_pk] = f"{_pk}:{hashlib.sha256(_ptxt.encode('utf-8')).hexdigest()[:12]}"

        if safety_cache_path.is_file():
            from data_forge.inference.structured_output import SafetyOutput

            for line in safety_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    rec_c = json.loads(line)
                    ckey = rec_c.get("key")
                    if isinstance(ckey, str) and isinstance(rec_c.get("val"), dict):
                        safety_cache[ckey] = SafetyOutput.model_validate(rec_c["val"])
                except Exception:
                    continue
        kept = 0
        dropped_duplicate = 0
        dropped_corrupt = 0
        dropped_unsafe = 0
        flagged_borderline = 0
        total_faces_blurred = 0

        max_workers = min(24, max(4, multiprocessing.cpu_count()))
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        thread_local = threading.local()
        worker_detectors: list[Any] = []
        detector_lock = threading.Lock()

        has_detector = face_detector is not None
        hash_lock = threading.Lock()

        def _get_detector():
            if not has_detector:
                return None
            if not hasattr(thread_local, "detector"):
                thread_local.detector = load_face_detector(min_confidence=face_conf)
                if thread_local.detector is not None:
                    with detector_lock:
                        worker_detectors.append(thread_local.detector)
            return thread_local.detector

        def _cpu_tasks(meta_path: Path) -> tuple[Any, ...]:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                # Resumable fast path for pairs already vetted by live VLM + face blur
                if meta.get("safety_vlm_checked") is True:
                    existing_dedup = meta.get("dedup_status")
                    existing_rej = meta.get("safety_rejected")
                    if existing_dedup == "unique" and (not has_detector or meta.get("pii_scrubbed") is True):
                        p_hash = meta.get("pair_hash")
                        if isinstance(p_hash, str) and p_hash:
                            with hash_lock:
                                if p_hash in seen_pair_hashes:
                                    return p_hash, "already_duplicate", meta_path, meta, False, 0, None, None, None, None
                                seen_pair_hashes.add(p_hash)
                        return p_hash, "already_kept", meta_path, meta, False, 0, None, None, None, None
                    if existing_rej in ("unsafe", "eval_overlap"):
                        return None, "already_unsafe", meta_path, meta, False, 0, None, None, None, None
                    if existing_rej in ("self_duplicate", "cross_duplicate", "semantic_duplicate", "degenerate_near_identical"):
                        return None, "already_duplicate", meta_path, meta, False, 0, None, None, None, None

                image_names = (meta.get("image_a"), meta.get("image_b"))
                if any(
                    not isinstance(name, str)
                    or not name
                    or name in {".", ".."}
                    or Path(name).is_absolute()
                    or Path(name).name != name
                    or "\\" in name
                    for name in image_names
                ):
                    return None, "corrupt", meta_path, "Unsafe preference-pair image path", None, None, None, None, None, None
                pair_dir = meta_path.parent.resolve()
                image_paths = [(meta_path.parent / name).resolve(strict=True) for name in image_names]
                if any(path.parent != pair_dir or not path.is_file() for path in image_paths):
                    return None, "corrupt", meta_path, "Preference-pair image escaped its source directory", None, None, None, None, None, None
                img_a_path, img_b_path = image_paths

                try:
                    with Image.open(img_a_path) as source_a:
                        format_a = source_a.format
                        img_a = source_a.convert("RGB")
                    with Image.open(img_b_path) as source_b:
                        format_b = source_b.format
                        img_b = source_b.convert("RGB")
                except (UnidentifiedImageError, FileNotFoundError, OSError):
                    return None, "corrupt", meta_path, None, None, None, None, None, None, None

                hash_a = hashlib.sha256(img_a.tobytes()).hexdigest()
                hash_b = hashlib.sha256(img_b.tobytes()).hexdigest()

                if hash_a == hash_b:
                    return None, "self_duplicate", meta_path, meta, None, None, None, None, None, None

                pair_hash = f"{min(hash_a, hash_b)}_{max(hash_a, hash_b)}"

                with hash_lock:
                    if pair_hash in seen_pair_hashes:
                        return pair_hash, "cross_duplicate", meta_path, meta, False, 0, None, None, None, None
                    seen_pair_hashes.add(pair_hash)

                # Skip re-running MediaPipe blur on already face-scrubbed images
                already_blurred = meta.get("pii_scrubbed") is True
                mod_a = mod_b = False
                faces_blurred = 0
                if not already_blurred:
                    detector = _get_detector()
                    if has_detector and detector is None:
                        return None, "corrupt", meta_path, "Face detector failed to initialize", None, None, None, None, None, None
                    img_a, mod_a, det_a = blur_faces(img_a, detector, blur_kernel)
                    img_b, mod_b, det_b = blur_faces(img_b, detector, blur_kernel)

                    if mod_a:
                        if format_a not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
                            return None, "corrupt", meta_path, f"Unsupported image format for redaction: {format_a}", None, None, None, None, None, None
                        temp_path = img_a_path.with_name(f".{img_a_path.name}.redacting")
                        img_a.save(
                            temp_path,
                            format=format_a,
                            **({"quality": 95} if format_a == "JPEG" else {}),
                        )
                        os.replace(temp_path, img_a_path)
                        hash_a = hashlib.sha256(img_a.tobytes()).hexdigest()
                    if mod_b:
                        if format_b not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
                            return None, "corrupt", meta_path, f"Unsupported image format for redaction: {format_b}", None, None, None, None, None, None
                        temp_path = img_b_path.with_name(f".{img_b_path.name}.redacting")
                        img_b.save(
                            temp_path,
                            format=format_b,
                            **({"quality": 95} if format_b == "JPEG" else {}),
                        )
                        os.replace(temp_path, img_b_path)
                        hash_b = hashlib.sha256(img_b.tobytes()).hexdigest()
                    det_a_list = [str(d) for d in (det_a or [])]
                    det_b_list = [str(d) for d in (det_b or [])]
                    faces_blurred = len(det_a_list) + len(det_b_list)
                    meta["face_detections_a"] = det_a_list
                    meta["face_detections_b"] = det_b_list
                    meta["faces_blurred_a"] = len(det_a_list)
                    meta["faces_blurred_b"] = len(det_b_list)
                    pref_side = meta.get("preferred")
                    chosen_dets = (
                        det_a_list
                        if pref_side == "a"
                        else (det_b_list if pref_side == "b" else det_a_list + det_b_list)
                    )
                    if chosen_dets:
                        existing_pii = [str(x) for x in (meta.get("pii_detections") or []) if str(x)]
                        meta["pii_detections"] = sorted(set(existing_pii + chosen_dets))

                # Pre-populate the shared in-memory JPEG cache from the already-decoded RGB PIL
                # buffers so Tier-1 safety and Stage 1.7 OCR avoid re-opening 9p files / sending huge PNGs.
                if hasattr(img_a, "size") and hasattr(img_b, "size"):
                    img_cache = get_global_image_cache()
                    for img_obj, img_path in ((img_a, img_a_path), (img_b, img_b_path)):
                        try:
                            mime, b64 = img_cache.encode_pil_rgb(img_obj, max_dimension=768)
                            img_cache.put_if_absent(
                                img_path,
                                max_dimension=768,
                                mime=mime,
                                b64_str=b64,
                            )
                        except Exception:
                            pass

                return pair_hash, "ok", meta_path, meta, (already_blurred or mod_a or mod_b), faces_blurred, img_a_path, img_b_path, hash_a, hash_b
            except Exception as e:
                return None, "error", meta_path, str(e), None, None, None, None, None, None

        async def _classify_unique_hashes(
            unique_items: list[tuple[str, Path]],
            prompt_key: str,
            safety_max_tokens: int,
        ) -> None:
            if not unique_items:
                return
            # Submit all unique images in the wave in a single batch so InferenceClient's
            # dynamic worker pool saturates all vLLM continuous-batching slots without wave barriers.
            paths = [p for _, p in unique_items]
            try:
                res_list = await tier1.batch_classify_safety(
                    paths,
                    prompt_key=prompt_key,
                    max_tokens=safety_max_tokens,
                )
            except TypeError:
                res_list = await tier1.batch_classify_safety(paths)
            except Exception:
                res_list = []

            psig = safety_prompt_sigs.get(prompt_key, prompt_key)
            if len(res_list) == len(unique_items):
                for (sha, _), res_val in zip(unique_items, res_list):
                    safety_cache[f"{psig}:{sha}"] = res_val
            else:
                for sha, p in unique_items:
                    try:
                        single = await tier1.batch_classify_safety([p])
                        safety_cache[f"{psig}:{sha}"] = single[0] if single else None
                    except Exception:
                        safety_cache[f"{psig}:{sha}"] = None

            to_persist = []
            for sha, _ in unique_items:
                ckey = f"{psig}:{sha}"
                val = safety_cache.get(ckey)
                if val is not None and hasattr(val, "model_dump"):
                    to_persist.append(json.dumps({"key": ckey, "val": val.model_dump()}, ensure_ascii=False))
            if to_persist:
                def _write_safety_cache(lines=to_persist):
                    safety_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with safety_cache_path.open("a", encoding="utf-8") as cf:
                        cf.write("\n".join(lines) + "\n")
                await asyncio.get_running_loop().run_in_executor(executor, _write_safety_cache)

        pending_write_future: Any = None

        async def _flush_prep_batch(
            prep_results: list[tuple[Any, ...]],
            prompt_key: str,
            safety_max_tokens: int,
        ) -> None:
            nonlocal kept, dropped_duplicate, dropped_corrupt, dropped_unsafe, flagged_borderline, total_faces_blurred, pending_write_future

            ready_pairs: list[tuple[Any, ...]] = []
            unique_needed: dict[str, Path] = {}
            json_writes: list[tuple[Path, dict[str, Any]]] = []

            for res in prep_results:
                pair_hash, status, m_path, m_data, _pii_mod, f_blurred, a_path, b_path, ha, hb = res
                if status == "already_kept":
                    kept += 1
                    if m_data.get("safety_tier") == "borderline":
                        flagged_borderline += 1
                    continue
                if status == "already_unsafe":
                    dropped_unsafe += 1
                    continue
                if status == "already_duplicate":
                    dropped_duplicate += 1
                    continue
                if status == "corrupt":
                    dropped_corrupt += 1
                    continue
                if status == "error":
                    log.error("preference_pair_processing_failed", pair=str(m_path), error=m_data)
                    dropped_corrupt += 1
                    continue
                if status in ("self_duplicate", "cross_duplicate"):
                    if status == "self_duplicate":
                        log.warning("preference_pair_degenerate_self_pair", pair=m_data.get("pair_id"))
                    m_data.pop("dedup_status", None)
                    m_data.pop("safety_tier", None)
                    m_data.pop("pair_hash", None)
                    m_data["safety_vlm_checked"] = True
                    m_data["safety_rejected"] = status
                    json_writes.append((m_path, m_data))
                    dropped_duplicate += 1
                    continue

                psig = safety_prompt_sigs.get(prompt_key, prompt_key)
                if f"{psig}:{ha}" not in safety_cache and ha not in unique_needed:
                    unique_needed[ha] = a_path
                if f"{psig}:{hb}" not in safety_cache and hb not in unique_needed:
                    unique_needed[hb] = b_path
                ready_pairs.append((pair_hash, m_path, m_data, f_blurred, a_path, b_path, ha, hb))

            if unique_needed:
                await _classify_unique_hashes(
                    list(unique_needed.items()),
                    prompt_key=prompt_key,
                    safety_max_tokens=safety_max_tokens,
                )

            # Handle legacy 2-item-per-pair AsyncMock fallback cleanly if needed
            for pair_hash, m_path, m_data, f_blurred, a_path, b_path, ha, hb in ready_pairs:
                safety_a = safety_cache.get(f"{psig}:{ha}")
                safety_b = safety_cache.get(f"{psig}:{hb}")
                if safety_a is None or safety_b is None:
                    try:
                        pair_res = await tier1.batch_classify_safety([a_path, b_path])
                        if pair_res and len(pair_res) >= 2:
                            safety_a = safety_a or pair_res[0]
                            safety_b = safety_b or pair_res[1]
                    except Exception:
                        pass

                if safety_a is None or safety_b is None:
                    log.warning("preference_pair_safety_inference_failed", pair=m_data.get("pair_id"))
                    dropped_corrupt += 1
                    continue

                if safety_a.tier == "unsafe" or safety_b.tier == "unsafe":
                    log.warning("preference_pair_dropped_unsafe", pair=m_data.get("pair_id"), tier_a=safety_a.tier, tier_b=safety_b.tier)
                    m_data.pop("dedup_status", None)
                    m_data.pop("safety_tier", None)
                    m_data.pop("pair_hash", None)
                    m_data["safety_vlm_checked"] = True
                    m_data["safety_rejected"] = "unsafe"
                    json_writes.append((m_path, m_data))
                    dropped_unsafe += 1
                    continue

                is_borderline = (
                    safety_a.tier == "borderline" or safety_b.tier == "borderline"
                    or safety_a.confidence < safety_conf_threshold
                    or safety_b.confidence < safety_conf_threshold
                )
                if is_borderline:
                    flagged_borderline += 1

                total_faces_blurred += f_blurred
                m_data.pop("safety_rejected", None)
                m_data["dedup_status"] = "unique"
                m_data["pii_scrubbed"] = has_detector or bool(m_data.get("pii_scrubbed"))
                m_data["safety_tier"] = "borderline" if is_borderline else "safe"
                m_data["safety_vlm_checked"] = True
                m_data["pair_hash"] = pair_hash
                json_writes.append((m_path, m_data))
                kept += 1

            if json_writes:
                loop = asyncio.get_running_loop()
                if pending_write_future is not None:
                    await pending_write_future
                pending_write_future = loop.run_in_executor(
                    executor,
                    lambda items: [_write_json_file(p, d) for p, d in items],
                    json_writes,
                )

        prep_chunk_size = max(128, min(512, int(stage_cfg.get("max_concurrent_pairs", 512))))
        try:
            loop = asyncio.get_running_loop()
            for source_key, spec in preference_sources.items():
                if spec.eval_only:
                    log.warning("eval_only_source_in_preference_pairs_skipped", dataset=source_key)
                    continue

                src_dir = pref_root / source_key
                if not src_dir.exists():
                    log.warning("preference_pair_source_dir_missing", dataset=source_key, path=str(src_dir))
                    continue

                is_general = spec.category == "dpo_preference_general"
                prompt_key = "safety_classification_general" if is_general else "safety_classification"
                safety_max_tokens = 48 if is_general else 96

                pair_meta_files = [
                    Path(e.path)
                    for e in sorted(os.scandir(src_dir), key=lambda entry: entry.name)
                    if e.is_file() and e.name.endswith(".json")
                ]
                log.info("preference_pairs_processing_source", dataset=source_key, pairs=len(pair_meta_files), prompt_key=prompt_key)

                # Double-buffer CPU MediaPipe/hash prep for chunk k+1 while chunk k runs VLM safety on GPU
                pending_prep_future = None
                for idx in range(0, len(pair_meta_files), prep_chunk_size):
                    chunk = pair_meta_files[idx : idx + prep_chunk_size]
                    if pending_prep_future is None:
                        cur_prep = await loop.run_in_executor(
                            None, lambda c: list(executor.map(_cpu_tasks, c)), chunk
                        )
                    else:
                        cur_prep = await pending_prep_future

                    next_chunk = pair_meta_files[idx + prep_chunk_size : idx + 2 * prep_chunk_size]
                    if next_chunk:
                        pending_prep_future = loop.run_in_executor(
                            None, lambda c: list(executor.map(_cpu_tasks, c)), next_chunk
                        )
                    else:
                        pending_prep_future = None

                    await _flush_prep_batch(cur_prep, prompt_key, safety_max_tokens)
                    if (idx // prep_chunk_size) % 4 == 0 or idx + len(chunk) >= len(pair_meta_files):
                        log.info(
                            "preference_pairs_progress",
                            dataset=source_key,
                            scanned=min(idx + len(chunk), len(pair_meta_files)),
                            total=len(pair_meta_files),
                            kept=kept,
                            dropped_unsafe=dropped_unsafe,
                            dropped_duplicate=dropped_duplicate,
                            unique_vlm_cached=len(safety_cache),
                        )

        finally:
            if pending_write_future is not None:
                await pending_write_future
            executor.shutdown(wait=True)
            for detector in worker_detectors:
                detector.close()
            if face_detector is not None:
                face_detector.close()

        result.records_processed = kept
        result.records_failed = dropped_corrupt
        result.records_excluded = dropped_duplicate + dropped_unsafe
        result.metadata = {
            "sources": list(preference_sources.keys()),
            "kept": kept,
            "dropped_duplicate": dropped_duplicate,
            "dropped_corrupt": dropped_corrupt,
            "dropped_unsafe": dropped_unsafe,
            "flagged_borderline": flagged_borderline,
            "faces_blurred": total_faces_blurred,
        }
        log.info(
            "preference_pairs_complete",
            kept=kept,
            dropped_duplicate=dropped_duplicate,
            dropped_corrupt=dropped_corrupt,
            dropped_unsafe=dropped_unsafe,
            flagged_borderline=flagged_borderline,
            faces_blurred=total_faces_blurred,
        )
        return result

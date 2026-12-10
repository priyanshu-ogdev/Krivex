"""Stage 2: Dedup — exact hash + FAISS semantic near-duplicate removal."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import hashlib as _hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from data_forge.config import PipelineConfig
from data_forge.data.dedup import DedupEngine, _letterbox_pil_square
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.hashing import perceptual_hash, sha256_file
from data_forge.utils.path_safety import resolve_data_path

log = get_logger("stages.s02")

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def _is_image_cell(val: Any) -> bytes | None:
    if isinstance(val, dict) and isinstance(val.get("bytes"), (bytes, bytearray)):
        return bytes(val["bytes"])
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    return None


def _eval_firewall_fingerprint(eval_root: Path, *, aspect_preserving: bool = True) -> tuple[str, list[Path], list[Path]]:
    img_files = sorted(
        p for p in eval_root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    pq_files = sorted(p for p in eval_root.rglob("*.parquet") if p.is_file())
    digest = hashlib.sha256()
    digest.update(f"ap={int(aspect_preserving)}\n".encode("utf-8"))
    for p in (*img_files, *pq_files):
        st = p.stat()
        digest.update(f"{p.relative_to(eval_root).as_posix()}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest(), img_files, pq_files


def _load_or_build_eval_firewall(
    eval_root: Path,
    manifests_dir: Path,
    clip_model: Any | None,
    clip_processor: Any | None,
    batch_size: int = 256,
    aspect_preserving: bool = True,
) -> tuple[set[str], Any | None]:
    """Build or reuse cached exact-SHA256 + CLIP FAISS firewall over heldout/external_eval."""
    if not eval_root.exists():
        return set(), None

    fp, img_files, pq_files = _eval_firewall_fingerprint(eval_root, aspect_preserving=aspect_preserving)
    if not img_files and not pq_files:
        return set(), None

    meta_path = manifests_dir / "eval_firewall.meta.json"
    hashes_path = manifests_dir / "eval_firewall.hashes.json"
    idx_path = manifests_dir / "eval_firewall.index.bin"

    need_clip = clip_model is not None and clip_processor is not None
    if meta_path.is_file() and hashes_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp and (not need_clip or idx_path.is_file()):
                eval_hashes = set(json.loads(hashes_path.read_text(encoding="utf-8")))
                eval_idx = None
                if need_clip and idx_path.is_file():
                    import faiss
                    eval_idx = faiss.read_index(str(idx_path))
                return eval_hashes, eval_idx
        except Exception:
            pass

    eval_hashes: set[str] = set()
    clip_vecs: list[np.ndarray] = []

    def _embed_pil_batch(pil_imgs: list[Any]) -> None:
        if not need_clip or not pil_imgs:
            return
        import torch

        raw_dev = getattr(clip_model, "device", None) or (
            next(clip_model.parameters()).device if hasattr(clip_model, "parameters") else "cpu"
        )
        target_dev = str(raw_dev)
        is_cuda = target_dev.startswith("cuda")
        dtype = getattr(clip_model, "dtype", torch.float16 if is_cuda else torch.float32)

        for i in range(0, len(pil_imgs), max(1, min(batch_size, 256))):
            chunk = pil_imgs[i : i + max(1, min(batch_size, 256))]
            inputs = clip_processor(images=chunk, return_tensors="pt", padding=True)
            inputs = {
                k: v.to(device=target_dev, dtype=dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                if is_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = clip_model.get_image_features(**inputs)
                else:
                    out = clip_model.get_image_features(**inputs)
                feats = out if isinstance(out, torch.Tensor) else getattr(out, "image_embeds", getattr(out, "pooler_output", out))
                feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                clip_vecs.append(feats.detach().cpu().numpy().astype(np.float32))
            for im in chunk:
                try:
                    im.close()
                except Exception:
                    pass

    # 1. Loose eval image files
    for p in img_files:
        try:
            eval_hashes.add(sha256_file(p))
        except Exception:
            continue
    if need_clip and img_files:
        loose_embs, _, _ = DedupEngine.generate_embeddings(
            image_paths=img_files,
            clip_model=clip_model,
            clip_processor=clip_processor,
            batch_size=min(batch_size, 256),
            aspect_preserving=aspect_preserving,
        )
        if len(loose_embs) > 0:
            clip_vecs.append(loose_embs)

    # 2. Parquet-embedded eval images (e.g., ScreenSpot, MagicBrush; skip mask columns)
    if pq_files:
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image, ImageOps

        ip_obj = getattr(clip_processor, "image_processor", clip_processor)
        crop_sz = getattr(ip_obj, "crop_size", None)
        ap_target = int(crop_sz["height"] if isinstance(crop_sz, dict) else getattr(crop_sz, "height", 0) or 0)
        mean_vals = getattr(ip_obj, "image_mean", (0.48145, 0.45782, 0.40821))
        ap_fill = tuple(int(round(float(m) * 255.0)) for m in mean_vals[:3]) if isinstance(mean_vals, (list, tuple)) and len(mean_vals) >= 3 else (123, 117, 104)

        def _decode_blob(raw_b: bytes) -> tuple[str, Any | None]:
            h = hashlib.sha256(raw_b).hexdigest()
            if not need_clip:
                return h, None
            try:
                with Image.open(io.BytesIO(raw_b)) as raw_im:
                    im = ImageOps.exif_transpose(raw_im).convert("RGB")
                    if aspect_preserving and ap_target > 0:
                        boxed = _letterbox_pil_square(im, ap_target, fill_rgb=ap_fill)
                        im.close()
                        return h, boxed
                    if im.width > 1024 or im.height > 1024:
                        im.thumbnail((768, 768), Image.Resampling.BILINEAR)
                    return h, im
            except Exception:
                return h, None

        max_workers = min(16, max(4, os.cpu_count() or 4))
        total_pq_imgs = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for pf in pq_files:
                try:
                    pfile = pq.ParquetFile(pf)
                    img_cols = [
                        field.name
                        for field in pfile.schema_arrow
                        if "mask" not in field.name.lower()
                        and (
                            pa.types.is_binary(field.type)
                            or pa.types.is_large_binary(field.type)
                            or pa.types.is_struct(field.type)
                        )
                    ]
                    if not img_cols:
                        continue
                    for rec_batch in pfile.iter_batches(batch_size=128, columns=img_cols):
                        col_dict = rec_batch.to_pydict()
                        blobs: list[bytes] = []
                        for col_name in img_cols:
                            for cell in col_dict.get(col_name, ()):
                                raw_b = _is_image_cell(cell)
                                if raw_b:
                                    blobs.append(raw_b)
                        del col_dict
                        if not blobs:
                            continue
                        pil_batch: list[Any] = []
                        for h, im in executor.map(_decode_blob, blobs):
                            eval_hashes.add(h)
                            if im is not None:
                                pil_batch.append(im)
                                total_pq_imgs += 1
                                if len(pil_batch) >= 256:
                                    _embed_pil_batch(pil_batch)
                                    pil_batch.clear()
                        if pil_batch:
                            _embed_pil_batch(pil_batch)
                            pil_batch.clear()
                        if total_pq_imgs and total_pq_imgs % 2048 < 256:
                            log.info("eval_firewall_parquet_progress", decoded=total_pq_imgs, parquet=pf.name)
                except Exception as e:
                    log.warning("eval_firewall_parquet_read_failed", file=str(pf), error=str(e))

    eval_idx = None
    manifests_dir.mkdir(parents=True, exist_ok=True)
    if need_clip and clip_vecs:
        import faiss
        mat = np.ascontiguousarray(np.concatenate(clip_vecs, axis=0), dtype=np.float32)
        faiss.normalize_L2(mat)
        eval_idx = faiss.IndexFlatIP(mat.shape[1])
        eval_idx.add(mat)
        tmp_idx = idx_path.with_suffix(".bin.tmp")
        faiss.write_index(eval_idx, str(tmp_idx))
        os.replace(tmp_idx, idx_path)

    tmp_h = hashes_path.with_suffix(".json.tmp")
    tmp_h.write_text(json.dumps(sorted(eval_hashes)), encoding="utf-8")
    os.replace(tmp_h, hashes_path)
    tmp_m = meta_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps({"fingerprint": fp, "hashes": len(eval_hashes)}), encoding="utf-8")
    os.replace(tmp_m, meta_path)
    return eval_hashes, eval_idx


def _cluster_dataset_groups(
    records: list[Any],
    embeddings: np.ndarray,
    threshold: float = 0.88,
) -> list[dict[str, Any]]:
    """Cluster same-dataset ungrouped records into visual family source_group_id values."""
    import faiss

    by_ds: dict[str, list[int]] = {}
    for pos, rec in enumerate(records):
        if not getattr(rec, "source_group_id", None):
            by_ds.setdefault(rec.source_dataset, []).append(pos)

    updates: list[dict[str, Any]] = []
    for ds_name, pos_list in by_ds.items():
        n = len(pos_list)
        if n == 0:
            continue
        if n == 1:
            rid = records[pos_list[0]].id
            gid = f"{ds_name}_sg_{rid[:12]}"
            updates.append({"id": rid, "source_group_id": gid, "group_id": gid})
            continue

        ds_embs = np.ascontiguousarray(embeddings[pos_list], dtype=np.float32)
        faiss.normalize_L2(ds_embs)
        idx = faiss.IndexFlatIP(ds_embs.shape[1])
        idx.add(ds_embs)
        k = min(32, n)
        sims, nbrs = idx.search(ds_embs, k)

        parent = list(range(n))

        def _find(x: int, parent: list[int] = parent) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for col in range(k):
                nb = int(nbrs[i, col])
                if nb >= 0 and nb != i and float(sims[i, col]) >= threshold:
                    ra, rb = _find(i), _find(nb)
                    if ra != rb:
                        parent[rb] = ra

        comps: dict[int, list[str]] = {}
        for i in range(n):
            comps.setdefault(_find(i), []).append(records[pos_list[i]].id)

        for members in comps.values():
            if len(members) > 1:
                # Anchor on min(members) so multi-member IDs remain deterministic and collision-free across chunks
                gid = f"{ds_name}_fam_{min(members)[:12]}"
            else:
                gid = f"{ds_name}_sg_{members[0][:12]}"
            for rid in members:
                updates.append({"id": rid, "source_group_id": gid, "group_id": gid})
    return updates


@register_stage("s02_dedup")
class DedupStage(Stage):
    name = "s02_dedup"
    requires: ClassVar[tuple[str, ...]] = ("s01_fetch",)

    async def run(
        self,
        manifest: Manifest,
        config: PipelineConfig,
        record_ids: list[str],
        engine: Any | None = None,
    ) -> StageResult:
        result = StageResult(stage_name=self.name)
        stage_cfg = config.get_stage("s02_dedup")

        records = manifest.get_records_by_ids(record_ids)
        records = [r for r in records if r.status == "fetched"]

        if not records:
            log.info("no_records_to_dedup")
            return result

        # Prefer geometry-valid, higher-resolution, larger records as canonical
        # exemplars so a low-res thumbnail or extreme crop never knocks out a crisp asset.
        q_cfg = config.get_stage("s03_quality")
        min_res_cfg = q_cfg.get("min_resolution", [400, 400])
        min_dim_req = min(min_res_cfg[0], min_res_cfg[1])
        max_ar_req = float(q_cfg.get("max_aspect_ratio", 2.5))

        def _canonical_sort_key(item: tuple[int, Any]) -> tuple[int, int, int, int]:
            idx, rec = item
            w, h = rec.image_width or 0, rec.image_height or 0
            has_dims = w > 0 and h > 0
            geom_ok = (not has_dims) or (
                min(w, h) >= min_dim_req and (max(w, h) / max(1, min(w, h))) <= max_ar_req
            )
            return (0 if geom_ok else 1, -min(w, h), -(rec.file_size_bytes or 0), idx)

        records = [rec for _, rec in sorted(enumerate(records), key=_canonical_sort_key)]

        manifests_dir = (
            config.resolved_paths.get("manifests")
            or config.paths.resolve(config.data_root).get("manifests")
            or (config.data_root / "manifests")
        )
        eval_root = (
            config.resolved_paths.get("heldout")
            or config.paths.resolve(config.data_root).get("heldout")
            or (config.data_root / "heldout")
        ) / "external_eval"
        semantic_enabled = stage_cfg.get("semantic_dedup", False)
        aspect_preserving = bool(stage_cfg.get("aspect_preserving", True))
        max_ar_diff = float(stage_cfg.get("max_aspect_ratio_diff", 1.35))
        loop = asyncio.get_running_loop()
        eval_hashes, eval_idx = await loop.run_in_executor(
            None,
            lambda: _load_or_build_eval_firewall(
                eval_root,
                manifests_dir,
                engine.clip_model if (semantic_enabled and engine is not None) else None,
                engine.clip_processor if (semantic_enabled and engine is not None) else None,
                batch_size=stage_cfg.get("embedding_batch_size", 256),
                aspect_preserving=aspect_preserving,
            ),
        )

        # ── Phase 1: High-Performance Exact Hash Dedup ──────────────────
        exact_dupes = 0
        exact_duplicate_updates: list[dict[str, Any]] = []

        if stage_cfg.get("exact_hash_dedup", True):
            # 1. Fill missing content_hash_sha256 (and perceptual_hash only when enabled)
            compute_phash = bool(stage_cfg.get("phash_dedup", False))
            hashes_to_query: list[str] = []
            computed_hashes: list[tuple[str, str, str | None]] = []
            
            def _compute_hash(rec):
                sha = rec.content_hash_sha256
                phash = rec.perceptual_hash
                err = None
                need_phash = compute_phash and not phash
                if (not sha or need_phash) and rec.image_path:
                    try:
                        img_path = resolve_data_path(config.data_root, rec.image_path)
                    except (OSError, ValueError) as e:
                        return rec, sha, phash, e
                    if img_path.is_file():
                        try:
                            if not sha:
                                sha = sha256_file(img_path)
                            if need_phash:
                                phash = perceptual_hash(img_path)
                        except Exception as e:
                            err = e
                return rec, sha, phash, err

            max_workers = min(64, max(4, (os.cpu_count() or 4) * 2))
            
            def _process_all_hashes(recs):
                res = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    for r in executor.map(_compute_hash, recs):
                        res.append(r)
                return res
            
            loop = asyncio.get_running_loop()
            hashed_results = await loop.run_in_executor(None, _process_all_hashes, records)
            
            for rec, computed_sha, computed_phash, err in hashed_results:
                if computed_sha:
                    rec.content_hash_sha256 = computed_sha
                    rec.perceptual_hash = computed_phash
                    computed_hashes.append((rec.id, computed_sha, computed_phash))
                elif err:
                    log.warning("hash_compute_failed", id=rec.id, error=str(err))
                
                if rec.content_hash_sha256:
                    hashes_to_query.append(rec.content_hash_sha256)

            if computed_hashes:
                manifest.bulk_update_hashes(computed_hashes)

            # 2. Batch query manifest for existing historical non-duplicate records
            existing_hash_map = manifest.check_hashes_exist(hashes_to_query)
            batch_id_set = {r.id for r in records}

            # 3. Detect collisions against external_eval, manifest, AND intra-batch
            seen_chunk_hashes: dict[str, str] = {}
            for rec in records:
                if not rec.content_hash_sha256:
                    continue

                h = rec.content_hash_sha256
                if h in eval_hashes:
                    exact_duplicate_updates.append({
                        "record_id": rec.id,
                        "duplicate_of": None,
                        "reason": "Exact SHA-256 overlap with heldout/external_eval",
                        "exclusion_reason": "external_eval_overlap",
                    })
                    exact_dupes += 1
                    continue

                canonical_id: str | None = None

                hist_id = existing_hash_map.get(h)
                if hist_id and hist_id not in batch_id_set and hist_id != rec.id:
                    canonical_id = hist_id
                elif h in seen_chunk_hashes and seen_chunk_hashes[h] != rec.id:
                    canonical_id = seen_chunk_hashes[h]
                else:
                    seen_chunk_hashes[h] = rec.id

                if canonical_id:
                    exact_duplicate_updates.append({
                        "record_id": rec.id,
                        "duplicate_of": canonical_id,
                        "reason": f"Exact SHA-256 match with {canonical_id}",
                        "exclusion_reason": "exact_hash_duplicate",
                    })
                    exact_dupes += 1

            if exact_duplicate_updates:
                manifest.bulk_mark_duplicates(exact_duplicate_updates, stage="dedup")

        log.info("exact_dedup_done", duplicates=exact_dupes)

        # Exclude exact duplicates from downstream dedup
        exact_excluded_ids = {u["record_id"] for u in exact_duplicate_updates}
        remaining = [r for r in records if r.id not in exact_excluded_ids]

        # ── Phase 1c: Perceptual Hash (pHash) Clone Dedup ──────────────────
        phash_dupes = 0
        phash_duplicate_updates: list[dict[str, Any]] = []
        if stage_cfg.get("phash_dedup", False):
            seen_chunk_phash: dict[tuple[str, int, int], str] = {}
            for rec in remaining:
                if not rec.perceptual_hash or rec.perceptual_hash in ("0", 0, "None"):
                    continue
                try:
                    if int(str(rec.perceptual_hash), 16) == 0:
                        continue
                except ValueError:
                    continue
                w, h = rec.image_width or 0, rec.image_height or 0
                key = (str(rec.perceptual_hash), w, h)
                if key in seen_chunk_phash:
                    canonical_id = seen_chunk_phash[key]
                    phash_duplicate_updates.append({
                        "record_id": rec.id,
                        "duplicate_of": canonical_id,
                        "reason": f"Exact perceptual clone of {canonical_id} with identical geometry {w}x{h}",
                        "exclusion_reason": "perceptual_hash_duplicate",
                    })
                    phash_dupes += 1
                else:
                    seen_chunk_phash[key] = rec.id

            if phash_duplicate_updates:
                manifest.bulk_mark_duplicates(phash_duplicate_updates, stage="dedup")
                log.info("phash_dedup_done", duplicates=phash_dupes)

            phash_excluded_ids = {u["record_id"] for u in phash_duplicate_updates}
            remaining = [r for r in remaining if r.id not in phash_excluded_ids]

        # ── Phase 1b: Image Path Existence Validation ──────────────────
        missing_ids: list[str] = []
        valid_records = []
        image_paths = []

        for rec in remaining:
            if not rec.image_path:
                missing_ids.append(rec.id)
                continue
            try:
                img_path = resolve_data_path(config.data_root, rec.image_path)
            except (OSError, ValueError):
                missing_ids.append(rec.id)
                continue
            if not img_path.is_file():
                missing_ids.append(rec.id)
                continue
            image_paths.append(img_path)
            valid_records.append(rec)

        if missing_ids:
            manifest.bulk_mark_failed(
                missing_ids,
                stage="dedup",
                reason="Image file missing or path not found on disk",
            )
            log.warning("missing_images_excluded", count=len(missing_ids))

        # Check if semantic dedup should proceed
        semantic_enabled = stage_cfg.get("semantic_dedup", False)
        if not semantic_enabled or engine is None or not valid_records:
            # Advance remaining valid records to "deduped" so downstream stages proceed
            surviving_ids = [r.id for r in valid_records]
            if surviving_ids:
                manifest.bulk_update_status(
                    surviving_ids,
                    new_status="deduped",
                    stage="dedup",
                    reason="Passed exact hash and perceptual clone dedup",
                )

            total_excluded = exact_dupes + phash_dupes + len(missing_ids)
            result.records_processed = len(records)
            result.records_excluded = total_excluded
            result.metadata = {
                "exact_duplicates": exact_dupes,
                "phash_duplicates": phash_dupes,
                "missing_files": len(missing_ids),
                "semantic_duplicates": 0,
                "surviving_records": len(surviving_ids),
            }
            return result

        # ── Phase 2: Semantic Dedup via CLIP Embeddings + FAISS ────────
        batch_size = stage_cfg.get("embedding_batch_size", 256)
        
        loop = asyncio.get_running_loop()
        embeddings, valid_indices, failed_indices = await loop.run_in_executor(
            None,
            lambda: DedupEngine.generate_embeddings(
                image_paths=image_paths,
                clip_model=engine.clip_model,
                clip_processor=engine.clip_processor,
                batch_size=batch_size,
                aspect_preserving=aspect_preserving,
            )
        )

        # Mark corrupt/unreadable images as failed
        if failed_indices:
            corrupt_ids = [valid_records[i].id for i in failed_indices]
            manifest.bulk_mark_failed(
                corrupt_ids,
                stage="dedup",
                reason="Corrupt or unreadable image file (PIL decode failure)",
            )
            log.warning("corrupt_images_excluded", count=len(corrupt_ids))

        candidate_records = [valid_records[i] for i in valid_indices]
        candidate_ids = [r.id for r in candidate_records]
        def _resolve_aspect(rec: Any) -> float | None:
            rw = getattr(rec, "image_width", None) or 0
            rh = getattr(rec, "image_height", None) or 0
            if rw > 0 and rh > 0:
                return float(rw) / float(rh)
            if getattr(rec, "image_path", None):
                try:
                    from PIL import Image

                    ip = resolve_data_path(config.data_root, rec.image_path)
                    with Image.open(ip) as im:
                        iw, ih = im.size
                    if iw > 0 and ih > 0:
                        return float(iw) / float(ih)
                except Exception:
                    return None
            return None

        candidate_aspects: list[float | None] = [
            _resolve_aspect(r)
            for r in candidate_records
        ]

        if not candidate_ids:
            total_excluded = exact_dupes + len(missing_ids) + len(failed_indices)
            result.records_processed = len(records)
            result.records_excluded = total_excluded
            result.metadata = {
                "exact_duplicates": exact_dupes,
                "missing_files": len(missing_ids),
                "corrupt_files": len(failed_indices),
                "semantic_duplicates": 0,
                "surviving_records": 0,
            }
            return result

        threshold = stage_cfg.get("similarity_threshold", 0.95)
        nprobe = stage_cfg.get("faiss_nprobe", 64)
        index_type = stage_cfg.get("faiss_index_type", "Flat")

        dedup_engine = DedupEngine(
            similarity_threshold=threshold,
            index_type=index_type,
            nprobe=nprobe,
            max_aspect_ratio_diff=max_ar_diff,
        )

        # Step 2a: Intra-batch deduplication (with aspect-ratio & orientation guard)
        intra_dupes, intra_survivor_indices = await loop.run_in_executor(
            None,
            lambda: dedup_engine.dedup_batch(
                embeddings,
                candidate_ids,
                threshold,
                aspect_ratios=candidate_aspects,
                max_aspect_ratio_diff=max_ar_diff,
            ),
        )
        intra_survivor_embeddings = embeddings[intra_survivor_indices]
        intra_survivor_ids = [candidate_ids[i] for i in intra_survivor_indices]
        intra_survivor_aspects = [candidate_aspects[i] for i in intra_survivor_indices]

        # Step 2b: Inter-batch deduplication against persistent index
        index_path = manifests_dir / "faiss_index.bin"
        if index_path.exists():
            await loop.run_in_executor(None, dedup_engine.load_index, index_path)

        hist_aspects = (
            manifest.get_aspect_ratios(dedup_engine._id_map)
            if dedup_engine._id_map
            else {}
        )
        inter_dupes, true_survivor_indices = await loop.run_in_executor(
            None,
            lambda: dedup_engine.search_existing(
                intra_survivor_embeddings,
                intra_survivor_ids,
                threshold,
                k=24,
                aspect_ratios=intra_survivor_aspects,
                historical_aspect_ratios=hist_aspects,
                max_aspect_ratio_diff=max_ar_diff,
            ),
        )
        true_survivor_embeddings = intra_survivor_embeddings[true_survivor_indices]
        true_survivor_ids = [intra_survivor_ids[i] for i in true_survivor_indices]
        id_to_rec = {r.id: r for r in candidate_records}
        true_survivor_recs = [id_to_rec[rid] for rid in true_survivor_ids]

        # Step 2b-eval: External Eval Firewall semantic similarity gate
        eval_dupes: list[tuple[str, float]] = []
        if eval_idx is not None and len(true_survivor_ids) > 0:
            eval_thresh = float(stage_cfg.get("eval_overlap_threshold", 0.90))
            import faiss as _faiss

            q_eval = np.ascontiguousarray(true_survivor_embeddings, dtype=np.float32)
            _faiss.normalize_L2(q_eval)
            eval_sims, _ = eval_idx.search(q_eval, 1)
            keep_mask = []
            for pos, sim_val in enumerate(eval_sims[:, 0]):
                if float(sim_val) >= eval_thresh:
                    eval_dupes.append((true_survivor_ids[pos], float(sim_val)))
                    keep_mask.append(False)
                else:
                    keep_mask.append(True)
            if eval_dupes:
                keep_idx = [i for i, ok in enumerate(keep_mask) if ok]
                true_survivor_embeddings = true_survivor_embeddings[keep_idx]
                true_survivor_ids = [true_survivor_ids[i] for i in keep_idx]
                true_survivor_recs = [true_survivor_recs[i] for i in keep_idx]

        # Step 2c: Add ONLY true survivors to persistent index and save
        if len(true_survivor_ids) > 0:
            await loop.run_in_executor(None, dedup_engine.add_records, true_survivor_embeddings, true_survivor_ids)
            await loop.run_in_executor(None, dedup_engine.save_index, index_path)

        # Step 2d: Record all semantic and external-eval duplicates in manifest
        semantic_duplicate_updates: list[dict[str, Any]] = []
        for dup_id, canonical_id, sim in intra_dupes:
            semantic_duplicate_updates.append({
                "record_id": dup_id,
                "duplicate_of": canonical_id,
                "reason": f"Intra-chunk semantic duplicate of {canonical_id} (sim={sim:.4f})",
                "exclusion_reason": "semantic_duplicate",
            })

        for dup_id, canonical_id, sim in inter_dupes:
            semantic_duplicate_updates.append({
                "record_id": dup_id,
                "duplicate_of": canonical_id,
                "reason": f"Semantic duplicate of historical {canonical_id} (sim={sim:.4f})",
                "exclusion_reason": "semantic_duplicate",
            })

        for dup_id, sim in eval_dupes:
            semantic_duplicate_updates.append({
                "record_id": dup_id,
                "duplicate_of": None,
                "reason": f"CLIP similarity {sim:.4f} to heldout/external_eval",
                "exclusion_reason": "external_eval_overlap",
            })

        if semantic_duplicate_updates:
            manifest.bulk_mark_duplicates(semantic_duplicate_updates, stage="dedup")

        # Step 2e: Cluster ungrouped visual families for source-disjoint train/val splitting
        if true_survivor_recs and stage_cfg.get("assign_source_groups", True):
            group_thresh = float(stage_cfg.get("group_similarity_threshold", 0.88))
            group_updates = await loop.run_in_executor(
                None,
                _cluster_dataset_groups,
                true_survivor_recs,
                true_survivor_embeddings,
                group_thresh,
            )
            if group_updates:
                manifest.bulk_update_records(group_updates, stage="dedup")

        # Step 2f: Transition true survivors to "deduped"
        if true_survivor_ids:
            manifest.bulk_update_status(
                true_survivor_ids,
                new_status="deduped",
                stage="dedup",
                reason="Passed exact, external-eval, and semantic dedup",
            )

        dedup_engine.cleanup()

        total_semantic = len(semantic_duplicate_updates)
        total_corrupt = len(failed_indices)
        total_missing = len(missing_ids)
        total_excluded = exact_dupes + total_semantic + total_corrupt + total_missing

        result.records_processed = len(records)
        result.records_excluded = total_excluded
        result.metadata = {
            "exact_duplicates": exact_dupes,
            "semantic_duplicates": total_semantic,
            "intra_batch_duplicates": len(intra_dupes),
            "historical_duplicates": len(inter_dupes),
            "external_eval_overlaps": len(eval_dupes),
            "missing_files": total_missing,
            "corrupt_files": total_corrupt,
            "surviving_records": len(true_survivor_ids),
        }

        log.info(
            "dedup_complete",
            total=len(records),
            exact_dupes=exact_dupes,
            semantic_dupes=total_semantic,
            missing=total_missing,
            corrupt=total_corrupt,
            surviving=len(true_survivor_ids),
        )
        return result

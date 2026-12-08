"""FAISS-based deduplication — exact hash + semantic near-duplicate removal.

Two-phase dedup:
1. Exact: SHA-256 hash match (from manifest or computed on disk)
2. Semantic: CLIP embedding cosine similarity via FAISS index
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from data_forge.logging_setup import get_logger

log = get_logger("data.dedup")


def _aspect_ratios_compatible(
    ar_a: float | None,
    ar_b: float | None,
    max_ar_diff: float = 1.35,
) -> bool:
    """Return True if two image aspect ratios (W/H) share compatible orientation and proportion."""
    if ar_a is None or ar_b is None or ar_a <= 0 or ar_b <= 0 or max_ar_diff <= 0:
        return True
    a_near_sq = min(ar_a, 1.0 / ar_a) >= 0.85
    b_near_sq = min(ar_b, 1.0 / ar_b) >= 0.85
    if not (a_near_sq and b_near_sq):
        if (ar_a > 1.0 and ar_b < 1.0) or (ar_a < 1.0 and ar_b > 1.0):
            return False
    return max(ar_a / ar_b, ar_b / ar_a) <= max_ar_diff


def _letterbox_pil_square(img: Any, target_size: int, fill_rgb: tuple[int, int, int] = (123, 117, 104)) -> Any:
    """Resize preserving full aspect ratio (long edge == target_size) and pad symmetrically onto fill_rgb."""
    from PIL import Image

    w, h = img.size
    if w <= 0 or h <= 0 or target_size <= 0:
        return img
    scale = target_size / float(max(w, h))
    nw = max(1, min(target_size, int(round(w * scale))))
    nh = max(1, min(target_size, int(round(h * scale))))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC) if (nw, nh) != (w, h) else img
    canvas = Image.new("RGB", (target_size, target_size), fill_rgb)
    left = (target_size - nw) // 2
    top = (target_size - nh) // 2
    canvas.paste(resized, (left, top))
    if resized is not img:
        resized.close()
    return canvas


class DedupEngine:
    """FAISS-powered deduplication engine with GPU/multi-core acceleration and atomic persistence."""

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        index_type: str = "Flat",
        nprobe: int = 64,
        use_gpu: bool = True,
        max_aspect_ratio_diff: float = 1.35,
    ) -> None:
        self._threshold = similarity_threshold
        self._index_type = index_type
        self._nprobe = nprobe
        self._use_gpu = use_gpu
        self._max_aspect_ratio_diff = max_aspect_ratio_diff
        self._index: Any = None
        self._gpu_res: Any = None
        self._is_gpu_index: bool = False
        self._id_map: list[str] = []

        # Optimize OpenMP thread count for CPU FAISS
        try:
            import faiss
            import psutil

            num_threads = max(1, psutil.cpu_count(logical=False) or 4)
            faiss.omp_set_num_threads(num_threads)
        except Exception:
            pass

    def _maybe_move_to_gpu(self) -> None:
        """Transfer FAISS index to GPU if CUDA and faiss-gpu are available."""
        if not self._use_gpu or self._index is None or self._is_gpu_index:
            return

        try:
            import faiss
            import torch

            if torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources") and hasattr(faiss, "index_cpu_to_gpu"):
                if self._gpu_res is None:
                    self._gpu_res = faiss.StandardGpuResources()
                    try:
                        # Allocate 2GB temporary workspace in VRAM for high-throughput GPU FAISS
                        self._gpu_res.setTempMemory(2 * 1024 * 1024 * 1024)
                    except Exception:
                        pass
                self._index = faiss.index_cpu_to_gpu(self._gpu_res, 0, self._index)
                self._is_gpu_index = True
                log.info("faiss_index_moved_to_gpu", device="cuda:0")
        except Exception as e:
            log.debug("faiss_gpu_transfer_skipped", error=str(e))
            self._is_gpu_index = False

    def _ensure_cpu_index(self) -> Any:
        """Return a CPU copy of the index for serialization."""
        if self._index is None:
            return None
        if self._is_gpu_index:
            try:
                import faiss
                if hasattr(faiss, "index_gpu_to_cpu"):
                    return faiss.index_gpu_to_cpu(self._index)
            except Exception as e:
                log.warning("faiss_gpu_to_cpu_failed", error=str(e))
        return self._index

    def build_index(
        self,
        embeddings: np.ndarray,
        record_ids: list[str],
    ) -> None:
        """Build a FAISS index from normalized embeddings.

        Args:
            embeddings: (N, D) float32 array, L2-normalized.
            record_ids: Corresponding record IDs.
        """
        import faiss

        if len(record_ids) == 0:
            return

        n, d = embeddings.shape
        self._id_map = list(record_ids)

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        # Determine index architecture
        idx_type = self._index_type.strip().lower()
        if idx_type.startswith("hnsw"):
            # Graph-based HNSW: ultra-fast incremental addition, zero training needed
            m = 32
            if idx_type.startswith("hnsw") and len(idx_type) > 4 and idx_type[4:].isdigit():
                m = int(idx_type[4:])
            log.info("building_hnsw_index", n=n, d=d, m=m)
            self._index = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
        elif idx_type.startswith("ivf"):
            # IVF index requires enough training vectors
            if n < 256:
                log.info("building_flat_index_small_corpus", n=n, d=d)
                self._index = faiss.IndexFlatIP(d)
            else:
                nlist = min(int(np.sqrt(n)), 4096)
                log.info("building_ivf_index", n=n, d=d, nlist=nlist)
                quantizer = faiss.IndexFlatIP(d)
                self._index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
                self._index.nprobe = self._nprobe
                self._index.train(embeddings)
        else:
            # Default: Flat index (exact cosine similarity)
            log.info("building_flat_index", n=n, d=d)
            self._index = faiss.IndexFlatIP(d)

        self._index.add(embeddings)
        self._maybe_move_to_gpu()
        log.info("index_built", total_vectors=self._index.ntotal)

    def add_records(
        self,
        embeddings: np.ndarray,
        record_ids: list[str],
    ) -> None:
        """Incrementally add records to the persistent index."""
        if len(record_ids) == 0:
            return

        if self._index is None:
            self.build_index(embeddings, record_ids)
            return

        import faiss

        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)
        self._id_map.extend(record_ids)
        log.info("records_added_to_index", added=len(record_ids), total=self._index.ntotal)

    def dedup_batch(
        self,
        embeddings: np.ndarray,
        record_ids: list[str],
        threshold: float | None = None,
        *,
        aspect_ratios: list[float | None] | None = None,
        max_aspect_ratio_diff: float | None = None,
    ) -> tuple[list[tuple[str, str, float]], list[int]]:
        """Intra-batch deduplication: identify pairs within the batch that are semantic duplicates.

        Returns:
            duplicates: list of (duplicate_id, canonical_id, similarity) where duplicate_id is
                        the subsequent record and canonical_id is the earlier record.
            survivor_indices: list of indices in record_ids that are not duplicates.
        """
        import faiss

        n = len(record_ids)
        if n <= 1:
            return [], list(range(n))

        thresh = threshold if threshold is not None else self._threshold
        ar_diff_limit = self._max_aspect_ratio_diff if max_aspect_ratio_diff is None else max_aspect_ratio_diff
        emb_norm = np.copy(embeddings)
        faiss.normalize_L2(emb_norm)
        d = emb_norm.shape[1]

        # Use temporary flat index for fast intra-batch search
        temp_index = faiss.IndexFlatIP(d)
        temp_index.add(emb_norm)

        k = min(1024, n)
        scores, indices = temp_index.search(emb_norm, k)

        duplicates: list[tuple[str, str, float]] = []
        excluded_indices: set[int] = set()

        for i in range(n):
            if i in excluded_indices:
                continue

            query_id = record_ids[i]
            ar_i = aspect_ratios[i] if aspect_ratios is not None and i < len(aspect_ratios) else None
            for sim, j in zip(scores[i], indices[i]):
                # j <= i means self or previous record
                if j <= i or j in excluded_indices or j >= n:
                    continue

                if float(sim) >= thresh:
                    ar_j = aspect_ratios[j] if aspect_ratios is not None and j < len(aspect_ratios) else None
                    if not _aspect_ratios_compatible(ar_i, ar_j, max_ar_diff=ar_diff_limit):
                        continue
                    match_id = record_ids[j]
                    excluded_indices.add(j)
                    duplicates.append((match_id, query_id, float(sim)))

        survivor_indices = [i for i in range(n) if i not in excluded_indices]
        log.info(
            "intra_batch_dedup_done",
            total=n,
            duplicates=len(duplicates),
            survivors=len(survivor_indices),
            threshold=thresh,
        )
        return duplicates, survivor_indices

    def search_existing(
        self,
        embeddings: np.ndarray,
        record_ids: list[str],
        threshold: float | None = None,
        k: int = 5,
        *,
        aspect_ratios: list[float | None] | None = None,
        historical_aspect_ratios: dict[str, float] | None = None,
        max_aspect_ratio_diff: float | None = None,
    ) -> tuple[list[tuple[str, str, float]], list[int]]:
        """Search surviving candidates against the persistent FAISS index.

        Returns:
            historical_duplicates: list of (incoming_id, historical_id, similarity)
            survivor_indices: list of indices in record_ids that have no historical duplicate match
        """
        if self._index is None or len(self._id_map) == 0 or len(record_ids) == 0:
            return [], list(range(len(record_ids)))

        import faiss

        thresh = threshold if threshold is not None else self._threshold
        ar_diff_limit = self._max_aspect_ratio_diff if max_aspect_ratio_diff is None else max_aspect_ratio_diff
        emb_norm = np.copy(embeddings)
        faiss.normalize_L2(emb_norm)

        effective_k = max(k, 24) if (aspect_ratios is not None and historical_aspect_ratios) else k
        k_search = min(effective_k, self._index.ntotal)
        scores, indices = self._index.search(emb_norm, k_search)

        historical_duplicates: list[tuple[str, str, float]] = []
        survivor_indices: list[int] = []

        for i, q_id in enumerate(record_ids):
            ar_q = aspect_ratios[i] if aspect_ratios is not None and i < len(aspect_ratios) else None
            matched = False
            for sim, j in zip(scores[i], indices[i]):
                if j < 0 or j >= len(self._id_map):
                    continue
                if float(sim) >= thresh:
                    match_id = self._id_map[j]
                    ar_m = historical_aspect_ratios.get(match_id) if historical_aspect_ratios else None
                    if not _aspect_ratios_compatible(ar_q, ar_m, max_ar_diff=ar_diff_limit):
                        continue
                    historical_duplicates.append((q_id, match_id, float(sim)))
                    matched = True
                    break

            if not matched:
                survivor_indices.append(i)

        log.info(
            "inter_batch_dedup_done",
            candidates=len(record_ids),
            historical_duplicates=len(historical_duplicates),
            survivors=len(survivor_indices),
            threshold=thresh,
        )
        return historical_duplicates, survivor_indices

    def find_duplicates(
        self,
        embeddings: np.ndarray,
        record_ids: list[str],
        k: int = 5,
    ) -> list[tuple[str, str, float]]:
        """Find near-duplicate pairs above the similarity threshold (legacy compatibility).

        Returns:
            List of (query_id, match_id, similarity) tuples.
        """
        import faiss

        if self._index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        faiss.normalize_L2(embeddings)
        k_search = min(k, self._index.ntotal)
        scores, indices = self._index.search(embeddings, k_search)

        duplicates: list[tuple[str, str, float]] = []
        seen: set[frozenset[str]] = set()

        for i, (score_row, idx_row) in enumerate(zip(scores, indices)):
            query_id = record_ids[i]
            for sim, j in zip(score_row, idx_row):
                if j < 0 or j >= len(self._id_map):
                    continue
                match_id = self._id_map[j]
                if match_id == query_id:
                    continue
                if float(sim) < self._threshold:
                    continue

                pair = frozenset([query_id, match_id])
                if pair not in seen:
                    seen.add(pair)
                    duplicates.append((query_id, match_id, float(sim)))

        log.info("duplicates_found", count=len(duplicates), threshold=self._threshold)
        return duplicates

    def save_index(self, path: Path) -> None:
        """Persist FAISS index and ID map to disk atomically."""
        if self._index is None:
            return

        import faiss

        path.parent.mkdir(parents=True, exist_ok=True)
        cpu_index = self._ensure_cpu_index()

        tmp_index_path = path.with_suffix(".bin.tmp")
        tmp_id_path = path.with_suffix(".ids.json.tmp")
        final_id_path = path.with_suffix(".ids.json")

        faiss.write_index(cpu_index, str(tmp_index_path))
        tmp_id_path.write_text(json.dumps(self._id_map), encoding="utf-8")

        # Atomic replacement to prevent corruption
        os.replace(tmp_index_path, path)
        os.replace(tmp_id_path, final_id_path)
        log.info("index_saved_atomically", path=str(path), vectors=len(self._id_map))

    def load_index(self, path: Path) -> None:
        """Load a previously saved FAISS index and ID map."""
        import faiss

        self._index = faiss.read_index(str(path))
        id_map_path = path.with_suffix(".ids.json")
        if id_map_path.exists():
            self._id_map = json.loads(id_map_path.read_text(encoding="utf-8"))

        if self._index.ntotal != len(self._id_map):
            log.warning(
                "index_id_map_length_mismatch",
                index_ntotal=self._index.ntotal,
                id_map_len=len(self._id_map),
            )

        if hasattr(self._index, "nprobe"):
            self._index.nprobe = self._nprobe

        self._maybe_move_to_gpu()
        log.info("index_loaded", path=str(path), vectors=self._index.ntotal)

    def cleanup(self) -> None:
        """Release FAISS GPU and CPU memory."""
        self._index = None
        self._gpu_res = None
        self._is_gpu_index = False

        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("dedup_engine_cleaned_up")

    @staticmethod
    def _load_rgb_image(p: Path) -> Any:
        """Open an image, apply EXIF orientation, and composite alpha onto a white RGB canvas."""
        from PIL import Image, ImageOps

        with Image.open(p) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            img.load()
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                composite = Image.alpha_composite(white_bg, rgba)
                rgba.close()
                white_bg.close()
                return composite.convert("RGB")
            return img.convert("RGB")

    @staticmethod
    def _preprocess_single_image(args: tuple[int, Path]) -> tuple[int, Any, str | None]:
        """Worker function for concurrent image decompression and alpha compositing on multi-core CPU."""
        from PIL import Image

        orig_idx, p = args
        try:
            rgb = DedupEngine._load_rgb_image(p)
            # Downscale massive web captures for fallback PIL processors
            if rgb.width > 1024 or rgb.height > 1024:
                rgb.thumbnail((768, 768), Image.Resampling.BILINEAR)
            return orig_idx, rgb, None
        except Exception as e:
            return orig_idx, None, str(e)

    @staticmethod
    def _extract_fast_clip_ip(clip_processor: Any) -> Any | None:
        """Return underlying CLIP image processor if it supports fast uint8 tensor resize/crop."""
        ip = getattr(clip_processor, "image_processor", clip_processor)
        if (
            ip is None
            or not callable(getattr(ip, "resize", None))
            or not callable(getattr(ip, "center_crop", None))
            or not isinstance(getattr(ip, "image_mean", None), (list, tuple))
            or not isinstance(getattr(ip, "image_std", None), (list, tuple))
            or not isinstance(getattr(ip, "rescale_factor", None), (int, float))
            or not bool(getattr(ip, "do_rescale", True))
            or not bool(getattr(ip, "do_normalize", True))
            or not bool(getattr(ip, "do_center_crop", True))
            or getattr(ip, "size", None) is None
            or getattr(ip, "crop_size", None) is None
        ):
            return None
        try:
            import torch

            probe = torch.zeros((3, 16, 16), dtype=torch.uint8)
            resized = ip.resize(probe, size=ip.size, resample=getattr(ip, "resample", None))
            cropped = ip.center_crop(resized, size=ip.crop_size)
            if (
                not isinstance(cropped, torch.Tensor)
                or cropped.dtype != torch.uint8
                or cropped.ndim != 3
            ):
                return None
        except Exception:
            return None
        return ip

    @staticmethod
    def _preprocess_clip_fast_worker(args: tuple[Any, ...]) -> tuple[int, Any, str | None]:
        """Parallel worker: decode + alpha composite -> aspect-preserving or center-crop CLIP uint8 CHW tensor."""
        import torch

        if len(args) == 6:
            orig_idx, local_idx, p, ip, dst_buf, aspect_preserving = args
        elif len(args) == 5:
            orig_idx, local_idx, p, ip, dst_buf = args
            aspect_preserving = False
        else:
            orig_idx, p, ip = args
            local_idx, dst_buf, aspect_preserving = -1, None, False
        try:
            rgb = DedupEngine._load_rgb_image(p)
            crop_sz = getattr(ip, "crop_size", None)
            ch = int(crop_sz["height"] if isinstance(crop_sz, dict) else getattr(crop_sz, "height", 0) or 0)
            cw = int(crop_sz["width"] if isinstance(crop_sz, dict) else getattr(crop_sz, "width", 0) or 0)
            if aspect_preserving and ch > 0 and ch == cw:
                mean_vals = getattr(ip, "image_mean", (0.48145, 0.45782, 0.40821))
                fill_rgb = tuple(int(round(float(m) * 255.0)) for m in mean_vals[:3])
                boxed = _letterbox_pil_square(rgb, ch, fill_rgb=fill_rgb)
                rgb.close()
                t = torch.from_numpy(np.array(boxed, copy=True)).permute(2, 0, 1)
                boxed.close()
            else:
                try:
                    t = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)
                finally:
                    rgb.close()
                t = ip.resize(t, size=ip.size, resample=getattr(ip, "resample", None))
                t = ip.center_crop(t, size=ip.crop_size)
            if dst_buf is not None:
                dst_buf[local_idx].copy_(t)
                return orig_idx, local_idx, None
            return orig_idx, t.contiguous(), None
        except Exception as e:
            return orig_idx, None, str(e)

    @staticmethod
    def _finalize_clip_outputs(outputs: Any, target_device: str) -> Any:
        """Extract normalized float32 numpy embeddings from HF or mock CLIP feature outputs."""
        import torch

        if isinstance(outputs, torch.Tensor):
            feats = outputs
        elif hasattr(outputs, "image_embeds"):
            feats = outputs.image_embeds
        elif hasattr(outputs, "pooler_output"):
            feats = outputs.pooler_output
        else:
            feats = torch.as_tensor(outputs, device=target_device)

        feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def generate_embeddings(
        image_paths: list[Path],
        clip_model: Any,
        clip_processor: Any,
        batch_size: int = 256,
        device: str | None = None,
        aspect_preserving: bool = False,
    ) -> tuple[np.ndarray, list[int], list[int]]:
        """Generate CLIP embeddings with multi-core CPU crop/resize and double-buffered GPU execution.

        Architecture Optimizations:
        1. Parallel CPU workers run decode, alpha-composite, exact Torchvision BICUBIC resize and crop.
        2. Background prefetch queue double-buffers pinned uint8 tensors while GPU executes forward pass.
        3. GPU Tensor Cores handle FP32 rescale/normalize + FP16 ViT inference + L2 normalization.

        Returns:
            embeddings: (M, D) float32 numpy array, L2-normalized.
            valid_indices: indices in image_paths that were successfully embedded.
            failed_indices: indices in image_paths that failed to load/decode.
        """
        import concurrent.futures
        import os
        import queue
        import threading
        import torch

        # Device and dtype detection
        raw_dev = (
            device
            or getattr(clip_model, "device", None)
            or getattr(clip_model, "_dev", None)
            or (next(clip_model.parameters()).device if hasattr(clip_model, "parameters") else "cpu")
        )
        target_device = str(raw_dev)
        is_cuda = target_device.startswith("cuda")
        model_dtype = getattr(clip_model, "dtype", torch.float16 if is_cuda else torch.float32)

        # Optimize GPU Tensor Cores (TF32 precision & cuDNN benchmark)
        if is_cuda and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        all_embeddings: list[np.ndarray] = []
        valid_indices: list[int] = []
        failed_indices: list[int] = []

        max_workers = min(32, max(4, os.cpu_count() or 4))

        # Adapt batch size on CPU to prevent L3 cache thrashing and memory paging
        actual_batch_size = min(32, batch_size) if not is_cuda else batch_size
        fast_ip = DedupEngine._extract_fast_clip_ip(clip_processor)

        if fast_ip is not None:
            rescale_f = float(fast_ip.rescale_factor)
            mean_t = torch.tensor(
                fast_ip.image_mean, device=target_device, dtype=torch.float32
            ).view(1, 3, 1, 1)
            std_t = torch.tensor(
                fast_ip.image_std, device=target_device, dtype=torch.float32
            ).view(1, 3, 1, 1)

            prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=2)
            stop_event = threading.Event()

            def _put_with_stop(item: Any) -> bool:
                while not stop_event.is_set():
                    try:
                        prefetch_q.put(item, timeout=0.5)
                        return True
                    except queue.Full:
                        continue
                return False

            crop_sz = getattr(fast_ip, "crop_size", None)
            ch = int(crop_sz["height"] if isinstance(crop_sz, dict) else getattr(crop_sz, "height", 0) or 0)
            cw = int(crop_sz["width"] if isinstance(crop_sz, dict) else getattr(crop_sz, "width", 0) or 0)
            ring_bufs: list[Any] | None = None
            if ch > 0 and cw > 0 and image_paths:
                slot_rows = min(actual_batch_size, len(image_paths))
                ring_bufs = [
                    (
                        torch.empty((slot_rows, 3, ch, cw), dtype=torch.uint8).pin_memory()
                        if is_cuda
                        else torch.empty((slot_rows, 3, ch, cw), dtype=torch.uint8)
                    )
                    for _ in range(4)
                ]

            def _producer() -> None:
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                        for batch_idx, batch_start in enumerate(range(0, len(image_paths), actual_batch_size)):
                            if stop_event.is_set():
                                break
                            batch_slice = image_paths[batch_start : batch_start + actual_batch_size]
                            slot_buf = ring_bufs[batch_idx % 4] if ring_bufs is not None else None
                            indexed_slice = (
                                [
                                    (batch_start + offset, offset, p, fast_ip, slot_buf, aspect_preserving)
                                    for offset, p in enumerate(batch_slice)
                                ]
                                if slot_buf is not None
                                else [
                                    (batch_start + offset, -1, p, fast_ip, None, aspect_preserving)
                                    for offset, p in enumerate(batch_slice)
                                ]
                            )
                            results = list(
                                executor.map(DedupEngine._preprocess_clip_fast_worker, indexed_slice)
                            )

                            batch_tensors: list[Any] = []
                            valid_offsets: list[int] = []
                            batch_valid_idx: list[int] = []
                            batch_failed: list[tuple[int, str | None]] = []
                            for orig_idx, payload, err in results:
                                if payload is not None:
                                    if slot_buf is not None:
                                        valid_offsets.append(int(payload))
                                    else:
                                        batch_tensors.append(payload)
                                    batch_valid_idx.append(orig_idx)
                                else:
                                    batch_failed.append((orig_idx, err))

                            stacked_u8 = None
                            if slot_buf is not None and valid_offsets:
                                if len(valid_offsets) == len(batch_slice):
                                    stacked_u8 = slot_buf[: len(batch_slice)]
                                else:
                                    stacked_u8 = slot_buf[valid_offsets]
                                    if is_cuda:
                                        stacked_u8 = stacked_u8.pin_memory()
                            elif batch_tensors:
                                stacked_u8 = torch.stack(batch_tensors, dim=0)
                                del batch_tensors
                                if is_cuda:
                                    stacked_u8 = stacked_u8.pin_memory()

                            if not _put_with_stop(
                                ("batch", batch_start, stacked_u8, batch_valid_idx, batch_failed)
                            ):
                                break
                except Exception as exc:
                    _put_with_stop(("error", exc))
                finally:
                    while True:
                        try:
                            prefetch_q.put(None, timeout=0.5)
                            break
                        except queue.Full:
                            if stop_event.is_set():
                                try:
                                    prefetch_q.get_nowait()
                                except queue.Empty:
                                    pass

            prod_thread = threading.Thread(
                target=_producer, name="clip-prefetch", daemon=True
            )
            prod_thread.start()
            try:
                while True:
                    item = prefetch_q.get()
                    if item is None:
                        break
                    if item[0] == "error":
                        raise item[1]

                    _, batch_start, stacked_u8, batch_valid_idx, batch_failed = item
                    for orig_idx, err in batch_failed:
                        log.warning("image_load_failed", path=str(image_paths[orig_idx]), error=err)
                        failed_indices.append(orig_idx)

                    if stacked_u8 is None:
                        continue

                    gpu_u8 = stacked_u8.to(device=target_device, non_blocking=is_cuda)
                    del stacked_u8

                    with torch.inference_mode():
                        pv = (gpu_u8.to(dtype=torch.float32) * rescale_f - mean_t) / std_t
                        del gpu_u8
                        if model_dtype != torch.float32:
                            pv = pv.to(dtype=model_dtype)
                        if is_cuda:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                outputs = clip_model.get_image_features(pixel_values=pv)
                        else:
                            outputs = clip_model.get_image_features(pixel_values=pv)

                        embeddings = DedupEngine._finalize_clip_outputs(outputs, target_device)
                        all_embeddings.append(embeddings)
                        valid_indices.extend(batch_valid_idx)
                    del pv, outputs

                    log.info(
                        "embeddings_batch_progress",
                        processed=min(batch_start + len(batch_valid_idx), len(image_paths)),
                        total=len(image_paths),
                    )
            finally:
                stop_event.set()
                prod_thread.join(timeout=5.0)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for batch_start in range(0, len(image_paths), actual_batch_size):
                    batch_slice = image_paths[batch_start : batch_start + actual_batch_size]
                    indexed_slice = [(batch_start + offset, p) for offset, p in enumerate(batch_slice)]

                    batch_images: list[Any] = []
                    batch_valid_idx: list[int] = []

                    # Parallel image decompression across CPU cores
                    results = list(executor.map(DedupEngine._preprocess_single_image, indexed_slice))

                    for orig_idx, img, err in results:
                        if img is not None:
                            batch_images.append(img)
                            batch_valid_idx.append(orig_idx)
                        else:
                            log.warning("image_load_failed", path=str(image_paths[orig_idx]), error=err)
                            failed_indices.append(orig_idx)

                    if not batch_images:
                        continue

                    inputs = clip_processor(images=batch_images, return_tensors="pt", padding=True)
                    inputs = {
                        k: v.to(
                            device=target_device,
                            dtype=model_dtype if v.is_floating_point() else v.dtype,
                            non_blocking=True,
                        )
                        for k, v in inputs.items()
                    }

                    with torch.inference_mode():
                        if is_cuda:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                outputs = clip_model.get_image_features(**inputs)
                        else:
                            outputs = clip_model.get_image_features(**inputs)

                        embeddings = DedupEngine._finalize_clip_outputs(outputs, target_device)
                        all_embeddings.append(embeddings)
                        valid_indices.extend(batch_valid_idx)

                    for img in batch_images:
                        if hasattr(img, "close"):
                            try:
                                img.close()
                            except Exception:
                                pass
                    batch_images.clear()
                    del inputs, outputs

                    log.info(
                        "embeddings_batch_progress",
                        processed=min(batch_start + len(batch_valid_idx), len(image_paths)),
                        total=len(image_paths),
                    )

        if not all_embeddings:
            cfg_obj = getattr(clip_model, "config", None)
            empty_dim = getattr(cfg_obj, "projection_dim", 768) if cfg_obj else 768
            return np.empty((0, empty_dim), dtype=np.float32), [], failed_indices

        result = np.concatenate(all_embeddings, axis=0)
        result = np.ascontiguousarray(result, dtype=np.float32)

        # Check for NaN / Inf embeddings to prevent FAISS index corruption
        nan_or_inf = ~np.isfinite(result).all(axis=-1)
        if np.any(nan_or_inf):
            corrupt_indices = set(np.where(nan_or_inf)[0])
            log.warning("corrupted_clip_embeddings_detected", count=len(corrupt_indices))
            clean_valid_indices: list[int] = []
            clean_rows: list[np.ndarray] = []
            for i, orig_idx in enumerate(valid_indices):
                if i in corrupt_indices:
                    failed_indices.append(orig_idx)
                else:
                    clean_valid_indices.append(orig_idx)
                    clean_rows.append(result[i])
            valid_indices = clean_valid_indices
            if clean_rows:
                result = np.ascontiguousarray(np.stack(clean_rows, axis=0), dtype=np.float32)
            else:
                cfg_obj = getattr(clip_model, "config", None)
                empty_dim = getattr(cfg_obj, "projection_dim", 768) if cfg_obj else 768
                return np.empty((0, empty_dim), dtype=np.float32), [], failed_indices

        log.info(
            "embeddings_generated",
            total_valid=result.shape[0],
            total_failed=len(failed_indices),
            dim=result.shape[1],
        )
        return result, valid_indices, failed_indices

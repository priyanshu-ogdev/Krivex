"""Stage 8: Encoding — produce Z-Image latents and control maps.

(Formerly "Tri-Path" — a Qwen-Image-Edit-2511 latent branch was removed
here; that model now ships frozen. See the branch-removal comment below
and s08_5_dpo_encoding.py for where Z-Image-Turbo's DPO-specific encoding
lives instead. CPU preprocessing feeds a bounded queue while the VAE
encodes prior batches, keeping memory bounded without serializing CPU/GPU work.)
"""

import asyncio
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, ClassVar

import torch
from PIL import Image as PILImage, UnidentifiedImageError
from safetensors import safe_open
from safetensors.torch import save_file

from data_forge.config import PipelineConfig
from data_forge.logging_setup import get_logger
from data_forge.manifest import Manifest, ManifestRecord
from data_forge.orchestrator import register_stage
from data_forge.stages.base import Stage, StageResult
from data_forge.utils.image_utils import (
    image_to_tensor,
    load_image,
    normalize_for_vae,
    pad_to_multiple,
    resize_for_model,
    to_normalized_rgb,
)
from data_forge.utils.path_safety import resolve_data_path

try:
    import cv2
    import numpy as np
    _HAS_OPENCV = True
except ImportError:
    cv2 = None
    np = None
    _HAS_OPENCV = False

log = get_logger("stages.s08")


_VERTICAL_WEB_UI_DATASETS = frozenset({"figma2code"})
# Keep aligned 1:1 with training/src/krivex_training/polish/qwen_buckets.py::SWEET_SPOT_UI_BUCKETS
_QWEN_ASPECT_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (768, 1376),
    (800, 1280),
    (896, 1184),
    (832, 1248),
    (1184, 896),
    (1216, 864),
    (1248, 832),
    (1376, 768),
    (1504, 672),
    (1664, 640),
    (672, 1536),
)


def _pick_qwen_bucket(h: int, w: int) -> tuple[int, int]:
    """Select closest Qwen-Image-2.1 12-bucket (height, width) via symmetric log-aspect distance."""
    aspect = max(1, h) / max(1, w)
    return min(_QWEN_ASPECT_BUCKETS, key=lambda bh_bw: abs(math.log(aspect / (bh_bw[0] / bh_bw[1]))))


def _sanitize_control_layout(value: Any) -> Any:
    """Strip literal '[REDACTED]' markers from serialized structure_output in control_tokens JSON."""
    from data_forge.utils.structure_converter import _strip_redaction_markers

    if isinstance(value, str):
        return _strip_redaction_markers(value)
    if isinstance(value, list):
        return [_sanitize_control_layout(v) for v in value]
    if isinstance(value, dict):
        return {k: _sanitize_control_layout(v) for k, v in value.items()}
    return value


def _prepare_qwen_rgba_pair(
    target_img: PILImage.Image,
    cond_img: PILImage.Image | None,
    bucket_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cover-resize & center-crop RGBA target (+ optional condition) cleanly to `[4, 1, H, W]` in `[-1, 1]`."""
    bh, bw = bucket_hw

    def _fit_rgba(im: PILImage.Image, *, is_wireframe: bool) -> torch.Tensor:
        rgba = im if im.mode == "RGBA" else im.convert("RGBA")
        iw, ih = rgba.size
        scale = max(bh / max(1, ih), bw / max(1, iw))
        nw = max(bw, round(iw * scale))
        nh = max(bh, round(ih * scale))
        if nw == iw and nh == ih:
            resized = rgba
        elif is_wireframe:
            resized = rgba.resize((nw, nh), PILImage.Resampling.BICUBIC)
        elif scale < 1.0:
            resized = rgba.resize((nw, nh), PILImage.Resampling.LANCZOS)
        else:
            resized = rgba.resize((nw, nh), PILImage.Resampling.BICUBIC)
        left = max(0, (nw - bw) // 2)
        top = max(0, (nh - bh) // 2)
        cropped = resized.crop((left, top, left + bw, top + bh))
        try:
            t = normalize_for_vae(image_to_tensor(cropped)).unsqueeze(1)  # [4, 1, H, W]
        finally:
            if resized is not rgba:
                resized.close()
            cropped.close()
            if rgba is not im:
                rgba.close()
        return t

    tgt_tensor = _fit_rgba(target_img, is_wireframe=False)
    cond_tensor = _fit_rgba(cond_img, is_wireframe=True) if cond_img is not None else None
    return tgt_tensor, cond_tensor


@register_stage("s08_encoding")
class EncodingStage(Stage):
    name = "s08_encoding"
    requires: ClassVar[tuple[str, ...]] = ("s07_routing",)

    async def run(self, manifest: Manifest, config: PipelineConfig,
                  record_ids: list[str], engine: Any | None = None) -> StageResult:
        started_at = time.monotonic()
        result = StageResult(stage_name=self.name)

        records = manifest.get_records_by_ids(record_ids)
        records = [
            r for r in records
            if r.status in ("routed", "encoded")
            and getattr(r, "safety_tier", None) not in ("unsafe", "borderline")
        ]
        if not records:
            return result
        if engine is None:
            raise RuntimeError("s08_encoding requires an active encoder session")

        # Group records by target Qwen aspect bucket so each preprocessing window packs
        # uniform shapes into full GPU VAE batches instead of splitting across 10+ buckets.
        records.sort(
            key=lambda r: (
                _pick_qwen_bucket(int(r.image_height), int(r.image_width))
                if (getattr(r, "image_height", None) and getattr(r, "image_width", None))
                else (0, 0),
                r.id,
            )
        )

        # Storage check before encoding
        from data_forge.data.storage import StorageManager
        storage = StorageManager(config)
        mid_check = storage.mid_flight_check()
        if not mid_check["safe"]:
            log.error("storage_unsafe_for_encoding", **mid_check)
            raise RuntimeError(f"Insufficient storage for encoding: {mid_check}")

        paths = config.paths.resolve(config.data_root) if config.paths else config.resolved_paths
        paths["latents_zimage"].mkdir(parents=True, exist_ok=True)
        paths["control_tokens"].mkdir(parents=True, exist_ok=True)
        paths.get("wireframes", config.data_root / "processed" / "wireframes").mkdir(parents=True, exist_ok=True)
        processed = failed = 0
        total_bytes = 0

        def _rel(p: Path) -> str:
            try:
                return p.relative_to(config.data_root).as_posix()
            except ValueError:
                return p.as_posix()

        from data_forge.utils import structure_converter as _struct_conv
        from data_forge.utils.wireframe_renderer import RENDERER_SPEC_HASH

        stage_cfg = config.get_stage("s08_encoding")
        canny_low = stage_cfg.get("canny_low_threshold", 50)
        canny_high = stage_cfg.get("canny_high_threshold", 150)
        max_enc_size = stage_cfg.get("max_encoding_resolution", 1024)
        max_aspect_ratio = stage_cfg.get("max_aspect_ratio", 2.5)
        encoders_map = getattr(config, "encoders", {}) or {}
        encode_zimage = bool(stage_cfg.get("encode_zimage_latents", True)) and (
            not encoders_map or "z_image_vae" in encoders_map
        )
        encode_qwen = bool(stage_cfg.get("encode_qwen_latents", True)) and (
            "qwen_image_vae" in encoders_map
        )
        if not encode_zimage and not encode_qwen:
            encode_zimage = True

        if encode_qwen:
            paths.setdefault("latents_qwen", config.data_root / "processed" / "latents_qwen")
            paths["latents_qwen"].mkdir(parents=True, exist_ok=True)

        encoder_spec = encoders_map.get("z_image_vae")
        qwen_encoder_spec = encoders_map.get("qwen_image_vae")
        stage_fingerprint_data = {
            "stage_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "renderer_hash": RENDERER_SPEC_HASH,
            "converter_hash": hashlib.sha256(Path(_struct_conv.__file__).read_bytes()).hexdigest(),
            "encoder": vars(encoder_spec) if (encode_zimage and encoder_spec is not None) else None,
            "qwen_encoder": vars(qwen_encoder_spec) if (encode_qwen and qwen_encoder_spec is not None) else None,
            "encode_zimage": encode_zimage,
            "encode_qwen": encode_qwen,
            "qwen_buckets": _QWEN_ASPECT_BUCKETS if encode_qwen else None,
            "max_encoding_resolution": max_enc_size,
            "max_aspect_ratio": max_aspect_ratio,
            "vertical_web_ui_max_aspect_ratio": 4.0,
            "canny_low_threshold": canny_low,
            "canny_high_threshold": canny_high,
            "canny_pre_pad": True,
            "pad_mode": "edge",
            "latent_mode": "posterior_mode_normalized",
            "opencv_version": getattr(cv2, "__version__", None) if _HAS_OPENCV else None,
        }
        def _atomic_json(path: Path, data: dict[str, Any]) -> None:
            temp_path = path.with_name(f".{path.name}.tmp")
            try:
                temp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                os.replace(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)

        def _atomic_latent(
            path: Path,
            tensors: dict[str, torch.Tensor],
            input_fingerprint: str,
            extra_metadata: dict[str, str] | None = None,
        ) -> None:
            for name, tensor in tensors.items():
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Corrupted tensor '{name}': contains NaN or Inf values")
            meta = {"input_fingerprint": input_fingerprint}
            if extra_metadata:
                meta.update(extra_metadata)
            temp_path = path.with_name(f".{path.name}.tmp")
            try:
                save_file(
                    tensors,
                    str(temp_path),
                    metadata=meta,
                )
                os.replace(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)

        def _record_fingerprint(rec: ManifestRecord, img_path: Path) -> str:
            stat = img_path.stat()
            data = {
                "stage": stage_fingerprint,
                "image_path": _rel(img_path),
                "image_size": stat.st_size,
                "image_mtime_ns": stat.st_mtime_ns,
                "structure_output": rec.structure_output,
                "ocr_output": getattr(rec, "ocr_output", None),
            }
            return hashlib.sha256(
                json.dumps(data, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        def _verify_image_readable(path: Path) -> bool:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
            try:
                with PILImage.open(path) as chk:
                    chk.verify()
                return True
            except Exception:
                return False

        def _zimage_cache_valid(z_path: Path, fingerprint: str) -> bool:
            if not z_path.is_file() or z_path.stat().st_size <= 0:
                return False
            try:
                with safe_open(str(z_path), framework="pt", device="cpu") as latent_file:
                    metadata = latent_file.metadata() or {}
                    if metadata.get("input_fingerprint") != fingerprint or "latent" not in latent_file.keys():
                        return False
                    if not torch.isfinite(latent_file.get_tensor("latent")).all():
                        log.warning("cached_latent_corrupted_nan_inf", record_id=z_path.stem)
                        return False
                return True
            except Exception:
                return False

        def _qwen_cache_valid(q_path: Path, has_cond: bool, fingerprint: str) -> bool:
            if not q_path.is_file() or q_path.stat().st_size <= 0:
                return False
            try:
                with safe_open(str(q_path), framework="pt", device="cpu") as qf:
                    metadata = qf.metadata() or {}
                    keys = set(qf.keys())
                    if metadata.get("input_fingerprint") != fingerprint or "target_latent" not in keys:
                        return False
                    if has_cond and "condition_latent" not in keys:
                        return False
                    if not torch.isfinite(qf.get_tensor("target_latent")).all():
                        return False
                    if "condition_latent" in keys and not torch.isfinite(qf.get_tensor("condition_latent")).all():
                        return False
                return True
            except Exception:
                return False

        def _control_cache_valid(rec: ManifestRecord, control_path: Path, edges_path: Path, wireframe_path: Path) -> bool:
            if not control_path.is_file() or control_path.stat().st_size <= 0:
                return False
            try:
                control_data = json.loads(control_path.read_text(encoding="utf-8"))
                if control_data.get("record_id") != rec.id:
                    return False
                edge_path = control_data.get("canny_edges_path")
                if edge_path and (edge_path != _rel(edges_path) or not edges_path.is_file()):
                    return False
                if getattr(rec, "domain", None) == "ui_first":
                    if control_data.get("wireframe_renderer_hash") != RENDERER_SPEC_HASH:
                        return False
                    if wireframe_path.is_file() and not _verify_image_readable(wireframe_path):
                        return False
                return True
            except Exception as error:
                log.warning("invalid_encoding_cache", record_id=rec.id, error=str(error))
                return False

        # Pre-load configured VAEs to avoid worker race conditions
        enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if enc_dev == "cuda":
            bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            enc_dtype = torch.bfloat16 if bf16_ok else torch.float16
        else:
            enc_dtype = torch.float32

        z_vae = None
        vae_scale = None
        vae_shift = 0.0
        latent_meta_tags: dict[str, str] = {"latent_mode": "mode", "latent_normalized": "false"}
        if encode_zimage:
            try:
                z_vae = engine.get_encoder("z_image_vae")
            except Exception as e:
                log.error("vae_load_failed", error=str(e))
                raise RuntimeError("Failed to load the required Z-Image VAE encoder") from e
            vae_cfg = getattr(z_vae, "config", None)
            raw_scale = getattr(vae_cfg, "scaling_factor", None) if vae_cfg is not None else None
            raw_shift = getattr(vae_cfg, "shift_factor", None) if vae_cfg is not None else None
            vae_scale = float(raw_scale) if isinstance(raw_scale, (int, float)) else None
            vae_shift = float(raw_shift) if isinstance(raw_shift, (int, float)) else 0.0
            latent_meta_tags["latent_normalized"] = "true" if vae_scale is not None else "false"
            if vae_scale is not None:
                latent_meta_tags["scaling_factor"] = str(vae_scale)
                latent_meta_tags["shift_factor"] = str(vae_shift)

        q_vae = None
        q_mean_t = None
        q_inv_std_t = None
        qwen_meta_tags: dict[str, str] = {"latent_mode": "mode", "latent_normalized": "false"}
        if encode_qwen:
            try:
                q_vae = engine.get_encoder("qwen_image_vae")
            except Exception as e:
                log.error("qwen_vae_load_failed", error=str(e))
                raise RuntimeError("Failed to load the configured Qwen-Image-2.1 VAE encoder") from e
            q_cfg = getattr(q_vae, "config", None)
            raw_q_mean = getattr(q_cfg, "latents_mean", None) if q_cfg is not None else None
            raw_q_std = getattr(q_cfg, "latents_std", None) if q_cfg is not None else None
            if (
                isinstance(raw_q_mean, (list, tuple))
                and isinstance(raw_q_std, (list, tuple))
                and len(raw_q_mean) == len(raw_q_std)
                and len(raw_q_std) > 0
            ):
                q_mean_raw = torch.tensor(raw_q_mean, dtype=torch.float32)
                q_std_raw = torch.tensor(raw_q_std, dtype=torch.float32)
                if not (
                    torch.isfinite(q_mean_raw).all()
                    and torch.isfinite(q_std_raw).all()
                    and (q_std_raw.abs() > 1e-8).all()
                ):
                    raise ValueError(
                        "Invalid Qwen VAE latents_mean/latents_std normalization stats (non-finite or zero std)"
                    )
                q_mean_t = q_mean_raw.view(1, -1, 1, 1, 1)
                q_inv_std_t = 1.0 / q_std_raw.view(1, -1, 1, 1, 1)
                qwen_meta_tags["latent_normalized"] = "true"
            z_dim_cfg = getattr(q_cfg, "z_dim", None) if q_cfg is not None else None
            if z_dim_cfg is not None:
                qwen_meta_tags["z_dim"] = str(z_dim_cfg)
            qwen_meta_tags["scale_factor_spatial"] = str(
                getattr(q_cfg, "scale_factor_spatial", 16) if q_cfg is not None else 16
            )

        def _extract_deterministic_latent(vae_out: Any) -> torch.Tensor:
            dist = getattr(vae_out, "latent_dist", None)
            if dist is not None and callable(getattr(dist, "mode", None)):
                raw_lat = dist.mode()
            elif dist is not None and isinstance(getattr(dist, "mean", None), torch.Tensor):
                raw_lat = dist.mean
            else:
                raw_lat = dist.sample()
            if vae_scale is not None:
                raw_lat = (raw_lat - vae_shift) * vae_scale
            return raw_lat.cpu()

        def _extract_qwen_latent(vae_out: Any) -> torch.Tensor:
            dist = getattr(vae_out, "latent_dist", None)
            if dist is not None and callable(getattr(dist, "mode", None)):
                raw_lat = dist.mode()
            elif dist is not None and isinstance(getattr(dist, "mean", None), torch.Tensor):
                raw_lat = dist.mean
            else:
                raw_lat = dist.sample()
            raw_lat_cpu = raw_lat.cpu()
            if q_mean_t is not None and q_inv_std_t is not None:
                orig_dtype = raw_lat_cpu.dtype
                raw_lat_cpu = ((raw_lat_cpu.float() - q_mean_t) * q_inv_std_t).to(dtype=orig_dtype)
            return raw_lat_cpu

        vae_batch_size = stage_cfg.get("vae_batch_size", 16 if enc_dev == "cuda" else 4)
        if vae_batch_size < 1:
            raise ValueError("s08_encoding.vae_batch_size must be at least 1")

        if enc_dev == "cuda" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        stage_fingerprint_data["vae_batch_size"] = vae_batch_size
        stage_fingerprint_data["device"] = enc_dev
        stage_fingerprint_data["dtype"] = str(enc_dtype)
        stage_fingerprint = hashlib.sha256(
            json.dumps(stage_fingerprint_data, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        def _preprocess_record(rec: ManifestRecord) -> dict[str, Any]:
            try:
                z_path = paths["latents_zimage"] / f"{rec.id}.safetensors"
                q_path = paths.get("latents_qwen", config.data_root / "processed" / "latents_qwen") / f"{rec.id}.safetensors"
                control_path = paths["control_tokens"] / f"{rec.id}.json"
                edges_path = paths["control_tokens"] / f"{rec.id}_edges.png"
                if not rec.scrubbed_image_path:
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": "No scrubbed_image_path (PII scrub missing/failed)",
                        "exclusion_reason": "pii_scrub_missing",
                    }

                img_path = resolve_data_path(config.data_root, rec.scrubbed_image_path)
                if not img_path.is_file():
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": "Image missing",
                        "exclusion_reason": "image_missing",
                    }
                fingerprint = _record_fingerprint(rec, img_path)
                wireframes_dir = paths.get("wireframes", config.data_root / "processed" / "wireframes")
                wireframe_path = wireframes_dir / f"{rec.id}.png"

                control_ok = _control_cache_valid(rec, control_path, edges_path, wireframe_path)
                z_ok = (not encode_zimage) or _zimage_cache_valid(z_path, fingerprint)

                has_cond_spec = getattr(rec, "domain", None) == "ui_first" and (
                    (isinstance(getattr(rec, "structure_output", None), dict) and bool(getattr(rec, "structure_output", {}).get("elements")))
                    or (isinstance(getattr(rec, "ocr_output", None), dict) and bool(getattr(rec, "ocr_output", {}).get("text_regions")))
                )
                wf_valid = _verify_image_readable(wireframe_path) if wireframe_path.is_file() else False

                encoding_paths: dict[str, str] = {}
                record_bytes = 0

                if control_ok:
                    encoding_paths["control_map"] = _rel(control_path)
                    record_bytes += control_path.stat().st_size
                    control_data = json.loads(control_path.read_text(encoding="utf-8"))
                    if control_data.get("canny_edges_path"):
                        encoding_paths["canny_edges"] = _rel(edges_path)
                        record_bytes += edges_path.stat().st_size
                    if wf_valid:
                        encoding_paths["condition_image"] = _rel(wireframe_path)
                        record_bytes += wireframe_path.stat().st_size
                    elif has_cond_spec:
                        try:
                            from data_forge.utils.wireframe_renderer import synthesize_record_wireframe
                            out_wf = synthesize_record_wireframe(rec, config, output_path=wireframe_path)
                            if out_wf and out_wf.is_file():
                                encoding_paths["condition_image"] = _rel(out_wf)
                                record_bytes += out_wf.stat().st_size
                                wf_valid = True
                        except Exception as e:
                            log.warning("wireframe_synthesis_failed", record_id=rec.id, error=str(e))

                q_ok = (not encode_qwen) or _qwen_cache_valid(q_path, wf_valid, fingerprint)
                if control_ok and z_ok and q_ok:
                    if encode_zimage and z_path.is_file():
                        encoding_paths["z_image_latent"] = _rel(z_path)
                        record_bytes += z_path.stat().st_size
                    if encode_qwen and q_path.is_file():
                        encoding_paths["qwen_image_latent"] = _rel(q_path)
                        record_bytes += q_path.stat().st_size
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "encoded",
                        "encoding_paths": encoding_paths,
                        "bytes": record_bytes,
                    }

                try:
                    image = load_image(img_path, preserve_alpha=True)
                except UnidentifiedImageError:
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": "Corrupt image",
                        "exclusion_reason": "image_corrupt",
                    }
                except Exception as e:
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "excluded_failed",
                        "reason": f"Image load error: {e}",
                        "exclusion_reason": "image_error",
                    }

                w, h = image.size
                ds_max_aspect = (
                    max(max_aspect_ratio, 4.0)
                    if getattr(rec, "source_dataset", None) in _VERTICAL_WEB_UI_DATASETS
                    else max_aspect_ratio
                )
                if max(w, h) / max(min(w, h), 1) > ds_max_aspect:
                    image.close()
                    return {
                        "type": "done",
                        "id": rec.id,
                        "status": "excluded_low_quality",
                        "reason": f"Extreme aspect ratio: {w}x{h} (>{ds_max_aspect}:1)",
                        "exclusion_reason": "extreme_aspect_ratio",
                    }

                if not control_ok:
                    encoding_paths = {}
                    record_bytes = 0
                    z_prep_img = None
                    if encode_zimage:
                        z_rgb = image if image.mode == "RGB" else to_normalized_rgb(image)
                        z_prep_img = resize_for_model(z_rgb, max_size=max_enc_size)
                        if z_rgb is not image and z_rgb is not z_prep_img:
                            z_rgb.close()
                    try:
                        control_data: dict[str, Any] = {
                            "layout": _sanitize_control_layout(rec.structure_output),
                            "record_id": rec.id,
                        }
                        edges_rel_path = None
                        if encode_zimage and z_prep_img is not None:
                            if _HAS_OPENCV:
                                try:
                                    img_array = np.array(z_prep_img.convert("L"))
                                    edges = cv2.Canny(img_array, canny_low, canny_high)
                                    temp_edges_path = edges_path.with_name(f".{edges_path.name}.tmp")
                                    edges_im = PILImage.fromarray(edges)
                                    try:
                                        edges_im.save(temp_edges_path, format="PNG")
                                        os.replace(temp_edges_path, edges_path)
                                    finally:
                                        edges_im.close()
                                        temp_edges_path.unlink(missing_ok=True)
                                    edges_rel_path = _rel(edges_path)
                                    record_bytes += edges_path.stat().st_size
                                except Exception as e:
                                    log.warning("canny_compute_failed", record_id=rec.id, error=str(e))
                            else:
                                log.warning("canny_skipped_no_opencv", record_id=rec.id, note="opencv-python-headless not installed")

                        control_data["canny_edges_path"] = edges_rel_path
                        control_data["canny_thresholds"] = [canny_low, canny_high] if encode_zimage else None
                        control_data["wireframe_renderer_hash"] = RENDERER_SPEC_HASH

                        _atomic_json(control_path, control_data)
                        encoding_paths["control_map"] = _rel(control_path)
                        if edges_rel_path:
                            encoding_paths["canny_edges"] = edges_rel_path
                        record_bytes += control_path.stat().st_size
                    except Exception as e:
                        log.warning("control_map_failed", record_id=rec.id, error=str(e))

                    if has_cond_spec:
                        try:
                            from data_forge.utils.wireframe_renderer import synthesize_record_wireframe
                            out_wf = synthesize_record_wireframe(rec, config, output_path=wireframe_path)
                            if out_wf and out_wf.is_file():
                                encoding_paths["condition_image"] = _rel(out_wf)
                                record_bytes += out_wf.stat().st_size
                                wf_valid = True
                        except Exception as e:
                            log.warning("wireframe_synthesis_failed", record_id=rec.id, error=str(e))
                else:
                    if encode_zimage and not z_ok:
                        z_rgb = image if image.mode == "RGB" else to_normalized_rgb(image)
                        z_prep_img = resize_for_model(z_rgb, max_size=max_enc_size)
                        if z_rgb is not image and z_rgb is not z_prep_img:
                            z_rgb.close()
                    else:
                        z_prep_img = None

                z_tensor = None
                z_res_wh = None
                if encode_zimage:
                    if z_ok and z_path.is_file():
                        encoding_paths["z_image_latent"] = _rel(z_path)
                        record_bytes += z_path.stat().st_size
                    elif z_prep_img is not None:
                        padded_img = pad_to_multiple(z_prep_img, 32, pad_mode="edge")
                        z_res_wh = (padded_img.width, padded_img.height)
                        z_tensor = normalize_for_vae(image_to_tensor(padded_img))
                        if padded_img is not z_prep_img:
                            padded_img.close()
                if z_prep_img is not None and z_prep_img is not image:
                    z_prep_img.close()

                q_tgt_tensor = None
                q_cond_tensor = None
                q_bucket_hw = None
                if encode_qwen:
                    if q_ok and q_path.is_file():
                        encoding_paths["qwen_image_latent"] = _rel(q_path)
                        record_bytes += q_path.stat().st_size
                    else:
                        q_bucket_hw = _pick_qwen_bucket(h, w)
                        cond_im = load_image(wireframe_path) if wf_valid else None
                        try:
                            q_tgt_tensor, q_cond_tensor = _prepare_qwen_rgba_pair(image, cond_im, q_bucket_hw)
                        finally:
                            if cond_im is not None:
                                cond_im.close()

                image.close()
                return {
                    "type": "needs_vae",
                    "id": rec.id,
                    "tensor": z_tensor,
                    "resolution": z_res_wh,
                    "z_path": z_path,
                    "q_target_tensor": q_tgt_tensor,
                    "q_condition_tensor": q_cond_tensor,
                    "qwen_bucket": q_bucket_hw,
                    "q_path": q_path,
                    "encoding_paths": encoding_paths,
                    "record_bytes": record_bytes,
                    "input_fingerprint": fingerprint,
                }

            except Exception as e:
                log.error("encoding_failed", record_id=rec.id, error=str(e))
                return {
                    "type": "done",
                    "id": rec.id,
                    "status": "excluded_failed",
                    "reason": f"Encoding error: {e}",
                    "exclusion_reason": "encoding_error",
                }

        window_size = max(16, min(128, vae_batch_size * 2))
        max_workers = min(32, max(4, multiprocessing.cpu_count()))

        def _encode_preprocessed_window(
            prep_results: list[dict[str, Any]],
        ) -> tuple[list[dict[str, Any]], int, int, int]:
            window_updates: list[dict[str, Any]] = []
            window_processed = window_failed = window_bytes = 0
            needs_zimage_by_res: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            needs_qwen_by_bucket: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            pending_items: list[dict[str, Any]] = []

            for res in prep_results:
                if res["type"] == "done":
                    item: dict[str, Any] = {
                        "id": res["id"],
                        "new_status": res["status"],
                    }
                    if res["status"] == "encoded":
                        item["encoding_paths"] = res["encoding_paths"]
                        window_processed += 1
                        window_bytes += res["bytes"]
                    else:
                        item["reason"] = res.get("reason")
                        item["exclusion_reason"] = res.get("exclusion_reason")
                        window_failed += 1
                    window_updates.append(item)
                else:
                    pending_items.append(res)
                    if res.get("tensor") is not None and res.get("resolution") is not None:
                        needs_zimage_by_res[res["resolution"]].append(res)
                    if res.get("q_target_tensor") is not None and res.get("qwen_bucket") is not None:
                        needs_qwen_by_bucket[res["qwen_bucket"]].append(res)

            if encode_zimage and z_vae is not None:
                # Cap RGB 8x VAE batches at 16 by default to avoid WDDM/VRAM spillover on 48GB GPUs.
                z_batch_cap = max(1, min(vae_batch_size, int(stage_cfg.get("zimage_vae_batch_size", 16))))
                for res_items in needs_zimage_by_res.values():
                    for b_start in range(0, len(res_items), z_batch_cap):
                        batch = res_items[b_start : b_start + z_batch_cap]
                        batch_tensor = torch.stack([item["tensor"] for item in batch])
                        if enc_dev == "cuda":
                            batch_tensor = batch_tensor.pin_memory()
                        batch_tensor = batch_tensor.to(enc_dev, dtype=enc_dtype, non_blocking=True)
                        try:
                            with torch.inference_mode():
                                if enc_dev == "cuda":
                                    with torch.autocast(device_type="cuda", dtype=enc_dtype):
                                        batch_latents = _extract_deterministic_latent(z_vae.encode(batch_tensor))
                                else:
                                    batch_latents = _extract_deterministic_latent(z_vae.encode(batch_tensor))
                            del batch_tensor
                            for item, latent in zip(batch, batch_latents, strict=True):
                                try:
                                    _atomic_latent(
                                        item["z_path"],
                                        {"latent": latent.unsqueeze(0).contiguous()},
                                        item["input_fingerprint"],
                                        latent_meta_tags,
                                    )
                                    item["encoding_paths"]["z_image_latent"] = _rel(item["z_path"])
                                    item["record_bytes"] += item["z_path"].stat().st_size
                                except Exception as write_err:
                                    log.warning("latent_save_failed", record_id=item["id"], error=str(write_err))
                                    item["error"] = str(write_err)
                                finally:
                                    item.pop("tensor", None)
                        except Exception as batch_error:
                            log.warning("z_image_batch_encode_fallback", batch_size=len(batch), error=str(batch_error))
                            if "batch_tensor" in locals():
                                del batch_tensor
                            if enc_dev == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            for item in batch:
                                try:
                                    single_tensor = item["tensor"].unsqueeze(0).to(enc_dev, dtype=enc_dtype)
                                    with torch.inference_mode():
                                        if enc_dev == "cuda":
                                            with torch.autocast(device_type="cuda", dtype=enc_dtype):
                                                single_latent = _extract_deterministic_latent(z_vae.encode(single_tensor))
                                        else:
                                            single_latent = _extract_deterministic_latent(z_vae.encode(single_tensor))
                                    del single_tensor
                                    _atomic_latent(
                                        item["z_path"],
                                        {"latent": single_latent.contiguous()},
                                        item["input_fingerprint"],
                                        latent_meta_tags,
                                    )
                                    item["encoding_paths"]["z_image_latent"] = _rel(item["z_path"])
                                    item["record_bytes"] += item["z_path"].stat().st_size
                                except Exception as error:
                                    log.warning("z_image_encode_failed", record_id=item["id"], error=str(error))
                                    item["error"] = str(error)
                                finally:
                                    item.pop("tensor", None)

            if encode_qwen and q_vae is not None:
                # Live RTX 6000 Ada telemetry: BS=8 peaks at 20.0 GB (8.8 img/s), whereas BS=32 spills 73.2 GB (0.5 img/s).
                q_batch_cap = max(1, min(vae_batch_size, int(stage_cfg.get("qwen_vae_batch_size", 8))))
                for bucket_hw, b_items in needs_qwen_by_bucket.items():
                    bh, bw = bucket_hw
                    per_bucket_tags = {
                        **qwen_meta_tags,
                        "bucket_height": str(bh),
                        "bucket_width": str(bw),
                    }
                    for b_start in range(0, len(b_items), q_batch_cap):
                        batch = b_items[b_start : b_start + q_batch_cap]
                        batch_tgt = torch.stack([it["q_target_tensor"] for it in batch])
                        cond_indices = [i for i, it in enumerate(batch) if it.get("q_condition_tensor") is not None]
                        if enc_dev == "cuda":
                            batch_tgt = batch_tgt.pin_memory()
                        batch_tgt = batch_tgt.to(enc_dev, dtype=enc_dtype, non_blocking=True)
                        batch_cond = None
                        if cond_indices:
                            batch_cond = torch.stack([batch[i]["q_condition_tensor"] for i in cond_indices])
                            if enc_dev == "cuda":
                                batch_cond = batch_cond.pin_memory()
                            batch_cond = batch_cond.to(enc_dev, dtype=enc_dtype, non_blocking=True)
                        try:
                            with torch.inference_mode():
                                if enc_dev == "cuda":
                                    with torch.autocast(device_type="cuda", dtype=enc_dtype):
                                        tgt_lats = _extract_qwen_latent(q_vae.encode(batch_tgt))
                                        cond_lats = _extract_qwen_latent(q_vae.encode(batch_cond)) if batch_cond is not None else None
                                else:
                                    tgt_lats = _extract_qwen_latent(q_vae.encode(batch_tgt))
                                    cond_lats = _extract_qwen_latent(q_vae.encode(batch_cond)) if batch_cond is not None else None
                            del batch_tgt
                            cond_by_pos: dict[int, torch.Tensor] = {}
                            if cond_lats is not None:
                                for c_idx, orig_pos in enumerate(cond_indices):
                                    cond_by_pos[orig_pos] = cond_lats[c_idx : c_idx + 1]
                                del batch_cond

                            for pos, item in enumerate(batch):
                                try:
                                    tensors_to_save = {"target_latent": tgt_lats[pos : pos + 1].contiguous()}
                                    if pos in cond_by_pos:
                                        tensors_to_save["condition_latent"] = cond_by_pos[pos].contiguous()
                                    _atomic_latent(
                                        item["q_path"],
                                        tensors_to_save,
                                        item["input_fingerprint"],
                                        per_bucket_tags,
                                    )
                                    item["encoding_paths"]["qwen_image_latent"] = _rel(item["q_path"])
                                    item["record_bytes"] += item["q_path"].stat().st_size
                                except Exception as write_err:
                                    log.warning("qwen_latent_save_failed", record_id=item["id"], error=str(write_err))
                                    item["error"] = str(write_err)
                                finally:
                                    item.pop("q_target_tensor", None)
                                    item.pop("q_condition_tensor", None)
                        except Exception as batch_error:
                            log.warning("qwen_batch_encode_fallback", batch_size=len(batch), error=str(batch_error))
                            if "batch_tgt" in locals():
                                del batch_tgt
                            if batch_cond is not None:
                                del batch_cond
                            if enc_dev == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            for item in batch:
                                try:
                                    s_tgt = item["q_target_tensor"].unsqueeze(0).to(enc_dev, dtype=enc_dtype)
                                    has_c = item.get("q_condition_tensor") is not None
                                    s_cond = item["q_condition_tensor"].unsqueeze(0).to(enc_dev, dtype=enc_dtype) if has_c else None
                                    with torch.inference_mode():
                                        if enc_dev == "cuda":
                                            with torch.autocast(device_type="cuda", dtype=enc_dtype):
                                                t_lat = _extract_qwen_latent(q_vae.encode(s_tgt))
                                                c_lat = _extract_qwen_latent(q_vae.encode(s_cond)) if s_cond is not None else None
                                        else:
                                            t_lat = _extract_qwen_latent(q_vae.encode(s_tgt))
                                            c_lat = _extract_qwen_latent(q_vae.encode(s_cond)) if s_cond is not None else None
                                    del s_tgt
                                    if s_cond is not None:
                                        del s_cond
                                    tensors_to_save = {"target_latent": t_lat.contiguous()}
                                    if c_lat is not None:
                                        tensors_to_save["condition_latent"] = c_lat.contiguous()
                                    _atomic_latent(
                                        item["q_path"],
                                        tensors_to_save,
                                        item["input_fingerprint"],
                                        per_bucket_tags,
                                    )
                                    item["encoding_paths"]["qwen_image_latent"] = _rel(item["q_path"])
                                    item["record_bytes"] += item["q_path"].stat().st_size
                                except Exception as error:
                                    log.warning("qwen_encode_failed", record_id=item["id"], error=str(error))
                                    item["error"] = str(error)
                                finally:
                                    item.pop("q_target_tensor", None)
                                    item.pop("q_condition_tensor", None)

                    if enc_dev == "cuda" and torch.cuda.is_available():
                        try:
                            total_vram = int(torch.cuda.get_device_properties(0).total_memory)
                            if total_vram > 0 and torch.cuda.memory_reserved() >= int(0.65 * total_vram):
                                torch.cuda.empty_cache()
                        except Exception:
                            pass

            required_keys = {"control_map"}
            if encode_zimage:
                required_keys.add("z_image_latent")
            if encode_qwen:
                required_keys.add("qwen_image_latent")

            for item in pending_items:
                rec_item: dict[str, Any] = {"id": item["id"]}
                if not required_keys.issubset(item["encoding_paths"]):
                    rec_item.update({
                        "new_status": "excluded_failed",
                        "reason": item.get("error", "Required latent or control-map artifact was not produced"),
                        "exclusion_reason": "encoding_incomplete",
                    })
                    window_failed += 1
                else:
                    rec_item["new_status"] = "encoded"
                    rec_item["encoding_paths"] = item["encoding_paths"]
                    window_processed += 1
                    window_bytes += item["record_bytes"]
                window_updates.append(rec_item)

            return window_updates, window_processed, window_failed, window_bytes

        sentinel = object()
        input_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=window_size)
        output_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=max(16, min(64, vae_batch_size)))
        loop = asyncio.get_running_loop()
        updates: list[dict[str, Any]] = []

        async def _feed_records() -> None:
            for record in records:
                await input_queue.put(record)
            for _ in range(max_workers):
                await input_queue.put(sentinel)

        async def _preprocess_worker(
            executor: concurrent.futures.ThreadPoolExecutor,
        ) -> None:
            while True:
                record = await input_queue.get()
                if record is sentinel:
                    await output_queue.put(sentinel)
                    return
                try:
                    prepared = await loop.run_in_executor(executor, _preprocess_record, record)
                except Exception as error:
                    prepared = {
                        "type": "done",
                        "id": record.id,
                        "status": "excluded_failed",
                        "reason": f"Preprocessing worker failed: {error}",
                        "exclusion_reason": "encoding_preprocess_error",
                    }
                await output_queue.put(prepared)

        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as cpu_executor,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as gpu_executor,
        ):
            feed_task = asyncio.create_task(_feed_records())
            worker_tasks = [
                asyncio.create_task(_preprocess_worker(cpu_executor))
                for _ in range(max_workers)
            ]
            finished_workers = 0
            prep_window: list[dict[str, Any]] = []
            pending_gpu: asyncio.Future[tuple[list[dict[str, Any]], int, int, int]] | None = None

            async def _collect_pending_gpu() -> None:
                nonlocal pending_gpu, processed, failed, total_bytes
                if pending_gpu is None:
                    return
                encoded, window_processed, window_failed, window_bytes = await pending_gpu
                pending_gpu = None
                updates.extend(encoded)
                processed += window_processed
                failed += window_failed
                total_bytes += window_bytes
                if len(updates) >= 200:
                    manifest.bulk_update_records(updates, stage="encoding")
                    updates.clear()

            try:
                while finished_workers < max_workers:
                    prepared = await output_queue.get()
                    if prepared is sentinel:
                        finished_workers += 1
                        continue
                    prep_window.append(prepared)
                    if len(prep_window) < window_size and finished_workers < max_workers:
                        continue
                    if pending_gpu is not None:
                        await _collect_pending_gpu()
                    batch_snapshot = list(prep_window)
                    prep_window.clear()
                    pending_gpu = loop.run_in_executor(
                        gpu_executor, _encode_preprocessed_window, batch_snapshot
                    )

                await _collect_pending_gpu()
                if prep_window:
                    batch_snapshot = list(prep_window)
                    prep_window.clear()
                    pending_gpu = loop.run_in_executor(
                        gpu_executor, _encode_preprocessed_window, batch_snapshot
                    )
                    await _collect_pending_gpu()
                await feed_task
                await asyncio.gather(*worker_tasks)
            finally:
                if pending_gpu is not None and not pending_gpu.done():
                    await asyncio.gather(pending_gpu, return_exceptions=True)
                for task in [feed_task, *worker_tasks]:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(feed_task, *worker_tasks, return_exceptions=True)

        if updates:
            manifest.bulk_update_records(updates, stage="encoding")

        result.records_processed = processed
        result.records_failed = failed
        elapsed_seconds = time.monotonic() - started_at
        records_per_second = processed / elapsed_seconds if elapsed_seconds else 0.0
        result.metadata = {
            "total_bytes_written": total_bytes,
            "elapsed_seconds": elapsed_seconds,
            "records_per_second": records_per_second,
            "preprocess_workers": max_workers,
            "preprocess_window_size": window_size,
            "vae_batch_size": vae_batch_size,
        }
        log.info("encoding_complete", processed=processed, failed=failed,
                 bytes_written=total_bytes, gb_written=round(total_bytes / 1e9, 3),
                 elapsed_seconds=round(elapsed_seconds, 2),
                 records_per_second=round(records_per_second, 2),
                 preprocess_workers=max_workers, preprocess_window_size=window_size,
                 vae_batch_size=vae_batch_size)
        return result

"""Batched GPU NVMe shard precomputation for Qwen-Image-2.1 SFT DoRA.

Replaces Diffusers' in-RAM `prompt_embeds_cache` (which exceeds 300 GB host RAM
at 35k+ pairs) and BS=1 text encoding with:
1. Content-addressed deduplication across `resample_weight` replicates.
2. Crisp LANCZOS/BICUBIC paired cover-resize + deterministic center-crop over
   the calibrated 12-bucket UI sweet-spot manifold.
3. Stage A: Batched `AutoencoderKLQwenImage21` encoding of `(target, condition)`
   RGBA tensors (optionally reusing Stage 8 `latents_qwen` when bucket matches).
4. Stage B: Batched pairwise `Qwen3VL` vision-language encoding preserving the
   `transformers` 5.x `language_model.norm` input hook and exact `(text_start,
   text_end)` span for post-encoding CFG text dropout.
5. Atomic `.safetensors` shard storage on fast Linux NVMe ext4 (mmap-safe,
   resumable, ~2-4 GB host RAM at train time).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import re
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from safetensors import SafetensorError
from tqdm import tqdm

from .dora_sota import pii_detections_to_latent_mask
from .qwen_buckets import (
    SWEET_SPOT_UI_BUCKETS,
    format_buckets_string,
    parse_buckets_string,
    pick_bucket,
    resize_and_crop_pair,
)
from .qwen_trainer_contract import (
    DIFFUSERS_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    verify_diffusers_checkout,
)

log = logging.getLogger("krivex_training.polish.precompute_qwen_shards")

_FALLBACK_BLUR_MODIFIER = (
    r"(?:(?:semi-)?transparent|subtle|soft|heavy|light|privacy|gaussian|protective|pixelated)?\s*"
    r"(?:blur(?:red|ring)?(?:\s+(?:effect|overlay|filter|patch|region|area))?|pixelation|mosaic)"
)
_FALLBACK_PERSON_SUBJECT = (
    r"(?:(?:a|an|the|his|her|their|this|that|each|some|both|all|visible|lower|upper|entire|smiling|"
    r"person'?s|user'?s|woman'?s|man'?s|model'?s|subject'?s?|subjects'?|individual'?s|people'?s)\s+){0,4}"
    r"(?:faces?|portraits?|heads?|identit(?:y|ies)|features?)"
)
_FALLBACK_BLUR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"(?:,\s*(?:and|though|while|although|whereas|where|with|whose)\s+|;\s*|\bwhere\s+|\bwhose\s+|\bwith\s+)?"
        rf"(?:the\s+)?{_FALLBACK_PERSON_SUBJECT}\s+"
        rf"(?:(?:is|are|was|were|appears?|looks?|seems?)\s+)?"
        rf"(?:partially\s+|heavily\s+|intentionally\s+|completely\s+|slightly\s+)?"
        rf"(?:obscured|hidden|covered|concealed|masked)\s+by\s+"
        rf"(?:a\s+|an\s+)?(?:[\w-]+\s+){{0,3}}{_FALLBACK_BLUR_MODIFIER}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:,\s*(?:and|though|while|although|whereas|where|with|whose)\s+|;\s*|\bwith\s+)?"
        rf"{_FALLBACK_PERSON_SUBJECT}\s+"
        rf"(?:(?:is|are|was|were)\s+)?"
        rf"(?:partially\s+|heavily\s+|intentionally\s+|completely\s+)?"
        rf"(?:blurred(?:\s+out)?|pixelated|obscured)\s+for\s+(?:privacy|anonymity)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?(?:with\s+)?(?:a\s+|an\s+)?(?:[\w-]+\s+){0,2}"
        r"(?:privacy\s+blur|gaussian\s+blur|blurred\s+(?:overlay|effect|patch|area))\s+"
        r"(?:obscuring|covering|masking|hiding|over|applied\s+to)\s+"
        r"(?:the\s+|his\s+|her\s+|their\s+|a\s+)?"
        r"(?:faces?|portraits?|heads?|features?|identit(?:y|ies))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?(?:partially\s+|heavily\s+|intentionally\s+)?obscured\s+by\s+"
        r"(?:a\s+|an\s+)?(?:[\w-]+\s+){0,3}blur(?:ring)?(?:\s+(?:effect|overlay|filter|patch|region|area))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?\b(?:with\s+(?:a|an|his|her|their)\s+)?blurred[- ]out\s+"
        r"(?:faces?|portraits?|heads?|identit(?:y|ies))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|;\s*)?\b(?:whose\s+)?(?:faces?|portraits?|heads?|identit(?:y|ies))\s+"
        r"(?:is|are)\s+(?:partially\s+|completely\s+)?blurred(?:\s+out)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|;\s*)?\b(?:face\s+is\s+blurred|blurred\s+(?:out\s+)?for\s+privacy|privacy[- ]blurred(?:\s+face)?)\b",
        re.IGNORECASE,
    ),
)
_FALLBACK_REDACTED_RE = re.compile(
    r"(?:\b(?:reading|showing|displaying|labeled|saying|titled)\s+)?['\"]?\s*\[REDACTED\]\s*['\"]?",
    re.IGNORECASE,
)


def _clean_caption_for_training(text: Any, *, fallback: str = "") -> str:
    """Strip Stage 3.5 privacy-blur commentary and literal `[REDACTED]` tokens for training."""
    raw = str(text or "").strip()
    if not raw:
        return fallback
    try:
        from data_forge.utils.caption_hygiene import clean_training_caption

        return clean_training_caption(raw, fallback=fallback)
    except ImportError:
        cleaned = raw
        for pat in _FALLBACK_BLUR_PATTERNS:
            cleaned = pat.sub("", cleaned)
        cleaned = _FALLBACK_REDACTED_RE.sub("", cleaned)
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"([,;:])\s*([,.;:!?])", r"\2", cleaned)
        cleaned = re.sub(r"^[,;:\s-]+", "", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned or fallback


def _has_blur_commentary_or_redaction(text: str) -> bool:
    """Detect explicit `[REDACTED]` markers or blur commentary in replay prompts."""
    if not text:
        return False
    if "[redacted]" in text.lower():
        return True
    try:
        from data_forge.utils.caption_hygiene import has_privacy_blur_commentary

        return has_privacy_blur_commentary(text)
    except ImportError:
        return any(pat.search(text) for pat in _FALLBACK_BLUR_PATTERNS)


def _has_pure_black_redaction_bar(image_path: Path) -> bool:
    """Detect solid `(0, 0, 0)` rectangular redaction bars stamped by Stage 1.7 text redaction."""
    import numpy as np

    try:
        with Image.open(image_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            if min(w, h) < 64:
                return True
            arr = np.asarray(rgb, dtype=np.uint8)
        black_mask = (arr[:, :, 0] <= 1) & (arr[:, :, 1] <= 1) & (arr[:, :, 2] <= 1)
        black_frac = float(black_mask.mean())
        # Ignore full-black dark canvases or single-pixel noise; flag localized synthetic bars (>= 32x12 px).
        if not (0.002 <= black_frac <= 0.45):
            return False
        # Integral sum via sliding row/col density: find contiguous zero runs of >= 32 cols in >= 12 rows.
        row_runs = (black_mask.sum(axis=1) >= 32)
        if int(row_runs.sum()) < 12:
            return False
        col_runs = (black_mask.sum(axis=0) >= 12)
        return int(col_runs.sum()) >= 32
    except OSError:
        return True


def _xyxy_to_xywh_box(raw_bbox: Any) -> list[float] | None:
    """Normalize `[x1, y1, x2, y2]` schema elements into `[x, y, w, h]` in `[0.0, 1.0]`."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        c = [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None
    if max(c) > 2.0:
        div = max(1000.0, max(c))
        c = [v / div for v in c]
    x1, x2 = sorted((max(0.0, min(1.0, c[0])), max(0.0, min(1.0, c[2]))))
    y1, y2 = sorted((max(0.0, min(1.0, c[1])), max(0.0, min(1.0, c[3]))))
    bw = round(x2 - x1, 4)
    bh = round(y2 - y1, 4)
    if bw <= 0.0 or bh <= 0.0:
        return None
    return [round(x1, 4), round(y1, 4), bw, bh]


def _pil_to_vae_tensor(img: Image.Image) -> torch.Tensor:
    """Convert RGBA PIL image to `[4, 1, H, W]` float32 tensor in `[-1, 1]`."""
    import numpy as np

    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 127.5 - 1.0  # [H, W, 4]
    chw = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return chw.unsqueeze(1)


def _flatten_rgba_over_white(img: Image.Image) -> Image.Image:
    """Match QwenImage21Pipeline._get_qwen_prompt_embeds alpha handling for Qwen3-VL."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    white = Image.new("RGB", img.size, (255, 255, 255))
    white.paste(img, mask=img.getchannel("A"))
    return white


def compute_sample_cache_key(
    condition_sha256: str,
    target_sha256: str,
    caption: str,
    bucket_hw: tuple[int, int],
    *,
    center_crop: bool = True,
) -> str:
    """Content-addressed cache key deduplicating resampled pairs cleanly."""
    payload = f"{condition_sha256}\0{target_sha256}\0{caption}\0{bucket_hw[0]}x{bucket_hw[1]}\0{int(center_crop)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _extract_user_text_span(
    unpadded_ids: torch.Tensor,
    *,
    drop_idx: int,
    vision_end_id: int | None,
    im_end_id: int | None,
    image_pad_mask_sliced: torch.Tensor,
) -> tuple[int, int]:
    """Locate `[text_start, text_end)` inside the sliced `prompt_embeds` sequence."""
    seq = unpadded_ids[drop_idx:]
    pad_positions = image_pad_mask_sliced.nonzero(as_tuple=True)[0]
    if len(pad_positions) > 0:
        default_start = int(pad_positions[-1].item()) + 1
    else:
        default_start = 0

    start = default_start
    if vision_end_id is not None:
        ve_pos = (seq == vision_end_id).nonzero(as_tuple=True)[0]
        if len(ve_pos) > 0:
            start = max(default_start, int(ve_pos[-1].item()) + 1)

    end = int(seq.shape[0])
    if im_end_id is not None:
        ie_pos = (seq[start:] == im_end_id).nonzero(as_tuple=True)[0]
        if len(ie_pos) > 0:
            end = start + int(ie_pos[0].item())
    return start, max(start, end)


def _load_receipt_and_db_annotations(
    dataset_dir: Path,
    manifest_db_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load optional per-record `pii_detections`, `expected_texts`, and `expected_regions` read-only."""
    annotations: dict[str, dict[str, Any]] = {}
    receipt_path = dataset_dir / "dataset_receipt.json"
    candidate_manifests: list[Path] = []
    if receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            raw_m = str(receipt.get("manifest_path") or "").strip()
            if raw_m:
                m_path = Path(raw_m)
                candidate_manifests.append(m_path)
                if not m_path.is_absolute():
                    candidate_manifests.append(dataset_dir / raw_m)
                candidate_manifests.append(dataset_dir / m_path.name)
        except (OSError, ValueError) as exc:
            log.warning("receipt_manifest_annotation_read_skipped", extra={"error": str(exc)})
    candidate_manifests.append(dataset_dir / "manifest.jsonl")

    src_manifest = next((p for p in candidate_manifests if p.is_file()), None)
    if src_manifest is not None:
        try:
            for line in src_manifest.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = str(rec.get("record_id") or "")
                if not rid:
                    continue
                ann: dict[str, Any] = {}
                for k in ("pii_detections", "expected_texts", "expected_regions"):
                    if rec.get(k):
                        ann[k] = rec[k]
                if ann:
                    annotations[rid] = ann
        except (OSError, ValueError) as exc:
            log.warning("receipt_manifest_annotation_read_skipped", extra={"error": str(exc)})

    if manifest_db_path:
        db_p = Path(manifest_db_path)
        if db_p.is_file():
            import sqlite3

            try:
                conn = sqlite3.connect(f"file:{db_p.resolve()}?mode=ro", uri=True, timeout=5.0)
                try:
                    rows = conn.execute(
                        "SELECT id, pii_detections_json, ocr_output_json, structure_output_json "
                        "FROM records WHERE status IN ('safety_classified', 'structured', 'routed', "
                        "'encoded', 'training_pool', 'audited', 'heldout')"
                    ).fetchall()
                finally:
                    conn.close()
                for rid, pii_j, ocr_j, struct_j in rows:
                    rid_s = str(rid)
                    ann = annotations.setdefault(rid_s, {})
                    if "pii_detections" not in ann and pii_j and pii_j not in ("null", "[]"):
                        parsed_pii = json.loads(pii_j)
                        if parsed_pii:
                            ann["pii_detections"] = parsed_pii
                    parsed_ocr = json.loads(ocr_j) if (ocr_j and ocr_j not in ("null", "{}")) else None
                    ocr_regs = parsed_ocr.get("text_regions") if isinstance(parsed_ocr, dict) else None
                    if "expected_texts" not in ann and isinstance(ocr_regs, list):
                        texts = [
                            _clean_caption_for_training(r.get("text"))
                            for r in ocr_regs
                            if isinstance(r, dict)
                        ]
                        texts = [t for t in texts if t]
                        if texts:
                            ann["expected_texts"] = texts[:48]
                    if "expected_regions" not in ann:
                        boxes: list[dict[str, Any]] = []
                        if struct_j and struct_j not in ("null", "{}"):
                            parsed_struct = json.loads(struct_j)
                            elems = parsed_struct.get("elements") if isinstance(parsed_struct, dict) else None
                            if isinstance(elems, list):
                                stack = list(reversed(elems))
                                while stack and len(boxes) < 48:
                                    el = stack.pop()
                                    if not isinstance(el, dict):
                                        continue
                                    xywh = _xyxy_to_xywh_box(el.get("bbox"))
                                    if xywh is not None:
                                        boxes.append(
                                            {
                                                "bbox": xywh,
                                                "coord_format": "xywh",
                                                "type": str(el.get("type") or "element"),
                                            }
                                        )
                                    children = el.get("children")
                                    if isinstance(children, list) and children:
                                        stack.extend(reversed(children))
                        if not boxes and isinstance(ocr_regs, list):
                            for ocr_reg in ocr_regs:
                                if len(boxes) >= 48:
                                    break
                                if not isinstance(ocr_reg, dict):
                                    continue
                                xywh = _xyxy_to_xywh_box(ocr_reg.get("bbox"))
                                if xywh is not None:
                                    boxes.append(
                                        {
                                            "bbox": xywh,
                                            "coord_format": "xywh",
                                            "type": "text",
                                        }
                                    )
                        if boxes:
                            ann["expected_regions"] = boxes[:48]
            except (OSError, ValueError, sqlite3.Error) as exc:
                log.warning("manifest_db_annotation_read_skipped", extra={"error": str(exc)})
    return annotations


_FACE_REPLAY_KEYWORDS = (
    "portrait",
    "face",
    "person",
    "woman",
    "man",
    "girl",
    "boy",
    "headshot",
    "avatar",
    "poster",
    "typography",
    "logo",
    "website",
    "dashboard",
    "interface",
    "design",
)


def _synthesize_canny_wireframe(src_path: Path, dst_path: Path) -> bool:
    """Render deterministic white-canvas edge wireframe matching Stage 8 control topology."""
    import numpy as np
    from PIL import ImageFilter

    if dst_path.is_file() and dst_path.stat().st_size > 0:
        return True
    try:
        with Image.open(src_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            if min(w, h) < 384:
                return False
            gray = rgb.convert("L")
            try:
                import cv2

                arr = np.asarray(gray, dtype=np.uint8)
                med = float(np.median(arr))
                lo = int(max(20, min(100, 0.66 * med)))
                hi = int(max(lo + 40, min(220, 1.33 * med)))
                edges = cv2.Canny(arr, lo, hi)
                # Keep structural lines crisp (~2px) on pure white canvas matching UI wireframes
                edges = cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)
                canvas = np.full_like(arr, 255, dtype=np.uint8)
                canvas[edges > 0] = 32
                wire = Image.fromarray(canvas, mode="L").convert("RGB")
            except ImportError:
                edges_pil = gray.filter(ImageFilter.FIND_EDGES)
                arr = np.asarray(edges_pil, dtype=np.uint8)
                canvas = np.full_like(arr, 255, dtype=np.uint8)
                canvas[arr > 28] = 32
                wire = Image.fromarray(canvas, mode="L").convert("RGB")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = dst_path.with_suffix(".wire.tmp")
            wire.save(tmp_p, format="PNG")
            tmp_p.replace(dst_path)
            return True
    except OSError:
        return False


def build_general_replay_records(
    preference_dir: str | Path,
    replay_cache_dir: Path,
    *,
    max_records: int = 2500,
    prefer_faces_and_design: bool = True,
) -> list[dict[str, Any]]:
    """Curate crisp chosen winners from `preference_pairs/{hpdv2,pickapic_v2}` into train-only wireframe pairs.

    Preserves exact image-conditioned wireframe-to-image topology while recovering crisp face,
    skin, lighting, and natural visual priors outside PII-scrubbed UI screens.
    """
    if max_records <= 0:
        return []
    pref_root = Path(preference_dir).resolve()
    if not pref_root.is_dir():
        return []

    prioritized: list[tuple[int, dict[str, Any]]] = []
    wire_dir = replay_cache_dir / "replay_wireframes"
    for source_name in ("pickapic_v2", "hpdv2"):
        sub = pref_root / source_name
        if not sub.is_dir():
            continue
        for json_p in sorted(sub.glob("*.json")):
            if len(prioritized) >= max_records * 4:
                break
            try:
                meta = json.loads(json_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                meta.get("dedup_status") != "unique"
                or meta.get("safety_tier") != "safe"
                or meta.get("pii_scrubbed") is not True
                or meta.get("text_pii_scrubbed") is not True
                or meta.get("safety_rejected")
                or meta.get("quality_rejected")
            ):
                continue
            pref = meta.get("preferred")
            if pref not in ("a", "b"):
                continue
            # Never replay blurry-face or PII-redacted DPO winners when seeking crisp visual/face priors.
            if (
                int(meta.get(f"faces_blurred_{pref}") or 0) > 0
                or bool(meta.get(f"face_detections_{pref}"))
                or bool(meta.get(f"text_pii_detections_{pref}"))
                or bool(meta.get("pii_detections"))
            ):
                continue
            chosen_name = meta.get("image_a") if pref == "a" else meta.get("image_b")
            if not isinstance(chosen_name, str) or not chosen_name or Path(chosen_name).name != chosen_name:
                continue
            chosen_path = sub / chosen_name
            if not chosen_path.is_file():
                continue
            raw_prompt = str(meta.get("prompt") or "").strip()
            if not raw_prompt or _has_blur_commentary_or_redaction(raw_prompt):
                continue
            prompt = _clean_caption_for_training(raw_prompt)
            if not prompt:
                continue
            lower_p = prompt.lower()
            score = sum(1 for kw in _FACE_REPLAY_KEYWORDS if kw in lower_p) if prefer_faces_and_design else 0
            prioritized.append(
                (
                    score,
                    {
                        "pair_id": f"replay_{meta.get('pair_id') or json_p.stem}",
                        "source_name": source_name,
                        "chosen_path": chosen_path,
                        "prompt": prompt,
                    },
                )
            )
            if len(prioritized) >= max_records * 4:
                break

    prioritized.sort(key=lambda item: item[0], reverse=True)
    replay_records: list[dict[str, Any]] = []
    for _, item in prioritized:
        if len(replay_records) >= max_records:
            break
        chosen_p: Path = item["chosen_path"]
        if _has_pure_black_redaction_bar(chosen_p):
            continue
        wire_p = wire_dir / f"{item['pair_id']}.png"
        if not _synthesize_canny_wireframe(chosen_p, wire_p):
            continue
        tgt_sha = hashlib.sha256(chosen_p.read_bytes()).hexdigest()
        cond_sha = hashlib.sha256(wire_p.read_bytes()).hexdigest()
        replay_records.append(
            {
                "pair_id": item["pair_id"],
                "split": "train",
                "source_dataset": f"replay_{item['source_name']}",
                "condition_image": str(wire_p),
                "image": str(chosen_p),
                "_split_dir": "",
                "caption": f"[visual portrait and material detail reference] {item['prompt']}",
                "condition_sha256": cond_sha,
                "target_sha256": tgt_sha,
            }
        )
    log.info("general_replay_curated", extra={"count": len(replay_records), "cap": max_records})
    return replay_records


def load_manifest_records(
    dataset_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "validation"),
    manifest_db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load split-isolated metadata rows and optional PII/verifier annotations cleanly."""
    annotations = _load_receipt_and_db_annotations(dataset_dir, manifest_db_path=manifest_db_path)
    records: list[dict[str, Any]] = []
    for split in splits:
        meta_path = dataset_dir / split / "metadata.jsonl"
        if not meta_path.is_file():
            continue
        split_dir = dataset_dir / split
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_split_dir"] = str(split_dir)
            raw_rid = str(row.get("record_id") or row["pair_id"])
            ann = annotations.get(raw_rid) or annotations.get(raw_rid.split("_rep")[0])
            if ann:
                if "pii_detections" in ann and "pii_detections" not in row:
                    row["pii_detections"] = ann["pii_detections"]
                if "expected_texts" in ann and "expected_texts" not in row:
                    row["expected_texts"] = ann["expected_texts"]
                if "expected_regions" in ann and "expected_regions" not in row:
                    row["expected_regions"] = ann["expected_regions"]
            records.append(row)
    if not records:
        raise ValueError(f"No metadata.jsonl rows found under {dataset_dir} for splits={splits}")
    return records


def build_cache_index(
    records: list[dict[str, Any]],
    *,
    buckets: list[tuple[int, int]],
    center_crop: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Resolve buckets & deduplicate records into unique cache entries."""
    manifest_items: list[dict[str, Any]] = []
    unique_specs: dict[str, dict[str, Any]] = {}

    for row in records:
        split_dir_raw = str(row.get("_split_dir") or "")
        cond_path = Path(row["condition_image"]) if not split_dir_raw else (Path(split_dir_raw) / row["condition_image"])
        tgt_path = Path(row["image"]) if not split_dir_raw else (Path(split_dir_raw) / row["image"])
        caption = _clean_caption_for_training(row.get("caption"), fallback="a polished production UI screen")

        with Image.open(tgt_path) as im:
            w, h = im.size
            exif_o = im.getexif().get(274)
            if exif_o in (5, 6, 7, 8):
                w, h = h, w
        bh, bw = pick_bucket(h, w, buckets)
        cache_key = compute_sample_cache_key(
            row["condition_sha256"],
            row["target_sha256"],
            caption,
            (bh, bw),
            center_crop=center_crop,
        )
        item_entry: dict[str, Any] = {
            "pair_id": row["pair_id"],
            "split": row["split"],
            "source_dataset": row["source_dataset"],
            "cache_key": cache_key,
            "bucket_h": bh,
            "bucket_w": bw,
            "shard_rel": f"tensors/{cache_key[:2]}/{cache_key}.safetensors",
            "cond_path": str(cond_path),
            "tgt_path": str(tgt_path),
            "caption": caption,
        }
        if row.get("expected_texts"):
            item_entry["expected_texts"] = row["expected_texts"]
        if row.get("expected_regions"):
            item_entry["expected_regions"] = row["expected_regions"]
        manifest_items.append(item_entry)
        if cache_key not in unique_specs:
            unique_specs[cache_key] = {
                "cache_key": cache_key,
                "record_id": row["pair_id"].split("_rep")[0],
                "cond_path": str(cond_path),
                "tgt_path": str(tgt_path),
                "caption": caption,
                "bucket_h": bh,
                "bucket_w": bw,
                "center_crop": center_crop,
                "src_wh": [w, h],
                "pii_detections": row.get("pii_detections") or [],
                "shard_rel": f"tensors/{cache_key[:2]}/{cache_key}.safetensors",
            }

    return manifest_items, unique_specs


def encode_paired_prompts_batch(
    *,
    prompts: list[str],
    cond_images: list[Image.Image],
    processor: Any,
    text_encoder: Any,
    prompt_template_ti2i: str,
    drop_idx: int,
    img_token_id: int,
    device: torch.device | str,
) -> list[tuple[torch.Tensor, torch.Tensor, int, int]]:
    """Encode N 1-to-1 `(prompt_i, cond_image_i)` pairs in one batched Qwen3-VL forward.

    Matches `QwenImage21Pipeline._get_qwen_prompt_embeds` including the
    `transformers` 5.x `language_model.norm` bypass hook.
    """
    formatted = [prompt_template_ti2i.format(p if p else " ") for p in prompts]
    vision_inputs = [_flatten_rgba_over_white(im) for im in cond_images]
    model_inputs = processor(
        text=formatted,
        images=vision_inputs,
        padding=True,
        padding_side="left",
        return_tensors="pt",
    ).to(device)

    forward_kwargs: dict[str, Any] = {
        "input_ids": model_inputs.input_ids,
        "attention_mask": model_inputs.attention_mask,
        "output_hidden_states": True,
    }
    if hasattr(model_inputs, "pixel_values"):
        forward_kwargs["pixel_values"] = model_inputs.pixel_values
    if hasattr(model_inputs, "image_grid_thw"):
        forward_kwargs["image_grid_thw"] = model_inputs.image_grid_thw
    if hasattr(model_inputs, "mm_token_type_ids"):
        forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

    text_model = getattr(text_encoder.model, "language_model", text_encoder.model)
    handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.inference_mode():
            outputs = text_encoder(**forward_kwargs)
    finally:
        handle.remove()

    hidden_states = outputs.hidden_states[-1]
    bool_mask = model_inputs.attention_mask.bool()
    tokenizer = getattr(processor, "tokenizer", processor)
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(vision_end_id, int) or vision_end_id < 0:
        vision_end_id = None
    if not isinstance(im_end_id, int) or im_end_id < 0:
        im_end_id = None

    results: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
    for idx in range(len(prompts)):
        sample_mask = bool_mask[idx]
        unpadded_hidden = hidden_states[idx][sample_mask][drop_idx:].detach().to("cpu", dtype=torch.bfloat16).contiguous()
        unpadded_ids = model_inputs.input_ids[idx][sample_mask].detach().to("cpu")
        image_pad = (unpadded_ids[drop_idx:] == img_token_id).contiguous()
        t_start, t_end = _extract_user_text_span(
            unpadded_ids,
            drop_idx=drop_idx,
            vision_end_id=vision_end_id,
            im_end_id=im_end_id,
            image_pad_mask_sliced=image_pad,
        )
        results.append((unpadded_hidden, image_pad, t_start, t_end))
    return results


def _valid_cached_shard(
    path: Path,
    expected_bh: int,
    expected_bw: int,
    *,
    require_prompts: bool = True,
    require_pii_checked: bool = False,
) -> bool:
    from safetensors import safe_open

    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            if int(meta.get("bucket_h", -1)) != expected_bh or int(meta.get("bucket_w", -1)) != expected_bw:
                return False
            if "target_latent" not in keys or "condition_latent" not in keys:
                return False
            if require_prompts and ("prompt_embeds" not in keys or "image_pad_mask" not in keys):
                return False
            if require_pii_checked and meta.get("pii_checked") != "1" and "loss_weight_mask" not in keys:
                return False
        return True
    except (OSError, ValueError, KeyError, SafetensorError):
        return False


def _try_load_s08_latent(
    reuse_dir: Path | None,
    record_id: str,
    bh: int,
    bw: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    from safetensors import safe_open

    if reuse_dir is None or not reuse_dir.is_dir():
        return None
    cand = reuse_dir / f"{record_id}.safetensors"
    if not cand.is_file():
        return None
    try:
        with safe_open(str(cand), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if int(meta.get("bucket_height", -1)) != bh or int(meta.get("bucket_width", -1)) != bw:
                return None
            if meta.get("latent_normalized") != "true":
                return None
            keys = set(f.keys())
            if "target_latent" not in keys or "condition_latent" not in keys:
                return None
            tgt = f.get_tensor("target_latent").squeeze(0).to(torch.bfloat16).contiguous()
            cond = f.get_tensor("condition_latent").squeeze(0).to(torch.bfloat16).contiguous()
            return tgt, cond
    except (OSError, ValueError, KeyError, SafetensorError):
        return None


def _ensure_diffusers_on_path(diffusers_dir: str | Path) -> None:
    verify_diffusers_checkout(diffusers_dir)
    if importlib.util.find_spec("diffusers") is None:
        src_path = str((Path(diffusers_dir) / "src").resolve())
        if src_path not in sys.path:
            sys.path.insert(0, src_path)


def _load_and_fit_pair(
    tgt_path: str,
    cond_path: str,
    bucket_hw: tuple[int, int],
    *,
    center_crop: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from PIL import ImageOps

    with Image.open(tgt_path) as t_im, Image.open(cond_path) as c_im:
        t_ex = ImageOps.exif_transpose(t_im)
        c_ex = ImageOps.exif_transpose(c_im)
        try:
            t_fit, c_fit = resize_and_crop_pair(t_ex, c_ex, bucket_hw, center_crop=center_crop)
            return _pil_to_vae_tensor(t_fit), _pil_to_vae_tensor(c_fit)
        finally:
            if t_ex is not t_im:
                t_ex.close()
            if c_ex is not c_im:
                c_ex.close()


def _load_and_fit_condition(
    cond_path: str,
    bucket_hw: tuple[int, int],
    *,
    center_crop: bool,
) -> Image.Image:
    from PIL import ImageOps

    from .qwen_buckets import _cover_resize_and_crop

    with Image.open(cond_path) as c_im:
        c_ex = ImageOps.exif_transpose(c_im)
        try:
            return _cover_resize_and_crop(c_ex, bucket_hw, is_wireframe=True, center_crop=center_crop)
        finally:
            if c_ex is not c_im:
                c_ex.close()


def run_precompute(
    *,
    dataset_dir: str | Path,
    cache_dir: str | Path,
    diffusers_dir: str | Path = "./third_party/diffusers",
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    buckets: list[tuple[int, int]] | None = None,
    center_crop: bool = True,
    vae_batch_size: int = 8,
    text_batch_size: int = 8,
    reuse_s08_latents_dir: str | Path | None = None,
    skip_vae: bool = False,
    manifest_db_path: str | Path | None = None,
    preference_dir: str | Path | None = None,
    general_replay_cap: int = 0,
    general_replay_prefer_faces: bool = True,
) -> Path:
    """Precompute bucket-aligned VAE latents, Qwen3-VL embeddings, and PII blur masks to NVMe shards."""
    import concurrent.futures
    import gc

    _ensure_diffusers_on_path(diffusers_dir)
    from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline
    from safetensors.torch import safe_open, save_file
    from transformers import Qwen3VLForConditionalGeneration

    ds_dir = Path(dataset_dir).resolve()
    out_dir = Path(cache_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = Path(reuse_s08_latents_dir).resolve() if reuse_s08_latents_dir else None

    bucket_list = buckets or list(SWEET_SPOT_UI_BUCKETS)
    records = load_manifest_records(ds_dir, manifest_db_path=manifest_db_path)
    if preference_dir and general_replay_cap > 0:
        records.extend(
            build_general_replay_records(
                preference_dir,
                out_dir,
                max_records=general_replay_cap,
                prefer_faces_and_design=general_replay_prefer_faces,
            )
        )
    manifest_items, unique_specs = build_cache_index(records, buckets=bucket_list, center_crop=center_crop)

    missing_vae: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for spec in unique_specs.values():
        bh, bw = spec["bucket_h"], spec["bucket_w"]
        shard_path = out_dir / spec["shard_rel"]
        if not _valid_cached_shard(shard_path, bh, bw, require_prompts=False):
            missing_vae[(bh, bw)].append(spec)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # ── Phase A: Reuse Stage 8 latents first, then encode misses via VAE ─────
    if missing_vae and not skip_vae:
        reused_count = 0
        decode_todo_by_bucket: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for (bh, bw), specs in missing_vae.items():
            for spec in tqdm(specs, desc=f"VAE check {bh}x{bw}", leave=False):
                reused = _try_load_s08_latent(reuse_dir, spec["record_id"], bh, bw)
                if reused is not None:
                    tgt_l, cond_l = reused
                    shard_p = out_dir / spec["shard_rel"]
                    shard_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = shard_p.with_suffix(".vae.tmp")
                    save_file(
                        {"target_latent": tgt_l, "condition_latent": cond_l},
                        str(tmp_p),
                        metadata={"bucket_h": str(bh), "bucket_w": str(bw), "cache_key": spec["cache_key"]},
                    )
                    tmp_p.replace(shard_p)
                    reused_count += 1
                    continue
                decode_todo_by_bucket[(bh, bw)].append(spec)

        vae_remaining = sum(len(v) for v in decode_todo_by_bucket.values())
        if vae_remaining > 0:
            log.info(
                "precompute_vae_start",
                extra={"reused_from_s08": reused_count, "unique_missing": vae_remaining},
            )
            try:
                vae = AutoencoderKLQwenImage21.from_pretrained(
                    model_id, subfolder="vae", revision=revision, local_files_only=True
                )
            except (OSError, ValueError):
                vae = AutoencoderKLQwenImage21.from_pretrained(model_id, subfolder="vae", revision=revision)
            vae.requires_grad_(False).eval().to(device=device, dtype=weight_dtype)

            latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
            latents_inv_std = (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32)).view(
                1, vae.config.z_dim, 1, 1, 1
            )

            for (bh, bw), decode_todo in decode_todo_by_bucket.items():
                def _flush_vae(
                    batch_items: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]],
                    *,
                    _bh: int = bh,
                    _bw: int = bw,
                ) -> None:
                    if not batch_items:
                        return
                    tgt_batch = torch.stack([x[1] for x in batch_items]).to(
                        device=device, dtype=weight_dtype, non_blocking=True
                    )
                    cond_batch = torch.stack([x[2] for x in batch_items]).to(
                        device=device, dtype=weight_dtype, non_blocking=True
                    )
                    amp_ctx = torch.autocast("cuda", dtype=weight_dtype) if device.type == "cuda" else nullcontext()
                    with torch.inference_mode(), amp_ctx:
                        tgt_lat = vae.encode(tgt_batch).latent_dist.mode().detach().to("cpu", dtype=torch.float32)
                        cond_lat = vae.encode(cond_batch).latent_dist.mode().detach().to("cpu", dtype=torch.float32)
                    tgt_lat = ((tgt_lat - latents_mean) * latents_inv_std).to(torch.bfloat16)
                    cond_lat = ((cond_lat - latents_mean) * latents_inv_std).to(torch.bfloat16)
                    for pos, (sp, _, _) in enumerate(batch_items):
                        shard_p = out_dir / sp["shard_rel"]
                        shard_p.parent.mkdir(parents=True, exist_ok=True)
                        tmp_p = shard_p.with_suffix(".vae.tmp")
                        save_file(
                            {
                                "target_latent": tgt_lat[pos].contiguous(),
                                "condition_latent": cond_lat[pos].contiguous(),
                            },
                            str(tmp_p),
                            metadata={"bucket_h": str(_bh), "bucket_w": str(_bw), "cache_key": sp["cache_key"]},
                        )
                        tmp_p.replace(shard_p)

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as io_pool:
                    for start in tqdm(
                        range(0, len(decode_todo), vae_batch_size), desc=f"VAE {bh}x{bw}", leave=False
                    ):
                        chunk = decode_todo[start : start + vae_batch_size]
                        tensors = list(
                            io_pool.map(
                                lambda sp, _bhw=(bh, bw): _load_and_fit_pair(
                                    sp["tgt_path"], sp["cond_path"], _bhw, center_crop=center_crop
                                ),
                                chunk,
                            )
                        )
                        pending_encode = [(sp, tgt_t, cond_t) for sp, (tgt_t, cond_t) in zip(chunk, tensors)]
                        _flush_vae(pending_encode)

            del vae
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        log.info("precompute_vae_done", extra={"reused_from_s08": reused_count, "vae_encoded": vae_remaining})

    # ── Phase B: Qwen3-VL Batched Vision-Language Embedding ────────────────
    missing_text: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for spec in unique_specs.values():
        bh, bw = spec["bucket_h"], spec["bucket_w"]
        shard_path = out_dir / spec["shard_rel"]
        has_pii = bool(spec.get("pii_detections"))
        if not _valid_cached_shard(shard_path, bh, bw, require_prompts=True, require_pii_checked=has_pii):
            missing_text[(bh, bw)].append(spec)

    if missing_text:
        log.info("precompute_text_start", extra={"unique_missing": sum(len(v) for v in missing_text.values())})
        # NOTE: In transformers 5.x, Qwen3VLProcessor.from_pretrained(repo_id, subfolder="processor")
        # probes processor/config.json and fails; QwenImage21Pipeline loads the `processor`
        # component cleanly without that probe.
        try:
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, subfolder="text_encoder", revision=revision, torch_dtype=weight_dtype, local_files_only=True
            )
            text_encoding_pipeline = QwenImage21Pipeline.from_pretrained(
                model_id,
                vae=None,
                transformer=None,
                text_encoder=text_encoder,
                scheduler=None,
                revision=revision,
                local_files_only=True,
            )
        except (OSError, ValueError):
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, subfolder="text_encoder", revision=revision, torch_dtype=weight_dtype
            )
            text_encoding_pipeline = QwenImage21Pipeline.from_pretrained(
                model_id,
                vae=None,
                transformer=None,
                text_encoder=text_encoder,
                scheduler=None,
                revision=revision,
            )
        processor = text_encoding_pipeline.processor
        text_encoder.requires_grad_(False).eval().to(device=device)

        prompt_template_ti2i = text_encoding_pipeline.prompt_template_ti2i
        drop_idx = int(text_encoding_pipeline._drop_idx)
        img_token_id = int(text_encoding_pipeline._img_token_id)
        expected_slots_ok = True

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as io_pool:
            for (bh, bw), specs in missing_text.items():
                cond_slots = (bh // 32) * (bw // 32)
                for start in tqdm(range(0, len(specs), text_batch_size), desc=f"Qwen3VL {bh}x{bw}", leave=False):
                    chunk = specs[start : start + text_batch_size]
                    cond_pils = list(
                        io_pool.map(
                            lambda sp, _bhw=(bh, bw): _load_and_fit_condition(
                                sp["cond_path"], _bhw, center_crop=center_crop
                            ),
                            chunk,
                        )
                    )
                    prompts = [sp["caption"] for sp in chunk]

                    encoded_list = encode_paired_prompts_batch(
                        prompts=prompts,
                        cond_images=cond_pils,
                        processor=processor,
                        text_encoder=text_encoder,
                        prompt_template_ti2i=prompt_template_ti2i,
                        drop_idx=drop_idx,
                        img_token_id=int(img_token_id),
                        device=device,
                    )

                    for spec, (prompt_embeds, image_pad_mask, t_start, t_end) in zip(chunk, encoded_list):
                        actual_slots = int(image_pad_mask.sum().item())
                        if actual_slots != cond_slots:
                            expected_slots_ok = False
                            raise ValueError(
                                f"Bucket {bh}x{bw} VLM slot mismatch for {spec['cache_key']}: "
                                f"got {actual_slots}, expected {cond_slots}"
                            )
                        shard_p = out_dir / spec["shard_rel"]
                        existing_tensors: dict[str, torch.Tensor] = {}
                        with safe_open(str(shard_p), framework="pt", device="cpu") as sf:
                            existing_tensors["target_latent"] = sf.get_tensor("target_latent")
                            existing_tensors["condition_latent"] = sf.get_tensor("condition_latent")
                        existing_tensors["prompt_embeds"] = prompt_embeds
                        existing_tensors["image_pad_mask"] = image_pad_mask.to(torch.uint8)
                        pii_dets = spec.get("pii_detections") or []
                        if pii_dets:
                            from PIL import ImageOps

                            with Image.open(spec["tgt_path"]) as tgt_chk:
                                tgt_ex = ImageOps.exif_transpose(tgt_chk)
                                try:
                                    tgt_w_raw, tgt_h_raw = tgt_ex.size
                                    loss_mask = pii_detections_to_latent_mask(
                                        (tgt_w_raw, tgt_h_raw),
                                        pii_dets,
                                        bucket_hw=(bh, bw),
                                        center_crop=center_crop,
                                        target_image=tgt_ex,
                                    )
                                finally:
                                    if tgt_ex is not tgt_chk:
                                        tgt_ex.close()
                            if loss_mask is not None:
                                existing_tensors["loss_weight_mask"] = loss_mask
                        tmp_p = shard_p.with_suffix(".full.tmp")
                        save_file(
                            existing_tensors,
                            str(tmp_p),
                            metadata={
                                "bucket_h": str(bh),
                                "bucket_w": str(bw),
                                "cache_key": spec["cache_key"],
                                "text_start": str(t_start),
                                "text_end": str(t_end),
                                "pii_checked": "1",
                            },
                        )
                        tmp_p.replace(shard_p)

        assert expected_slots_ok
        del text_encoding_pipeline
        del text_encoder
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    index_payload = {
        "schema_version": 1,
        "model_id": model_id,
        "revision": revision,
        "diffusers_revision": DIFFUSERS_REVISION,
        "dataset_dir": str(ds_dir),
        "center_crop": center_crop,
        "buckets": format_buckets_string(bucket_list),
        "total_exposures": len(manifest_items),
        "unique_cached_entries": len(unique_specs),
        "items": manifest_items,
    }
    index_path = out_dir / "shard_index.json"
    tmp_idx = out_dir / "shard_index.json.tmp"
    tmp_idx.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    tmp_idx.replace(index_path)
    return index_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, help="Prepared dataset dir (with dataset_receipt.json)")
    parser.add_argument("--cache-dir", required=True, help="Fast Linux NVMe output dir for precomputed shards")
    parser.add_argument("--diffusers-dir", default="./third_party/diffusers")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--aspect-ratio-buckets", default=format_buckets_string(SWEET_SPOT_UI_BUCKETS))
    parser.add_argument("--center-crop", action="store_true", default=True)
    parser.add_argument("--no-center-crop", dest="center_crop", action="store_false")
    parser.add_argument("--vae-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=8)
    parser.add_argument("--reuse-s08-latents-dir", default=None)
    parser.add_argument("--manifest-db", default=None, help="Optional Data-Forge manifest.db for PII/OCR/structure join")
    parser.add_argument("--preference-dir", default=None, help="Optional preference_pairs dir for face/material replay")
    parser.add_argument("--general-replay-cap", type=int, default=0, help="Max replay winners to curate into train shards")
    parser.add_argument("--general-replay-prefer-faces", action="store_true", default=True)
    parser.add_argument("--no-general-replay-prefer-faces", dest="general_replay_prefer_faces", action="store_false")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    buckets = parse_buckets_string(args.aspect_ratio_buckets)
    idx_path = run_precompute(
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        diffusers_dir=args.diffusers_dir,
        model_id=args.model_id,
        revision=args.revision,
        buckets=buckets,
        center_crop=args.center_crop,
        vae_batch_size=args.vae_batch_size,
        text_batch_size=args.text_batch_size,
        reuse_s08_latents_dir=args.reuse_s08_latents_dir,
        manifest_db_path=args.manifest_db,
        preference_dir=args.preference_dir,
        general_replay_cap=args.general_replay_cap,
        general_replay_prefer_faces=args.general_replay_prefer_faces,
    )
    print(f"Precomputed NVMe shard index written to: {idx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

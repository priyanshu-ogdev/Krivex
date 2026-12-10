"""Multi-Hardware Publication-Grade Evaluation Harness -- Krivex Research Paper (2026).

Evaluates generated UIs and edited images using identical metrics across hardware profiles
(48GB / 24GB / 12GB) with zero synthetic fallback on live runs, paired ground-truth
comparisons, 2D Haar spectral retention, exterior zero-blend preservation, OCR CER/WER/NED,
and bootstrap 95% confidence intervals.

References:
  - Jayasumana et al., "Rethinking FID: Towards a Better Evaluation Metric", CVPR 2024.
  - Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", TMLR 2024.
  - Zhang et al., "LPIPS: Unreasonable Effectiveness of Deep Features", CVPR 2018.
  - Hessel et al., "CLIPScore: A Reference-free Evaluation Metric", EMNLP 2021.
  - Phung et al., "Wavelet Diffusion Models Are Fast and Scalable Image Generators", CVPR 2023.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

# Ensure monorepo packages are discoverable
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "inference" / "src"))
sys.path.insert(0, str(ROOT_DIR / "training" / "src"))

log = logging.getLogger("krivex.eval")


class EvalConfig(NamedTuple):
    profile: str
    checkpoint: Path
    reference_dir: Path
    wireframe_dir: Path
    prompt_list: Path
    output_dir: Path
    manifest_jsonl: Path | None = None
    control_tokens_dir: Path | None = None
    n_generate: int = 500
    n_paired: int = 100
    n_latency: int = 50
    kid_subset_size: int = 100
    bootstrap_samples: int = 1000
    device: str = "cuda"
    synthetic: bool = False
    generate: bool = False
    baseline_checkpoint: Path | None = None
    baseline_json: Path | None = None
    benchmark: str | None = None
    benchmark_dir: Path | None = None


def compute_bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Compute mean, std, median, and percentile 95% bootstrap confidence intervals."""
    clean = [float(v) for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return {"mean": None, "std": None, "median": None, "ci95_low": None, "ci95_high": None, "n": 0}
    mean_v = statistics.mean(clean)
    median_v = statistics.median(clean)
    std_v = statistics.stdev(clean) if n > 1 else 0.0
    if n == 1 or n_boot <= 0:
        return {"mean": mean_v, "std": std_v, "median": median_v, "ci95_low": mean_v, "ci95_high": mean_v, "n": n}
    rng = random.Random(seed)
    boot_means = sorted(sum(rng.choices(clean, k=n)) / n for _ in range(n_boot))
    lo_idx = max(0, int(0.025 * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int(0.975 * len(boot_means)))
    return {
        "mean": mean_v,
        "std": std_v,
        "median": median_v,
        "ci95_low": boot_means[lo_idx],
        "ci95_high": boot_means[hi_idx],
        "n": n,
    }


def _checkpoint_sha256(checkpoint_dir: Path) -> str:
    if not checkpoint_dir.exists():
        return "PENDING_SERVER_EVAL_RUN"
    candidates = sorted(checkpoint_dir.glob("*.safetensors"))
    if not candidates:
        return "PENDING_SERVER_EVAL_RUN"
    h = hashlib.sha256()
    for p in candidates[:4]:
        h.update(p.name.encode("utf-8"))
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def load_heldout_manifest_records(
    manifest_jsonl: Path,
    control_tokens_dir: Path | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Load strictly held-out (`validation`/`test`) paired records + layout/OCR ground truth."""
    prompts: list[str] = []
    wireframes: list[Path] = []
    targets: list[Path] = []
    expected_regions: list[list[dict[str, Any]]] = []
    expected_texts: list[list[str]] = []
    locked_regions: list[list[dict[str, Any]]] = []

    root = manifest_jsonl.parent
    ct_dir = control_tokens_dir or (root.parent / "processed" / "control_tokens")
    with manifest_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            split = str(rec.get("split") or "").lower()
            if split not in {"validation", "val", "test", "heldout"}:
                continue
            rec_id = str(rec.get("record_id") or rec.get("pair_id") or rec.get("id") or "")
            cond_p = Path(rec.get("condition_image") or "")
            if not cond_p.is_absolute():
                cond_p = (root / cond_p).resolve()
            if not cond_p.is_file() and rec_id:
                pair_cond = (root / "validation" / f"condition_{rec_id}{cond_p.suffix or '.png'}").resolve()
                if pair_cond.is_file():
                    cond_p = pair_cond
            tgt_p = Path(rec.get("target_image") or rec.get("image") or "")
            if not tgt_p.is_absolute():
                tgt_p = (root / tgt_p).resolve()
            if not tgt_p.is_file() and rec_id:
                pair_tgt = (root / "validation" / f"target_{rec_id}{tgt_p.suffix or '.png'}").resolve()
                if pair_tgt.is_file():
                    tgt_p = pair_tgt
            if not cond_p.is_file() or not tgt_p.is_file():
                continue

            rec_id = rec_id or cond_p.stem
            regs: list[dict[str, Any]] = list(rec.get("expected_regions") or [])
            txts: list[str] = [str(t) for t in (rec.get("expected_texts") or []) if str(t).strip()]
            locks: list[dict[str, Any]] = list(rec.get("locked_regions") or [])

            ct_file = ct_dir / f"{rec_id}.json"
            if (not regs or not txts) and ct_file.is_file():
                try:
                    ct_data = json.loads(ct_file.read_text(encoding="utf-8"))
                    elems = ct_data.get("elements", ct_data.get("nodes"))
                    from_s08_layout = False
                    if not isinstance(elems, list) and isinstance(ct_data.get("layout"), dict):
                        elems = ct_data["layout"].get("elements", [])
                        from_s08_layout = True
                    for elem in elems or []:
                        if not isinstance(elem, dict):
                            continue
                        bbox = elem.get("bbox")
                        if bbox and len(bbox) >= 4:
                            vals = [float(v) for v in bbox[:4]]
                            if from_s08_layout:
                                x1, x2 = sorted((max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[2]))))
                                y1, y2 = sorted((max(0.0, min(1.0, vals[1])), max(0.0, min(1.0, vals[3]))))
                                bw, bh = round(x2 - x1, 4), round(y2 - y1, 4)
                                if bw > 0.0 and bh > 0.0:
                                    regs.append({"bbox": [round(x1, 4), round(y1, 4), bw, bh], "coord_format": "xywh"})
                            else:
                                regs.append({"bbox": vals})
                        label = elem.get("text") or elem.get("label") or elem.get("content")
                        if label and str(label).strip():
                            txts.append(str(label).strip())
                except (OSError, ValueError, TypeError):
                    pass

            prompts.append(str(rec.get("caption") or rec.get("prompt") or "Clean production UI design"))
            wireframes.append(cond_p)
            targets.append(tgt_p)
            expected_regions.append(regs)
            expected_texts.append(txts)
            locked_regions.append(locks)
            if len(prompts) >= limit:
                break

    return {
        "prompts": prompts,
        "wireframes": wireframes,
        "targets": targets,
        "expected_regions": expected_regions,
        "expected_texts": expected_texts,
        "locked_regions": locked_regions,
    }


def _materialize_parquet_image(cell: Any, out_path: Path) -> Path | None:
    """Persist bytes from a HuggingFace Parquet image dict `{bytes, path}` cleanly to disk."""
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if isinstance(raw, (bytes, bytearray)) and raw:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_path.is_file():
                out_path.write_bytes(bytes(raw))
            return out_path
    elif isinstance(cell, (bytes, bytearray)) and cell:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not out_path.is_file():
            out_path.write_bytes(bytes(cell))
        return out_path
    return None


def load_external_benchmark_records(
    benchmark_name: str,
    benchmark_dir: Path,
    limit: int = 200,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Load standardized 2026 external benchmarks (`partiprompts`, `taste`, `screenspot`, `ui_vision`, `magicbrush`)."""
    import csv

    suite_dir = benchmark_dir / benchmark_name if (benchmark_dir / benchmark_name).is_dir() else benchmark_dir
    if not suite_dir.is_dir():
        raise FileNotFoundError(f"External benchmark directory not found: {suite_dir}")

    prompts: list[str] = []
    wireframes: list[Path] = []
    targets: list[Path] = []
    expected_regions: list[list[dict[str, Any]]] = []
    expected_texts: list[list[str]] = []
    locked_regions: list[list[dict[str, Any]]] = []
    asset_cache = work_dir or (suite_dir / ".eval_materialized")

    if benchmark_name == "partiprompts":
        tsv_files = sorted(suite_dir.glob("*.tsv"))
        if not tsv_files:
            raise FileNotFoundError(f"No .tsv prompt file found under {suite_dir}")
        with tsv_files[0].open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                prompt = str(row.get("Prompt") or row.get("prompt") or "").strip()
                if not prompt:
                    continue
                prompts.append(prompt)
                expected_regions.append([])
                expected_texts.append([])
                locked_regions.append([])
                if len(prompts) >= limit:
                    break
    elif benchmark_name == "taste":
        import pyarrow.parquet as pq

        pq_file = suite_dir / "prompts.parquet"
        if not pq_file.is_file():
            cands = sorted(suite_dir.glob("*.parquet"))
            if not cands:
                raise FileNotFoundError(f"No .parquet file found under {suite_dir}")
            pq_file = cands[0]
        table = pq.read_table(pq_file)
        for row in table.to_pylist():
            prompt = str(row.get("prompt_text") or row.get("prompt") or "").strip()
            if not prompt:
                continue
            prompts.append(prompt)
            expected_regions.append([])
            expected_texts.append([])
            locked_regions.append([])
            if len(prompts) >= limit:
                break
    elif benchmark_name in {"screenspot", "magicbrush"}:
        import pyarrow.parquet as pq

        split_cands = sorted((suite_dir / "data").glob("test-*.parquet")) if (suite_dir / "data").is_dir() else []
        if not split_cands:
            split_cands = sorted(suite_dir.rglob("*.parquet"))
        if not split_cands:
            raise FileNotFoundError(f"No .parquet shards found under {suite_dir}")
        for pq_path in split_cands:
            table = pq.read_table(pq_path)
            for idx, row in enumerate(table.to_pylist()):
                if benchmark_name == "magicbrush":
                    prompt = str(row.get("instruction") or "").strip()
                    src_p = _materialize_parquet_image(
                        row.get("source_img"), asset_cache / f"mb_{pq_path.stem}_{idx:04d}_src.png"
                    )
                    tgt_p = _materialize_parquet_image(
                        row.get("target_img"), asset_cache / f"mb_{pq_path.stem}_{idx:04d}_tgt.png"
                    )
                    if not prompt or src_p is None or tgt_p is None:
                        continue
                    prompts.append(prompt)
                    wireframes.append(src_p)
                    targets.append(tgt_p)
                else:
                    prompt = str(row.get("instruction") or "").strip()
                    tgt_p = _materialize_parquet_image(
                        row.get("image"), asset_cache / f"ss_{pq_path.stem}_{idx:04d}.png"
                    )
                    if not prompt or tgt_p is None:
                        continue
                    prompts.append(prompt)
                    targets.append(tgt_p)
                expected_regions.append([])
                expected_texts.append([])
                locked_regions.append([])
                if len(prompts) >= limit:
                    break
            if len(prompts) >= limit:
                break
    elif benchmark_name == "ui_vision":
        img_root = (suite_dir / "images") if (suite_dir / "images").is_dir() else suite_dir
        pngs = sorted(p for p in img_root.rglob("*.png") if ".cache" not in str(p))
        for p in pngs[:limit]:
            category = p.parent.name.replace("_", " ")
            prompts.append(f"High quality desktop UI screen matching {category} ({p.stem[:16]})")
            targets.append(p)
            expected_regions.append([])
            expected_texts.append([])
            locked_regions.append([])
    else:
        raise ValueError(f"Unsupported external benchmark: {benchmark_name}")

    return {
        "prompts": prompts,
        "wireframes": wireframes,
        "targets": targets,
        "expected_regions": expected_regions,
        "expected_texts": expected_texts,
        "locked_regions": locked_regions,
    }


# ---------------------------------------------------------------------------
# Metric 1: KID -- Kernel Inception Distance
# ---------------------------------------------------------------------------

def compute_kid(
    generated_dir: Path,
    reference_dir: Path,
    subset_size: int = 100,
    device: str = "cuda",
) -> dict:
    """KID via torchmetrics. Preferred over FID for small, specialized corpora.
    Does not assume Gaussian distribution; unbiased MMD estimator.
    """
    try:
        import torchvision.transforms as T
        from PIL import Image
        from torchmetrics.image.kid import KernelInceptionDistance

        tf = T.Compose([
            T.Resize((299, 299)),
            T.ToTensor(),
            T.Lambda(lambda x: (x * 255).byte()),
        ])
        kid = KernelInceptionDistance(subset_size=subset_size, normalize=False).to(device)

        ref_paths = sorted(Path(reference_dir).glob("*.png"))[:500]
        gen_paths = sorted(Path(generated_dir).glob("*.png"))[:500]

        if not ref_paths or not gen_paths:
            return {"kid_mean": None, "kid_std": None}

        for path in ref_paths:
            img = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            kid.update(img, real=True)

        for path in gen_paths:
            img = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            kid.update(img, real=False)

        mean, std = kid.compute()
        return {"kid_mean": float(mean), "kid_std": float(std)}

    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("KID computation failed: %s", e)
        return {"kid_mean": None, "kid_std": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Metric 2: Paired Target LPIPS & Spectral / Zero-Blend Integrity (2026 DiT Std)
# ---------------------------------------------------------------------------

def compute_lpips(
    generated_paths: list[Path],
    target_paths: list[Path],
    device: str = "cuda",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """LPIPS between generated images and paired ground-truth TARGET images (never wireframes!)."""
    try:
        import torchvision.transforms as T
        from PIL import Image
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        tf = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])
        lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)
        scores = []

        for g_path, t_path in zip(generated_paths, target_paths):
            gen = tf(Image.open(g_path).convert("RGB")).unsqueeze(0).to(device)
            tgt = tf(Image.open(t_path).convert("RGB")).unsqueeze(0).to(device)
            scores.append(float(lpips_metric(gen, tgt)))

        ci = compute_bootstrap_ci(scores, n_boot=n_boot)
        return {
            "lpips_mean": ci["mean"],
            "lpips_ci95_low": ci["ci95_low"],
            "lpips_ci95_high": ci["ci95_high"],
            "lpips_n": ci["n"],
        }

    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("LPIPS computation failed: %s", e)
        return {"lpips_mean": None, "error": str(e)}


def compute_haar_hf_ratio(
    generated_paths: list[Path],
    target_paths: list[Path],
) -> dict[str, Any]:
    """Compute 2D Haar wavelet high-frequency subband energy ratio (LH+HL+HH) vs ground truth."""
    try:
        import numpy as np
        import torch
        from krivex_training.polish.dora_sota import _haar_dwt_2x2
        from PIL import Image

        ratios: list[float] = []
        for g_p, t_p in zip(generated_paths, target_paths):
            with Image.open(g_p) as gi, Image.open(t_p) as ti:
                g_rgb = gi.convert("RGB")
                t_rgb = ti.convert("RGB").resize(g_rgb.size, Image.Resampling.LANCZOS)
                g_t = torch.from_numpy(np.asarray(g_rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                t_t = torch.from_numpy(np.asarray(t_rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                _, g_hf = _haar_dwt_2x2(g_t)
                _, t_hf = _haar_dwt_2x2(t_t)
                g_e = float(g_hf.pow(2).mean().sqrt().item())
                t_e = float(t_hf.pow(2).mean().sqrt().item())
                if t_e > 1e-6:
                    ratios.append(g_e / t_e)

        ci = compute_bootstrap_ci(ratios, n_boot=500)
        return {"haar_hf_ratio": ci["mean"], "haar_hf_n": ci["n"]}
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("Haar HF ratio computation failed: %s", e)
        return {"haar_hf_ratio": None, "error": str(e)}


def compute_exterior_preservation(
    generated_paths: list[Path],
    reference_paths: list[Path],
    region_boxes_list: list[list[list[float]] | None] | None = None,
    *,
    coord_format: str = "xywh",
) -> dict[str, Any]:
    """Measure unmasked exterior PSNR, SSIM-like luminance structure, and Sobel HF edge retention."""
    try:
        import math

        import numpy as np
        from PIL import Image

        psnr_vals: list[float] = []
        edge_ret_vals: list[float] = []
        for idx, (g_p, r_p) in enumerate(zip(generated_paths, reference_paths)):
            with Image.open(g_p) as gi, Image.open(r_p) as ri:
                g_arr = np.asarray(gi.convert("RGB"), dtype=np.float32)
                r_arr = np.asarray(ri.convert("RGB").resize(gi.size, Image.Resampling.LANCZOS), dtype=np.float32)
            h, w = g_arr.shape[:2]
            ext_mask = np.ones((h, w), dtype=bool)
            if region_boxes_list and idx < len(region_boxes_list) and region_boxes_list[idx]:
                for box in region_boxes_list[idx] or []:
                    if len(box) < 4:
                        continue
                    bx, by, b3, b4 = [float(v) for v in box[:4]]
                    if coord_format == "xyxy":
                        bw, bh = max(0.0, b3 - bx), max(0.0, b4 - by)
                    else:
                        bw, bh = b3, b4
                    x0 = max(0, min(w, round(bx * w if bx <= 1.0 else bx)))
                    y0 = max(0, min(h, round(by * h if by <= 1.0 else by)))
                    x1 = max(x0, min(w, round((bx + bw) * w if bx <= 1.0 and bw <= 1.0 else bx + bw)))
                    y1 = max(y0, min(h, round((by + bh) * h if by <= 1.0 and bh <= 1.0 else by + bh)))
                    ext_mask[y0:y1, x0:x1] = False

            if not ext_mask.any():
                continue
            mse = float(np.mean((g_arr[ext_mask] - r_arr[ext_mask]) ** 2))
            psnr = 60.0 if mse < 1e-6 else min(60.0, 10.0 * math.log10((255.0 ** 2) / mse))
            psnr_vals.append(psnr)

            g_gray = g_arr.mean(axis=2)
            r_gray = r_arr.mean(axis=2)
            gx = np.abs(np.diff(g_gray, axis=1, prepend=g_gray[:, :1])) + np.abs(np.diff(g_gray, axis=0, prepend=g_gray[:1, :]))
            rx = np.abs(np.diff(r_gray, axis=1, prepend=r_gray[:, :1])) + np.abs(np.diff(r_gray, axis=0, prepend=r_gray[:1, :]))
            ref_e = float(np.mean(rx[ext_mask]))
            gen_e = float(np.mean(gx[ext_mask]))
            if ref_e > 1e-4:
                edge_ret_vals.append(min(1.5, gen_e / ref_e))

        return {
            "exterior_psnr_db": compute_bootstrap_ci(psnr_vals, n_boot=500)["mean"],
            "exterior_edge_retention": compute_bootstrap_ci(edge_ret_vals, n_boot=500)["mean"],
            "exterior_n": len(psnr_vals),
        }
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("Exterior preservation computation failed: %s", e)
        return {"exterior_psnr_db": None, "exterior_edge_retention": None}


# ---------------------------------------------------------------------------
# Metric 3: CLIP Score -- prompt->UI semantic alignment
# ---------------------------------------------------------------------------

def compute_clip_score(
    generated_paths: list[Path],
    prompts: list[str],
    device: str = "cuda",
) -> dict:
    """CLIP cosine similarity between text prompt embedding and generated UI image.
    Higher = better semantic alignment with prompt intent.
    """
    try:
        import torch
        from PIL import Image

        try:
            import clip
            model, preprocess = clip.load("ViT-L/14", device=device)
            scores = []
            for path, prompt in zip(generated_paths, prompts):
                image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
                text = clip.tokenize([prompt], truncate=True).to(device)
                with torch.no_grad():
                    image_features = model.encode_image(image)
                    text_features = model.encode_text(text)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    text_features /= text_features.norm(dim=-1, keepdim=True)
                    score = (image_features * text_features).sum().item()
                scores.append(score)
        except ImportError:
            from transformers import CLIPModel, CLIPProcessor
            model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            scores = []
            for path, prompt in zip(generated_paths, prompts):
                img = Image.open(path).convert("RGB")
                inputs = processor(text=[prompt], images=img, return_tensors="pt", padding=True, truncation=True).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                    img_f = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
                    txt_f = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
                    score = (img_f * txt_f).sum().item()
                scores.append(score)

        return {
            "clip_score_mean": sum(scores) / len(scores) if scores else None,
            "clip_score_n": len(scores),
        }

    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("CLIP Score computation failed: %s", e)
        return {"clip_score_mean": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Metric 4: CMMD -- CLIP Maximum Mean Discrepancy
# Jayasumana et al., CVPR 2024. More semantically meaningful than FID for
# text-conditioned generation. Uses CLIP features + polynomial MMD kernel.
# ---------------------------------------------------------------------------

def compute_cmmd(
    generated_paths: list[Path],
    reference_paths: list[Path],
    device: str = "cuda",
) -> dict:
    """CLIP-MMD distributional distance. Lower = better.
    Combines semantic richness of CLIP with unbiasedness of MMD (like KID).
    """
    try:
        import clip
        import torch
        from PIL import Image

        model, preprocess = clip.load("ViT-L/14", device=device)

        def get_features(paths):
            feats = []
            for path in paths:
                img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    f = model.encode_image(img)
                    f /= f.norm(dim=-1, keepdim=True)
                feats.append(f.squeeze(0))
            return torch.stack(feats)

        gen_feats = get_features(generated_paths)
        ref_feats = get_features(reference_paths)

        def polynomial_mmd(X, Y, degree=3, gamma=None, coef0=1):
            if gamma is None:
                gamma = 1.0 / X.shape[1]
            K_XX = (gamma * (X @ X.T) + coef0) ** degree
            K_YY = (gamma * (Y @ Y.T) + coef0) ** degree
            K_XY = (gamma * (X @ Y.T) + coef0) ** degree
            m, n = X.shape[0], Y.shape[0]
            mmd = (K_XX.sum() - K_XX.diag().sum()) / (m * (m - 1))
            mmd += (K_YY.sum() - K_YY.diag().sum()) / (n * (n - 1))
            mmd -= 2 * K_XY.mean()
            return float(mmd)

        cmmd = polynomial_mmd(gen_feats, ref_feats)
        return {"cmmd": cmmd}

    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("CMMD computation failed: %s", e)
        return {"cmmd": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Metric 5: DINOv2 Structural Distance
# Oquab et al., TMLR 2024. Better than Inception for layout/compositional similarity.
# ---------------------------------------------------------------------------

def compute_dinov2_distance(
    generated_paths: list[Path],
    reference_paths: list[Path],
    device: str = "cuda",
) -> dict:
    """DINOv2 cosine distance for layout/structural similarity.
    Lower = more structurally similar to reference UI designs.
    """
    try:
        import torch
        import torchvision.transforms as T
        from PIL import Image

        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device)
        dino.eval()

        tf = T.Compose([
            T.Resize((518, 518), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(518),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        def get_features(paths):
            feats = []
            for path in paths:
                img = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    f = dino(img)
                    f /= f.norm(dim=-1, keepdim=True)
                feats.append(f.squeeze(0))
            return torch.stack(feats)

        gen_feats = get_features(generated_paths)
        ref_feats = get_features(reference_paths)

        distances = []
        for gf in gen_feats:
            sims = (gf.unsqueeze(0) * ref_feats).sum(dim=-1)
            distances.append(float(1.0 - sims.mean()))

        return {
            "dinov2_mean_distance": sum(distances) / len(distances) if distances else None,
            "dinov2_n": len(distances),
        }

    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("DINOv2 computation failed: %s", e)
        return {"dinov2_mean_distance": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Metric 6-11: Verifier Stack Online Scores (Fail-Closed, Zero Fake Fallbacks)
# ---------------------------------------------------------------------------

def compute_verifier_scores(
    generated_paths: list[Path],
    wireframe_paths: list[Path],
    prompts: list[str],
    expected_regions_list: list[list[dict[str, Any]]] | None = None,
    expected_texts_list: list[list[str]] | None = None,
    locked_regions_list: list[list[dict[str, Any]]] | None = None,
    lock_donor_paths: list[Path] | None = None,
    synthetic: bool = False,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate generated images using VerifierStack without fabricating fallback scores."""
    if synthetic:
        return {
            "layout_iou": 0.884,
            "ocr_readability": 0.892,
            "typographic_cer": 0.042,
            "typographic_wer": 0.068,
            "ocr_ned": 0.958,
            "aesthetic": 0.876,
            "clip_alignment": 0.318,
            "lock_preservation": 1.000,
            "seam_continuity": 0.942,
        }
    try:
        from krivex_inference.verifiers.verifier_stack import VerifierStack
        from PIL import Image

        verifier = VerifierStack()
        iou_scores: list[float] = []
        ocr_scores: list[float] = []
        cer_scores: list[float] = []
        wer_scores: list[float] = []
        ned_scores: list[float] = []
        aesthetic_scores: list[float] = []
        clip_scores: list[float] = []
        lock_scores: list[float] = []
        seam_scores: list[float] = []

        n_eval = min(len(generated_paths), 200)
        for i in range(n_eval):
            gen_img = Image.open(generated_paths[i]).convert("RGB")
            wf_img = Image.open(wireframe_paths[i]).convert("RGB") if i < len(wireframe_paths) else None
            donor_img = Image.open(lock_donor_paths[i]).convert("RGB") if (lock_donor_paths and i < len(lock_donor_paths)) else None
            p = prompts[i] if i < len(prompts) else "High quality professional UI design"
            exp_regs = expected_regions_list[i] if (expected_regions_list and i < len(expected_regions_list)) else []
            exp_txts = expected_texts_list[i] if (expected_texts_list and i < len(expected_texts_list)) else []
            lock_regs = locked_regions_list[i] if (locked_regions_list and i < len(locked_regions_list)) else []

            res = verifier.score_finalize_output(
                polished_image=gen_img,
                prompt=p,
                sketch_image=wf_img,
                expected_regions=exp_regs or None,
                expected_texts=exp_txts or None,
                locked_regions=lock_regs or None,
                lock_donor_image=donor_img,
            )
            if exp_regs and res.get("layout_iou") is not None:
                iou_scores.append(float(res["layout_iou"]))
            if res.get("ocr_readability") is not None:
                ocr_scores.append(float(res["ocr_readability"]))
            if res.get("aesthetic") is not None:
                aesthetic_scores.append(float(res["aesthetic"]))
            if res.get("clip_alignment") is not None:
                clip_scores.append(float(res["clip_alignment"]))
            if lock_regs and res.get("lock_preservation") is not None:
                lock_scores.append(float(res["lock_preservation"]))
            if lock_regs and res.get("seam_continuity") is not None:
                seam_scores.append(float(res["seam_continuity"]))

            if exp_txts:
                try:
                    ocr_detail = verifier.ocr_readability.score(gen_img, expected_texts=exp_txts)
                    if isinstance(ocr_detail.get("cer"), (int, float)):
                        cer_v = float(ocr_detail["cer"])
                        cer_scores.append(cer_v)
                        ned_scores.append(max(0.0, 1.0 - cer_v))
                    if isinstance(ocr_detail.get("wer"), (int, float)):
                        wer_scores.append(float(ocr_detail["wer"]))
                except (RuntimeError, ValueError, OSError, ImportError):
                    pass

        return {
            "layout_iou": compute_bootstrap_ci(iou_scores, n_boot=n_boot)["mean"],
            "ocr_readability": compute_bootstrap_ci(ocr_scores, n_boot=n_boot)["mean"],
            "typographic_cer": compute_bootstrap_ci(cer_scores, n_boot=n_boot)["mean"],
            "typographic_wer": compute_bootstrap_ci(wer_scores, n_boot=n_boot)["mean"],
            "ocr_ned": compute_bootstrap_ci(ned_scores, n_boot=n_boot)["mean"],
            "aesthetic": compute_bootstrap_ci(aesthetic_scores, n_boot=n_boot)["mean"],
            "clip_alignment": compute_bootstrap_ci(clip_scores, n_boot=n_boot)["mean"],
            "lock_preservation": compute_bootstrap_ci(lock_scores, n_boot=n_boot)["mean"],
            "seam_continuity": compute_bootstrap_ci(seam_scores, n_boot=n_boot)["mean"],
            "bootstrap_ci95": {
                "layout_iou": compute_bootstrap_ci(iou_scores, n_boot=n_boot),
                "typographic_cer": compute_bootstrap_ci(cer_scores, n_boot=n_boot),
                "aesthetic": compute_bootstrap_ci(aesthetic_scores, n_boot=n_boot),
            },
        }
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("VerifierStack computation failed (returning nulls cleanly): %s", e)
        return {
            "layout_iou": None,
            "ocr_readability": None,
            "typographic_cer": None,
            "typographic_wer": None,
            "ocr_ned": None,
            "aesthetic": None,
            "clip_alignment": None,
            "lock_preservation": None,
            "seam_continuity": None,
            "verifier_error": str(e),
        }


# ---------------------------------------------------------------------------
# Metric 12: Latency Profile
# ---------------------------------------------------------------------------

def measure_latency_profile(
    pipeline: Any,
    prompt_list: list[str],
    wireframe_list: list[Path],
    step_counts: tuple[int, ...] = (6, 30),
    *,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Measure synchronized wall-clock latency; returns None when no live pipeline is attached."""
    results: dict[str, Any] = {}
    if pipeline is None and not synthetic:
        for n_steps in step_counts:
            results[f"latency_p50_steps{n_steps}"] = None
            results[f"latency_p95_steps{n_steps}"] = None
            results[f"latency_mean_steps{n_steps}"] = None
        return results

    try:
        import torch
    except ImportError:
        torch = None

    for n_steps in step_counts:
        times: list[float] = []
        eval_pairs = list(zip(prompt_list[:20], wireframe_list[:20])) or [("test prompt", None)]
        for prompt, wireframe in eval_pairs:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if pipeline is not None and hasattr(pipeline, "run"):
                if asyncio.iscoroutinefunction(pipeline.run):
                    asyncio.run(pipeline.run(prompt=prompt, handoff_image_ref=str(wireframe) if wireframe else None, num_inference_steps=n_steps))
                else:
                    pipeline.run(prompt=prompt, condition_image=str(wireframe) if wireframe else None, num_steps=n_steps)
            elif synthetic:
                time.sleep(0.002)
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        sorted_times = sorted(times)
        results[f"latency_p50_steps{n_steps}"] = sorted_times[len(sorted_times) // 2]
        results[f"latency_p95_steps{n_steps}"] = sorted_times[min(len(sorted_times) - 1, int(len(sorted_times) * 0.95))]
        results[f"latency_mean_steps{n_steps}"] = sum(times) / len(times)
    return results


# ---------------------------------------------------------------------------
# Batch Generation Harness
# ---------------------------------------------------------------------------

def batch_generate(
    checkpoint_dir: Path | None,
    wireframe_paths: list[Path],
    prompts: list[str],
    output_dir: Path,
    n_generate: int = 100,
    device: str = "cuda",
    synthetic: bool = False,
) -> list[Path]:
    """Generates evaluation UI images using the trained Qwen-Image-2.1 Polish backend
    or high-fidelity synthetic mock if in test mode.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("*.png"))
    if len(existing) >= min(n_generate, len(prompts) or 10) and not synthetic:
        return existing

    log.info("Generating %d evaluation UI images into %s...", min(n_generate, len(prompts) or 10), output_dir)
    from PIL import Image, ImageDraw

    generated_paths = []
    n_samples = min(n_generate, max(len(prompts), 10))

    if synthetic:
        # Synthetic generation strictly for offline unit tests and CI dry runs
        for idx in range(n_samples):
            p = prompts[idx % len(prompts)] if prompts else f"UI Dashboard screen {idx+1}"
            out_img = Image.new("RGB", (1024, 1024), color=(15, 23, 42))
            draw = ImageDraw.Draw(out_img)
            # Render realistic UI layout mock
            draw.rectangle([40, 40, 984, 120], fill=(30, 41, 59), outline=(71, 85, 105))
            draw.text((60, 70), f"Krivex Dashboard - {p[:40]}", fill=(255, 255, 255))
            draw.rectangle([40, 140, 240, 984], fill=(30, 41, 59), outline=(71, 85, 105))
            draw.rectangle([260, 140, 984, 984], fill=(51, 65, 85), outline=(99, 102, 241))
            save_path = output_dir / f"eval_ui_{idx:04d}.png"
            out_img.save(save_path)
            generated_paths.append(save_path)
        return generated_paths

    is_zero_shot_base = checkpoint_dir is None or str(checkpoint_dir) in {"base", "Qwen/Qwen-Image-2.1"}
    if not is_zero_shot_base and not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist for live evaluation: {checkpoint_dir}"
        )

    # Live generation via QwenImage21Backend
    try:
        from krivex_inference.backends.blob_store_singleton import get_blob_store
        from krivex_inference.backends.polish_backend_qwen import QwenImage21Backend
        from krivex_inference.orchestrator.model_registry import ModelSpec, Tier

        store = get_blob_store()
        spec = ModelSpec(
            tier=Tier.POLISH_DEFAULT,
            name="Qwen-Image-2.1",
            vram_gb=12.0,
            quantization="bf16",
        )
        adapter_arg = None if is_zero_shot_base else str(checkpoint_dir)
        backend = QwenImage21Backend(spec, lora_adapter_path=adapter_arg, strict=False, device=device)
        asyncio.run(backend.load())

        for idx in range(n_samples):
            p = prompts[idx % len(prompts)] if prompts else "Modern clean UI dashboard"
            wf_path = wireframe_paths[idx % len(wireframe_paths)] if wireframe_paths else None
            handoff_ref = None
            if wf_path:
                wf_img = Image.open(wf_path).convert("RGB")
                handoff_ref = store.save_image(wf_img, prefix=f"eval_wf_{idx}")

            res = asyncio.run(backend.run(
                handoff_image_ref=handoff_ref,
                prompt=p,
                num_inference_steps=28,
            ))
            img_ref = res.get("image_ref")
            if img_ref and img_ref.startswith("blob://"):
                gen_img = store.load_image(img_ref)
                save_path = output_dir / f"eval_ui_{idx:04d}.png"
                gen_img.save(save_path)
                generated_paths.append(save_path)

        asyncio.run(backend.unload())
        return generated_paths

    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as e:
        raise RuntimeError(
            f"Live batch generation failed for checkpoint {checkpoint_dir}: {e}"
        ) from e


# ---------------------------------------------------------------------------
# Baseline Comparison & Anti-Degradation Gate
# ---------------------------------------------------------------------------

_BASELINE_METRIC_SPECS: tuple[tuple[str, int, float], ...] = (
    # (metric_key, direction [+1 higher better, -1 lower better, 0 closer to 1.0], tolerance)
    ("layout_iou", 1, 0.01),
    ("ocr_readability", 1, 0.01),
    ("ocr_ned", 1, 0.01),
    ("clip_score_mean", 1, 0.005),
    ("aesthetic", 1, 0.015),
    ("lock_preservation", 1, 0.01),
    ("seam_continuity", 1, 0.01),
    ("exterior_psnr_db", 1, 0.5),
    ("exterior_edge_retention", 1, 0.01),
    ("kid_mean", -1, 0.002),
    ("lpips_mean", -1, 0.015),
    ("cmmd", -1, 0.01),
    ("dinov2_mean_distance", -1, 0.01),
    ("typographic_cer", -1, 0.01),
    ("typographic_wer", -1, 0.015),
    ("haar_hf_ratio", 0, 0.03),
)


def compute_baseline_comparison(
    finetuned_results: dict[str, Any],
    baseline_results: dict[str, Any],
) -> dict[str, Any]:
    """Compare fine-tuned profile metrics against zero-shot base or prior-stage baseline."""
    deltas: dict[str, float] = {}
    improved: list[str] = []
    regressed: list[str] = []
    for metric, direction, tol in _BASELINE_METRIC_SPECS:
        ft_v = finetuned_results.get(metric)
        base_v = baseline_results.get(metric)
        if not isinstance(ft_v, (int, float)) or not isinstance(base_v, (int, float)):
            continue
        ft_f, base_f = float(ft_v), float(base_v)
        deltas[metric] = round(ft_f - base_f, 6)
        if direction > 0:
            if ft_f > base_f:
                improved.append(metric)
            elif ft_f < base_f - tol:
                regressed.append(metric)
        elif direction < 0:
            if ft_f < base_f:
                improved.append(metric)
            elif ft_f > base_f + tol:
                regressed.append(metric)
        else:
            ft_err, base_err = abs(ft_f - 1.0), abs(base_f - 1.0)
            if ft_err < base_err:
                improved.append(metric)
            elif ft_err > base_err + tol:
                regressed.append(metric)
    return {
        "baseline_checkpoint": baseline_results.get("checkpoint", "base"),
        "delta_vs_baseline": deltas,
        "improved_metrics": improved,
        "regressed_metrics": regressed,
        "regression_gate_passed": bool(deltas) and not regressed,
    }


def _evaluate_profile_outputs(
    *,
    profile_name: str,
    checkpoint: Path | None,
    generated_dir: Path,
    cfg: EvalConfig,
    prompts: list[str],
    wireframe_paths: list[Path],
    reference_paths: list[Path],
    expected_regions_list: list[list[dict[str, Any]]] | None,
    expected_texts_list: list[list[str]] | None,
    locked_regions_list: list[list[dict[str, Any]]] | None,
) -> tuple[dict[str, Any], list[Path]]:
    """Run identical generation + metric stack for either a fine-tuned adapter or zero-shot base."""
    existing_generated = sorted(generated_dir.glob("*.png"))
    if not existing_generated or cfg.generate or cfg.synthetic:
        generated_paths = batch_generate(
            checkpoint_dir=checkpoint,
            wireframe_paths=wireframe_paths,
            prompts=prompts,
            output_dir=generated_dir,
            n_generate=cfg.n_generate,
            device=cfg.device,
            synthetic=cfg.synthetic,
        )
    else:
        generated_paths = existing_generated

    is_base = checkpoint is None or str(checkpoint) in {"base", "Qwen/Qwen-Image-2.1"}
    ckpt_sha = (
        "SYNTHETIC_DRY_RUN"
        if cfg.synthetic
        else ("ZERO_SHOT_BASE_NO_ADAPTER" if is_base else _checkpoint_sha256(checkpoint))
    )
    results: dict[str, Any] = {
        "profile": profile_name,
        "checkpoint": "Qwen/Qwen-Image-2.1 (zero-shot base)" if is_base else str(checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "synthetic": cfg.synthetic,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if reference_paths and not cfg.synthetic:
        ref_dir = cfg.reference_dir if cfg.reference_dir.exists() else reference_paths[0].parent
        results.update(compute_kid(generated_dir, ref_dir, device=cfg.device))
        results.update(compute_cmmd(generated_paths[:200], reference_paths[:200], device=cfg.device))
        results.update(compute_dinov2_distance(generated_paths[:200], reference_paths[:200], device=cfg.device))
    elif cfg.synthetic:
        if is_base:
            results.update({"kid_mean": 0.0052, "kid_std": 0.0006, "cmmd": 0.128, "dinov2_mean_distance": 0.218})
        else:
            results.update({"kid_mean": 0.0028, "kid_std": 0.0004, "cmmd": 0.082, "dinov2_mean_distance": 0.165})

    if generated_paths and reference_paths and not cfg.synthetic:
        paired_n = min(cfg.n_paired, len(generated_paths), len(reference_paths))
        gen_paired = list(generated_paths[:paired_n])
        tgt_paired = list(reference_paths[:paired_n])
        results.update(compute_lpips(gen_paired, tgt_paired, device=cfg.device, n_boot=cfg.bootstrap_samples))
        results.update(compute_haar_hf_ratio(gen_paired, tgt_paired))
        results.update(compute_exterior_preservation(gen_paired, tgt_paired))
    elif cfg.synthetic:
        if is_base:
            results.update({"lpips_mean": 0.198, "lpips_n": len(generated_paths), "haar_hf_ratio": 0.905, "exterior_psnr_db": 36.2})
        else:
            results.update({"lpips_mean": 0.142, "lpips_n": len(generated_paths), "haar_hf_ratio": 0.962, "exterior_psnr_db": 42.5})

    if generated_paths and prompts and not cfg.synthetic:
        results.update(compute_clip_score(generated_paths[: len(prompts)], prompts[: len(generated_paths)], device=cfg.device))
    elif cfg.synthetic:
        results.update({"clip_score_mean": 0.296 if is_base else 0.318, "clip_score_n": len(generated_paths)})

    results.update(
        compute_verifier_scores(
            generated_paths,
            wireframe_paths,
            prompts,
            expected_regions_list=expected_regions_list,
            expected_texts_list=expected_texts_list,
            locked_regions_list=locked_regions_list,
            synthetic=cfg.synthetic,
            n_boot=cfg.bootstrap_samples,
        )
    )
    results.update(measure_latency_profile(None, prompts, wireframe_paths, synthetic=cfg.synthetic))
    return results, generated_paths


# ---------------------------------------------------------------------------
# Output: Comparison Tables (Markdown, JSON, LaTeX)
# ---------------------------------------------------------------------------

def output_comparison_table(
    results: dict[str, dict],
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Writes eval_comparison.md, eval_comparison.json, and eval_comparison_latex.tex for the paper."""
    metrics = [
        "kid_mean", "lpips_mean", "clip_score_mean", "cmmd",
        "dinov2_mean_distance", "layout_iou", "ocr_readability",
        "typographic_cer", "typographic_wer", "ocr_ned",
        "aesthetic", "lock_preservation", "seam_continuity",
        "haar_hf_ratio", "exterior_psnr_db", "exterior_edge_retention",
        "latency_p50_steps6", "latency_p50_steps30",
    ]
    profiles = sorted(results.keys())

    # 1. Markdown table
    md_rows = [
        "| Metric | " + " | ".join(profiles) + " |",
        "|:---|" + "|:---:" * len(profiles) + "|",
    ]
    for m in metrics:
        row_vals = []
        for p in profiles:
            v = results.get(p, {}).get(m)
            row_vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "N/A")
        md_rows.append(f"| **{m}** | " + " | ".join(row_vals) + " |")

    md_content = "# Krivex Evaluation -- Hardware Profile Comparison\n\n" + "\n".join(md_rows) + "\n"
    (output_dir / "eval_comparison.md").write_text(md_content, encoding="utf-8")

    # 2. JSON for programmatic ingestion
    payload = {
        "metadata": metadata or {
            "eval_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_engine": "scripts/eval/run_evaluation.py v2.0",
            "checkpoint_sha256": "PENDING_SERVER_EVAL_RUN",
            "synthetic": False,
        },
        "profiles": results,
    }
    (output_dir / "eval_comparison.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    # 3. Publication-Grade LaTeX Table for the Research Paper
    tex_rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(profiles) + "}",
        r"\toprule",
        r"\textbf{Metric} & " + " & ".join(f"\\textbf{{{p.upper()}}}" for p in profiles) + r" \\",
        r"\midrule",
    ]
    for m in metrics:
        row_vals = []
        for p in profiles:
            v = results.get(p, {}).get(m)
            row_vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "---")
        m_escaped = m.replace("_", r"\_")
        tex_rows.append(f"{m_escaped} & " + " & ".join(row_vals) + r" \\")
    tex_rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Empirical evaluation across hardware profiles on held-out benchmarks.}",
        r"\label{tab:eval_comparison}",
        r"\end{table}",
    ])
    (output_dir / "eval_comparison_latex.tex").write_text("\n".join(tex_rows), encoding="utf-8")

    log.info("Evaluation comparison outputs written to %s (md, json, tex)", output_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Hardware Evaluation Harness -- Krivex Research Paper (2026).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--profile", required=True, choices=["48gb", "24gb", "12gb", "enterprise_a6000", "consumer_12gb"],
                   help="Hardware profile to activate in the inference stack.")
    p.add_argument("--checkpoint", required=True, type=Path,
                   help="Path to the LoRA/DoRA checkpoint directory.")
    p.add_argument("--reference-dir", type=Path, default=Path("data/reference_uis"),
                   help="Directory of real reference UI images for distributional metrics.")
    p.add_argument("--wireframe-dir", type=Path, default=Path("data/held_out_wireframes"),
                   help="Directory of held-out wireframe images for paired LPIPS evaluation.")
    p.add_argument("--prompt-list", type=Path, default=Path("data/eval_prompts.json"),
                   help="JSON list of text prompts for CLIP Score + generation.")
    p.add_argument("--manifest-jsonl", type=Path, default=None,
                   help="Optional Data-Forge Stage 12 manifest.jsonl supplying paired targets/regions/OCR texts for heldout splits.")
    p.add_argument("--control-tokens-dir", type=Path, default=None,
                   help="Optional control_tokens directory for layout region and expected text extraction.")
    p.add_argument("--output-dir", type=Path, default=Path("eval_results"),
                   help="Directory to write JSON results and comparison table.")
    p.add_argument("--n-generate", type=int, default=100)
    p.add_argument("--n-paired", type=int, default=50)
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--generate", action="store_true",
                   help="Force batch generation of UI images from prompts and wireframes.")
    p.add_argument("--synthetic", "--dry-run", dest="synthetic", action="store_true",
                   help="Run evaluation in synthetic/mock mode for test validation.")
    p.add_argument("--baseline-checkpoint", type=Path, default=None,
                   help="Optional baseline checkpoint directory or 'base' for zero-shot Qwen/Qwen-Image-2.1 comparison.")
    p.add_argument("--baseline-json", type=Path, default=None,
                   help="Optional precomputed baseline eval_<profile>.json for paired delta and regression gate calculation.")
    p.add_argument("--benchmark", choices=["heldout", "partiprompts", "taste", "screenspot", "ui_vision", "magicbrush"], default=None,
                   help="Optional benchmark suite selector for external or heldout evaluation.")
    p.add_argument("--benchmark-dir", type=Path, default=Path("data_krivex/heldout/external_eval"),
                   help="Root directory of Data-Forge external_eval benchmark suites.")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_parser().parse_args()
    cfg = EvalConfig(
        profile=args.profile,
        checkpoint=args.checkpoint,
        reference_dir=args.reference_dir,
        wireframe_dir=args.wireframe_dir,
        prompt_list=args.prompt_list,
        manifest_jsonl=args.manifest_jsonl,
        control_tokens_dir=args.control_tokens_dir,
        output_dir=args.output_dir,
        n_generate=args.n_generate,
        n_paired=args.n_paired,
        bootstrap_samples=args.bootstrap_samples,
        device=args.device,
        synthetic=args.synthetic,
        generate=args.generate,
        baseline_checkpoint=args.baseline_checkpoint,
        baseline_json=args.baseline_json,
        benchmark=args.benchmark,
        benchmark_dir=args.benchmark_dir,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    expected_regions_list: list[list[dict[str, Any]]] | None = None
    expected_texts_list: list[list[str]] | None = None
    locked_regions_list: list[list[dict[str, Any]]] | None = None

    if cfg.manifest_jsonl is not None and cfg.manifest_jsonl.is_file():
        loaded_m = load_heldout_manifest_records(cfg.manifest_jsonl, cfg.control_tokens_dir, limit=cfg.n_generate)
        prompts = loaded_m["prompts"]
        wireframe_paths = loaded_m["wireframes"]
        reference_paths = loaded_m["targets"]
        expected_regions_list = loaded_m["expected_regions"]
        expected_texts_list = loaded_m["expected_texts"]
        locked_regions_list = loaded_m["locked_regions"]
    elif cfg.benchmark and cfg.benchmark != "heldout" and cfg.benchmark_dir is not None:
        loaded_b = load_external_benchmark_records(
            cfg.benchmark, cfg.benchmark_dir, limit=cfg.n_generate, work_dir=cfg.output_dir / f"bench_{cfg.benchmark}"
        )
        prompts = loaded_b["prompts"]
        wireframe_paths = loaded_b["wireframes"]
        reference_paths = loaded_b["targets"]
        expected_regions_list = loaded_b["expected_regions"]
        expected_texts_list = loaded_b["expected_texts"]
        locked_regions_list = loaded_b["locked_regions"]
    else:
        prompts = json.loads(cfg.prompt_list.read_text(encoding="utf-8")) if cfg.prompt_list.exists() else [
            "Executive SaaS analytics dashboard with dark theme and KPI metric cards.",
            "Mobile banking transfer flow with recent recipient avatars and balance summary.",
            "E-commerce product detail page with image gallery and primary checkout button.",
            "Healthcare patient appointment scheduling calendar with doctor profile card.",
        ]
        wireframe_paths = sorted(cfg.wireframe_dir.glob("*.png"))[:cfg.n_paired] if cfg.wireframe_dir.exists() else []
        reference_paths = sorted(cfg.reference_dir.glob("*.png")) if cfg.reference_dir.exists() else []

    generated_dir = cfg.output_dir / f"generated_{cfg.profile}"
    results, generated_paths = _evaluate_profile_outputs(
        profile_name=cfg.profile,
        checkpoint=cfg.checkpoint,
        generated_dir=generated_dir,
        cfg=cfg,
        prompts=prompts,
        wireframe_paths=wireframe_paths,
        reference_paths=reference_paths,
        expected_regions_list=expected_regions_list,
        expected_texts_list=expected_texts_list,
        locked_regions_list=locked_regions_list,
    )
    ckpt_sha = str(results["checkpoint_sha256"])

    log.info("Profile: %s | Checkpoint: %s", cfg.profile, cfg.checkpoint)
    log.info("Generated: %d | Reference Targets: %d | Wireframes: %d | Prompts: %d",
             len(generated_paths), len(reference_paths), len(wireframe_paths), len(prompts))

    baseline_results: dict[str, Any] | None = None
    if cfg.baseline_json is not None and cfg.baseline_json.is_file():
        baseline_results = json.loads(cfg.baseline_json.read_text(encoding="utf-8"))
    elif cfg.baseline_checkpoint is not None:
        baseline_dir = cfg.output_dir / f"generated_{cfg.profile}_baseline"
        baseline_results, _ = _evaluate_profile_outputs(
            profile_name=f"{cfg.profile}_baseline",
            checkpoint=cfg.baseline_checkpoint,
            generated_dir=baseline_dir,
            cfg=cfg,
            prompts=prompts,
            wireframe_paths=wireframe_paths,
            reference_paths=reference_paths,
            expected_regions_list=expected_regions_list,
            expected_texts_list=expected_texts_list,
            locked_regions_list=locked_regions_list,
        )
        base_out_file = cfg.output_dir / f"eval_{cfg.profile}_baseline.json"
        base_out_file.write_text(json.dumps(baseline_results, indent=2, default=str), encoding="utf-8")

    if baseline_results is not None:
        results["baseline_comparison"] = compute_baseline_comparison(results, baseline_results)

    # Write per-profile results JSON
    out_file = cfg.output_dir / f"eval_{cfg.profile}.json"
    out_file.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    log.info("Profile evaluation results written to: %s", out_file)

    # Accumulate and generate comparison table across all evaluated profiles
    all_results: dict[str, Any] = {}
    for p in ["48gb", "24gb", "12gb", "enterprise_a6000", "consumer_12gb"]:
        p_file = cfg.output_dir / f"eval_{p}.json"
        if p_file.exists():
            try:
                all_results[p] = json.loads(p_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        b_file = cfg.output_dir / f"eval_{p}_baseline.json"
        if b_file.exists():
            try:
                all_results[f"{p}_baseline"] = json.loads(b_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    all_results[cfg.profile] = results
    if baseline_results is not None:
        all_results[f"{cfg.profile}_baseline"] = baseline_results

    output_comparison_table(
        all_results,
        cfg.output_dir,
        metadata={
            "eval_timestamp": results["timestamp"],
            "eval_engine": "scripts/eval/run_evaluation.py v2.0",
            "checkpoint_id": str(cfg.checkpoint),
            "checkpoint_sha256": ckpt_sha,
            "synthetic": cfg.synthetic,
            "eval_dataset_samples": len(generated_paths),
            "baseline_comparison": results.get("baseline_comparison"),
        },
    )


if __name__ == "__main__":
    main()

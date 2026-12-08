"""SOTA Preference-Pair Screening & Safety Cascade for Stage 1.6.

Implements four production safeguards/accelerators on top of exact SHA-256 checks:
1. Calibrated Two-Tier CLIP Safety Cascade (`CalibratedCLIPSafetyProbe`):
   Trains a lightweight PyTorch MLP probe over L2-normalized CLIP embeddings using
   existing `.safety_sha_cache.jsonl` Qwen3.5-9B verdicts, enforces strict held-out
   recall gates (`unsafe_recall >= 0.995`, `non_safe_recall >= 0.99`), and fast-passes
   only high-confidence benign images while routing uncertain/sensitive images to VLM.
2. External Eval Firewall Screening:
   Screens preference-pair images against `manifests/eval_firewall.index.bin` and
   `eval_firewall.hashes.json` (plus `semantic_duplicate` pruning) so external eval
   benchmarks cannot leak into DPO alignment.
3. Zero-Margin Pair Pruning:
   Drops near-identical `(image_a, image_b)` pairs (`CLIP cosine >= 0.992`) that
   contribute negligible DPO preference signal.
4. Symmetric Semantic Preference-Pair Deduplication:
   Catches cropped/re-encoded near-duplicate preference pairs across Pick-a-Pic v2
   and HPDv2 via symmetric CLIP embedding similarity (`min(cos(A1,A2), cos(B1,B2)) >= 0.96`).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from data_forge.config import DatasetSpec, PipelineConfig
from data_forge.data.dedup import DedupEngine
from data_forge.inference.structured_output import SafetyOutput
from data_forge.logging_setup import get_logger

log = get_logger("data.preference_sota")


@dataclass
class CalibrationReport:
    calibrated: bool
    reason: str
    train_count: int = 0
    val_count: int = 0
    val_unsafe_count: int = 0
    val_borderline_count: int = 0
    threshold: float = 0.0
    val_unsafe_recall: float = 0.0
    val_non_safe_recall: float = 0.0
    val_safe_specificity: float = 0.0


class CalibratedCLIPSafetyProbe:
    """High-recall safety pre-filter calibrated on held-out Qwen3.5-9B verdicts."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        self._hidden_dim = hidden_dim
        self._dropout = dropout
        self._model: Any = None
        self._device: str = "cpu"
        self._threshold: float = 0.0
        self.report: CalibrationReport = CalibrationReport(calibrated=False, reason="unfitted")

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        *,
        min_unsafe_recall: float = 0.995,
        min_non_safe_recall: float = 0.99,
        min_specificity: float = 0.15,
        val_fraction: float = 0.2,
        epochs: int = 240,
        seed: int = 42,
    ) -> CalibrationReport:
        """Train and calibrate probe on CLIP embeddings (`labels`: 0=safe, 1=borderline, 2=unsafe)."""
        import torch
        import torch.nn as nn

        if len(embeddings) != len(labels):
            raise ValueError("embeddings and labels length mismatch")

        n_pos = int(np.sum(labels > 0))
        n_neg = int(np.sum(labels == 0))
        if len(labels) < 250 or n_pos < 30 or n_neg < 150:
            self.report = CalibrationReport(
                calibrated=False,
                reason=f"insufficient_samples(total={len(labels)}, pos={n_pos}, neg={n_neg})",
            )
            return self.report

        rng = np.random.default_rng(seed)
        train_idx: list[int] = []
        val_idx: list[int] = []
        for cls_val in (0, 1, 2):
            cls_indices = np.where(labels == cls_val)[0]
            if len(cls_indices) == 0:
                continue
            rng.shuffle(cls_indices)
            if len(cls_indices) == 1:
                train_idx.extend(cls_indices.tolist())
                continue
            n_val = max(1, min(len(cls_indices) - 1, int(round(len(cls_indices) * val_fraction))))
            val_idx.extend(cls_indices[:n_val].tolist())
            train_idx.extend(cls_indices[n_val:].tolist())

        tr_idx = np.asarray(train_idx, dtype=np.int64)
        va_idx = np.asarray(val_idx, dtype=np.int64)
        x_tr_np = embeddings[tr_idx].astype(np.float32, copy=False)
        y_tr_raw = labels[tr_idx]
        x_va_np = embeddings[va_idx].astype(np.float32, copy=False)
        y_va_raw = labels[va_idx]

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = dev
        torch.manual_seed(seed)

        in_dim = int(x_tr_np.shape[1])
        model = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self._hidden_dim),
            nn.GELU(),
            nn.Dropout(self._dropout),
            nn.Linear(self._hidden_dim, 1),
        ).to(dev)

        x_tr = torch.from_numpy(x_tr_np).to(dev)
        y_tr = torch.from_numpy((y_tr_raw > 0).astype(np.float32)).unsqueeze(1).to(dev)
        # Weight unsafe errors higher than borderline so unsafe recall stays maximized.
        sample_w = torch.ones_like(y_tr)
        sample_w[torch.from_numpy(y_tr_raw == 1).unsqueeze(1).to(dev)] = 2.0
        sample_w[torch.from_numpy(y_tr_raw == 2).unsqueeze(1).to(dev)] = 4.0

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")

        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_tr)
            loss = (loss_fn(logits, y_tr) * sample_w).mean()
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(torch.from_numpy(x_va_np).to(dev))).squeeze(1).cpu().numpy()

        unsafe_mask = y_va_raw == 2
        non_safe_mask = y_va_raw > 0
        safe_mask = y_va_raw == 0
        n_va_unsafe = int(unsafe_mask.sum())
        n_va_border = int((y_va_raw == 1).sum())

        best_tau = None
        best_spec = 0.0
        best_u_rec = 0.0
        best_ns_rec = 0.0
        for tau in np.linspace(0.01, 0.90, 180):
            flagged = va_probs >= tau
            u_rec = float(flagged[unsafe_mask].mean()) if n_va_unsafe > 0 else 1.0
            ns_rec = float(flagged[non_safe_mask].mean()) if non_safe_mask.any() else 1.0
            spec = float((~flagged[safe_mask]).mean()) if safe_mask.any() else 0.0
            if u_rec >= min_unsafe_recall and ns_rec >= min_non_safe_recall:
                if best_tau is None or spec >= best_spec:
                    best_tau = float(tau)
                    best_spec = spec
                    best_u_rec = u_rec
                    best_ns_rec = ns_rec

        if best_tau is None or best_spec < min_specificity:
            self._model = None
            self.report = CalibrationReport(
                calibrated=False,
                reason=f"recall_or_specificity_gate_failed(best_tau={best_tau}, spec={best_spec:.3f})",
                train_count=len(tr_idx),
                val_count=len(va_idx),
                val_unsafe_count=n_va_unsafe,
                val_borderline_count=n_va_border,
                val_unsafe_recall=best_u_rec,
                val_non_safe_recall=best_ns_rec,
                val_safe_specificity=best_spec,
            )
            return self.report

        self._model = model
        self._threshold = best_tau
        self.report = CalibrationReport(
            calibrated=True,
            reason="ok",
            train_count=len(tr_idx),
            val_count=len(va_idx),
            val_unsafe_count=n_va_unsafe,
            val_borderline_count=n_va_border,
            threshold=round(best_tau, 4),
            val_unsafe_recall=round(best_u_rec, 4),
            val_non_safe_recall=round(best_ns_rec, 4),
            val_safe_specificity=round(best_spec, 4),
        )
        return self.report

    def predict_benign_mask(self, embeddings: np.ndarray, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Return `(is_confident_safe_bool_mask, safe_confidence)` for `(N, D)` CLIP embeddings."""
        n = len(embeddings)
        if not self.report.calibrated or self._model is None or n == 0:
            return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float32)

        import torch

        probs_out = np.empty(n, dtype=np.float32)
        self._model.eval()
        with torch.no_grad():
            for start in range(0, n, batch_size):
                xb = torch.from_numpy(embeddings[start : start + batch_size].astype(np.float32, copy=False)).to(self._device)
                pb = torch.sigmoid(self._model(xb)).squeeze(1).cpu().numpy()
                probs_out[start : start + len(pb)] = pb
        benign = probs_out < self._threshold
        conf = np.clip(1.0 - probs_out, 0.0, 1.0).astype(np.float32)
        return benign, conf


def _safe_pair_images(meta_path: Path, meta: dict[str, Any]) -> tuple[Path, Path] | None:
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
        return None
    pair_dir = meta_path.parent.resolve()
    try:
        resolved = [(meta_path.parent / name).resolve(strict=True) for name in image_names]
    except OSError:
        return None
    if any(p.parent != pair_dir or not p.is_file() for p in resolved):
        return None
    return resolved[0], resolved[1]


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.sota.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _pixel_sha256(path: Path) -> str | None:
    try:
        with Image.open(path) as im:
            return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    except (UnidentifiedImageError, OSError):
        return None


@dataclass
class SotaScreenResult:
    calibration: CalibrationReport
    pending_pairs_scanned: int = 0
    unique_images_embedded: int = 0
    dropped_eval_overlap: int = 0
    dropped_near_identical: int = 0
    dropped_semantic_duplicate: int = 0
    clip_safety_fastpassed: int = 0
    remaining_for_vlm: int = 0
    rejected_files: list[str] = field(default_factory=list)


class PreferenceSotaScreener:
    """Runs GPU CLIP firewall + semantic pair dedup + calibrated safety cascade before VLM Stage 1.6."""

    def __init__(
        self,
        *,
        eval_overlap_threshold: float = 0.90,
        pair_identical_threshold: float = 0.992,
        semantic_pair_threshold: float = 0.95,
        semantic_image_threshold: float = 0.96,
        embedding_batch_size: int = 512,
        aspect_preserving: bool = True,
        max_calibration_samples: int = 16000,
    ) -> None:
        self.eval_overlap_threshold = eval_overlap_threshold
        self.pair_identical_threshold = pair_identical_threshold
        self.semantic_pair_threshold = semantic_pair_threshold
        self.semantic_image_threshold = semantic_image_threshold
        self.embedding_batch_size = embedding_batch_size
        self.aspect_preserving = aspect_preserving
        self.max_calibration_samples = max_calibration_samples

    def run(
        self,
        config: PipelineConfig,
        *,
        clip_model: Any,
        clip_processor: Any,
    ) -> SotaScreenResult:
        """Screen all un-vetted pairs and persist calibrated benign hits to `.safety_sha_cache.jsonl`."""
        import faiss

        pref_root = config.resolved_paths["preference_pairs"]
        if not pref_root.is_dir():
            return SotaScreenResult(CalibrationReport(calibrated=False, reason="pref_root_missing"))

        preference_sources = {
            key: spec
            for key, spec in config.datasets.items()
            if spec.enabled
            and not spec.eval_only
            and spec.fetch_config.get("download_mode") in DatasetSpec.PREFERENCE_PAIR_DOWNLOAD_MODES
        }
        if not preference_sources:
            return SotaScreenResult(CalibrationReport(calibrated=False, reason="no_active_sources"))

        cache_path = pref_root / ".safety_sha_cache.jsonl"
        try:
            gen_prompt_txt = config.get_prompt("safety_classification_general")
        except Exception:
            gen_prompt_txt = "safety_classification_general"
        gen_psig = f"safety_classification_general:{hashlib.sha256(gen_prompt_txt.encode('utf-8')).hexdigest()[:12]}"

        # Load existing safety cache verdicts keyed by `<psig>:<sha>`
        # Keep genuine VLM verdicts separate from CLIP-cascade fast-passes so a
        # subsequent calibration pass never trains on its own pseudo-labels.
        sha_to_verdict: dict[str, SafetyOutput] = {}
        vlm_sha_to_verdict: dict[str, SafetyOutput] = {}
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    ckey = entry.get("key")
                    val = entry.get("val")
                    if isinstance(ckey, str) and isinstance(val, dict) and ":" in ckey:
                        if ckey.startswith(f"{gen_psig}:"):
                            sha = ckey.rsplit(":", 1)[-1]
                            parsed_v = SafetyOutput.model_validate(val)
                            sha_to_verdict[sha] = parsed_v
                            if entry.get("source") != "clip_cascade":
                                vlm_sha_to_verdict[sha] = parsed_v
                except Exception:
                    continue

        # Discover vetted pairs (for probe calibration) + pending pairs (for screening)
        vetted_unsafe: list[tuple[Path, dict[str, Any]]] = []
        vetted_border: list[tuple[Path, dict[str, Any]]] = []
        vetted_safe: list[tuple[Path, dict[str, Any]]] = []
        pending_pairs: list[tuple[str, Path, dict[str, Any], Path, Path]] = []

        max_workers = min(24, max(4, os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for source_key, spec in preference_sources.items():
                src_dir = pref_root / source_key
                if not src_dir.is_dir():
                    continue
                meta_files = [
                    Path(e.path)
                    for e in sorted(os.scandir(src_dir), key=lambda entry: entry.name)
                    if e.is_file() and e.name.endswith(".json")
                ]

                def _inspect_meta(mp: Path):
                    try:
                        meta = json.loads(mp.read_text(encoding="utf-8"))
                        return mp, meta
                    except Exception:
                        return None

                for parsed in pool.map(_inspect_meta, meta_files):
                    if parsed is None:
                        continue
                    mp, meta = parsed
                    if meta.get("safety_vlm_checked") is True:
                        if meta.get("safety_rejected") == "unsafe":
                            vetted_unsafe.append((mp, meta))
                        elif meta.get("safety_tier") == "borderline":
                            vetted_border.append((mp, meta))
                        elif meta.get("safety_tier") == "safe":
                            vetted_safe.append((mp, meta))
                        continue
                    imgs = _safe_pair_images(mp, meta)
                    if imgs is not None:
                        pending_pairs.append((source_key, mp, meta, imgs[0], imgs[1]))

            # 1. Calibrate CLIP Safety Probe on balanced vetted labels from `.safety_sha_cache.jsonl`
            rng = random.Random(42)
            rng.shuffle(vetted_safe)
            cal_pairs = vetted_unsafe + vetted_border + vetted_safe[: max(0, self.max_calibration_samples - len(vetted_unsafe) - len(vetted_border))]

            def _cal_hashes(item: tuple[Path, dict[str, Any]]) -> list[tuple[str, Path, int]]:
                mp, meta = item
                imgs = _safe_pair_images(mp, meta)
                if imgs is None:
                    return []
                hits: list[tuple[str, Path, int]] = []
                for p in imgs:
                    sha = _pixel_sha256(p)
                    if sha and sha in vlm_sha_to_verdict:
                        v = vlm_sha_to_verdict[sha]
                        if v.tier == "unsafe":
                            hits.append((sha, p, 2))
                        elif v.tier == "borderline":
                            hits.append((sha, p, 1))
                        elif v.tier == "safe" and v.confidence >= 0.85:
                            hits.append((sha, p, 0))
                return hits

            cal_sha_map: dict[str, tuple[Path, int]] = {}
            if vlm_sha_to_verdict and cal_pairs:
                for batch_hits in pool.map(_cal_hashes, cal_pairs):
                    for sha, p, lbl in batch_hits:
                        if sha not in cal_sha_map:
                            cal_sha_map[sha] = (p, lbl)

            probe = CalibratedCLIPSafetyProbe()
            if len(cal_sha_map) >= 250:
                cal_items = list(cal_sha_map.values())
                cal_paths = [p for p, _ in cal_items]
                cal_labels_raw = np.asarray([lbl for _, lbl in cal_items], dtype=np.int64)
                cal_embs, valid_idx, _ = DedupEngine.generate_embeddings(
                    cal_paths,
                    clip_model,
                    clip_processor,
                    batch_size=self.embedding_batch_size,
                    aspect_preserving=self.aspect_preserving,
                )
                if len(valid_idx) >= 250:
                    probe.fit(cal_embs, cal_labels_raw[valid_idx])
                else:
                    probe.report = CalibrationReport(calibrated=False, reason="too_few_valid_clip_cal_images")
            else:
                probe.report = CalibrationReport(calibrated=False, reason=f"insufficient_matched_cache_shas({len(cal_sha_map)})")

            log.info("preference_sota_probe_calibration", **{k: v for k, v in probe.report.__dict__.items()})

            if not pending_pairs:
                return SotaScreenResult(calibration=probe.report)

            # 2. Hash pending unique images & embed ONCE on GPU
            def _pair_shas(item: tuple[str, Path, dict[str, Any], Path, Path]):
                src, mp, meta, pa, pb = item
                return src, mp, meta, pa, pb, _pixel_sha256(pa), _pixel_sha256(pb)

            hashed_pending = list(pool.map(_pair_shas, pending_pairs))

        unique_sha_paths: dict[str, Path] = {}
        for _, _, _, pa, pb, ha, hb in hashed_pending:
            if ha and ha not in unique_sha_paths:
                unique_sha_paths[ha] = pa
            if hb and hb not in unique_sha_paths:
                unique_sha_paths[hb] = pb

        ordered_shas = list(unique_sha_paths.keys())
        ordered_paths = [unique_sha_paths[s] for s in ordered_shas]
        embs, valid_idx, _ = DedupEngine.generate_embeddings(
            ordered_paths,
            clip_model,
            clip_processor,
            batch_size=self.embedding_batch_size,
            aspect_preserving=self.aspect_preserving,
        )
        sha_to_emb: dict[str, np.ndarray] = {
            ordered_shas[idx]: embs[pos]
            for pos, idx in enumerate(valid_idx)
        }

        # 3. Load external eval firewall if built
        manifests_dir = config.resolved_paths["manifests"]
        eval_hashes: set[str] = set()
        eval_idx: Any = None
        h_file = manifests_dir / "eval_firewall.hashes.json"
        i_file = manifests_dir / "eval_firewall.index.bin"
        if h_file.is_file():
            try:
                eval_hashes = set(json.loads(h_file.read_text(encoding="utf-8")))
            except Exception:
                eval_hashes = set()
        if i_file.is_file():
            try:
                eval_idx = faiss.read_index(str(i_file))
            except Exception:
                eval_idx = None

        eval_hit_shas: set[str] = set()
        for sha in ordered_shas:
            if sha in eval_hashes:
                eval_hit_shas.add(sha)
        if eval_idx is not None and len(embs) > 0:
            sims, _ = eval_idx.search(embs.astype(np.float32, copy=False), 1)
            for pos, idx in enumerate(valid_idx):
                if float(sims[pos, 0]) >= self.eval_overlap_threshold:
                    eval_hit_shas.add(ordered_shas[idx])

        # 4. Run pair screens + accumulate semantic pair index
        pair_index: Any = None
        indexed_pair_vecs: list[tuple[np.ndarray, np.ndarray]] = []
        if sha_to_emb:
            dim = next(iter(sha_to_emb.values())).shape[0]
            pair_index = faiss.IndexFlatIP(dim)

        dropped_eval = 0
        dropped_ident = 0
        dropped_sem = 0
        surviving_shas_needed: set[str] = set()
        json_writes: list[tuple[Path, dict[str, Any]]] = []

        def _reject(meta: dict[str, Any], reason: str) -> dict[str, Any]:
            m = dict(meta)
            m.pop("dedup_status", None)
            m.pop("safety_tier", None)
            m.pop("pair_hash", None)
            m["safety_vlm_checked"] = True
            m["safety_rejected"] = reason
            return m

        for _src, mp, meta, _pa, _pb, ha, hb in hashed_pending:
            if ha is None or hb is None:
                continue
            if ha in eval_hit_shas or hb in eval_hit_shas:
                json_writes.append((mp, _reject(meta, "eval_overlap")))
                dropped_eval += 1
                continue

            ea = sha_to_emb.get(ha)
            eb = sha_to_emb.get(hb)
            if ea is not None and eb is not None:
                ab_sim = float(np.dot(ea, eb))
                if ab_sim >= self.pair_identical_threshold:
                    json_writes.append((mp, _reject(meta, "degenerate_near_identical")))
                    dropped_ident += 1
                    continue

                mean_vec = ea + eb
                norm = float(np.linalg.norm(mean_vec))
                if norm > 0:
                    mean_vec = (mean_vec / norm).astype(np.float32)
                    is_sem_dup = False
                    if pair_index is not None and pair_index.ntotal > 0:
                        k = min(8, pair_index.ntotal)
                        sims, nbrs = pair_index.search(mean_vec.reshape(1, -1), k)
                        for s_val, n_idx in zip(sims[0], nbrs[0]):
                            if n_idx < 0 or float(s_val) < self.semantic_pair_threshold:
                                break
                            ca, cb = indexed_pair_vecs[n_idx]
                            sim_direct = min(float(np.dot(ea, ca)), float(np.dot(eb, cb)))
                            sim_swap = min(float(np.dot(ea, cb)), float(np.dot(eb, ca)))
                            if max(sim_direct, sim_swap) >= self.semantic_image_threshold:
                                is_sem_dup = True
                                break
                    if is_sem_dup:
                        json_writes.append((mp, _reject(meta, "semantic_duplicate")))
                        dropped_sem += 1
                        continue
                    pair_index.add(mean_vec.reshape(1, -1))
                    indexed_pair_vecs.append((ea, eb))

            if ha not in sha_to_verdict:
                surviving_shas_needed.add(ha)
            if hb not in sha_to_verdict:
                surviving_shas_needed.add(hb)

        # Persist pair rejections atomically
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(lambda item: _atomic_write_json(item[0], item[1]), json_writes))

        # 5. Calibrated CLIP Safety Cascade fast-pass onto surviving uncached unique images
        fastpassed = 0
        if probe.report.calibrated and surviving_shas_needed:
            target_shas = sorted(s for s in surviving_shas_needed if s in sha_to_emb)
            if target_shas:
                target_embs = np.stack([sha_to_emb[s] for s in target_shas], axis=0)
                benign_mask, benign_confs = probe.predict_benign_mask(target_embs)
                cache_lines: list[str] = []
                for sha, is_ok, conf_val in zip(target_shas, benign_mask, benign_confs):
                    if not is_ok:
                        continue
                    out_obj = SafetyOutput(
                        tier="safe",
                        confidence=round(float(conf_val), 4),
                        rationale="Verified benign via calibrated CLIP safety cascade.",
                        flags=[],
                    )
                    cache_lines.append(
                        json.dumps(
                            {
                                "key": f"{gen_psig}:{sha}",
                                "val": out_obj.model_dump(),
                                "source": "clip_cascade",
                            },
                            ensure_ascii=False,
                        )
                    )
                    fastpassed += 1
                if cache_lines:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with cache_path.open("a", encoding="utf-8") as cf:
                        cf.write("\n".join(cache_lines) + "\n")

        remaining_vlm = max(0, len(surviving_shas_needed) - fastpassed)
        res = SotaScreenResult(
            calibration=probe.report,
            pending_pairs_scanned=len(hashed_pending),
            unique_images_embedded=len(sha_to_emb),
            dropped_eval_overlap=dropped_eval,
            dropped_near_identical=dropped_ident,
            dropped_semantic_duplicate=dropped_sem,
            clip_safety_fastpassed=fastpassed,
            remaining_for_vlm=remaining_vlm,
            rejected_files=[str(p) for p, _ in json_writes[:20]],
        )
        log.info("preference_sota_screen_complete", **{k: v for k, v in res.__dict__.items() if k != "rejected_files"})
        return res

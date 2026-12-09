# Unified evaluation protocol

Status: implementation-aligned publication metric contract, 2026-12-10

Krivex now emits a `krivex.eval.v1` receipt for verifier-backed finalization.
The receipt combines several dimensions, reports missing dimensions explicitly,
and never turns a paper-reported correlation into an uncalibrated production
pass/fail claim.

## Metric stack

| Dimension | Current implementation | Standard / research basis | Current target |
|---|---|---|---:|
| Safety | Safety verifier gate | Product safety requirement | ≥ 0.90 |
| Text/image compatibility | CLIP alignment | CLIPScore shows reference-free CLIP metrics can correlate with human judgments, but warns of domain weaknesses (EMNLP 2021, [DOI:10.18653/v1/2021.emnlp-main.595](https://doi.org/10.18653/v1/2021.emnlp-main.595)) | ≥ 0.70 |
| OCR readability | OCR confidence + alphanumeric heuristic; optional CER/WER against Layout IR literals | CER/WER are interpretable text fidelity metrics; fixed OCR engine and preprocessing are required | ≥ 0.80 score; CER/WER recorded when references exist |
| Layout adherence | Contour-detected region IoU against Layout IR and lock regions | IoU is a structural metric, not an aesthetic metric; future semantic detector can replace contours | ≥ 0.70 |
| Aesthetic quality | Existing aesthetic verifier | Must be calibrated against held-out human ratings; no universal threshold is assumed | ≥ 0.70 |
| Handoff consistency | CLIP image-image similarity + paired Target LPIPS | Deep perceptual features against paired ground-truth targets (`target_image`, never wireframe) outperform pixel metrics (LPIPS, IEEE/CVF CVPR 2018, [DOI:10.1109/CVPR.2018.00068](https://doi.org/10.1109/CVPR.2018.00068)) | ≥ 0.65 (handoff); LPIPS ≤ 0.180 |
| Lock & zero-blend edge integrity | Pixel preservation complement inside protected regions + Exterior PSNR/Edge Retention | Bitwise donor preservation (`S_lock`), gradient harmony without perimeter haloing (ACM TOG 2003, [DOI:10.1145/882262.882269](https://doi.org/10.1145/882262.882269)) | ≥ 0.95 (product goal 1.000) |
| Spectral micro-detail retention | 2D Haar wavelet HF subband energy ratio (`LH+HL+HH`) | Preserves hairline strokes, irises, and small glyphs against $2\times 2$ DiT smoothing (Wavelet Diffusion, IEEE/CVF CVPR 2023) | ≥ 0.90 of target HF energy |
| Distributional & semantic realism | Unbiased KID + CMMD + DINOv2 distance | CMMD avoids Gaussian assumptions of FID (Jayasumana et al., IEEE/CVF CVPR 2024, [DOI:10.1109/CVPR52733.2024.00889](https://doi.org/10.1109/CVPR52733.2024.00889)); DINOv2 (TMLR 2024) | KID ≤ 0.004 |

## Aggregation

The receipt records each metric separately and computes a geometric mean over
available metrics. The geometric mean penalizes a single weak dimension more
than an arithmetic mean. A receipt is:

- `pass` only when all required metrics are available and meet targets;
- `fail` when all required metrics are present but at least one misses target;
- `incomplete` when any required metric is unavailable;
- safety remains a separate hard gate and is never averaged away.

The current thresholds are **Krivex project targets**, not claimed universal
standards. They must be calibrated on a fixed source-disjoint validation set
with bootstrap confidence intervals before being used as paper results.

## Evaluation receipt

`FinalizeOutput.evaluation_receipt` contains:

- policy version;
- raw metric values;
- per-metric target and pass status;
- missing and failed metric lists;
- geometric aggregate;
- safety score and gate result;
- calibration status;
- metric references.

The same receipt is available through the normal session response and therefore
can be joined to a training or inference run ID without scraping logs.

## 2026 DiT Benchmark Standards & Paper-Release Gates

For peer-reviewed conference/journal release (`NeurIPS` / `ICLR` / `CVPR` / `TPAMI`), `scripts/eval/run_evaluation.py` and `scripts/eval/ingest_eval_results.py` enforce:

1. **Five Standard Benchmark Axes**:
   - *Compositional & Dense T2I*: **GenEval** (*NeurIPS 2023*), **DPG-Bench / ELLA** (*AAAI 2025*), **OneIG-Bench** (*NeurIPS 2025*), **T2I-CompBench++** (*NeurIPS 2023* / *IEEE TPAMI 2025*), **PartiPrompts** (*TMLR 2022*).
   - *Dense Visual Typography*: **LongText-Bench**, **CVTG-2K**, **MARIO-Eval / TextDiffuser-2** (*ECCV 2024*), **AnyText** (*ICLR 2024*), and layout-anchored `DBNet + SVTR` `CER`, `WER`, `1 - NED`.
   - *Controlled & Zero-Blend Editing*: **MagicBrush** (*NeurIPS 2023*), **Emu Edit** (*CVPR 2024*), **ImgEdit-Bench** (*NeurIPS 2025*), **GEdit-Bench**, plus `exterior_psnr_db`, `exterior_edge_retention`, `haar_hf_ratio`, and `ArcFace` (*CVPR 2019*) identity retention under `minimal_edit`.
   - *UI Structural Grounding & Human Design Preference*: source-disjoint held-out `data_krivex` pairs (`--manifest-jsonl`), **ScreenSpot** (*ACL 2024*), **UI-Vision**, **TASTE**, **Pick-a-Pic** (*NeurIPS 2023*), **HPS** (*ICCV 2023*).
   - *Few-Step Trajectory Pareto*: measured wall-clock latency (`torch.cuda.synchronize()`) and quality retention across 4 / 6 / 8 / 28 / 40 NFE (`Base Qwen-Image-2.1`, `Stage 1 SFT DoRA`, `Stage 2 DiffusionNFT`, `Stage 2 Flow-DPO`, `Stage 3 CFM`).
2. **Fail-Closed Publication Integrity**:
   - `run_evaluation.py` never substitutes hardcoded fallback numbers or blank-box fake images when `synthetic=False`, never measures LPIPS against grayscale wireframes (paired targets only), never computes vacuous `layout_iou = 1.0` when `expected_regions` are absent, and supports paired zero-shot baseline comparison (`--baseline-checkpoint base` / `--baseline-json`) with fail-closed `regression_gate_passed` checks against unadapted `Qwen/Qwen-Image-2.1`.
   - `ingest_eval_results.py` rejects `synthetic=True`, `synthetic_template=True`, `"PENDING..."` `checkpoint_sha256`, or missing/null required bounds, and requires per-sample `bootstrap_ci95` (`n_boot = 1000`) plus $\ge 3$ evaluation seeds on core ablations before updating paper tables.

## Validation procedure

1. Freeze model, adapter (`SHA-256`), prompt set, seed policy ($\ge 3$ seeds), evaluator versions, and source-disjoint split manifest (`--manifest-jsonl`).
2. Run zero-shot `Qwen/Qwen-Image-2.1`, `FLUX.1-Dev` (open DiT baseline), Stage 1 SFT DoRA, Stage 2 DiffusionNFT, Stage 2 Flow-DPO, and Stage 3 CFM under the identical harness.
3. Record per-sample receipts, mean, median, std, bootstrap 95% CI, missing-metric rate, safety-gate failures, and OOM/fallback rate.
4. Use TASTE as strictly held-out human evaluation; never tune thresholds or select adapters on test splits.
5. Report CER/WER/NED only with the exact OCR engine, language, preprocessing, and reference literals recorded.

## Interpretation boundary

CLIPScore, LPIPS, IoU, OCR, and aesthetic scores measure different properties.
No single score establishes UI quality. A high CLIP score cannot compensate for
bad typography, a high IoU cannot prove visual appeal, and a low LPIPS distance
is not automatically desirable for an intentional edit. The combined receipt
exists to expose these tradeoffs rather than hide them in one number.

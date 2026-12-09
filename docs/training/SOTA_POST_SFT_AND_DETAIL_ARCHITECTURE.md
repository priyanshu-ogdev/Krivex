# Krivex Unified SOTA Architecture: Generalization, Face & Detail Integrity, Minimal-Edit DiT, and Post-SFT Alignment

> **Citation & Integrity Standard:** Every mathematical formulation below is verified against peer-reviewed proceedings (`IEEE/CVF CVPR`, `IEEE/CVF ICCV`, `NeurIPS`, `ICML/PMLR`, `ICLR`, `ACM SIGGRAPH/TOG`) and archived in [`docs/citations.md`](../citations.md). Official publisher credentials supplied locally are kept strictly outside git and untracked files.

---

## 1. Root-Cause Audit Summary

1. **Blurred-Face PII Supervision Leak (`1,483 / 31,090` active UI records)**:
   Data-Forge's [s03_5_pii_scrub.py](../../data-forge/src/data_forge/stages/s03_5_pii_scrub.py) blurs detected human faces via elliptical Gaussian blur (`blur_kernel_size: 99`) and records face coordinates in `manifest.db` (`pii_detections_json`), while [s12_model_data_export.py](../../data-forge/src/data_forge/stages/s12_model_data_export.py) previously omitted PII boxes from exported training manifests. Without spatial loss masking, supervised flow-matching teaches `Qwen/Qwen-Image-2.1` to synthesize Gaussian smudges whenever an avatar, testimonial, or portrait region appears.
2. **Under-Utilized High-Resolution Natural & Face Corpus (`93,982` `hpdv2` / `pickapic_v2` pairs)**:
   Sampling `data_krivex/preference_pairs/` on `krivex-gpu` confirmed `30.8%` (`hpdv2`) and `38.0%` (`pickapic_v2`) contain face/portrait prompts, yet all `93,982` pairs lack wireframe condition images (`c`). Feeding them as unconditioned T2I into [train_dpo.py](../../training/src/krivex_training/polish/train_dpo.py) causes catastrophic forgetting of wireframe adherence, whereas discarding them wastes crisp portrait/lighting/skin-detail supervision.
3. **Latent `2x2` Patch & Fourier Spectral Bias**:
   Standard spatial MSE oversmooths 1px dividers, typography strokes, iris detail, skin pores, and hairline edges near `16x` VAE and `2x2` DiT patch boundaries.
4. **Blended Edges & Inflexible Binary Locking (`_apply_locked_regions` & `_build_inpaint_mask`)**:
   - Unfeathered hard pastes leave harsh photometric seams against mismatched backdrops, whereas naive RGB perimeter alpha averaging smears/blurs crisp edges (`edge haloing`).
   - Binary all-or-nothing pixel copying overwrites `[x0:x1, y0:y1]` blindly, preventing **minimal localized feature edits** (e.g., rim lighting, eyewear, subtle expression tweaks) expected in modern DiT editors (`RF-Solver`, `FireFlow`, `KV-Edit`, `PuLID`, `UNO`, `OminiControl`).
5. **Formula & Wiring Audits in Legacy Post-SFT Branches (`polish-dpo` & `polish-cfm`)**:
   - `train_dpo.py` targeted text-to-image `AutoPipelineForText2Image`, called unsupported `encode_prompt(..., do_classifier_free_guidance=False)`, used 4D `shift_factor`/`scaling_factor` instead of `AutoencoderKLQwenImage21`'s `5D` per-channel `latents_mean`/`latents_std`, omitted `img_shapes`/`img_mask`, referenced undefined `_alpha`, and offloaded a redundant `14 GB` reference transformer.
   - `cfm_loss.py` left `solver` unused at 1st-order Euler, used `0.001` fixed mean Pseudo-Huber rather than iCT's normalized threshold + $\Delta t$-reciprocal weighting, and `train_polish_fast_preview.sh` only invoked a receipt script.

---

## 2. Three-Stage SOTA Training & Minimal-Edit Inference Funnel

```text
  Stage 12 Export (~36.7k UI pairs)         Preference Corpus (93.9k hpdv2/pickapic_v2)
        │ (+ manifest.db PII blur coords)         │ (top aesthetic & crisp-face winners)
        ▼                                         ▼ (Canny wireframe condition synthesis)
  [precompute_qwen_shards.py] ◄───────────────────┘ (opt-in domain-bridged train-only replay)
        │ NVMe .safetensors shards + latent-space `loss_weight_mask` (0 over PII blur)
        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Stage 1: SFT DoRA v2 (`train_sft_dora.py`)                                               │
│  • 12-Bucket UI Sweet Spot (~1.01–1.06 MP, FlexAttn, compile_repeated_blocks)            │
│  • DoRA (Liu et al. ICML 2024) + LoRA+ 4x LR_B / 0 WD Magnitude (Hayou et al. ICML 2024) │
│  • Masked Flow-Matching + Haar 2x2 Wavelet (CVPR 2023) + Focal Frequency Loss (ICCV 2021)│
│  • Partial-Horizon Minimal-Edit Mixture (`minimal_edit_prob=0.25`, sigma in [0.05,0.40]) │
└───────────────────────────────────────┬──────────────────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Stage 2: Verifiable Post-SFT Alignment (`train_post_sft.py`, PRD §6 compliant)          │
│  Primary: On-Policy DiffusionNFT (Zheng et al. ICLR 2026 Oral) + Flow-GRPO KL (NeurIPS25)│
│   • Rollout G=4 candidates/prompt (12 buckets, FlexAttn, true_cfg_scale=4.0)             │
│   • Deterministic Reward (no VLM-judge!): OCR CER (rapidocr) + Layout IoU + Wireframe    │
│   • Single-Transformer PEFT `set_adapter("sft_ref")` vs `"policy"` (-14 GB VRAM)         │
│  Ablation: Adapter-Toggled Paired Flow-DPO (`train_dpo.py`, Wallace CVPR24 / Kim NeurIPS)│
└───────────────────────────────────────┬──────────────────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Stage 3: Consistency / RF-Solver / MeanFlow Fast Distillation (`train_cfm_distill.py`)   │
│  • 2nd-Order Midpoint / RF-Solver Teacher ODE (Wang/Deng ICML 2025, O(dt^3) local error) │
│  • iCT Pseudo-Huber + 1/dt Weighting (Song & Dhariwal ICLR 2024) + Shortcut + MeanFlow   │
│  • Masked Haar Wavelet + Focal Frequency Preservation (4/6/8-step UI & portrait detail)  │
└───────────────────────────────────────┬──────────────────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Serving Compositor (`polish_backend_qwen.py`): Crisp Unblended Locks & Minimal DiT Edit  │
│  • `edge_preservation_mode="crisp"` (Default): 0% edge blurring; exact [y0:y1,x0:x1] +  │
│    razor-sharp binary masks (`score == 1.000`).                                          │
│  • `edge_preservation_mode="poisson"`: Discrete Jacobi Poisson LF illumination solver       │
│    (Perez et al. ACM TOG 2003) + 100% high-pass edge retention outside lock border.      │
│  • `preserve_mode="minimal_edit"`: Frequency-disentangled minimal edits (tau in [0.05,   │
│    0.85]) anchoring crisp facial HF detail (`ConsisID` CVPR25) without blurry borders.   │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Verified Mathematical Formulation Matrix

### 3.1 Masked Multi-Scale Haar Wavelet + Focal Frequency + Sobel Loss (`dora_sota.py`)
Given clean latent $x_1$, noisy latent $x_t = (1 - \sigma) x_1 + \sigma \epsilon$, one-step clean recovery $\hat{x}_1 = x_t - \sigma v_\theta$, and latent privacy mask $M \in \{0, 1\}^{B \times 1 \times 1 \times H_l \times W_l}$:
1. **Orthonormal $2 \times 2$ Haar DWT** *(Phung et al., IEEE/CVF CVPR 2023)* extracts $LH, HL, HH$ high-frequency subbands across levels $\ell \in \{1, 2\}$ matching Qwen's `2x2` spatial packing patches, weighted by shrunk privacy mask $M_\ell$ and timestep gate $(1-\sigma)^2 \mathbf{1}[\sigma < \sigma_{\text{cutoff}}]$.
2. **2D DFT Focal Frequency Loss** *(Jiang et al., IEEE/CVF ICCV 2021)* fills masked ovals with reference pixels ($\tilde{x}_1 = M \odot \hat{x}_1 + (1-M) \odot x_1$) to prevent spurious FFT ringing, then computes:
   $$\mathcal{L}_{\text{FFL}} = \frac{1}{MN}\sum_{u=0}^{M-1}\sum_{v=0}^{N-1} w(u,v) \left| F_r(u,v) - F_f(u,v) \right|^2, \qquad w(u,v) = \operatorname{norm}\!\left(\left|F_r(u,v) - F_f(u,v)\right|^\alpha\right).$$
3. **Partial-Horizon Minimal-Edit Sampling (`minimal_edit_prob = 0.25`)**: allocates $25\%$ of SFT steps to $\sigma \in [0.05, 0.40]$ so `Qwen-Image-2.1` specializes in subtle fine-detail edits and unblended facial/edge refinement.

### 3.2 Forward-Process DiffusionNFT + Flow-GRPO Trust Region (`post_sft_algs.py`)
For rollout group $\{x_1^{(k)}\}_{k=1}^K$ with pairwise win-rate/sigmoid optimality $r_k \in [0, 1]$ and frozen SFT reference velocity $v_{\text{old}}$:
$$v_\theta^+(x_t) = \beta v_\theta(x_t) + (1 - \beta)v_{\text{old}}(x_t), \qquad v_\theta^-(x_t) = -\beta v_\theta(x_t) + (1 + \beta)v_{\text{old}}(x_t)$$
$$\mathcal{L}_{\text{NFT}}(\theta) = \mathbb{E}\!\left[M \odot \Big(r_k \|v_\theta^+(x_t) - (x_1^{(k)} - x_0)\|^2 + (1 - r_k)\|v_\theta^-(x_t) - (x_1^{(k)} - x_0)\|^2\Big)\right] + \lambda_{\text{KL}}\mathbb{E}\!\left[M \odot \|v_\theta - v_{\text{old}}\|^2\right] + \lambda_{\text{freq}}\mathcal{L}_{\text{freq}}^+.$$
- Exact algebraic match to **DiffusionNFT** *(Zheng et al., ICLR 2026 Oral)* + explicit **Flow-GRPO** reference KL trust region *(Liu et al., NeurIPS 2025)*.
- **Flow-DPO Ablation (`dpo_loss.py`)**: $-\log\sigma(-\beta_{\text{code}}(\Delta_w - \Delta_l))$ with explicit equivalence $\beta_{\text{code}} = \beta_{\text{Wallace Eq. 14}}/2$, spatial `loss_weight_mask` support, and single-transformer adapter toggling (`--share-ref-transformer`).

### 3.3 Consistency / RF-Solver / MeanFlow Distillation (`cfm_loss.py`)
- **2nd-Order Midpoint / RF-Solver Teacher Integration** *(Wang et al., RF-Solver ICML 2025; Deng et al., FireFlow ICML 2025)*:
  $x_{\text{mid}} = x_{t_{n+1}} + \frac{\Delta t}{2} v_\phi(x_{t_{n+1}}, t_{n+1})$, $x_{t_n} = x_{t_{n+1}} + \Delta t\, v_\phi(x_{\text{mid}}, t_{\text{mid}})$, reducing local ODE teacher error from $\mathcal{O}(\Delta t^2)$ to $\mathcal{O}(\Delta t^3)$. Per-step `teacher_v_cache` eliminates redundant 7B teacher forward passes across consistency distillation and Shortcut loss evaluation.
- **Flow Euler Endpoint Parameterization & iCT Weighting** *(Song & Dhariwal, ICLR 2024; Frans et al., Shortcut Models ICLR 2025 Oral)*:
  `train_cfm_distill.py` enables `euler_flow_parameterization=True` so $f_\theta(x_t, t) = x_t - t v_\theta(x_t, t)$ satisfies $f(x_0, 0) = x_0$ and reaches zero loss identically at exact optimal-transport velocities without secondary EDM $c_{\text{skip}}/c_{\text{out}}$ attenuation bias, paired with iCT adaptive Pseudo-Huber $c = 0.00054\sqrt{d}$ and $\lambda(\Delta t) \propto 1/\Delta t$ weighting.
- **MeanFlow Identity Support** *(Geng et al., NeurIPS 2025 Oral)*: `meanflow_average_velocity_loss()` implements $u_{\text{tgt}} = \operatorname{sg}(v(z_t, t) - (t-r)\frac{d}{dt}u_\theta(z_t, r, t))$.

### 3.4 Zero-Blend Edge Preservation & DiT Minimal Feature Editing (`polish_backend_qwen.py`)
1. **Default `"crisp"` Mode**: zero RGB perimeter smearing (`seam_collar_px=0`, hard binary mask); guarantees `LockPreservationVerifier.score == 1.000` and razor-sharp edges inside and outside locked assets.
2. **Opt-In Discrete Poisson Gradient Harmony (`edge_preservation_mode="poisson"`)**: solves $4f_p - \sum_{q\in\mathcal{N}_p} f_q = 4L_p - \sum_{q\in\mathcal{N}_p} L_q$ *(Pérez et al., ACM TOG 2003)* on the exterior low-frequency field only, re-adding $100\%$ of exterior high-frequency edge detail ($H_{\text{bg}}$) so seams harmonize without edge blurring.
3. **Minimal Feature Editing (`preserve_mode="minimal_edit"`)**: clamps inference partial-flow strength $\tau \in [0.05, 0.65]$, retains multi-reference conditioning, applies proportional soft spatial masking inside `[y0:y1, x0:x1]`, and preserves high-frequency facial/subject detail ($H_{\text{ref}}$) while applying low/mid-frequency semantic edits cleanly.

---

## 4. Literature Survey, Audit Safeguards & Verification Status

1. **Cross-Stage Adapter & Latent Cache Safety Audits**:
   - **Dynamic Checkpoint Rank/Alpha/DoRA Resolution** (`dora_sota.py::infer_lora_config_from_checkpoint`): Stage 2 (`train_post_sft.py`, `train_dpo.py`) and Stage 3 (`train_cfm_distill.py`) inspect `.safetensors` key shapes, `lora_magnitude_vector` presence, `adapter_config.json`, and `manifest.json` instead of assuming CLI rank/alpha defaults, preventing tensor mismatch crashes when loading `r=128, alpha=24` Stage 1 checkpoints.
   - **Strict Normalized Stage 8 Cache Guard** (`precompute_qwen_shards.py::_try_load_s08_latent`): rejects `.safetensors` files lacking `metadata["latent_normalized"] == "true"` (written by `s08_encoding.py`) so unnormalized VAE latents cannot silently corrupt shard caches, and applies `ImageOps.exif_transpose` before computing PII box transforms.
   - **Sequence-Length & Qwen-Image-2.1 Pipeline Contract Alignment**: `train_dpo.py` resolves explicit packed latent token counts `(H_l * W_l) // 4` for dynamic exponential shifts, routes `qwen-image-2.1` reference pipelines through `QwenImage21Pipeline` when dual-adapter sharing is off, and unifies validation/training reference velocity forwards via `_forward_dpo_ref_pair`.
2. **Peer-Reviewed Literature Mapping (`docs/citations.md` §§3.1–3.15 & §5.5)**:
   - *Data Curation*: DataComp (Gadre et al., *NeurIPS 2023*), Pick-a-Pic (Kirstain et al., *NeurIPS 2023*), HPS (Wu et al., *IEEE/CVF ICCV 2023*).
   - *PEFT & Flow Matching*: LoRA (Hu et al., *ICLR 2022*), DoRA (Liu et al., *ICML 2024*), LoRA+ (Hayou et al., *ICML 2024*), QLoRA (Dettmers et al., *NeurIPS 2023*), Flow Matching (Lipman et al., *ICLR 2023*), Rectified Flow (Liu et al., *ICLR 2023*), Scaling Rectified Flow / SD3 (Esser et al., *ICML 2024*).
   - *Frequency & Spectral Details*: Wavelet Diffusion / 2D Haar (Phung et al., *CVPR 2023*), Focal Frequency Loss (Jiang et al., *ICCV 2021*).
   - *Alignment & Verifiable Rewards*: DiffusionNFT (Zheng et al., *ICLR 2026 Oral*), Flow-GRPO (Liu et al., *NeurIPS 2025*), Diffusion-DPO (Wallace et al., *CVPR 2024*), Flow-Match DPO (Kim et al., *NeurIPS 2024*), Curriculum DPO (Croitoru et al., *CVPR 2025*), DBNet (Liao et al., *AAAI 2020*), SVTR (Du et al., *IJCAI 2022*).
   - *Trajectory Distillation & Crisp DiT Editing*: Consistency Models (Song et al., *ICML 2023*), iCT (Song & Dhariwal, *ICLR 2024*), LCM-LoRA (Luo et al., *ECCV 2024*), Shortcut Models (Frans et al., *ICLR 2025 Oral*), MeanFlows (Geng et al., *NeurIPS 2025 Oral*), RF-Solver & FireFlow (Wang et al. & Deng et al., *ICML 2025*), Poisson Editing (Pérez et al., *ACM TOG 2003*), ConsisID (Shen et al., *CVPR 2025*), PuLID (Guo et al., *NeurIPS 2024*), OminiControl (Tan et al., *ICCV 2025*), UNO (Wu et al., *ICCV 2025*), KV-Edit (Zhu et al., *ICCV 2025*).
3. **Current Evidence Boundary**: All mathematical kernels, dataset shard pipelines, checkpoint adapters, and crisp/Poisson/minimal-edit compositor paths are implemented and CPU-verified via automated `pytest` suites + `ruff`; multi-step CUDA training convergence on `krivex-gpu` remains pending Data-Forge corpus completion.

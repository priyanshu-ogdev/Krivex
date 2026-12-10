# Data-Forge <-> Training <-> Evaluation Sync Architecture

> **Status:** Active production bridge specification (`polish_qwen_image21`, `dpo_alignment`, `eval_external`).

## 1. Authoritative Dataflow Boundary

Data-Forge produces self-contained, immutable artifacts inside `DATA_ROOT/model_data/` and `DATA_ROOT/preference_pairs/`:

1. **Supervised Fine-Tuning (`model_data/polish_qwen_image21/` -> `training/src/krivex_training/polish/precompute_qwen_shards.py`):**
   - `scripts/data-forge/sync_to_training.py` and `krivex_training/data_forge_bridge/sync_polish_qwen.py` link `model_data/polish_qwen_image21/` into `./data/qwen_image21_pairs/` and generate split-isolated Parquet shards via `prepare_qwen_pairs_from_manifest(...)` (`split == "train"` vs `"validation"`, strictly enforcing Stage 9 `source_disjoint` `source_group` separation).
   - `precompute_qwen_shards.py` packs each unique `(condition_sha256, target_sha256, caption, bucket)` into `.safetensors` NVMe cache shards over the **12-bucket `SWEET_SPOT_UI_BUCKETS`** manifold (`qwen_buckets.py`), reusing Stage 8 `latents` when bucket dimensions match and computing Qwen3-VL prompt embeddings with exact `(text_start, text_end)` spans for post-encoding CFG text dropout without breaking `<image1>` batch slots.
   - Clean unblurred preference winners (`<=2,500` train-only records from `preference_pairs/{pickapic_v2,hpdv2}`) are optionally Canny-bridged by `build_general_replay_records(...)` while strictly excluding `safety_rejected`, `quality_rejected`, `faces_blurred_* > 0`, `pii_detections`, redacted prompts, and `(0,0,0)` synthetic bars.
2. **Spatial Loss-Masking & Caption Hygiene:**
   - Stage 3.5 (`face_detected_at_x1_y1_x2_y2`) and Stage 5.5 (`text_pii_detected_at_x1_y1_x2_y2`) emit explicit pixel coordinates propagated through `manifest.jsonl` (`pii_detections`) and `manifest.db` into `dora_sota.py::pii_detections_to_latent_mask(...)`, zeroing out blurred face regions (with Gaussian halo margin) and repainted text-PII strips (with tight `4px` margin) in `loss_weight_mask` (`0=masked`, `1=clean`).
   - `caption_hygiene.clean_training_caption(...)` and `precompute_qwen_shards.py::_clean_caption_for_training(...)` strip Stage 3.5 `"obscured by a blur"` phrases and literal `[REDACTED]` markers from prompts and `expected_texts` without mutating clean UI descriptions.
3. **Verifiable Rewards & Evaluation (`xywh` Coordinate Sync):**
   - Stage 6 `StructureOutput` stores `[x1, y1, x2, y2]` (`xyxy`), which Stage 12 (`s12_model_data_export.py`), `precompute_qwen_shards.py` (`_xyxy_to_xywh_box`), and `run_evaluation.py` normalize to `[x, y, w, h]` with `"coord_format": "xywh"`.
   - Both `training/src/krivex_training/polish/verifiable_rewards.py` (`_region_to_xywh`) and `inference/src/krivex_inference/verifiers/layout_iou.py` honor `"coord_format": "xyxy"` if encountered on legacy manifests while defaulting cleanly to `"xywh"`.
4. **DPO Preference Alignment (`preference_pairs/{pickapic_v2,hpdv2}/`):**
   - `train_dpo.py` reads Stage 1.6 + Stage 1.7 screened preference pair JSONs + images directly (`dedup_status="unique"`, `safety_tier="safe"`, `pii_scrubbed=true`, `text_pii_scrubbed=true`), using Stage 1.6 `face_detections_{a,b}` and Stage 1.7 `text_pii_detections_{a,b}` / `pii_detections` for spatial loss masking without requiring Stage 8.5 pre-encoded latents.
5. **External Benchmark Suites (`model_data/eval_external/` & `heldout/external_eval/`):**
   - `scripts/eval/run_evaluation.py` consumes held-out `polish_qwen_image21/manifest.jsonl` (`validation` split only) plus `eval_external/` (`magicbrush`, `taste`, `screenspot`, `ui_vision`, `partiprompts`). Note: if `ui_vision` lacks JSON/Parquet metadata annotations on disk, `run_evaluation.py` restricts `ui_vision` to reference-free/distributional metrics.

---

## 2. Synchronized Schema & Artifact Contracts

### 2.1 `model_data/polish_qwen_image21/manifest.jsonl` Row Contract

| Field | Producer (`s12`) | Consumer Usage & Validation |
|---|---|---|
| `record_id`, `source_record_id`, `source_group` | `s12_model_data_export.py` | Enforces Stage 9 `source_disjoint` split identity (no `_rep*` in `validation`) |
| `condition_image`, `target_image`, `image` | `s12_model_data_export.py` | Relative paths (`conditions/<id>.png`, `targets/<id>.png`); target & condition SHA-256 verified distinct |
| `caption`, `prompt` | `clean_training_caption(...)` | Sanitized prompt with Stage 3.5 blur phrases & `[REDACTED]` stripped |
| `qwen_image_latent`, `qwen_latent_sha256` | `s08` + `s12` | `[1, 64, 1, H/16, W/16]` pre-encoded target latents reused when matching `SWEET_SPOT_UI_BUCKETS` |
| `pii_detections` | `s03_5`, `s05_5` | Spatial `face_detected_at_*` & `text_pii_detected_at_*` tags projected into `loss_weight_mask` (`0=masked, 1=clean`) |
| `expected_texts` | `s12` (cleaned `ocr_output`) | Non-redacted legible text strings checked by DBNet/SVTR `verifiable_rewards.py` & `run_evaluation.py` |
| `expected_regions` | `s12` (converted `structure_output`) | List of `{"bbox": [x, y, w, h], "coord_format": "xywh", "type": "..."}` aligned to `LayoutIoUVerifier` |

### 2.2 NVMe Precomputation Shard Schema (`precompute_qwen_shards.py`)

Each `.safetensors` file under `cache/tensors/<prefix>/<cache_key>.safetensors` stores:
- `target_latent`, `condition_latent`: `[64, 1, H/16, W/16]` `bfloat16` latents in `SWEET_SPOT_UI_BUCKETS` (`(1024,1024)` through `(672,1536)` / `(1664,640)`).
- `prompt_embeds`, `prompt_embeds_mask`, `text_start`, `text_end`: exact post-encoding Qwen3-VL embeddings and CFG dropout boundaries.
- `loss_weight_mask`: optional `[1, H/16, W/16]` `uint8` keep-mask (omitted when all spatial pixels are clean -> `0` bytes overhead).

### 2.3 Cross-Layer Training <-> Inference <-> Eval Parity Matrix

| Layer Boundary | Synchronized Contract | Enforcing Modules & Guards |
|---|---|---|
| **DoRA + rsLoRA Adapter Geometry** | `use_dora=True`, `use_rslora=True`, `rank`/`lora_alpha` persisted verbatim in `adapter_config.json`, auto-resolved by checkpoint inspector | `dora_sota.py` (`infer_lora_config_from_checkpoint`), `polish_backend_qwen.py`, `train_sft_dora.py`, `train_post_sft.py`, `train_dpo.py`, `train_cfm_distill.py` |
| **Qwen-Image-2.1 5D VAE & Transformer Call** | 5D `[B, C, 1, H, W]` RGBA tensors, per-channel `latents_mean` / `latents_std`, `img_shapes`, `img_mask` | `precompute_qwen_shards.py`, `train_sft_dora.py`, `train_post_sft.py`, `train_dpo.py`, `train_cfm_distill.py`, `polish_backend_qwen.py` |
| **Dual-Adapter Memory Sharing** | Single `QwenImage21Transformer2DModel` holding frozen `"sft_ref"` + trainable `"policy"` adapters (saves ~14 GB VRAM vs dual transformers) | `train_post_sft.py`, `train_dpo.py` |
| **Minimal Edit & Lock Preservation** | 25% partial-horizon low-$\sigma$ sampling (`[0.05, 0.40]`), masked Haar DWT + FFL, crisp binary pixel locks + optional Jacobi Poisson exterior harmony | `dora_sota.py`, `polish_backend_qwen.py`, `lock_preservation.py`, `run_evaluation.py` (`compute_exterior_preservation`) |
| **Deterministic Reward & Benchmark Eval** | Non-VLM DBNet + SVTR (`rapidocr_onnxruntime`) OCR CER/NED, `xywh` Layout IoU, Laplacian/Haar edge sharpness, `CMMD` + `DINOv2` + `LPIPS` + bootstrap 95% CIs | `verifiable_rewards.py`, `layout_iou.py`, `run_evaluation.py` |

### 2.4 Clean Portrait Replay & Contamination Guards (`build_general_replay_records`)

When `--replay-preference-dir` is enabled for SFT DoRA (`precompute_qwen_shards.py`), up to `max_records=2500` winners from `preference_pairs/{pickapic_v2,hpdv2}` are curated into `split: "train"` pairs with Canny white-canvas wireframes (`_synthesize_canny_wireframe`):
- **Metadata Gates:** requires `dedup_status == "unique"`, `safety_tier == "safe"`, `pii_scrubbed is True`, `text_pii_scrubbed is True`, `preferred in ("a", "b")`, and no `safety_rejected` / `quality_rejected`.
- **Blur & Redaction Guards:** rejects any winner where `faces_blurred_{pref} > 0`, `face_detections_{pref}` is non-empty, `text_pii_detections_{pref}` is non-empty, `pii_detections` is populated, the prompt contains `[REDACTED]` or privacy-blur commentary (`_has_blur_commentary_or_redaction`), or `_has_pure_black_redaction_bar` detects localized `(0, 0, 0)` Stage 1.7 strips.

### 2.5 Synchronization Runbook (`krivex-gpu` Before Stage 8 / Stage 12 / Training)

1. Wait for active Phase 4 (`PID 10` + `PID 43`) on `krivex-gpu` to complete `s05`–`s06` and `s05_5`.
2. Commit locally and pull sealed `main` onto `krivex-gpu` so updated `s08_encoding.py`, `s12_model_data_export.py`, `caption_hygiene.py`, `wireframe_renderer.py`, `precompute_qwen_shards.py`, `dora_sota.py`, `verifiable_rewards.py`, and `run_evaluation.py` are active.
3. Verify `python scripts/data-forge/audit_registry.py` and `python scripts/training/audit_training_pipeline.py` exit `0`.
4. Run downstream stages and build split-isolated Parquet pairs via `prepare_qwen_pairs_from_manifest`:
   ```bash
   DATA_ROOT=/mnt/c/Users/Student/Krivex/data_krivex python scripts/data-forge/run_ui_s3_to_s12.py --downstream-only
   python scripts/data-forge/sync_to_training.py --target polish_qwen_image21
   python scripts/training/write_qwen_image21_manifest.py
   ```
   `audit_prepared_dataset(prepared_dir)` confirms `train`/`validation` split parity before shard precomputation.
5. Precompute deduplicated NVMe shards and launch Linux SFT DoRA + optional Post-SFT / CFM stages:
   ```bash
   bash scripts/training/run_sft_dora_linux.sh
   python -m krivex_training.polish.train_post_sft --config training/configs/polish_qwen_image21_nft.yaml
   python -m krivex_training.polish.train_cfm_distill --config training/configs/cfm_distill_qwen_image21.yaml
   ```
6. Evaluate held-out splits and external suites (`scripts/eval/run_evaluation.py --benchmark magicbrush|partiprompts|taste|screenspot|ui_vision`), keeping synthetic and live verification receipts strictly separated (`tests/training/test_eval_harness_standards.py`).

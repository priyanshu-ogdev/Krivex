# Data-Forge Architecture Specification

> **Status:** Canonical production architecture synchronized with `data-forge/configs/{pipeline,datasets,models}.yaml` and `training/src/krivex_training/polish/`.

Data-Forge is Krivex's SQLite-backed, resumable multimodal curation DAG (`version: 0.14.0`) converting pinned Hugging Face UI, editorial document, graphic design, and human preference repositories into deterministic training and evaluation packages under `DATA_ROOT`.

## 1. Stage DAG Topology (`data-forge/src/data_forge/stages/`)

```
  s00_manifest_planning ──> s01_fetch (or preference_pairs / eval_only ingest)
         │
         ├──[Preference Track: pickapic_v2, hpdv2]──> s01_6_preference_pairs (BlazeFace + Tier-1 VLM safety + dedup)
         │                                                   │
         │                                                   ▼
         │                                            s01_7_preference_pair_pii (TextPresenceGate + OCR + (0,0,0) PII mask)
         │
         └──[Supervised UI / Design Track (10 sources)]──> s02_dedup (SHA-256 + CLIP-ViT-L/14-336 FAISS IndexFlat)
                                                                │
                                                                ▼
                                                           s03_quality (min 400px, AR<=2.5/4.0, Laplacian sharpness, defect purge)
                                                                │
                                                                ▼
                                                           s03_5_pii_scrub (MediaPipe BlazeFace 99x99 blur + face_detected_at_x1_y1_x2_y2)
                                                                │
                                                                ▼
                                                           s04_safety (Tier-1 Qwen3.5-9B safety, conf>=0.8) ──> [s04_5_escalation opt-in]
                                                                │
                                                                ▼
                                                           s05_recaption ──> s05_ocr_enrichment ──> s06_structure (Qwen3.5-9B)
                                                                │
                                                                ▼
                                                           s05_5_pii_text_redact (surface-fill OCR PII + text_pii_detected_at_x1_y1_x2_y2)
                                                                │
                                                                ▼
                                                           s07_routing (ui_first vs general_design tag)
                                                                │
                                                                ▼
                                                           s08_encoding (control_tokens JSON + RGB wireframe + 64ch Qwen-Image-2.1 VAE latents)
                                                                │
                                                                ▼
                                                           s09_heldout (source-disjoint train/validation split by source_group_id)
                                                                │
                                                                ▼
                                                           s10_audit (completeness, split-leak & redaction audit gate >= 0.90)
                                                                │
                                                                ▼
                                                           s12_model_data_export (polish_qwen_image21 + eval_external + dpo_alignment on request)
```

*Inactive / Bypassed Stages:* `s01_5_uicrit_join` is registered cleanly (`enabled: false` until a pinned RICO target is enabled; `planner_rag_corpus` omitted from `s12_model_data_export.active_targets`). `s04_5_escalation` (`enabled: false` by default) runs only when `--with-escalation` is passed. `s08_5_dpo_encoding` (`enabled: false`) is bypassed because `train_dpo.py` consumes screened `preference_pairs/{pickapic_v2,hpdv2}` directly. `s11_registry_watcher` (`enabled: false`) runs on demand as `audit_registry.py`.

## 2. Stage-by-Stage Runtime Reference (`pipeline.yaml`)

| Stage Module | Batch / Workers | Key Thresholds & Logic | Output / Artifact |
|---|---|---|---|
| `s00_manifest_planning` | Serial setup | Validates `source_policy` (`allow_synthetic: false`, `require_verified_license: true`, `require_immutable_revisions: true`) | `manifests/manifest.db` plan |
| `s01_fetch` | `max_concurrent_downloads: 16` | Pinned Hugging Face commit downloads (`download_timeout_seconds: 3600`, `license_confidence_threshold: 0.85`) | `raw/` assets -> `fetched` |
| `s01_6_preference_pairs` | `max_concurrent_pairs: 512` | RGB content hash dedup, MediaPipe BlazeFace (`conf: 0.5`, `blur_kernel: 99`), Tier-1 safety (`conf: 0.8`) | `face_detections_{a,b}`, `faces_blurred_{a,b}`, `pii_detections` |
| `s01_7_preference_pair_pii` | `batch_size: 512`, `ocr_sub_batch_size: 512` | `TextPresenceGate` (`det_box_thresh: 0.45`, `min_alnum_chars: 1`), OCR PII `(0,0,0)` blackout, `min_res: 256`, `min_std: 4.0`, `min_edge: 0.04` | `text_pii_detections_{a,b}`, `text_pii_scrubbed=true` |
| `s02_dedup` | `embedding_batch_size: 512` | `exact_hash_dedup: true`, `phash_dedup: false`, `CLIP-ViT-L/14-336` FAISS `Flat` (`dup >= 0.95`, `eval >= 0.90`, `group >= 0.88`, `max_ar_diff: 1.35`) | `deduped` + `source_group_id` |
| `s03_quality` | `batch_size: 512` | `min_resolution: [400, 400]`, `max_resolution: [8192, 8192]`, `max_aspect_ratio: 2.5` (`4.0` vertical web), `min_edge_sharpness: 0.06`, `aesthetic >= 0.70`, `purge_legacy_era: true`, `pre_gate_blank: true` | `quality_scored` + `native_sharpness` |
| `s03_5_pii_scrub` | Thread pool | MediaPipe BlazeFace multi-scale tiling (`face_detection_confidence: 0.72`, `blur_kernel_size: 99`) + EXIF transpose | `scrubbed/` + `face_detected_at_x1_y1_x2_y2` |
| `s04_safety` | `batch_size: 512` | Tier-1 `Qwen/Qwen3.5-9B` visual safety (`confidence_threshold: 0.8`) | `safety_classified` or `excluded_pending_review`/`excluded_unsafe` |
| `s05_recaption` | `batch_size: 112` | `Qwen/Qwen3.5-9B` visual recaption (`max_caption_tokens: 512`), non-imperative priors (`caption_hints.py`), privacy-blur suppression (`recaption.txt` Rule 7) | `recaptioned` + `caption_output` |
| `s05_ocr_enrichment` | `batch_size: 112` | `Qwen/Qwen3.5-9B` OCR extraction (`max_ocr_tokens: 3072`) | `ocr_output` (`text_regions`) |
| `s06_structure` | `batch_size: 112` | `Qwen/Qwen3.5-9B` UI structure tree extraction (`max_structure_tokens: 3072`, `max_retries_on_schema_fail: 1`) | `structured` + `structure_output` |
| `s05_5_pii_text_redact` | Thread pool | Regex PII scrubbing (`email`, `phone`, `ssn`, `credit_card`), `_sample_surface_fill` visual repaint in `scrubbed/`, metadata sanitization (`[REDACTED]`) | `text_pii_detected_at_x1_y1_x2_y2` |
| `s07_routing` | In-memory | `ui_first_ratio: 0.7`, `overflow_action: keep_unrouted` via `domain_tagger.py` | `routed` |
| `s08_encoding` | `vae_batch_size: 64` | Deterministic wireframe rendering (`wireframe_renderer.py`, blank discard), `control_tokens/<id>.json`, `Qwen-Image-2.1` 64ch 16x VAE (`12` `SWEET_SPOT_UI_BUCKETS`) | `encoded` + `encoding_paths` |
| `s09_heldout` | `heldout_fraction: 0.05` | `source_disjoint: true` stratified by `(domain, source, quality_score_bucket)` grouped by `source_group_id` | `training_pool` vs `heldout` |
| `s10_audit` | `batch_size: 128`, `min_samples: 200` | Sampled (`sample_rate: 0.03`) completeness, redaction, schema & split-leak audit (`pass_rate_threshold: 0.90`) | `audit_reports/latest_audit.json` |
| `s12_model_data_export` | File link/copy | Exports `active_targets: [polish_qwen_image21, eval_external]`, applies `export_sample_cap` (unblurred tie-break), `resample_weight` (train only), `caption_hygiene`, `[x,y,w,h]` `expected_regions` | `model_data/polish_qwen_image21/` & `eval_external/` |

## 3. Compute, vLLM Server & Model Pinnings (`data-forge/configs/models.yaml`)

| Role | Model / Revision | Pipeline Consumer |
|---|---|---|
| **Primary VLM (`tier1_fast`, `ocr_vlm`, `structure_vlm`)** | `Qwen/Qwen3.5-9B` (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, `max_model_len: 8192`) | Local vLLM server (`127.0.0.1:8000`) for `s01_6`, `s01_7`, `s04`, `s05`, `s05_ocr_enrichment`, `s06` |
| **Visual Embedding Encoder** | `openai/clip-vit-large-patch14-336` (`ce19dc912ca5cd21c8a653c79e251e808ccabcd1`) | `s02_dedup` FAISS semantic deduplication |
| **Target VAE (`qwen_image_vae`)** | `Qwen/Qwen-Image-2.1` (`d26bb61231c349cf6b7896fa83353113880e1ba3`, `expected_channels: 64`) | `s08_encoding` (`encode_qwen_latents: true`, `encode_zimage_latents: false`); 4-ch RGBA -> `64`-ch `16x` latents |

### vLLM Runtime Configuration (`vllm_server`)
- **Host / Port:** `127.0.0.1:8000` (local internal loopback only, `startup_timeout_seconds: 600`, `health_check_interval_seconds: 5`, `graceful_shutdown_timeout_seconds: 30`).
- **Hybrid Mamba Qwen3.5-9B Tuning:** `max_num_seqs: 160`, `max_num_batched_tokens: 8192`, `swap_space_gb: 32`, `enable_prefix_caching: false` (halves Mamba state blocks and stops KV preemptions), `enforce_eager: false`, `cudagraph_mode: "FULL_DECODE_ONLY"`, `encoder_cache_size: 65536`, `mm_processor_cache_gb: 2`.

## 4. SQLite Manifest State Machine & JSON Schema (`src/data_forge/manifest.py`, `schemas/`)

Every record persists atomic status transitions, JSON payloads (`ocr_output_json`, `caption_output_json`, `structure_output_json`, `quality_output_json`, `license_output_json`, `pii_detections_json`, `encoding_paths_json`), `source_group_id`, and `stage_history` inside `manifests/manifest.db`:

- **Progressive Statuses:** `fetched` -> `deduped` -> `quality_scored` -> `pii_scrubbed` -> `safety_classified` -> `recaptioned` -> `structured` -> `routed` -> `encoded` -> `audited`.
- **Terminal Export / Quarantine Statuses:** `training_pool`, `heldout`, `excluded_duplicate`, `excluded_low_quality`, `excluded_unsafe`, `excluded_pending_review`, `excluded_failed`, `overflow_excluded`.

### `StructureOutput` Schema (`configs/schemas/structure_output.json`)
- **Required Top-Level Keys:** `elements` (array of `UIElement`), `layout_type` (`grid`, `list`, `form`, `navigation`, `dashboard`, `detail`, `modal`, `split`, `tabbed`, `freeform`), `hierarchy_depth` (`integer >= 0`), optional `background_style` (`solid_light`, `solid_dark`, `gradient`, `image`, `blurred`, `null`), `additionalProperties: false`.
- **`UIElement` Nodes:** `required: ["type", "bbox"]`, normalized `[x1, y1, x2, y2]` coordinates in `[0.0, 1.0]` (`minItems: 4`, `maxItems: 4`), optional `label`, and recursive `children`.

## 5. Data-Forge -> Training Contracts

1. **Manifest & Artifacts (`model_data/polish_qwen_image21/`):**
   - `conditions/<id>.png`: deterministic 3-channel RGB wireframe rendered via `structure_to_layout_ir` + `wireframe_renderer.py` (never raw target screenshots, never bare Canny edges, never uniform blank renders, and never literal `[REDACTED]` strings).
   - `targets/<id>.png`: EXIF-normalized, PII-scrubbed UI/graphic targets (`targets/` hardlinked/copied cleanly from `scrubbed/`).
   - `latents/<id>.safetensors`: precomputed `Qwen-Image-2.1` VAE `[1, 64, 1, H/16, W/16]` latents matching `qwen_buckets.py`.
   - `manifest.jsonl`: source-disjoint `train` / `validation` rows containing `record_id`, `source_group`, `condition_image`, `target_image`, `image`, sanitized `caption` / `prompt` (`caption_hygiene.clean_training_caption` strips Stage 3.5 `"obscured by a blur"` commentary & `[REDACTED]`), `pii_detections` (spatial face + text PII coords for `loss_weight_mask=0`), cleaned `expected_texts`, `expected_regions` normalized in `[x, y, w, h]` with `"coord_format": "xywh"`, SHA-256 digests, and source provenance.
   - `exclusions.jsonl` & `manifest_summary.json`: fail-closed ledger recording every excluded record reason:
     - `source_disjoint_split_not_configured` / `source_disjoint_split_violation`
     - `record_not_in_training_pool` / `not_explicit_ui_source` / `source_not_registered`
     - `source_license_not_approved` / `source_revision_receipt_mismatch` / `target_not_pii_scrubbed` / `source_safety_not_approved`
     - `structure_output_missing` / `structure_not_suitable_for_condition` / `structure_output_invalid`
     - `condition_renderer_unavailable` / `condition_image_missing` / `condition_equals_target`
2. **Export Capping & Clean Tie-Breaking (`s12_model_data_export.py`):**
   - Training records respect `export_sample_cap` and `resample_weight` per source (`crello` cap 5k/1x, `doclaynet` cap 2.5k/1x, `android_control` cap 6.5k/1x, `seeclick_web` cap 5k/1x, `figma2code` 4x, `ui2app` 4x, `os_atlas_desktop` 4x, `os_atlas_desktop_windows` 3x, `figma_slides` 5x, `omniact` 5x). Validation (`heldout`) rows remain strictly 1x un-duplicated.
   - Within `0.05` `aesthetic_score` tiers under `export_sample_cap`, unblurred records without face-blur commentary or `face_detected_at_*` entries break ties above face-blurred captures before descending by exact `aesthetic_score` and `native_sharpness`.
3. **Storage Accounting (`storage` in `pipeline.yaml`):**
   - Orchestrator enforces `safety_margin: 0.1` across estimated per-record sizes (`raw_image_bytes: 500000`, `scrubbed_image_bytes: 500000`, `qwen_image_latent_bytes: 524288`, `control_map_bytes: 4096`, `preference_pair_source_bytes: 1000000`).
4. **Preference Pairs (`preference_pairs/{pickapic_v2,hpdv2}/`):**
   - Pair JSONs store `dedup_status`, `safety_tier`, `pii_scrubbed`, `text_pii_scrubbed`, `face_detections_{a,b}`, `faces_blurred_{a,b}`, `text_pii_detections_{a,b}`, and `pii_detections`, consumed directly by `train_dpo.py` and filtered cleanly by `precompute_qwen_shards.py::build_general_replay_records`.

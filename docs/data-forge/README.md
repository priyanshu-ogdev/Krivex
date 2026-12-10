# Data-Forge Multimodal Curation Pipeline

Data-Forge curates UI screenshots, editorial documents, graphic design templates, human preference pairs, and held-out benchmarks under `DATA_ROOT` (`data_krivex/`) for Krivex's `Qwen/Qwen-Image-2.1` SFT DoRA, DiffusionNFT/Flow-DPO alignment, and external evaluation suites.

## Active Pipeline Summary

- **17 Enabled Datasets (`configs/datasets.yaml`):**
  - **10 Supervised SFT UI/Design Sources (`polish_qwen_image21`):** `crello`, `doclaynet`, `android_control`, `figma2code`, `seeclick_web`, `ui2app`, `omniact`, `os_atlas_desktop`, `os_atlas_desktop_windows`, `figma_slides`.
  - **2 Preference Pair Sources (`preference_pairs`):** `pickapic_v2`, `hpdv2`.
  - **5 Held-Out Evaluation Benchmarks (`heldout/external_eval` & `eval_external`):** `magicbrush`, `ui_vision`, `screenspot`, `taste`, `partiprompts`.
- **Execution Engine (`configs/pipeline.yaml`, `configs/models.yaml`):**
  - **Source Policy (`source_policy`):** `approved_model_training_exports: true`, `allow_synthetic: false`, `require_verified_license: true`, `require_immutable_revisions: true`.
  - **Tier-1 VLM:** `Qwen/Qwen3.5-9B` served via local vLLM (`127.0.0.1:8000`, `max_model_len: 8192`) for safety classification (`batch_size: 512`), recaptioning (`batch_size: 112`, `max_caption_tokens: 512`), OCR enrichment (`batch_size: 112`, `max_ocr_tokens: 3072`), and structured JSON extraction (`batch_size: 112`, `max_structure_tokens: 3072`).
  - **Deduplication & Quality:** SHA-256 + `CLIP-ViT-L/14-336` FAISS `IndexFlat` dedup (`s02`, cosine `0.95`, eval firewall `0.90`, group cluster `0.88`), Laplacian focus/sharpness (`min_edge_sharpness: 0.06`, `aesthetic_score_threshold: 0.70`, `min_resolution: [400, 400]`) & non-design purging (`s03`), MediaPipe BlazeFace blurring (`blur_kernel_size: 99`, `face_detection_confidence: 0.72`) with 4-coord spatial loss-mask tracking (`s03_5`, `s01_6`), and OCR text-PII surface-fill/redaction (`email`, `phone`, `ssn`, `credit_card` regexes) with spatial coordinates (`s05_5`, `s01_7`).
  - **Spatial Conditioning & Export:** Deterministic TrueType wireframe rendering (`s08_encoding`), `64`-ch `Qwen-Image-2.1` 16x VAE latents across `12`-bucket `SWEET_SPOT_UI_BUCKETS`, `source_disjoint` Stage 9 splits (`heldout_fraction: 0.05`), fail-closed Stage 10 audit gate (`pass_rate_threshold: 0.90`), and Stage 12 export (`active_targets: [polish_qwen_image21, eval_external]`) with caption hygiene (`caption_hygiene.py`) + `[x, y, w, h]` `expected_regions`.

## Repository & `DATA_ROOT` Directory Layout

```text
data-forge/
  configs/
    datasets.yaml          # 17 enabled / 21 disabled source pins, caps, resample weights
    pipeline.yaml          # s00-s12 parameters, orchestrator chunking (chunk_size: 50000), storage estimates
    models.yaml            # Pinned VLM (Qwen3.5-9B), CLIP-ViT-L/14-336, and Qwen-Image-2.1 VAE revisions
    prompts/               # recaption.txt, structural_extraction.txt, safety, quality prompts
    schemas/               # structure_output.json, ocr_output.json, caption_output.json
  src/data_forge/
    manifest.py            # SQLite manifest.db state machine + VALID_STATUSES + history
    stages/                # s00_manifest_planning .. s12_model_data_export + split_identity.py
    data/                  # domain_tagger.py, prebudget.py, preference_sota.py, schema_validator.py
    inference/             # client.py, vlm_batch.py, ocr.py
    utils/                 # caption_hygiene.py, caption_hints.py, pii_faces.py, wireframe_renderer.py, path_safety.py
scripts/data-forge/        # run_ui_s3_to_s12.py, run_preference_sota_16_17.py, audit_registry.py, sync_to_training.py
tests/data_forge/          # Unit, adversarial, safety, wireframe, and s12 export integration suite
```

Under `DATA_ROOT` (`data_krivex/`):
- `raw/` — pinned downloaded source captures (immutable once verified).
- `scrubbed/` — EXIF-transposed, BlazeFace-blurred, and OCR surface-fill redacted UI targets.
- `processed/{wireframes,control_tokens,latents_qwen}/` — deterministic RGB wireframes, `control_tokens/<id>.json`, and `[1, 64, 1, H/16, W/16]` VAE latents.
- `preference_pairs/{pickapic_v2,hpdv2}/` — Stage 1.6 + Stage 1.7 screened DPO pairs and clean portrait replay candidates.
- `heldout/external_eval/` — read-only external benchmark suites (`magicbrush`, `ui_vision`, `screenspot`, `taste`, `partiprompts`).
- `model_data/{polish_qwen_image21,eval_external}/` — Stage 12 linked/exported pair directories (`manifest.jsonl`, `exclusions.jsonl`, `manifest_summary.json`).
- `manifests/manifest.db` & `audit_reports/` — authoritative SQLite state store and Stage 10 audit receipts.

## Quick Verification & Operational Commands

```powershell
# Audit config & dataset registry invariants
python scripts/data-forge/audit_registry.py

# Run complete Data-Forge + sync unit test suite
python -m pytest tests/data_forge/ -q

# Resume Stage 7 -> Stage 12 after Phase 4 completion (non-VLM downstream stages)
DATA_ROOT=/mnt/c/Users/Student/Krivex/data_krivex python scripts/data-forge/run_ui_s3_to_s12.py --downstream-only

# Stage 2 cluster/eval-firewall repair or Stage 1.6+1.7 preference pair screening
python scripts/data-forge/run_ui_s3_to_s12.py --repair-stage2 --stage2-only
python scripts/data-forge/run_preference_sota_16_17.py
```

## Further Documentation

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Stage DAG, pinned models, SQLite state machine, and Stage 12 export contracts.
- [`DATA_SOURCES.md`](./DATA_SOURCES.md) — Verified per-source inventory ledger.
- [`LITERATURE_SURVEY.md`](./LITERATURE_SURVEY.md) — Peer-reviewed IEEE/ACM/CVF/NeurIPS/ICML/ICLR/ACL/TMLR citations & mathematical equations synchronized with training & evaluation.
- [`../architecture/SYNC_DESIGN.md`](../architecture/SYNC_DESIGN.md) — Cross-repo Data-Forge <-> Training <-> Inference bridge contract.

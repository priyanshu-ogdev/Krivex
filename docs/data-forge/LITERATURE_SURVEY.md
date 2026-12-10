# Data-Forge: Peer-Reviewed Literature Survey & Training Architecture Synchronization

> **Scope & Verification Rule.** Every citation below cites either a peer-reviewed conference/journal publication (IEEE, ACM, CVF, NeurIPS, ICML, ICLR, ACL, TMLR, AAAI, IJCAI, Springer LNCS, SPIE) with verified bibliographic metadata or an official Hugging Face dataset/model card (`datasets.yaml` / `models.yaml`). All runtime parameters are verified directly against `data-forge/configs/pipeline.yaml`, `datasets.yaml`, `models.yaml`, and `training/src/krivex_training/polish/`.

---

## 1. Active System Scope & End-to-End Architecture Synchronization

Data-Forge (`data-forge/src/data_forge/`) is a governed, SQLite-checkpointed curation DAG transforming raw multimodal UI, document, and graphic design sources into cryptographically pinned, source-disjoint training and evaluation artifacts consumed downstream by Krivex Training (`training/src/krivex_training/polish/`) and Evaluation (`scripts/eval/run_evaluation.py`).

### 1.1 Active Dataset Portfolio (`data-forge/configs/datasets.yaml`)

Unlike historical early-prototype estimates (`356k–400k` / `1.75M` mixed dumps including `PubLayNet`, `DocBank`, `Raw RICO`, `HQ-Edit`, and `UltraEdit`), the production pipeline enables **17 verified sources** partitioned into three isolated tracks:

| Track | Source Key | Hugging Face Repo (`revision` pinned in `datasets.yaml`) | Category / Role | Training Cap & Resample (`s12`) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen-Image-2.1 SFT (10)** | `crello` | `cyberagent/crello` (`7997e2f4...`) | Graphic design templates & banners | Cap `5,000`, `1x` |
| **Qwen-Image-2.1 SFT** | `doclaynet` | `docling-project/DocLayNet-v1.1` (`5e893923...`) | Editorial & financial/manual layouts (scientific papers & patents purged in `s03`) | Cap `2,500`, `1x` |
| **Qwen-Image-2.1 SFT** | `android_control` | `ckg/AndroidControlParsedWithImages-20k` | Material Design 3 mobile UI screens (with episode `group_column`) | Cap `6,500`, `1x` |
| **Qwen-Image-2.1 SFT** | `figma2code` | `xcodemind/Figma2Code` | Community Figma vector UI components & responsive SaaS pages | Uncapped, `4x` |
| **Qwen-Image-2.1 SFT** | `seeclick_web` | `moondream/seeclick` | Desktop & web UI screenshots | Cap `5,000`, `1x` |
| **Qwen-Image-2.1 SFT** | `ui2app` | `UI2App/UI2App` (`2233b407...`) | React/Tailwind web application UIs | Uncapped, `4x` |
| **Qwen-Image-2.1 SFT** | `omniact` | `Writer/omniact` (`5e4bcb26...`) | Desktop & web OS GUI screenshots (train split) | Uncapped, `5x` |
| **Qwen-Image-2.1 SFT** | `os_atlas_desktop` | `OS-Copilot/OS-Atlas-data` (`e3a4c90c...`) | Linux native desktop UIs | Uncapped, `4x` |
| **Qwen-Image-2.1 SFT** | `os_atlas_desktop_windows` | `OS-Copilot/OS-Atlas-data` (`e3a4c90c...`) | Windows native desktop UIs | Uncapped, `3x` |
| **Qwen-Image-2.1 SFT** | `figma_slides` | `BloomBerry/figma-slide-benchmark` (`9d4e5b58...`) | 16:9 / 4K presentation slide decks | Uncapped, `5x` |
| **DPO Preference (2)** | `pickapic_v2` | `liuhuohuo2/pick-a-pic-v2` (`f602d48e...`) | General human image preferences + crisp clean-portrait replay pool (`<=2,500` train-only) | Firewalled from SFT pair export |
| **DPO Preference (2)** | `hpdv2` | `ymhao/HPDv2` (`bb0f2563...`) | Human Preference Dataset v2 aesthetic pairs | Firewalled from SFT pair export |
| **Held-Out Eval (5)** | `magicbrush` | `osunlp/MagicBrush` | Instruction-guided editing (`eval_only: true`) | Zero train overlap |
| **Held-Out Eval (5)** | `ui_vision` | `ServiceNow/ui-vision` | Desktop UI benchmark (`eval_only: true`) | Zero train overlap |
| **Held-Out Eval (5)** | `screenspot` | `bevaya/ScreenSpot` | Cross-platform GUI screenshots (`eval_only: true`) | Zero train overlap |
| **Held-Out Eval (5)** | `taste` | `purvanshi/TASTE` | Multi-axis graphic design preference (`eval_only: true`) | Zero train overlap |
| **Held-Out Eval (5)** | `partiprompts` | `nateraw/parti-prompts` (`944b156a...`) | Challenge prompt diversity (`eval_only: true`) | Zero train overlap |

> **Governance Purges Enforced at Config & Stage 3 Level:** Academic paper/patent scans (`PubLayNet`, `DocBank`, and `doclaynet` `scientific_articles` / `patents` via `defect_non_design_content`), synthetic HTML dumps (`WebSight`, `AtomBlock-WebUI`), uncleaned legacy dumps (`Raw RICO`, `CLAY`, `Enrico`, `Screen2Words`), synthetic diffusion edit corpora (`HQ-Edit`, `UltraEdit`), and web scrapes (`PD12M`, `CC12M`, `ABO`) are disabled (`enabled: false`) in `datasets.yaml` or filtered before Phase 4 VLM annotation.

### 1.2 Active Stage Execution Graph & Compute Models (`pipeline.yaml`, `models.yaml`)

- **Unified Tier-1 VLM (`Qwen/Qwen3.5-9B`, `c202236235762e1c871ad0ccb60c8ee5ba337b9a`):** Served via local vLLM OpenAI-compatible runtime (`max_model_len: 8192`) for preference-pair safety (`s01_6`), preference-pair OCR (`s01_7`), Tier-1 UI safety classification (`s04`), opt-in safety escalation (`s04_5`, `enabled: false` unless `--with-escalation`), recaptioning (`s05`), OCR enrichment (`s05_ocr_enrichment`), and structured JSON extraction (`s06_structure`). `Qwen/Qwen3.8-27B` remains a config option (`tier2_heavy`) disabled in active UI runs (`enable_tier2_fallback: false`).
- **Frozen Visual Embedding Encoder (`openai/clip-vit-large-patch14-336`, `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`):** Used in `s02_dedup` (`embedding_batch_size: 512`) and safety filtering.
- **Frozen Generative Target VAE (`Qwen/Qwen-Image-2.1`, `d26bb61231c349cf6b7896fa83353113880e1ba3`):** `AutoencoderKLQwenImage21` (`expected_channels: 64`, `16x` spatial downsample, 4-channel RGBA input) enabled in `s08_encoding` (`encode_qwen_latents: true`, `encode_zimage_latents: false`).
- **Active Stage Flow:** `s00_manifest_planning` -> `s01_fetch` / (`s01_5_uicrit_join` inactive) / `s01_6_preference_pairs` / `s01_7_preference_pair_pii` -> `s02_dedup` -> `s03_quality` -> `s03_5_pii_scrub` -> `s04_safety` -> (`s04_5_escalation` opt-in) -> `s05_recaption` -> `s05_ocr_enrichment` -> `s06_structure` -> `s05_5_pii_text_redact` -> `s07_routing` -> `s08_encoding` -> (`s08_5_dpo_encoding` skipped unless enabled) -> `s09_heldout` -> `s10_audit` -> `s12_model_data_export`.

---

## 2. Stage-by-Stage Mathematical & Peer-Reviewed Methodological Grounding

### 2.1 Large-Scale Data Filtering & Deduplication (`s02_dedup`, `s03_quality`, `s01_7`)

1. **Vector Similarity & Exact Inner-Product Indexing (`s02_dedup`):**
   - **Johnson, J., Douze, M., & Jégou, H. (IEEE TBD 2021)** — *Billion-Scale Similarity Search with GPUs*, *IEEE Transactions on Big Data*, vol. 7, no. 3, pp. 535–547, DOI: `10.1109/TBDATA.2019.2921572`.
   - *Mathematical Formulation & Code Sync:* Given unit-normalized `CLIP-ViT-L/14-336` image embeddings $\mathbf{z}_i = \mathbf{e}_i / \|\mathbf{e}_i\|_2 \in \mathbb{R}^{768}$, `s02_dedup` builds a FAISS `IndexFlatIP` (`faiss_index_type: Flat`) and rejects any candidate pair $(i, j)$ exceeding the cosine similarity ceiling while within aspect-ratio tolerance (`max_aspect_ratio_diff: 1.35`):
     $$\text{sim}(\mathbf{z}_i, \mathbf{z}_j) = \mathbf{z}_i^\top \mathbf{z}_j \ge \tau_{\text{dup}} = 0.95, \qquad \text{eval firewall: } \mathbf{z}_i^\top \mathbf{z}_{\text{eval}} \ge 0.90.$$
     Across source clusters, connected components linked at $\mathbf{z}_i^\top \mathbf{z}_j \ge 0.88$ (`group_similarity_threshold: 0.88`) assign unified `source_group_id` identifiers so Stage 9 never leaks visually related screens across `train` and `validation`.
2. **Semantic Deduplication via Embedding Clustering (`s02_dedup`):**
   - **Abbas, A., Tirumala, K., Simig, D., Ganguli, S., & Morcos, A. S. (ICLR 2023 Workshop on Multimodal Representation Learning)** — *SemDeDup: Data-Efficient Learning at Web-Scale through Semantic Deduplication*.
   - *Data-Forge Synchronization:* Eliminates dense intra-app trajectory redundancy across `android_control`, `seeclick_web`, `crello`, and `os_atlas_desktop_windows`, maximizing gradient information density per optimizer step.
3. **Cryptographic & Perceptual Hashing Foundations (`s02_dedup`):**
   - **Broder, A. Z. (IEEE SEQUENCES 1997)** — *On the Resemblance and Containment of Documents*, DOI: `10.1109/SEQUEN.1997.666900`.
   - **Zauner, C., Steinebach, M., & Hermann, E. (SPIE 2011)** — *Rihamark: Perceptual Image Hash Benchmarking*, *Proc. SPIE 7880*, DOI: `10.1117/12.876617`.
   - *Data-Forge Synchronization:* `s02_dedup` runs exact SHA-256 byte deduplication (`exact_hash_dedup: true`) before semantic clustering (optional dHash/pHash supported via `phash_dedup: false` toggle in `pipeline.yaml`).
4. **Principled Dataset Pruning for Foundation Models (`prebudget.py`, `s03_quality`):**
   - **Gadre, S. Y., Ilharco, G., Fang, A., Hayase, J., Smyrnis, G., Nguyen, T., Marten, R., et al. (NeurIPS 2023 Datasets & Benchmarks)** — *DataComp: In Search of the Next Generation of Multimodal Datasets*, *Advances in Neural Information Processing Systems*, vol. 36, pp. 27092–27112.
   - *Data-Forge Synchronization:* Implements quality-tiered pre-budgeting, resolution bounds (`min_resolution: [400, 400]`, `max_resolution: [8192, 8192]`), aspect-ratio bounds (`max_aspect_ratio: 2.5`, extended to `4.0` for `figma2code` full-page scroll layouts), blank-frame entropy gating (`pre_gate_blank: true`), `aesthetic_score_threshold: 0.70`, and defect/legacy purging (`defect_non_design_content`, `defect_broken_layout`, `defect_empty_content`, `purge_legacy_era: true`).
5. **Discrete Laplacian Focus & Edge-Sharpness Gating (`s03_quality`, `s01_7`):**
   - **Pech-Pacheco, J. L., Cristóbal, G., Chamorro-Martínez, J., & Fernández-Valdivia, J. (IEEE ICPR 2000)** — *Diatom Autofocusing in Brightfield Microscopy: A Comparative Study*, *Proc. 15th ICPR*, vol. 3, pp. 314–317, DOI: `10.1109/ICPR.2000.903548`.
   - *Mathematical Formulation & Code Sync:* `s03_quality` computes normalized high-percentile discrete Laplacian response and directional edge gradients at native capture resolution:
     $$\text{native\_sharpness} = \min\!\left(1.0,\; \frac{P_{95}(|\nabla^2 I_{\text{gray}}|)}{80.0}\right), \qquad \text{edge\_sharpness} = \min\!\left(1.0,\; \frac{\max|\nabla I_{\text{gray}}|}{160.0}\right) \ge 0.06,$$
     paired with Stage 1.7 (`min_edge_sharpness: 0.04`) to reject defocused captures before VAE encoding and to serve as secondary cap tie-breaking rank in `s12_model_data_export.py`.

### 2.2 Privacy Anonymization & Spatial Loss-Mask Continuity (`s03_5`, `s05_5`, `s01_6`, `s01_7`, `dora_sota.py`)

6. **Real-Time Face Detection & Latent-Space Loss Zeroing (`s03_5_pii_scrub`, `s01_6_preference_pairs`, `dora_sota.py`):**
   - **Bazarevsky, V., Kartynnik, Y., Vakunov, A., Raveendran, K., & Grundmann, M. (IEEE/CVF CVPR 2019 Workshop on Computer Vision for AR/VR)** — *BlazeFace: Sub-Millisecond Neural Face Detection on Mobile GPUs*.
   - *Closed-Loop Mathematical Sync:* MediaPipe BlazeFace (`face_detection_confidence: 0.72`) runs multi-scale tiling across wide UI captures (`pii_faces.py`) and applies Gaussian blur (`blur_kernel_size: 99`), emitting `face_detected_at_{x1}_{y1}_{x2}_{y2}`. Stage 5.5 (`s05_5_pii_text_redact.py`) detects OCR text PII and repaints padded text strips using ring-median `_sample_surface_fill`, emitting `text_pii_detected_at_{x1}_{y1}_{x2}_{y2}`. Likewise, `s01_6` persists `face_detections_{a,b}` / `faces_blurred_{a,b}` and `s01_7` persists `text_pii_detections_{a,b}` / `pii_detections`.
   - Downstream, `dora_sota.py::pii_detections_to_latent_mask` maps each box $(x_1, y_1, x_2, y_2)$ via cover-crop scale $s$ and offsets $(l, t)$ onto the $1/16$ latent grid $(\lfloor (x_1 s - l)/16 \rfloor \dots \lceil (x_2 s - l)/16 \rceil)$ with halo dilation (gaussian halo padding for faces, tight `4px` guard for text-PII strips), setting $M = 0$ on velocity, Haar DWT (`latent_haar_frequency_loss`), and masked FFL (`latent_focal_frequency_loss`) objectives so SFT DoRA/DPO adapters never memorize privacy blur or redacted patches.

### 2.3 Automated VLM Annotation, OCR & Structured Layout Verification (`s04`–`s06`)

7. **VLM-as-a-Judge Safety, Quality, Caption & Structure Schema Verification (`s04`, `s05`, `s06`):**
   - **Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (NeurIPS 2023)** — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, *Advances in Neural Information Processing Systems*, vol. 36.
   - *Data-Forge Synchronization:* `Qwen/Qwen3.5-9B` outputs schema-validated JSON (`caption_output.json`, `ocr_output.json`, `structure_output.json`) with truncation recovery (`_parse_json_robustly`), EXIF transposition normalization, visual privacy-blur suppression rule (`recaption.txt` Rule 7), and non-imperative visual priors (`caption_hints.py`).
8. **OCR Detection & Recognition Grounding (`s05_ocr_enrichment`, `s01_7`, `verifiable_rewards.py`):**
   - **Liao, M., Wan, Z., Yao, C., Chen, K., & Bai, X. (AAAI 2020)** — *Real-Time Scene Text Detection with Differentiable Binarization (DBNet)*, *Proc. AAAI*, vol. 34, no. 7, pp. 11474–11481, DOI: `10.1609/aaai.v34i07.6812`.
   - **Du, Y., Chen, Z., Jia, C., Yin, X., Zheng, T., Li, C., Du, Y., & Jiang, Y.-G. (IJCAI 2022)** — *SVTR: Scene Text Recognition with a Single Visual Model*, *Proc. 31st IJCAI*, pp. 884–890, DOI: `10.24963/ijcai.2022/124`.
   - *Data-Forge <-> Training <-> Eval Synchronization:* `s01_7` uses `TextPresenceGate` (DBNet text detection gate `det_box_thresh: 0.45`) to skip blank images cleanly before VLM OCR; `s05_ocr_enrichment` provides verified bounding boxes reused by `s05_5`, `wireframe_renderer.py`, and `s12` (`expected_texts`), while Post-SFT `DiffusionNFT` & `run_evaluation.py` evaluate generated glyph CER/NED via DBNet + SVTR (`rapidocr_onnxruntime`).

### 2.4 Spatial Conditioning, Latent Packing & Multi-Aspect Bucketing (`s08_encoding`, `s12`, `qwen_buckets.py`)

9. **Deterministic Spatial Conditioning & Semantic Layout Control (`wireframe_renderer.py`, `s08_encoding`):**
   - **Zhang, L., Rao, A., & Agrawala, M. (IEEE/CVF ICCV 2023)** — *Adding Conditional Control to Text-to-Image Diffusion Models*, pp. 3836–3847, DOI: `10.1109/ICCV51070.2023.00355`.
   - **Park, T., Liu, M.-Y., Wang, T.-C., & Zhu, J.-Y. (IEEE/CVF CVPR 2019)** — *Semantic Image Synthesis with Spatially-Adaptive Normalization (SPADE)*, pp. 2337–2346, DOI: `10.1109/CVPR.2019.00244`.
   - *Data-Forge Synchronization:* `s08_encoding` synthesizes crisp deterministic RGB wireframes via `structure_to_layout_ir` (`structure_converter.py`), discarding constant/blank renders and `[REDACTED]` tokens cleanly while prohibiting target screenshots or bare Canny edges from serving as UI conditions.
10. **Native-Resolution Patch Packing & Multi-Aspect Bucketing (`qwen_buckets.py`, `s08_encoding`):**
    - **Podell, D., English, Z., Lacey, K., Blattmann, A., Dockhorn, T., Müller, J., Penna, J., & Rombach, R. (ICLR 2024 Spotlight)** — *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*.
    - **Dehghani, M., Mustafa, B., Djolonga, J., Klar, P., Minderer, M., Puigcerver, J., et al. (NeurIPS 2023)** — *Patch n' Pack: NaViT, a Vision Transformer for Any Aspect Ratio and Resolution*, vol. 36.
    - *Data-Forge <-> Training Synchronization:* Both Stage 8 (`s08_encoding.py`) and `precompute_qwen_shards.py` use the synchronized 12-bucket `(height, width)` UI manifold (`SWEET_SPOT_UI_BUCKETS`, multiple-of-32 dims preserving `16x` VAE + `2x2` DiT patch geometry -> `(H/32)*(W/32)` image tokens): square `(1024, 1024)` [1024 slots], desktop/slides/laptop `(768, 1376)` [1032], `(800, 1280)` [1000], tablet/card `(896, 1184)` [1036], `(832, 1248)` [1014], `(1184, 896)` [1036], `(1248, 832)` [1014], ISO A4 `(1216, 864)` [1026], mobile portrait `(1376, 768)` [1032], `(1504, 672)` [987], tall scrolling web/Figma `(1664, 640)` [1040], and ultrawide banners `(672, 1536)` [1008].

---

## 3. Peer-Reviewed Grounding of the 17 Active Datasets

### 3.1 Supervised UI, Editorial & Graphic Design Sources (`polish_qwen_image21`, 10 Sources)

1. **Crello (`cyberagent/crello`, Cap `5,000`, Weight `1x`)**:
   - **Yamaguchi, K. (IEEE/CVF ICCV 2021)** — *CanvasVAE: Learning to Generate Vector Graphic Documents*, *Proc. ICCV 2021*, pp. 5481–5489, DOI: `10.1109/ICCV48922.2021.00543`.
2. **DocLayNet v1.1 (`docling-project/DocLayNet-v1.1`, Cap `2,500`, Weight `1x`)**:
   - **Pfitzmann, B., Auer, C., Dolfi, M., Nassar, A. S., & Staar, P. W. J. (ACM KDD 2022)** — *DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis*, *Proc. 28th ACM SIGKDD*, pp. 3743–3751, DOI: `10.1145/3534678.3539043`. (Scoped to `financial_reports`, `government_tenders`, and `manuals`; academic PDFs & patents purged in `s03_quality`.)
3. **AndroidControl (`ckg/AndroidControlParsedWithImages-20k`, Cap `6,500`, Weight `1x`)**:
   - **Li, W., Bishop, W., Li, A., Rawles, C., Campbell-Ajala, F., Tyamagundlu, D., & Riva, O. (NeurIPS 2024 Spotlight, Datasets & Benchmarks Track)** — *On the Effects of Data Scale on UI Control Agents*, *Advances in Neural Information Processing Systems*, vol. 37.
4. **Figma2Code (`xcodemind/Figma2Code`, Uncapped, Weight `4x`)**:
   - **Gui, Y., Zhang, J., Wang, Y., Ma, T., Wan, Y., He, S., Chen, D., Zhao, Z., Jiang, W., Shi, X., Jin, H., & Yu, P. S. (ICLR 2026)** — *Figma2Code: Automating Multimodal Design to Code in the Wild*, *The Fourteenth International Conference on Learning Representations (ICLR 2026)*.
5. **SeeClick (`moondream/seeclick`, Cap `5,000`, Weight `1x`)**:
   - **Cheng, K., Sun, Q., Chu, H., Xu, F., Li, Y., Zhang, J., & Wu, Z. (ACL 2024)** — *SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents*, *Proc. 62nd ACL*, pp. 9399–9417, DOI: `10.18653/v1/2024.acl-long.505`. (Filtered in `s03_quality` & recaptioned into visual UI descriptions in `s05`.)
6. **OS-Atlas Linux & Windows (`OS-Copilot/OS-Atlas-data`, Linux `4x`, Windows `3x`)**:
   - **Wu, Z., Wu, Z., Xu, F., Wang, Y., Sun, Q., Jia, C., Cheng, K., Ding, Z., Chen, L., Liang, P. P., & Qiao, Y. (ICLR 2025 Spotlight)** — *OS-ATLAS: A Foundation Action Model for Generalist GUI Agents*, *ICLR 2025*.
7. **OmniACT (`Writer/omniact`, Uncapped, Weight `5x`)**:
   - **Kapoor, R., Butala, Y. P., Russak, M., Koh, J. Y., Kamble, K., AlShikh, W., & Salakhutdinov, R. (ECCV 2024)** — *OmniACT: A Dataset and Benchmark for Enabling Multimodal Generalist Autonomous Agents for Desktop and Web*, *Computer Vision – ECCV 2024*, Springer LNCS, vol. 15126, pp. 161–178, DOI: `10.1007/978-3-031-73113-6_10`.
8. **UI2App (`UI2App/UI2App`, Uncapped, Weight `4x`) & Figma Slides (`BloomBerry/figma-slide-benchmark`, Uncapped, Weight `5x`)**:
   - Official Hugging Face dataset releases pinned by immutable commit SHA (`2233b407...` and `9d4e5b58...`) supplying React/Tailwind web interfaces and 16:9 presentation slides, recaptioned and structurally parsed via Data-Forge Phase 4.

### 3.2 Preference Alignment & Crisp Visual Replay Corpora (`dpo_alignment`, 2 Sources)

9. **Pick-a-Pic v2 (`liuhuohuo2/pick-a-pic-v2`)**:
   - **Kirstain, Y., Polyak, A., Singer, U., Matiana, S., Penna, J., & Levy, O. (NeurIPS 2023)** — *Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation*, *NeurIPS 2023*, vol. 36, pp. 36652–36663.
10. **Human Preference Dataset v2 (`ymhao/HPDv2`)**:
    - Grounded in **Wu, X., Sun, K., Zhu, F., Zhao, R., & Li, H. (IEEE/CVF ICCV 2023)** — *Human Preference Score: Better Aligning Text-to-Image Models with Human Preference*, pp. 2096–2105, DOI: `10.1109/ICCV51070.2023.00198`, paired with the official `ymhao/HPDv2` preference release.
    - *Training Synchronization:* Screened through Stage `s01_6` (BlazeFace + VLM safety) and `s01_7` (TextPresenceGate + OCR text-PII blackout). Clean, unblurred, non-redacted winning images supply up to `2,500` train-only Canny-bridged replay pairs (`precompute_qwen_shards.py::build_general_replay_records`).

### 3.3 Held-Out External Evaluation Benchmarks (`eval_only`, 5 Sources)

11. **MagicBrush (`osunlp/MagicBrush`)**: **Zhang, K., Mo, L., Chen, W., Sun, H., & Su, Y. (NeurIPS 2023 Oral, Datasets & Benchmarks Track)** — *MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing*, vol. 36, pp. 25761–25785.
12. **UI-Vision (`ServiceNow/ui-vision`)**: **Nayak, S., Jian, X., et al. (ICML 2025)** — *UI-Vision: A Desktop-Centric GUI Benchmark for Visual Perception and Interaction*, PMLR.
13. **ScreenSpot (`bevaya/ScreenSpot`)**: **Cheng, K., Sun, Q., Chu, H., et al. (ACL 2024)** — *SeeClick*, DOI: `10.18653/v1/2024.acl-long.505`.
14. **PartiPrompts (`nateraw/parti-prompts`)**: **Yu, J., Xu, Y., Koh, J. Y., et al. (TMLR 2022)** — *Scaling Autoregressive Models for Content-Rich Text-to-Image Generation*, OpenReview.
15. **TASTE (`purvanshi/TASTE`)**: Official Hugging Face multi-axis graphic-design preference benchmark repository (`https://huggingface.co/datasets/purvanshi/TASTE`).

### 3.4 Retired / Disabled Historical Benchmark Citations (`enabled: false` in `datasets.yaml`)

For historical audit continuity in the Krivex monograph, retired legacy datasets (`PubLayNet` Zhong et al. IEEE ICDAR 2019 DOI `10.1109/ICDAR.2019.00166`; `RICO` Deka et al. ACM UIST 2017; `CLAY` Li et al. ACM CHI 2022; `Screen2Words` Wang et al. ACM UIST 2021; `Enrico` Leiva et al. ACM MobileHCI 2020; `PosterLayout` Hsu et al. IEEE TMM 2023; `HQ-Edit` Huang et al. ICLR 2025; `UltraEdit` Zhang et al. ECCV 2024) remain documented in archival comparative context while explicitly disabled in `datasets.yaml`.

---

## 4. Sealed Data-Forge <-> Training <-> Evaluation Contracts

| Contract Point | Data-Forge Producer | Training / Eval Consumer | Enforced Invariant |
| :--- | :--- | :--- | :--- |
| **Bucket Manifold** | `s08_encoding.py` (`_QWEN_ASPECT_BUCKETS`) | `qwen_buckets.py`, `precompute_qwen_shards.py` | Identical `12` aspect buckets (`SWEET_SPOT_UI_BUCKETS`, divisible by `32` for `16x` VAE + `2x2` DiT patch packing) |
| **Caption Hygiene** | `caption_hygiene.py`, `s12_model_data_export.py`, `recaption.txt` | `precompute_qwen_shards.py::build_cache_index` | Zero `"obscured by a ... blur"` phrases or literal `[REDACTED]` strings in prompts or `expected_texts` |
| **Spatial PII Masks** | `s03_5`, `s05_5`, `s01_6`, `s01_7` | `dora_sota.py::pii_detections_to_latent_mask` | `face_detected_at_*` (gaussian halo margin) and `text_pii_detected_at_*` (tight `4px` margin) map to `loss_weight_mask=0` |
| **Clean Replay Guard** | `s01_6` + `s01_7` metadata & `(0,0,0)` bars | `precompute_qwen_shards.py::build_general_replay_records` | Excludes `safety_rejected`, `quality_rejected`, `faces_blurred_* > 0`, `pii_detections`, redacted prompts, and black redaction bars |
| **Coordinate Format** | `s12_model_data_export.py` (`expected_regions`), `s08_encoding.py` (`control_tokens`) | `verifiable_rewards.py`, `layout_iou.py`, `run_evaluation.py` | Normalizes `StructureOutput` `[x1, y1, x2, y2]` to `[x, y, w, h]` (`coord_format: "xywh"`) and supports explicit `coord_format` |
| **Wireframe Integrity** | `structure_converter.py`, `wireframe_renderer.py` | `s12_model_data_export.py` | Strips literal `[REDACTED]` from wireframe labels; discards blank constant-extrema renders automatically |

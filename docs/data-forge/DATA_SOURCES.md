# The Master Dataset Registry & Data Cards (Source Ledger)

> [!IMPORTANT]
> **Canonical Literature Survey**: See [LITERATURE_SURVEY.md](LITERATURE_SURVEY.md) for the formal theoretical analysis, methodology evaluation, and academic credits for all prior research underpinning Data-Forge.
>
> **Authoritative Runtime Config**: [datasets.yaml](../../data-forge/configs/datasets.yaml) + [pipeline.yaml](../../data-forge/configs/pipeline.yaml). Every source revision is pinned to an immutable 40-char SHA/commit and validated by `scripts/data-forge/audit_registry.py`.

---

## 1. Finalized DoRA Training & Evaluation Portfolio (`17` Enabled Sources)

The active registry in `datasets.yaml` contains **17 enabled sources**:
- **10 Training-Eligible UI & Visual Design Sources** (`polish_qwen_image21`, `184,591` max raw image intake capacity before dedup & Stage 3/4 pruning)
- **2 Deferred General DPO Preference Sources** (`dpo_alignment`: `pickapic_v2` + `hpdv2`, `100,000` pair cap; retained for Stage 0 preflight/policy contracts and excluded from `polish_qwen_image21` exports while `s08_5_dpo_encoding` is disabled)
- **5 Isolated Evaluation Sources** (`eval_only: true`, structurally unreachable from Stage 12 training exports via exact-SHA256 + CLIP FAISS firewall in `s02_dedup`)

> [!NOTE]
> **Photographic Prior Preservation**: General stock photography downloads (`pd12m`, `cc12m`) and synthetic renders (`websight`, `atomblock_webui`, `hq_edit`) remain **disabled** (`allow_synthetic: false`). Base model weights stay frozen (`base_weights_frozen: true`) while DoRA adapts spatial wireframe-to-UI rendering, component layout, typography, and design hierarchy cleanly across five balanced real-world pillars.

Run before fetching or exporting:
```powershell
python scripts/data-forge/audit_registry.py
```

---

## 2. Finalized Pillar Balance & Stage 12 Export Caps (`polish_qwen_image21`)

Stage 12 (`_export_qwen_image21` in `s12_model_data_export.py`) ranks capped datasets by `aesthetic_score DESC` (`export_sample_cap`) and applies deterministic training-exposure replication (`resample_weight`) to balance scarce native OS, React SaaS, Figma, and 4K slide pillars without introducing synthetic or low-quality scrapes:

| Pillar | Dataset Key | Repo & License | Intake Cap (`sample_size`) | Stage 3/4 Policy | Stage 12 Cap × Weight | Target Pillar Share |
| :--- | :--- | :--- | ---: | :--- | :---: | :---: |
| **1. Web & SaaS UI** | `figma2code` | `xcodemind/Figma2Code` (MIT) | `2,817` | Vertical UI `AR <= 4.0`, aesthetic `>= 0.70` | Uncapped × `4` | ~24% |
| **1. Web & SaaS UI** | `ui2app` | `UI2App/UI2App` (CC-BY-4.0) | `600` | Curated React/Tailwind; aesthetic `>= 0.60` | Uncapped × `4` | ~6% |
| **1. Web & SaaS UI** | `seeclick_web` | `moondream/seeclick` (Apache-2.0) | `45,000` | Strict VLM defect filter + `AR <= 2.5` + `>= 0.70` | `5,000` × `1` | ~14% |
| **2. Mobile UI** | `android_control` | `ckg/AndroidControlParsedWithImages-20k` (Apache-2.0) | `20,000` | Complete-UI status/placeholder guard, `>= 0.70` | `6,500` × `1` | ~18% |
| **3. Desktop Native OS** | `os_atlas_desktop_windows` | `OS-Copilot/OS-Atlas-data` (Apache-2.0) | `11,769` | Native Windows desktop UIs, `>= 0.65` | `4,000` × `3` | ~8–14% |
| **3. Desktop Native OS** | `os_atlas_desktop` | `OS-Copilot/OS-Atlas-data` (Apache-2.0) | `613` | macOS & Linux OS UIs, `>= 0.60` | `4,000` × `4` | ~4% |
| **3. Desktop Native OS** | `omniact` | `Writer/omniact` (MIT train split) | `101` | Desktop/Web OS train split, `>= 0.60` | `4,000` × `5` | ~1.3% |
| **4. Graphic & Slides** | `crello` | `cyberagent/crello` (CDLA-Permissive-2.0) | `25,000` | Min-res `>= 400px`, marketing composition prompt | `5,000` × `1` | ~14% |
| **4. Graphic & Slides** | `figma_slides` | `BloomBerry/figma-slide-benchmark` (CC-BY-4.0) | `409` | 4K `3840×2160` GroundTruthA slides, `>= 0.60` | Uncapped × `5` | ~5% |
| **5. Editorial Docs** | `doclaynet` | `docling-project/DocLayNet-v1.1` (CDLA-Permissive-1.0) | `80,000` | Excludes `scientific_articles` / `patents` / `laws_and_regulations`; `>= 0.55` | `2,500` × `1` | ~7% |

---

## 3. Isolated Evaluation & Deferred Preference Data Cards

| Track | Dataset Key | Repo / Source | License | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Eval Only** | `taste` | `purvanshi/TASTE` | Permissive / MIT | `14,500` expert multi-axis design evaluations (`eval_external` isolation) |
| **Eval Only** | `ui_vision` | `ServiceNow/ui-vision` | MIT | `1,464` expected desktop UI grounding benchmark |
| **Eval Only** | `screenspot` | `bevaya/ScreenSpot` | Apache-2.0 | `1,272` cross-platform GUI grounding benchmark (CLIP firewall) |
| **Eval Only** | `magicbrush` | `osunlp/MagicBrush` | CC-BY-4.0 | `10,500` instruction editing benchmark (`eval_only`) |
| **Eval Only** | `partiprompts` | `nateraw/parti-prompts` | Apache-2.0 | `1,632` compositional text prompt suite (`eval_external`) |
| **Deferred DPO** | `pickapic_v2` | `liuhuohuo2/pick-a-pic-v2` | MIT | `50,000` cap human preference comparisons (`dpo_alignment`, Stage 8.5 disabled) |
| **Deferred DPO** | `hpdv2` | `ymhao/HPDv2` | Apache-2.0 | `50,000` cap human preference rankings (`dpo_alignment`, Stage 8.5 disabled) |

---

## 4. Disabled & Quarantined Sources (`21` Entries in `datasets.yaml`)

| Group | Datasets | Quarantine / Disable Reason |
| :--- | :--- | :--- |
| **Synthetic / LLM HTML** | `websight`, `atomblock_webui`, `hq_edit` | Violates `allow_synthetic: false` and introduces HTML renderer / DALL-E 3 artifacts. |
| **Monochrome Print Bloat** | `publaynet`, `docbank` | ~860k monochrome arXiv / PubMed PDF pages cause aesthetic collapse toward academic LaTeX. |
| **Unverified License / IP** | `mobileviews`, `webui`, `aria_ui`, `pd12m`, `showui_desktop`, `wave_ui`, `magazine` | Missing verified redistribution or derivative-content rights receipt (`license_status: unverified` or third-party app capture risk). |
| **Visual / Domain Mismatch** | `pku_poster`, `abo_ecommerce`, `gamelabel_10k`, `anyword_3m` | Empty studio canvas (`pku_poster`), catalog cutouts (`abo_ecommerce`), fantasy art (`gamelabel_10k`), or unfiltered outdoor scene OCR (`anyword_3m`). |
| **Superseded / Duplicate** | `rico_semantic`, `seeclick`, `uicrit`, `design2code` | Legacy RICO/UICrit disabled cleanly; `seeclick` superseded by `seeclick_web`; `design2code` kept off/isolated benchmark. |

---

## 5. Domain Tagging & Routing Behavior

Records are tagged `ui_first` or `general_design` (`data-forge/src/data_forge/data/domain_tagger.py`) via exact `source_dataset` match (`_UI_FIRST_SOURCES` / `_GENERAL_DESIGN_SOURCES`) during Stage 7 (`s07_routing.py`), with `ShardRouter.route()` round-robin interleaving across all datasets inside each chunk so every exported shard preserves cross-pillar representation.

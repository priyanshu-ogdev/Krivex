"""Configuration loading, validation, and environment overlay for data-forge."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml

_IMMUTABLE_REVISION_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


def _default_data_root() -> Path:
    """Return the default DATA_ROOT when no DATA_ROOT env var is set.

    UPGRADED (docs/review/26_data_root_path_consistency.md): this used to
    return a platform-branched default (an absolute `/data_krivex` on
    Linux, `D:\\data_krivex` on Windows). That default was never actually
    reachable in practice, though, because the repo's own committed
    `.env` unconditionally set `DATA_ROOT=D:\\data_krivex` and
    data_forge/cli.py's `_load_env_file()` loads that file on every
    platform, including the Linux/WSL2 target `run_data_forge.sh` is
    written for. `Path("D:\\data_krivex")` on POSIX is not a drive path —
    backslashes aren't separators there — so it silently resolved to a
    single-component relative folder literally named "D:\\data_krivex",
    which also disagreed with scripts/data-forge/sync_to_training.py's
    own independent default (`REPO_ROOT / "data_krivex"`) and with
    train.sh --help's documented default (`./data_krivex`).

    Fixed by standardizing on one repo-relative default everywhere,
    matching sync_to_training.py and train.sh, rather than branching on
    platform.system() at all. A real per-platform override is still
    fully supported via the DATA_ROOT env var (see .env.example); this
    function only governs what happens when nothing is set.
    """
    return Path.cwd() / "data_krivex"


def _default_prompts_dir() -> Path:
    candidates = [
        Path.cwd() / "configs" / "prompts",
        Path.cwd() / "data-forge" / "configs" / "prompts",
        Path(__file__).resolve().parents[2] / "configs" / "prompts",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return Path("configs/prompts")


def _default_schemas_dir() -> Path:
    candidates = [
        Path.cwd() / "configs" / "schemas",
        Path.cwd() / "data-forge" / "configs" / "schemas",
        Path(__file__).resolve().parents[2] / "configs" / "schemas",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return Path("configs/schemas")



@dataclass
class VLLMServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str = "data-forge-internal"
    startup_timeout_seconds: int = 600
    health_check_interval_seconds: int = 5
    graceful_shutdown_timeout_seconds: int = 30
    max_num_seqs: int = 256
    swap_space_gb: int = 32
    enable_prefix_caching: bool = True
    enforce_eager: bool = True
    cudagraph_mode: str | None = None
    encoder_cache_size: int = 131072
    max_num_batched_tokens: int = 8192
    mm_processor_cache_gb: int = 2


@dataclass
class LocalVLMConfig:
    """Resource contract for the strict single-GPU preprocessing profile."""

    model_key: str = "tier1"
    concurrency: int = 48
    max_image_dimension: int = 2048
    host_ram_budget_gb: int = 96
    gpu_memory_budget_gb: int = 44
    require_cuda: bool = True


@dataclass
class ModelSpec:
    model_id: str
    revision: str = "main"
    quantization: str | None = None
    dtype: str = "auto"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.95
    trust_remote_code: bool = True
    role: str = ""
    load_on_demand: bool = False
    capabilities: list[str] = field(default_factory=list)
    vram_estimate_gb: float = 0.0
    device: str = "cuda"
    reasoning_parser: str | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class EncoderSpec:
    model_id: str
    revision: str = "main"
    dtype: str = "float16"
    device: str = "cuda"
    role: str = ""
    vram_estimate_gb: float = 0.0
    expected_channels: int | None = None
    expected_downsample: int | None = None


@dataclass
class DatasetSpec:
    display_name: str
    source_type: str  # "huggingface", "github", "url"
    category: str
    license_status: str = "unverified"
    license_url: str | None = None
    license_notes: str | None = None
    expected_record_count: int = 0
    # A disabled entry remains in the audit catalog but is never fetched or
    # counted toward storage. This makes negative source decisions explicit.
    enabled: bool = True
    # Explicit source-governance metadata.  The defaults are deliberately
    # conservative: a source must opt in to training eligibility, while a
    # missing provenance URL, quality tier, or target list remains visible to
    # callers instead of being inferred from fetch settings.
    training_eligible: bool = False
    synthetic: bool = False
    synthetic_status: str = "unknown"
    provenance_url: str | None = None
    quality_tier: str = "unrated"
    training_targets: list[str] = field(default_factory=list)
    # HuggingFace-specific
    repo_id: str | None = None
    revision: str | None = "main"
    subset: str | None = None
    # GitHub-specific
    repo_url: str | None = None
    branch: str | None = "main"
    # Fetch settings
    fetch_config: dict[str, Any] = field(default_factory=dict)
    note: str | None = None
    # Set true for sources whose value is annotations to JOIN against
    # already-ingested images (e.g. UICrit's ratings against RICO screens),
    # not standalone images of their own. Prevents the generic image-glob
    # fetch path from creating duplicate/meaningless image records for a
    # repo that's really just annotation files — see uicrit_ingest.py.
    annotation_only: bool = False

    # True for sources that exist purely to benchmark against (TASTE,
    # PartiPrompts) — fetched via download_mode "eval_reference" straight
    # into heldout/external_eval/ (see fetcher.py::_fetch_eval_reference)
    # and never eligible for training_pool or preference_pairs/ under any
    # stage configuration. Kept as an explicit field (not inferred from
    # download_mode alone) so anything auditing datasets.yaml can answer
    # "is this training data?" without knowing fetch-path internals.
    eval_only: bool = False
    export_sample_cap: int | None = None
    resample_weight: int = 1

    # Download modes whose fetch path never inserts a standalone image
    # record into the main manifest at all: `annotation_only` sources
    # (UICrit — joins onto existing RICO records), `caption_join`'s
    # realistic path (Screen2Words — joins captions onto existing RICO
    # records; see fetcher.py::_fetch_huggingface_caption_join),
    # `preference_pair`/`hpdv2_ranked_list` (Pick-a-Pic v2/HPDv2/
    # DesignSense-10k/DesignPref — written directly to preference_pairs/,
    # see fetcher.py::_fetch_huggingface_preference_pairs and
    # ::_fetch_hpdv2_ranked_pairs), and `eval_reference` (TASTE/
    # PartiPrompts — written directly to heldout/external_eval/, never
    # touches training data at all). These consume ~0 of the per-record
    # image-storage budget in pipeline.yaml's `per_record_estimates`,
    # which assumes a raw+scrubbed+latent+vq+control+metadata image
    # record — projecting full storage for them would double-count
    # storage that either doesn't exist (annotations are tiny compared to
    # per_record_estimates) or was already counted under the dataset they
    # join onto (rico_core/rico_semantic), or is tracked separately under
    # its own preference-pair/eval storage estimate instead.
    #
    # BUG FIX: this set and PREFERENCE_PAIR_DOWNLOAD_MODES below used to
    # be defined independently in two places (here and in
    # stages/s01_6_preference_pairs.py's source-selection filter). When
    # HPDv2 was moved from "preference_pair" to its own
    # "hpdv2_ranked_list" mode (its real schema doesn't fit the generic
    # two-image-table path — see fetcher.py), only one of the two sets
    # was updated at first, which would have both (a) silently excluded
    # HPDv2's pairs from dedup/blur/safety post-processing and (b)
    # mis-projected its storage as if it were 60,000 ordinary image
    # records instead of 60,000 preference pairs. Centralized here so
    # there is exactly one list of "these are preference-pair modes" to
    # keep in sync, not two.
    PREFERENCE_PAIR_DOWNLOAD_MODES: ClassVar[frozenset[str]] = frozenset(
        {"preference_pair", "hpdv2_ranked_list", "gamelabel_csv"}
    )

    _ZERO_IMAGE_STORAGE_MODES: ClassVar[frozenset[str]] = frozenset(
        {"caption_join", "eval_reference"} | PREFERENCE_PAIR_DOWNLOAD_MODES
    )

    def storage_relevant_record_count(self) -> int:
        """Records this dataset actually contributes to the per-record
        image-storage projection in StorageManager.calculate_projected_size.

        BUG FIX: the pre-flight check previously summed every dataset's
        raw `expected_record_count` — PD12M's full 12.4M, CC12M's full
        12.4M, etc. — completely ignoring `fetch_config.sample_size`,
        which actually caps what gets downloaded (200K/150K respectively).
        That inflated the projected corpus from the PRD's real ~100K-500K
        target (see PRD §8.3, "3TB budget is generous at this scale") to
        ~26M records / ~33TB, which would false-fail `pre_flight_check`
        against any realistic single-workstation disk before Stage 1 ever
        ran. This method is the single place that reconciles the two:
        respect `sample_size` when set, and zero out sources whose fetch
        path doesn't produce a standalone image record at all (see
        `_ZERO_IMAGE_STORAGE_MODES` and `annotation_only` above).
        """
        if not self.enabled or self.annotation_only:
            return 0
        download_mode = self.fetch_config.get("download_mode")
        if download_mode in self._ZERO_IMAGE_STORAGE_MODES:
            return 0
        sample_size = self.fetch_config.get("sample_size")
        if sample_size is not None:
            return min(self.expected_record_count, int(sample_size))
        return self.expected_record_count

    def preference_pair_relevant_count(self) -> int:
        """Records this dataset contributes to the preference-pair storage
        projection specifically — the counterpart to
        storage_relevant_record_count() for preference-pair sources
        (any mode in PREFERENCE_PAIR_DOWNLOAD_MODES), which are excluded
        from that method (see _ZERO_IMAGE_STORAGE_MODES) because a pair
        costs a different, larger amount of storage than a single image
        record (two source images + two latents, tracked via
        storage.per_record_estimates.preference_pair_*). Mixing the two
        into one count would either under- or over-project depending on
        which per-record constant got applied to it.
        """
        if not self.enabled or self.fetch_config.get("download_mode") not in self.PREFERENCE_PAIR_DOWNLOAD_MODES:
            return 0
        sample_size = self.fetch_config.get("sample_size")
        if sample_size is not None:
            return min(self.expected_record_count, int(sample_size))
        return self.expected_record_count

    @property
    def is_synthetic(self) -> bool:
        """Whether this source is synthetic according to its explicit metadata."""
        return self.synthetic or self.synthetic_status.lower() in {
            "synthetic",
            "generated",
            "model_generated",
        }

    def immutable_revision(self) -> str | None:
        """Return the pinned source revision, when it is an immutable SHA.

        GitHub adapters keep their commit pin in ``fetch_config.commit_sha``;
        Hugging Face sources use the normal ``revision`` field.  Branch names,
        tags, and missing revisions intentionally return ``None``.
        """
        candidate = self.fetch_config.get("commit_sha") if self.source_type == "github" else self.revision
        if isinstance(candidate, str) and _IMMUTABLE_REVISION_RE.fullmatch(candidate):
            return candidate
        return None

    def policy_violations(self, policy: SourceEligibilityPolicy) -> list[str]:
        """Return source-policy violations for a training-approved dataset.

        Non-eligible, evaluation-only, and annotation-only datasets are
        intentionally ignored.  Evaluation references and annotation joins
        have isolated fetch/consumer paths and must not be mistaken for
        standalone model-training sources merely because they have a source
        revision or a license field in the registry.
        """
        if not self.enabled or not self.training_eligible or self.eval_only or self.annotation_only:
            return []

        violations: list[str] = []
        if not isinstance(self.provenance_url, str) or not self.provenance_url.strip():
            violations.append("provenance_url must be configured")
        if self.synthetic_status.lower() in {"", "unknown", "unverified"}:
            violations.append("synthetic_status must be explicit")
        if not policy.allow_synthetic and self.is_synthetic:
            violations.append("synthetic source is not allowed")
        if policy.require_verified_license and self.license_status.lower() != "verified":
            violations.append("license_status must be 'verified'")
        if policy.require_immutable_revisions and self.immutable_revision() is None:
            violations.append("source revision must be a full immutable commit SHA")
        if not self.training_targets:
            violations.append("training_targets must assign the source to an export")
        return violations


@dataclass(frozen=True)
class SourceEligibilityPolicy:
    """Policy applied to datasets approved for model-training exports."""

    approved_model_training_exports: bool = True
    allow_synthetic: bool = False
    require_verified_license: bool = True
    require_immutable_revisions: bool = True

    @property
    def disallow_synthetic(self) -> bool:
        """Compatibility/readability alias for the deny-by-default setting."""
        return not self.allow_synthetic

    @property
    def allow_synthetic_records(self) -> bool:
        """Alias matching the record-oriented wording used by callers."""
        return self.allow_synthetic

    @property
    def approved_training_exports(self) -> bool:
        """Alias for the policy's approved model-training export switch."""
        return self.approved_model_training_exports

    @property
    def require_immutable_revision(self) -> bool:
        """Singular alias useful to callers validating one source."""
        return self.require_immutable_revisions


# A short name keeps call sites readable while retaining the descriptive
# public class name for configuration and documentation consumers.
SourcePolicy = SourceEligibilityPolicy


@dataclass
class PathsConfig:
    raw: str = "raw/"
    scrubbed: str = "scrubbed/"
    processed_root: str = "processed/"
    latents_zimage: str = "processed/latents_zimage/"
    latents_qwen: str = "processed/latents_qwen/"
    # REMOVED: vq_tokens_sketch. Sync audit item #1 — its only reader was
    # s08_encoding.py's maskgit_vq branch, deleted along with the dead
    # encoder (see models.yaml, inference/engine.py).
    control_tokens: str = "processed/control_tokens/"
    wireframes: str = "processed/wireframes/"
    training_pool: str = "training_pool/"
    heldout: str = "heldout/"
    manifests: str = "manifests/"
    checkpoints: str = ".checkpoints/"
    logs: str = "logs/"
    registry_reports: str = "registry_reports/"
    audit_reports: str = "audit_reports/"
    compliance_briefs: str = "compliance_briefs/"
    # REMOVED (data-pipeline upgrade): latents_qwenimage/, edit_pairs/, and
    # planner_data/conversations/ all existed to feed training jobs that no
    # longer exist. Qwen-Image-Edit-2511 and the Qwen3.5-9B planner now ship
    # frozen (zero-shot ICL / SDEdit inference for the former, RAG over
    # UICrit's real critique text for the latter) — see PRD "no-RLHF-loop"
    # revision. Deleting these fields is deliberate, not an oversight: their
    # only two producers (s07_5_edit_pairs.py, s01_6_planner_synthesis.py)
    # and only consumer (s12_model_data_export.py's old per-model exporters)
    # were removed in the same pass. See docs/DATA_COMPLETENESS.md.
    ui_critique: str = "ui_critique/"
    preference_pairs: str = "preference_pairs/"         # raw pairs, per-source subfolders
    dpo_latents: str = "processed/dpo_latents/"          # encoded pairs, ready for Diffusion-DPO
    model_data_root: str = "model_data/"                 # Final per-model segmented export

    def resolve(self, data_root: Path) -> dict[str, Path]:
        """Resolve all paths relative to DATA_ROOT, creating dirs as needed."""
        resolved: dict[str, Path] = {}
        for name, rel_path in vars(self).items():
            full_path = data_root / rel_path
            full_path.mkdir(parents=True, exist_ok=True)
            resolved[name] = full_path
        return resolved


@dataclass
class StageConfig:
    """Per-stage threshold and parameter container."""

    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)


@dataclass
class StorageConfig:
    safety_margin: float = 0.10
    per_record_estimates: dict[str, int] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    """Top-level configuration container for the entire pipeline."""

    version: str = "0.13.0"
    dataset_version_prefix: str = "krivex_v"
    data_root: Path = field(default_factory=_default_data_root)
    paths: PathsConfig = field(default_factory=PathsConfig)
    resolved_paths: dict[str, Path] = field(default_factory=dict)

    # Orchestrator
    chunk_size: int = 10000
    max_retries_per_record: int = 2
    fail_fast: bool = False
    checkpoint_enabled: bool = True
    dry_run: bool = False
    # Opt-in for local VLM profiles: inference stages must have an engine and
    # may not replace VLM results with source annotations or synthetic output.
    strict_vlm_no_fallback: bool = False

    # Models
    models: dict[str, ModelSpec] = field(default_factory=dict)
    encoders: dict[str, EncoderSpec] = field(default_factory=dict)
    vllm_server: VLLMServerConfig = field(default_factory=VLLMServerConfig)
    local_vlm: LocalVLMConfig = field(default_factory=LocalVLMConfig)

    # Datasets
    datasets: dict[str, DatasetSpec] = field(default_factory=dict)
    source_policy: SourceEligibilityPolicy = field(default_factory=SourceEligibilityPolicy)

    # Stages
    stages: dict[str, StageConfig] = field(default_factory=dict)

    # Storage
    storage: StorageConfig = field(default_factory=StorageConfig)

    # Prompts directory
    prompts_dir: Path = field(default_factory=_default_prompts_dir)
    schemas_dir: Path = field(default_factory=_default_schemas_dir)

    _prompt_cache: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.validate_vlm_policy()

    def validate_vlm_policy(self) -> None:
        """Reject ambiguous strict-policy values (e.g. the string 'false')."""
        if type(self.strict_vlm_no_fallback) is not bool:
            raise ValueError("pipeline.strict_vlm_no_fallback must be a boolean")
        if self.local_vlm.concurrency < 1:
            raise ValueError("pipeline.local_vlm.concurrency must be positive")
        if self.local_vlm.gpu_memory_budget_gb <= 0 or self.local_vlm.host_ram_budget_gb <= 0:
            raise ValueError("pipeline.local_vlm memory budgets must be positive")
        if self.local_vlm.max_image_dimension < 256:
            raise ValueError("pipeline.local_vlm.max_image_dimension must be at least 256")

    def get_prompt(self, name: str) -> str:
        """Load a prompt template by name (without extension)."""
        if name not in self._prompt_cache:
            prompt_file = self.prompts_dir / f"{name}.txt"
            if not prompt_file.exists():
                raise FileNotFoundError(f"Prompt template not found: {prompt_file}")
            self._prompt_cache[name] = prompt_file.read_text(encoding="utf-8")
        return self._prompt_cache[name]

    def get_stage(self, stage_name: str) -> StageConfig:
        """Get stage config, returning a disabled default if not configured."""
        return self.stages.get(stage_name, StageConfig(enabled=False))

    @property
    def training_export_policy(self) -> SourceEligibilityPolicy:
        """Alias for integrations that call the source policy an export policy."""
        return self.source_policy

    @property
    def dataset_policy(self) -> SourceEligibilityPolicy:
        """Alias for integrations that call source governance a dataset policy."""
        return self.source_policy

    def training_policy_violations(self) -> dict[str, list[str]]:
        """Return policy violations keyed by approved dataset name.

        Policy checks are exposed on configuration rather than embedded in the
        exporter, so preflight and other consumers can make the same decision
        without duplicating source-governance rules.
        """
        if not self.source_policy.approved_model_training_exports:
            return {}
        return {
            key: violations
            for key, spec in self.datasets.items()
            if (violations := spec.policy_violations(self.source_policy))
        }

    def validate_training_policy(self) -> None:
        """Raise a clear error when an approved source cannot be exported."""
        violations = self.training_policy_violations()
        if violations:
            details = "; ".join(
                f"{key}: {', '.join(reasons)}" for key, reasons in violations.items()
            )
            raise ValueError(f"Training source policy failed: {details}")


def _parse_model_spec(data: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        model_id=data["model_id"],
        revision=data.get("revision", "main"),
        quantization=data.get("quantization"),
        dtype=data.get("dtype", "auto"),
        max_model_len=data.get("max_model_len", 32768),
        gpu_memory_utilization=data.get("gpu_memory_utilization", 0.95),
        trust_remote_code=data.get("trust_remote_code", True),
        role=data.get("role", ""),
        load_on_demand=data.get("load_on_demand", False),
        capabilities=data.get("capabilities", []),
        vram_estimate_gb=data.get("vram_estimate_gb", 0.0),
        device=data.get("device", "cuda"),
        reasoning_parser=data.get("reasoning_parser"),
        chat_template_kwargs=dict(data.get("chat_template_kwargs") or {}),
    )


def _parse_encoder_spec(data: dict[str, Any]) -> EncoderSpec:
    return EncoderSpec(
        model_id=data["model_id"],
        revision=data.get("revision", "main"),
        dtype=data.get("dtype", "float16"),
        device=data.get("device", "cuda"),
        role=data.get("role", ""),
        vram_estimate_gb=data.get("vram_estimate_gb", 0.0),
        expected_channels=data.get("expected_channels"),
        expected_downsample=data.get("expected_downsample"),
    )


def _parse_dataset_spec(key: str, data: dict[str, Any]) -> DatasetSpec:
    synthetic = data.get("synthetic", False)
    synthetic_status = data.get("synthetic_status")
    if synthetic_status is None:
        synthetic_status = "synthetic" if synthetic else "unknown"
    raw_targets = data.get("training_targets", [])
    if raw_targets is None:
        training_targets: list[str] = []
    elif isinstance(raw_targets, str):
        training_targets = [raw_targets]
    else:
        training_targets = list(raw_targets)
    return DatasetSpec(
        display_name=data.get("display_name", key),
        source_type=data.get("source_type", "huggingface"),
        category=data.get("category", "unknown"),
        license_status=data.get("license_status", "unverified"),
        license_url=data.get("license_url"),
        license_notes=data.get("license_notes"),
        expected_record_count=data.get("expected_record_count", 0),
        enabled=data.get("enabled", True),
        training_eligible=data.get("training_eligible", False),
        synthetic=synthetic,
        synthetic_status=synthetic_status,
        provenance_url=data.get("provenance_url"),
        quality_tier=data.get("quality_tier", "unrated"),
        training_targets=training_targets,
        repo_id=data.get("repo_id"),
        revision=data.get("revision", "main"),
        subset=data.get("subset"),
        repo_url=data.get("repo_url"),
        branch=data.get("branch", "main"),
        fetch_config=data.get("fetch_config", {}),
        note=data.get("note"),
        annotation_only=data.get("annotation_only", False),
        eval_only=data.get("eval_only", False),
        export_sample_cap=data.get("export_sample_cap"),
        resample_weight=int(data.get("resample_weight", 1) or 1),
    )


def _parse_paths(data: dict[str, Any]) -> PathsConfig:
    pc = PathsConfig()
    if "raw" in data:
        pc.raw = data["raw"]
    if "scrubbed" in data:
        pc.scrubbed = data["scrubbed"]
    processed = data.get("processed", {})
    if isinstance(processed, dict):
        pc.processed_root = processed.get("root", pc.processed_root)
        pc.latents_zimage = processed.get("latents_zimage", pc.latents_zimage)
        pc.latents_qwen = processed.get("latents_qwen", pc.latents_qwen)
        pc.control_tokens = processed.get("control_tokens", pc.control_tokens)
        pc.dpo_latents = processed.get("dpo_latents", pc.dpo_latents)
        pc.wireframes = processed.get("wireframes", pc.wireframes)
    for key in (
        "training_pool", "heldout", "manifests", "checkpoints",
        "logs", "registry_reports", "audit_reports", "compliance_briefs",
        "ui_critique", "preference_pairs",
    ):
        if key in data:
            setattr(pc, key, data[key])
    return pc


def _resolve_config_path(p: str | Path) -> Path:
    """Resolve a config path, falling back to data-forge/configs when run from repo root."""
    path = Path(p)
    if path.is_file():
        return path
    for base in (
        Path.cwd(),
        Path.cwd() / "data-forge",
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent.parent.parent,
        Path(__file__).resolve().parent.parent.parent / "data-forge",
        Path(__file__).resolve().parent.parent.parent.parent / "data-forge",
    ):
        candidate = base / p
        if candidate.is_file():
            return candidate
    return path


def load_config(
    pipeline_yaml: str | Path = "configs/pipeline.yaml",
    models_yaml: str | Path = "configs/models.yaml",
    datasets_yaml: str | Path = "configs/datasets.yaml",
) -> PipelineConfig:
    """Load and merge all YAML configs into a single PipelineConfig.

    Environment variable overrides:
      - DATA_ROOT: base path for all data
      - HF_TOKEN: HuggingFace auth (validated at CLI startup, not here)
      - CUDA_VISIBLE_DEVICES: GPU selection
    """
    config = PipelineConfig()

    # --- DATA_ROOT from env ---
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        config.data_root = Path(env_root)

    # --- pipeline.yaml ---
    pipeline_path = _resolve_config_path(pipeline_yaml)
    if pipeline_path.exists():
        with open(pipeline_path, encoding="utf-8") as f:
            pdata = yaml.safe_load(f) or {}

        top = pdata.get("pipeline", {})
        config.version = top.get("version", config.version)
        config.dataset_version_prefix = top.get(
            "dataset_version_prefix", config.dataset_version_prefix
        )
        config.strict_vlm_no_fallback = top.get(
            "strict_vlm_no_fallback", config.strict_vlm_no_fallback
        )
        local_vlm_data = top.get("local_vlm", {})
        if isinstance(local_vlm_data, dict):
            config.local_vlm = LocalVLMConfig(
                model_key=local_vlm_data.get("model_key", config.local_vlm.model_key),
                concurrency=int(local_vlm_data.get("concurrency", config.local_vlm.concurrency)),
                max_image_dimension=int(
                    local_vlm_data.get("max_image_dimension", config.local_vlm.max_image_dimension)
                ),
                host_ram_budget_gb=int(
                    local_vlm_data.get("host_ram_budget_gb", config.local_vlm.host_ram_budget_gb)
                ),
                gpu_memory_budget_gb=int(
                    local_vlm_data.get("gpu_memory_budget_gb", config.local_vlm.gpu_memory_budget_gb)
                ),
                require_cuda=bool(local_vlm_data.get("require_cuda", config.local_vlm.require_cuda)),
            )
        config.validate_vlm_policy()

        # Source policy is intentionally top-level and independently parsed
        # from stages.  Accept the two older/convenient spellings as input so
        # callers can migrate without silently dropping the policy.
        policy_data = (
            top.get("source_policy")
            or top.get("policy")
            or pdata.get("source_policy")
            or pdata.get("policy")
            or pdata.get("training_export_policy")
            or {}
        )
        if isinstance(policy_data, dict):
            # Also accept a nested ``approved_model_training_exports`` block;
            # the canonical file uses a flat block, but both forms describe
            # the same policy and should not silently lose requirements.
            export_data = policy_data.get("approved_model_training_exports")
            if not isinstance(export_data, dict):
                export_data = policy_data
            approved_exports = policy_data.get("approved_model_training_exports", True)
            if isinstance(approved_exports, dict):
                approved_exports = True
            else:
                approved_exports = policy_data.get("approved_training_exports", approved_exports)
            config.source_policy = SourceEligibilityPolicy(
                approved_model_training_exports=approved_exports,
                allow_synthetic=export_data.get(
                    "allow_synthetic", not export_data.get("disallow_synthetic", True)
                ),
                require_verified_license=export_data.get("require_verified_license", True),
                require_immutable_revisions=export_data.get(
                    "require_immutable_revisions",
                    export_data.get("require_immutable_revision", True),
                ),
            )

        if "paths" in pdata:
            config.paths = _parse_paths(pdata["paths"])

        orch = pdata.get("orchestrator", {})
        config.chunk_size = orch.get("chunk_size", config.chunk_size)
        config.max_retries_per_record = orch.get(
            "max_retries_per_record", config.max_retries_per_record
        )
        config.fail_fast = orch.get("fail_fast", config.fail_fast)
        config.checkpoint_enabled = orch.get("checkpoint_enabled", config.checkpoint_enabled)

        for stage_key, stage_data in pdata.get("stages", {}).items():
            if isinstance(stage_data, dict):
                enabled = stage_data.pop("enabled", True)
                config.stages[stage_key] = StageConfig(enabled=enabled, params=stage_data)

        storage_data = pdata.get("storage", {})
        config.storage = StorageConfig(
            safety_margin=storage_data.get("safety_margin", 0.10),
            per_record_estimates=storage_data.get("per_record_estimates", {}),
        )

    # --- models.yaml ---
    models_path = _resolve_config_path(models_yaml)
    if models_path.exists():
        with open(models_path, encoding="utf-8") as f:
            mdata = yaml.safe_load(f) or {}

        for key, spec_data in mdata.get("models", {}).items():
            if isinstance(spec_data, dict) and "model_id" in spec_data:
                config.models[key] = _parse_model_spec(spec_data)

        for key, spec_data in mdata.get("encoders", {}).items():
            if isinstance(spec_data, dict) and "model_id" in spec_data:
                config.encoders[key] = _parse_encoder_spec(spec_data)

        vllm_data = mdata.get("vllm_server", {})
        if vllm_data:
            config.vllm_server = VLLMServerConfig(
                host=vllm_data.get("host", "127.0.0.1"),
                port=vllm_data.get("port", 8000),
                api_key=vllm_data.get("api_key", "data-forge-internal"),
                startup_timeout_seconds=vllm_data.get("startup_timeout_seconds", 600),
                health_check_interval_seconds=vllm_data.get("health_check_interval_seconds", 5),
                graceful_shutdown_timeout_seconds=vllm_data.get(
                    "graceful_shutdown_timeout_seconds", 30
                ),
                max_num_seqs=vllm_data.get("max_num_seqs", 256),
                swap_space_gb=vllm_data.get("swap_space_gb", 32),
                enable_prefix_caching=bool(vllm_data.get("enable_prefix_caching", True)),
                enforce_eager=bool(vllm_data.get("enforce_eager", True)),
                cudagraph_mode=vllm_data.get("cudagraph_mode"),
                encoder_cache_size=int(vllm_data.get("encoder_cache_size", 131072)),
                max_num_batched_tokens=int(vllm_data.get("max_num_batched_tokens", 8192)),
                mm_processor_cache_gb=int(vllm_data.get("mm_processor_cache_gb", 2)),
            )

    # --- datasets.yaml ---
    datasets_path = _resolve_config_path(datasets_yaml)
    if datasets_path.exists():
        with open(datasets_path, encoding="utf-8") as f:
            ddata = yaml.safe_load(f) or {}

        for key, ds_data in ddata.get("datasets", {}).items():
            if isinstance(ds_data, dict):
                config.datasets[key] = _parse_dataset_spec(key, ds_data)

    # --- Resolve paths ---
    config.resolved_paths = config.paths.resolve(config.data_root)

    # --- Resolve prompts/schemas dirs relative to pipeline.yaml location ---
    if pipeline_path.exists():
        config.prompts_dir = pipeline_path.parent / "prompts"
        config.schemas_dir = pipeline_path.parent / "schemas"

    return config

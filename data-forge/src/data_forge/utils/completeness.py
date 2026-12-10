"""Domain-aware completeness predicates for encoded records.

Stage 8 (Encoding) produces a different artifact set depending on a
record's domain: `vq_tokens` (sketch-tier training data) is only computed
for `ui_first` records — see s08_encoding.py's domain gate. A
`general_design` record correctly having two artifacts instead of three is
NOT an incompleteness — it's the intended, resource-efficient behavior.
Any code checking "did this record encode successfully" needs to know
that distinction rather than applying one blanket rule, which would
incorrectly flag every properly-processed general_design record as
broken.

UPDATED (data-pipeline upgrade): `qwen_image_latent` was dropped from
`_REQUIRED_ALWAYS` — Qwen-Image-Edit-2511 ships frozen now, and
s08_encoding.py no longer produces that artifact for any record (see its
Branch 2 removal comment). Leaving it in this set would have made
`is_encoding_complete()` return False for every record in the corpus,
silently starving s09_heldout/s10_audit/s12_model_data_export of any
input at all — exactly the class of drift this module's docstring warns
about, just triggered by a removal instead of an addition this time.

UPDATED AGAIN (sync audit item #1 — maskgit_vq removal): `vq_tokens` has
now been dropped from `_REQUIRED_UI_FIRST_ONLY` for the same reason, and
this one was live, not hypothetical: data-forge's `maskgit_vq` encoder
always raised RuntimeError on load (see engine.py's former loader), so
s08_encoding.py's VQ-token branch failed on literally every ui_first
record, `vq_tokens` was never present, and `is_encoding_complete()` was
False for the entire ui_first domain on every run of this pipeline.
Concretely that meant s09_heldout excluded every ui_first record as
"encoding_incomplete" and s12_model_data_export's
`_export_sketch_tier`/training-pool filters (both gated on
`is_encoding_complete`) produced an empty sketch tier. The branch, its
encoder, and this requirement are removed together; the real Sketch
tokenizer (`boris/vqgan_f16_16384`, via training/data_forge_bridge) never
depended on `vq_tokens` existing in the first place, so this does not
change what the training path actually consumes — only what data-forge's
own bookkeeping (heldout carve, export, audit sampling) now correctly
believes is complete.
"""

from __future__ import annotations

from typing import Any

from data_forge.manifest import ManifestRecord

# Every record, regardless of domain, needs these two.
_REQUIRED_ALWAYS = frozenset({"z_image_latent", "control_map"})
# No domain-specific extras remain — ui_first and general_design records
# require the same artifact set. Kept as an explicit (currently empty)
# constant, rather than removing `required_artifacts_for`'s branch
# entirely, so a future domain-specific artifact has an obvious place to
# be added without re-deriving this function's shape.
_REQUIRED_UI_FIRST_ONLY: frozenset[str] = frozenset()


def required_artifacts_for(domain: str | None, config: Any | None = None) -> frozenset[str]:
    """The complete artifact set a record of this domain should have."""
    reqs = set(_REQUIRED_ALWAYS)
    if config is not None:
        encoders = getattr(config, "encoders", None) or {}
        s08_cfg = config.get_stage("s08_encoding") if hasattr(config, "get_stage") else {}
        if "z_image_vae" not in encoders and encoders:
            reqs.discard("z_image_latent")
        elif hasattr(s08_cfg, "get") and not s08_cfg.get("encode_zimage_latents", True):
            reqs.discard("z_image_latent")
        if "qwen_image_vae" in encoders and (
            not hasattr(s08_cfg, "get") or bool(s08_cfg.get("encode_qwen_latents", True))
        ):
            reqs.add("qwen_image_latent")
    if domain == "ui_first":
        reqs |= _REQUIRED_UI_FIRST_ONLY
    return frozenset(reqs)


def is_encoding_complete(rec: ManifestRecord, config: Any | None = None) -> bool:
    """Whether a record has every artifact its domain requires.

    Used wherever downstream code (heldout carve, audit sampling, the
    model-data export) needs to trust that a record's encoded artifacts
    are actually all present, not just that status == "encoded" (which
    Stage 8 sets as soon as ANY artifact succeeds, per its own "don't
    silently produce a record with zero artifacts" rule — that's a
    weaker guarantee than "produced everything this domain needs").
    """
    if not rec.encoding_paths:
        return False
    required = required_artifacts_for(rec.domain, config=config)
    return required.issubset(rec.encoding_paths.keys())


def missing_artifacts(rec: ManifestRecord, config: Any | None = None) -> frozenset[str]:
    """Which required artifacts (if any) this record is missing."""
    required = required_artifacts_for(rec.domain, config=config)
    if not rec.encoding_paths:
        return required
    return required - rec.encoding_paths.keys()

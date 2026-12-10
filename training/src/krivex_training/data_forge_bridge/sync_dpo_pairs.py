"""Imports data-forge's raw preference pairs (`preference_pairs/{source}/
*.json` + the image_a/image_b files next to each) into this project's
`dpo.preference_store.PreferenceStore` as real `PreferencePair` rows.

Reads the PRE-latent-encoding stage (data-forge's `s01_6_preference_pairs`
output), not `s08_5_dpo_encoding.py`'s `.safetensors` latents. This is
still correct even now that `polish/train_dpo.py` exists as the real DPO
trainer: `train_dpo.py` resolves `chosen_ref`/`rejected_ref` through the
shared `BlobStore` too, i.e. it also consumes images and encodes them
itself at train time, not `s08_5_dpo_encoding.py`'s precomputed latents
— so importing images here (rather than waiting on a latent-consuming
path) is still the right call, just for a different reason than
originally written: not because no trainer exists, but because the real
trainer doesn't consume that artifact either. (`s08_5_dpo_encoding.py`'s
output remains unconsumed anywhere in this project — see
`docs/review/02_polish_tier.md` for the full design-sync review of this.)
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
from pathlib import Path

from krivex_training.dpo.preference_store import PreferencePair, PreferenceStore

log = logging.getLogger("krivex_training.data_forge_bridge.sync_dpo_pairs")

# data-forge's preference_pairs/ subfolder names -> this project's
# preference_store.VALID_SOURCES entries. A 1:1 mapping today, kept
# explicit (not just "use the folder name directly") so a data-forge-side
# rename doesn't silently produce an invalid source value here — it'll
# raise KeyError instead, loud and immediate.
_SOURCE_KEY_MAP = {
    "pickapic_v2": "pickapic_v2",
    "hpdv2": "hpdv2",
    "gamelabel_10k": "gamelabel_10k",
    "designsense_10k": "designsense_10k",
    "designpref": "designpref",
}


def _clean_dpo_prompt(text: object) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    try:
        from data_forge.utils.caption_hygiene import clean_training_caption

        return clean_training_caption(raw, fallback=raw)
    except ImportError:
        import re

        cleaned = re.sub(r"\[REDACTED\]", "", raw, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", cleaned).strip() or raw


def sync(
    data_forge_data_root: str | Path,
    preference_store: PreferenceStore,
    blob_store,
    sources: list[str] | None = None,
) -> dict[str, int]:
    """data-forge's DATA_ROOT (parent of
    `preference_pairs/`, NOT `model_data/` — this reads the raw stage).
    blob_store: an inference.common.BlobStore (or
    blob_store_singleton.get_blob_store()) to copy image_a/image_b into.
    sources: which data-forge subfolders to import; defaults to all four
    mapped keys.

    Returns {source_key: pairs_imported} plus telemetry counts (`skipped_not_deduped`,
    `skipped_missing_images`, `skipped_unsafe_or_unredacted`,
    `skipped_borderline`, `skipped_safety_rejected`).
    """
    pref_root = Path(data_forge_data_root) / "preference_pairs"
    if not pref_root.exists():
        raise FileNotFoundError(
            f"{pref_root} not found — pass data-forge's DATA_ROOT, not model_data_root "
            "(this reads the raw pre-latent-encoding stage)."
        )

    sources = sources or list(_SOURCE_KEY_MAP)
    counts: dict[str, int] = {}
    skipped_not_deduped = 0
    skipped_missing_images = 0
    skipped_unsafe_or_unredacted = 0
    skipped_borderline = 0
    skipped_safety_rejected = 0

    existing_ids: set[str] | None = (
        preference_store.existing_ids()
        if hasattr(preference_store, "existing_ids")
        else None
    )
    use_bulk_add = hasattr(preference_store, "add_many")
    max_workers = min(16, max(4, os.cpu_count() or 4))

    def _prepare_and_store_pair(
        task: tuple[Path, str, str, str, str, Path, Path, str, str],
    ) -> PreferencePair | str:
        meta_path, pair_id, mapped_source, prompt, preferred, image_a_path, image_b_path, raw_pair_id = (
            task[0], task[1], task[2], task[3], task[4], task[5], task[6], task[7],
        )
        from PIL import Image

        try:
            with Image.open(image_a_path) as image_a:
                image_a.load()
                copy_a = image_a.copy()
            with Image.open(image_b_path) as image_b:
                image_b.load()
                copy_b = image_b.copy()
        except OSError as error:
            log.warning(
                "sync_dpo_corrupt_image",
                extra={"path": str(meta_path), "error": str(error)},
            )
            return "missing"

        ref_a = blob_store.save_image(copy_a, prefix=f"{mapped_source}_a")
        ref_b = blob_store.save_image(copy_b, prefix=f"{mapped_source}_b")
        chosen_ref, rejected_ref = (ref_a, ref_b) if preferred == "a" else (ref_b, ref_a)
        try:
            return PreferencePair(
                id=pair_id,
                prompt=prompt,
                chosen_ref=chosen_ref,
                rejected_ref=rejected_ref,
                source=mapped_source,
            )
        except ValueError as e:
            log.warning(
                "sync_dpo_pair_construction_failed",
                extra={"pair_id": raw_pair_id, "error": str(e)},
            )
            return "skip"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for source_dir_name in sources:
            if source_dir_name not in _SOURCE_KEY_MAP:
                raise KeyError(
                    f"Unknown source '{source_dir_name}' — not in _SOURCE_KEY_MAP. "
                    "If data-forge added a new preference-pair source, add it here "
                    "AND to preference_store.VALID_SOURCES deliberately, not silently."
                )
            mapped_source = _SOURCE_KEY_MAP[source_dir_name]
            source_dir = pref_root / source_dir_name
            if not source_dir.exists():
                counts[mapped_source] = 0
                continue

            imported = 0
            source_root = source_dir.resolve()
            pending_tasks: list[tuple[Path, str, str, str, str, Path, Path, str, str]] = []

            def _flush_batch(tasks_buf: list[tuple[Path, str, str, str, str, Path, Path, str, str]]) -> None:
                nonlocal imported, skipped_missing_images
                if not tasks_buf:
                    return
                prepared_pairs: list[PreferencePair] = []
                for outcome in executor.map(_prepare_and_store_pair, tasks_buf):
                    if outcome == "missing":
                        skipped_missing_images += 1
                    elif isinstance(outcome, PreferencePair):
                        prepared_pairs.append(outcome)
                tasks_buf.clear()
                if prepared_pairs:
                    if use_bulk_add:
                        preference_store.add_many(prepared_pairs)
                    else:
                        for pair in prepared_pairs:
                            preference_store.add(pair)
                    imported += len(prepared_pairs)

            for meta_path in sorted(source_dir.glob("*.json")):
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as e:
                    log.warning("sync_dpo_bad_metadata", extra={"path": str(meta_path), "error": str(e)})
                    continue

                if meta.get("dedup_status") != "unique":
                    skipped_not_deduped += 1
                    continue
                if meta.get("safety_rejected") or meta.get("quality_rejected"):
                    skipped_safety_rejected += 1
                    skipped_unsafe_or_unredacted += 1
                    continue
                if meta.get("safety_tier") == "borderline":
                    skipped_borderline += 1
                    skipped_unsafe_or_unredacted += 1
                    continue
                if (
                    meta.get("safety_tier") != "safe"
                    or meta.get("pii_scrubbed") is not True
                    or meta.get("text_pii_scrubbed") is not True
                ):
                    skipped_unsafe_or_unredacted += 1
                    continue

                pair_id = _deterministic_pair_id(mapped_source, meta)
                if existing_ids is not None:
                    if pair_id in existing_ids:
                        continue
                    existing_ids.add(pair_id)
                elif preference_store.exists(pair_id):
                    continue

                image_a_name = meta.get("image_a")
                image_b_name = meta.get("image_b")
                if (
                    not isinstance(image_a_name, str)
                    or not isinstance(image_b_name, str)
                    or not image_a_name
                    or not image_b_name
                    or image_a_name in {".", ".."}
                    or image_b_name in {".", ".."}
                    or Path(image_a_name).is_absolute()
                    or Path(image_b_name).is_absolute()
                    or Path(image_a_name).name != image_a_name
                    or Path(image_b_name).name != image_b_name
                    or "\\" in image_a_name
                    or "\\" in image_b_name
                ):
                    skipped_missing_images += 1
                    log.warning(
                        "sync_dpo_missing_image_field",
                        extra={"path": str(meta_path), "has_image_a": bool(image_a_name), "has_image_b": bool(image_b_name)},
                    )
                    continue
                try:
                    image_a_path = (source_dir / image_a_name).resolve(strict=True)
                    image_b_path = (source_dir / image_b_name).resolve(strict=True)
                except OSError:
                    skipped_missing_images += 1
                    continue
                if (
                    image_a_path.parent != source_root
                    or image_b_path.parent != source_root
                    or not image_a_path.is_file()
                    or not image_b_path.is_file()
                ):
                    skipped_missing_images += 1
                    continue

                preferred = meta.get("preferred")
                if preferred not in {"a", "b"}:
                    log.warning(
                        "sync_dpo_missing_preferred_label",
                        extra={"pair_id": meta.get("pair_id"), "preferred": preferred},
                    )
                    continue

                pending_tasks.append((
                    meta_path,
                    pair_id,
                    mapped_source,
                    _clean_dpo_prompt(meta.get("prompt", "")),
                    preferred,
                    image_a_path,
                    image_b_path,
                    str(meta.get("pair_id") or ""),
                    source_dir_name,
                ))
                if len(pending_tasks) >= 256:
                    _flush_batch(pending_tasks)

            _flush_batch(pending_tasks)
            counts[mapped_source] = imported

    counts["skipped_not_deduped"] = skipped_not_deduped
    counts["skipped_missing_images"] = skipped_missing_images
    counts["skipped_unsafe_or_unredacted"] = skipped_unsafe_or_unredacted
    counts["skipped_borderline"] = skipped_borderline
    counts["skipped_safety_rejected"] = skipped_safety_rejected
    log.info("sync_dpo_pairs_complete", extra=counts)
    return counts


def _deterministic_pair_id(mapped_source: str, meta: dict) -> str:
    """A stable id for the SAME underlying preference pair across repeated
    syncs of the same (or a re-exported, unchanged) data-forge source —
    see preference_store.py's module docstring. Real dataset `pair_id`
    values (when present) are already unique per pair within a source;
    namespacing by `mapped_source` guards against an accidental collision
    across two different sources that happen to reuse pair_id numbering.
    """
    import hashlib
    import uuid

    pair_id = meta.get("pair_id")
    if pair_id:
        key = f"{mapped_source}:{pair_id}"
    else:
        key = f"{mapped_source}:{meta.get('image_a', '')}:{meta.get('image_b', '')}"
    return str(uuid.UUID(hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]))

"""Shared caption hygiene helpers for Data-Forge export and training ingestion."""

from __future__ import annotations

import re

_BLUR_MODIFIER = (
    r"(?:(?:semi-)?transparent|subtle|soft|heavy|light|privacy|gaussian|protective|pixelated)?\s*"
    r"(?:blur(?:red|ring)?(?:\s+(?:effect|overlay|filter|patch|region|area))?|pixelation|mosaic)"
)
_PERSON_SUBJECT = (
    r"(?:(?:a|an|the|his|her|their|this|that|each|some|both|all|visible|lower|upper|entire|smiling|"
    r"person'?s|user'?s|woman'?s|man'?s|model'?s|subject'?s?|subjects'?|individual'?s|people'?s)\s+){0,4}"
    r"(?:faces?|portraits?|heads?|identit(?:y|ies)|features?)"
)

_PRIVACY_BLUR_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Clause-level Stage 3.5 privacy-blur commentary ("with her face partially obscured by a blur",
    # ", though her face is obscured by a semi-transparent blur", "; her lower face is blurred for privacy")
    re.compile(
        rf"(?:,\s*(?:and|though|while|although|whereas|where|with|whose)\s+|;\s*|\bwhere\s+|\bwhose\s+|\bwith\s+)?"
        rf"(?:the\s+)?{_PERSON_SUBJECT}\s+"
        rf"(?:(?:is|are|was|were|appears?|looks?|seems?)\s+)?"
        rf"(?:partially\s+|heavily\s+|intentionally\s+|completely\s+|slightly\s+)?"
        rf"(?:obscured|hidden|covered|concealed|masked)\s+by\s+"
        rf"(?:a\s+|an\s+)?(?:[\w-]+\s+){{0,3}}{_BLUR_MODIFIER}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:,\s*(?:and|though|while|although|whereas|where|with|whose)\s+|;\s*|\bwith\s+)?"
        rf"{_PERSON_SUBJECT}\s+"
        rf"(?:(?:is|are|was|were)\s+)?"
        rf"(?:partially\s+|heavily\s+|intentionally\s+|completely\s+)?"
        rf"(?:blurred(?:\s+out)?|pixelated|obscured)\s+for\s+(?:privacy|anonymity)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?(?:with\s+)?(?:a\s+|an\s+)?(?:[\w-]+\s+){0,2}"
        r"(?:privacy\s+blur|gaussian\s+blur|blurred\s+(?:overlay|effect|patch|area))\s+"
        r"(?:obscuring|covering|masking|hiding|over|applied\s+to)\s+"
        r"(?:the\s+|his\s+|her\s+|their\s+|a\s+)?"
        r"(?:faces?|portraits?|heads?|features?|identit(?:y|ies))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?(?:partially\s+|heavily\s+|intentionally\s+)?obscured\s+by\s+"
        r"(?:a\s+|an\s+)?(?:[\w-]+\s+){0,3}blur(?:ring)?(?:\s+(?:effect|overlay|filter|patch|region|area))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*(?:and|with)\s+|;\s*)?\b(?:with\s+(?:a|an|his|her|their)\s+)?blurred[- ]out\s+"
        r"(?:faces?|portraits?|heads?|identit(?:y|ies))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|;\s*)?\b(?:whose\s+)?(?:faces?|portraits?|heads?|identit(?:y|ies))\s+"
        r"(?:is|are)\s+(?:partially\s+|completely\s+)?blurred(?:\s+out)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|;\s*)?\b(?:face\s+is\s+blurred|blurred\s+(?:out\s+)?for\s+privacy|privacy[- ]blurred(?:\s+face)?)\b",
        re.IGNORECASE,
    ),
)

_REDACTED_QUOTED_RE = re.compile(
    r"(?:\b(?:reading|showing|displaying|labeled|saying|titled)\s+)?"
    r"['\"]\s*\[REDACTED\]\s*['\"]",
    re.IGNORECASE,
)
_REDACTED_BARE_RE = re.compile(r"\[REDACTED\]", re.IGNORECASE)

_REFUSAL_CAPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|as an ai|unable to view|no image provided|cannot determine)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i(?:'m| am)\s+unable to (?:view|analyze|describe|process)|cannot verify the image|cannot read any text in (?:the|this) image|no screenshot or image (?:was )?provided)\b",
        re.IGNORECASE,
    ),
)

_MARKUP_LEAK_RE = re.compile(
    r"(?:<\|im_start\|>|<\|im_end\|>|```\s*json\b|\"ui_elements_mentioned\"\s*:)",
    re.IGNORECASE,
)


def has_redaction_marker(text: str | None) -> bool:
    """Return True when text contains a Stage 5.5 `[REDACTED]` placeholder token."""
    if not text or not isinstance(text, str):
        return False
    return bool(_REDACTED_BARE_RE.search(text))


def is_degenerate_or_refusal_caption(text: str | None) -> tuple[bool, str | None]:
    """Detect boilerplate VLM refusals, empty noise, markup leaks, or n-gram token loops."""
    if not isinstance(text, str):
        return True, "non_string"
    cleaned = text.strip()
    if len(cleaned) < 20:
        return True, "too_short"

    words = cleaned.split()
    if len(words) < 4:
        return True, "too_few_words"
    if not any(any(ch.isalpha() for ch in w) for w in words):
        return True, "no_alphabetic_content"

    if _MARKUP_LEAK_RE.search(cleaned):
        return True, "markup_leakage"
    for pat in _REFUSAL_CAPTION_PATTERNS:
        if pat.search(cleaned):
            return True, "vlm_refusal"

    # Guard against quantized VLM decoding loops (e.g., repeating a 4-word phrase)
    norm_words = [re.sub(r"[^\w]+", "", w.lower()) for w in words]
    norm_words = [w for w in norm_words if w]
    if len(norm_words) >= 18:
        ngram_counts: dict[tuple[str, ...], int] = {}
        for idx in range(len(norm_words) - 3):
            gram = tuple(norm_words[idx : idx + 4])
            cnt = ngram_counts.get(gram, 0) + 1
            if cnt >= 4:
                return True, "repetition_collapse"
            ngram_counts[gram] = cnt
    if len(norm_words) >= 24 and (len(set(norm_words)) / len(norm_words)) < 0.28:
        return True, "low_lexical_entropy"

    return False, None


def has_privacy_blur_commentary(text: str | None) -> bool:
    """Return True when a caption explicitly describes privacy blur redaction artifacts."""
    if not text or not isinstance(text, str):
        return False
    return any(pattern.search(text) for pattern in _PRIVACY_BLUR_PATTERNS)


def clean_training_caption(caption: str | None, *, fallback: str = "") -> str:
    """Strip Stage 3.5 blur commentary and literal Stage 5.5 `[REDACTED]` markers.

    Preserves legitimate typography, layout, color, and UI structure wording
    while preventing diffusion prompts from associating faces with Gaussian blur
    or rendering literal `[REDACTED]` strings onto generated UI elements.
    """
    if not caption or not isinstance(caption, str):
        return fallback

    cleaned = caption
    for pattern in _PRIVACY_BLUR_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    cleaned = _REDACTED_QUOTED_RE.sub("", cleaned)
    cleaned = _REDACTED_BARE_RE.sub("", cleaned)

    # Tidy punctuation artifacts left by clause/token stripping
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*([,.;:!?])", r"\2", cleaned)
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    cleaned = re.sub(r"^[,;:\s-]+", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if not cleaned:
        return fallback
    return cleaned

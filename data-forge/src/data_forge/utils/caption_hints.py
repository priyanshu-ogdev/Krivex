"""Domain-aware caption hint normalization for UI and graphic design recaptioning."""

from __future__ import annotations

import re

# Trajectory and click-grounding corpora whose source_caption carries action commands
# or spatial point instructions rather than descriptive screen captions.
_MOBILE_ACTION_SOURCES = frozenset({"android_control", "os_atlas_mobile"})
_DESKTOP_ACTION_SOURCES = frozenset({
    "omniact",
    "os_atlas_desktop",
    "os_atlas_desktop_windows",
    "showui_desktop",
    "ui_vision",
})
_WEB_GROUNDING_SOURCES = frozenset({
    "mind2web",
    "seeclick",
    "seeclick_web",
    "screenspot",
    "aria_ui",
    "showui_web",
    "wave_ui",
})

_VISUAL_DOMAIN_PRIORS: dict[str, str] = {
    "doclaynet": "Structured editorial document layout (report, table, magazine, or article page)",
    "crello": "Marketing graphic composition, promotional banner, or styled layout",
    "pku_poster": "Graphic poster composition with display typography and focal imagery",
    "figma_slides": "High-resolution presentation slide deck layout",
    "figma2code": "Web application or landing page user interface design",
    "ui2app": "Web application React/Tailwind user interface dashboard or form",
}

_IMPERATIVE_ACTION_RE = re.compile(
    r"^\s*(?:click|tap|press|select|scroll|swipe|hover|drag|type|enter|open|close|go to|navigate to|find|locate)\b"
    r"|\[\s*0?\.\d+\s*,\s*0?\.\d+",
    re.IGNORECASE,
)


def resolve_caption_hint(source_dataset: str | None, source_caption: str | None) -> str | None:
    """Return a clean visual prior instead of trajectory action commands or coordinate strings."""
    ds = (source_dataset or "").strip()
    if ds in _MOBILE_ACTION_SOURCES:
        return "Mobile application user interface screenshot"
    if ds in _DESKTOP_ACTION_SOURCES:
        return "Desktop operating system and software application UI screenshot"
    if ds in _WEB_GROUNDING_SOURCES:
        return "Web or application user interface screenshot"

    raw = (source_caption or "").strip()
    if raw and not _IMPERATIVE_ACTION_RE.search(raw):
        return raw
    return _VISUAL_DOMAIN_PRIORS.get(ds)

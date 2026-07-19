from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from imgui_bundle import hello_imgui, imgui


@dataclass(frozen=True)
class FontCandidate:
    filename: str
    inside_assets: bool = False


@dataclass
class FontSet:
    ui: object | None = None
    manuscript_serif: object | None = None
    manuscript_sans: object | None = None


FONTS = FontSet()

SERIF_TONE_TERMS = {
    "aged parchment",
    "classical",
    "classic",
    "eighteenth",
    "eighteenth-century",
    "elevated prose",
    "gothic",
    "historical",
    "literary",
    "nineteenth",
    "nineteenth-century",
    "period",
    "regency",
    "romantic",
    "victorian",
}

SANS_TONE_TERMS = {
    "contemporary",
    "cyberpunk",
    "interface",
    "minimal",
    "modern",
    "near future",
    "present day",
    "sci-fi",
    "science fiction",
    "screenplay",
    "technical",
}


def _windows_font_dir() -> Path:
    return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def _existing_windows_font(filename: str) -> FontCandidate | None:
    path = _windows_font_dir() / filename
    if path.exists():
        return FontCandidate(str(path), inside_assets=False)
    return None


def _font_params(candidate: FontCandidate) -> hello_imgui.FontLoadingParams:
    return hello_imgui.FontLoadingParams(
        use_full_glyph_range=True,
        inside_assets=candidate.inside_assets,
    )


def _load_first_font(candidates: list[FontCandidate], size: float) -> object | None:
    for candidate in candidates:
        try:
            return hello_imgui.load_font(candidate.filename, size, _font_params(candidate))
        except Exception:
            continue
    return None


def _font_candidates(*windows_filenames: str, asset_fallback: str) -> list[FontCandidate]:
    candidates = [_existing_windows_font(filename) for filename in windows_filenames]
    return [candidate for candidate in candidates if candidate is not None] + [
        FontCandidate(asset_fallback, inside_assets=True)
    ]


def load_napkin_art_fonts() -> None:
    """Load the app font set during HelloImGui startup."""
    FONTS.ui = _load_first_font(
        _font_candidates("segoeui.ttf", asset_fallback="fonts/Roboto/Roboto-Regular.ttf"),
        15.5,
    )
    FONTS.manuscript_serif = _load_first_font(
        _font_candidates("georgia.ttf", "cambria.ttc", "times.ttf", asset_fallback="fonts/Roboto/Roboto-Regular.ttf"),
        17.0,
    )
    FONTS.manuscript_sans = _load_first_font(
        _font_candidates("segoeui.ttf", asset_fallback="fonts/Roboto/Roboto-Regular.ttf"),
        16.5,
    )
    if FONTS.ui is None:
        hello_imgui.imgui_default_settings.load_default_font_with_font_awesome_icons()
    else:
        imgui.get_io().font_default = FONTS.ui
    try:
        from models.config import load_global_config

        imgui.get_io().font_global_scale = load_global_config().ui.text_scale
    except Exception:
        # A malformed preference must not prevent the app window from opening.
        imgui.get_io().font_global_scale = 1.0


def manuscript_uses_serif(project: object) -> bool:
    bible = getattr(project, "bible", None)
    world = getattr(bible, "world_setting", None)
    tone_parts = [
        getattr(project, "name", ""),
        getattr(project, "mode", ""),
        getattr(world, "prose_card", ""),
        getattr(world, "period", ""),
        getattr(world, "register", ""),
        getattr(world, "visual_tone", ""),
        getattr(world, "art_style", ""),
        getattr(world, "palette", ""),
    ]
    tone = " ".join(str(part) for part in tone_parts if part).casefold()
    if any(term in tone for term in SANS_TONE_TERMS) and not any(term in tone for term in SERIF_TONE_TERMS):
        return False
    return True


def manuscript_font(project: object) -> object | None:
    if manuscript_uses_serif(project):
        return FONTS.manuscript_serif or FONTS.ui
    return FONTS.manuscript_sans or FONTS.ui


@contextmanager
def push_font(font: object | None) -> Iterator[None]:
    if font is None:
        yield
        return
    imgui.push_font(font)
    try:
        yield
    finally:
        imgui.pop_font()


def push_manuscript_font(project: object) -> Iterator[None]:
    return push_font(manuscript_font(project))

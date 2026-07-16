from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bible.bible import Bible


@dataclass
class SanityFlag:
    message: str
    question: str
    can_continue: bool = True
    code: str = ""


def _word_count(text: str) -> int:
    return len([word for word in text.split() if word.strip()])


def _vignette_source_words(vignettes: list[Any]) -> int:
    return sum(_word_count(str(getattr(vignette, "source_text", ""))) for vignette in vignettes)


def _narrative_weight(vignette: Any) -> str:
    return str(getattr(vignette, "narrative_weight", "significant") or "").lower()


def _has_world_setting(bible: Bible) -> bool:
    world = bible.world_setting
    return any(
        getattr(world, field_name).strip()
        for field_name in (
            "prose_card",
            "period",
            "geography",
            "register",
            "visual_tone",
            "art_style",
            "palette",
            "notes",
        )
    )


def check_pipeline_output(bible: Bible, vignettes: list[Any], input_text: str = "") -> list[SanityFlag]:
    flags: list[SanityFlag] = []
    word_count = _word_count(input_text) if input_text.strip() else _vignette_source_words(vignettes)

    if not _has_world_setting(bible):
        flags.append(
            SanityFlag(
                code="missing_world_setting",
                message="No world setting card was found.",
                question="Generate anyway, knowing prompts may miss period and style continuity?",
            )
        )

    if not bible.characters:
        flags.append(
            SanityFlag(
                code="no_named_characters",
                message="No named characters were found in the project Bible.",
                question="Continue with generic figures, or review the manuscript/Bible first?",
            )
        )

    if vignettes and all(_narrative_weight(vignette) == "transitional" for vignette in vignettes):
        flags.append(
            SanityFlag(
                code="all_transitional",
                message=f"All {len(vignettes)} vignettes are marked transitional.",
                question="Is this a dialogue-heavy or connective chapter, or should the segmentation be reviewed?",
            )
        )

    if word_count >= 1200:
        minimum_expected = max(2, word_count // 900)
        if len(vignettes) < minimum_expected:
            flags.append(
                SanityFlag(
                    code="few_vignettes",
                    message=f"{len(vignettes)} vignette(s) for about {word_count} words looks unusually sparse.",
                    question="Continue, or review the vignette segmentation first?",
                )
            )

    return flags

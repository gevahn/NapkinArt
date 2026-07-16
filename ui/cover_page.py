from __future__ import annotations

from dataclasses import dataclass

from ui.app_state import NapkinArtProjectView


@dataclass
class CoverPageSummary:
    title: str
    chapter_title: str
    word_count: int
    passage_count: int
    character_count: int
    location_count: int


def cover_page_summary(project: NapkinArtProjectView) -> CoverPageSummary:
    return CoverPageSummary(
        title=project.name,
        chapter_title=project.chapter_title,
        word_count=len(project.input_text.split()),
        passage_count=project.vignette_count,
        character_count=len(project.bible.characters),
        location_count=len(project.bible.locations),
    )

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pipeline.error_context import ErrorContext


ASSISTANT_SYSTEM_PROMPT = """You are Napkin Art's illustration assistant.
You help with prompts, Bible entries, LoRA choices, generation failures, and visual consistency.
Do not rewrite manuscript prose or invent story content.
Offer concrete actions the user can approve; do not act unilaterally."""


@dataclass
class AssistantContext:
    project_name: str
    chapter_title: str
    vignette_index: int
    vignette_count: int
    blurb: str
    image_prompt: str
    source_excerpt: str
    bible_counts: dict[str, int]
    queue_status: str = ""
    error_context: ErrorContext | None = None


def _excerpt(text: str, max_chars: int = 420) -> str:
    text = " ".join(str(text or "").split())
    return text[:max_chars].rstrip()


def build_assistant_context(
    project: Any,
    vignette: Any,
    queue_status: str = "",
    error_context: ErrorContext | None = None,
) -> AssistantContext:
    bible = getattr(project, "bible", None)
    return AssistantContext(
        project_name=str(getattr(project, "name", "")),
        chapter_title=str(getattr(project, "chapter_title", "")),
        vignette_index=int(getattr(vignette, "index", 0) or 0),
        vignette_count=int(getattr(project, "vignette_count", 0) or 0),
        blurb=str(getattr(vignette, "blurb", "") or ""),
        image_prompt=str(getattr(vignette, "image_prompt", "") or ""),
        source_excerpt=_excerpt(getattr(vignette, "source_text", "")),
        bible_counts={
            "characters": len(getattr(bible, "characters", {}) or {}),
            "locations": len(getattr(bible, "locations", {}) or {}),
            "objects": len(getattr(bible, "objects", {}) or {}),
        },
        queue_status=queue_status,
        error_context=error_context,
    )


def assistant_context_text(context: AssistantContext) -> str:
    character_count = context.bible_counts.get("characters", 0)
    location_count = context.bible_counts.get("locations", 0)
    lines = [
        f"Project: {context.project_name}",
        f"Chapter: {context.chapter_title}",
        f"Vignette: {context.vignette_index} of {context.vignette_count}",
        f"Bible: {character_count} characters, {location_count} locations",
    ]
    if context.queue_status:
        lines.append(f"Queue: {context.queue_status}")
    if context.blurb:
        lines.extend(["", "Scene blurb:", context.blurb])
    if context.image_prompt:
        lines.extend(["", "Image prompt:", context.image_prompt])
    if context.source_excerpt:
        lines.extend(["", "Source excerpt:", context.source_excerpt])
    if context.error_context is not None:
        lines.extend(
            [
                "",
                "Recent error:",
                f"{context.error_context.error_type}: {context.error_context.technical_detail}",
            ]
        )
    return "\n".join(lines)


def assistant_prompt(user_question: str, context: AssistantContext) -> str:
    return "\n\n".join(
        [
            assistant_context_text(context),
            f"User question: {user_question.strip()}",
            "Answer with one practical suggestion and mention the specific scene detail you used.",
        ]
    )

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bible.bible import Bible


MAX_BIBLE_CONTEXT_ENTITIES = 12
MAX_BIBLE_CONTEXT_CHARS = 420
MAX_TECHNICAL_DETAIL_CHARS = 1200


@dataclass
class ErrorContext:
    error_type: str
    vignette_id: str | None = None
    chapter: int | None = None
    loras_active: list[dict[str, Any]] = field(default_factory=list)
    resolution: tuple[int, int] | None = None
    steps: int | None = None
    last_action: str = ""
    technical_detail: str = ""
    bible_snapshot: dict[str, Any] = field(default_factory=dict)
    prompt: str = ""
    source_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.error_type,
            "vignette_id": self.vignette_id,
            "chapter": self.chapter,
            "loras_active": self.loras_active,
            "resolution": list(self.resolution) if self.resolution else None,
            "steps": self.steps,
            "last_action": self.last_action,
            "technical_detail": self.technical_detail,
            "bible_snapshot": self.bible_snapshot,
            "prompt": self.prompt,
            "source_text": self.source_text,
        }


def classify_error(technical_detail: str) -> str:
    detail = technical_detail.lower()
    if any(marker in detail for marker in ("flat black image", "invalid pixels", "rejected it before saving")):
        return "invalid_image"
    if any(marker in detail for marker in ("out of memory", "cuda out", "hip out", "memoryerror", "allocation")):
        return "oom"
    if any(marker in detail for marker in ("timed out", "timeout", "context window", "requested tokens")):
        return "llm_timeout"
    if "lora" in detail and any(marker in detail for marker in ("conflict", "mismatch", "incompatible", "missing")):
        return "lora_conflict"
    if any(marker in detail for marker in ("prompt", "empty", "unrelated")):
        return "bad_prompt"
    return "generation_error"


def _truncate(value: str, max_chars: int = MAX_BIBLE_CONTEXT_CHARS) -> str:
    value = " ".join(str(value or "").split())
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return "." * max(0, max_chars)
    return value[: max_chars - 3].rstrip() + "..."


def _entity_keys(available: set[str], requested: list[str]) -> list[str]:
    requested_keys = [entity_id for entity_id in requested if entity_id in available]
    keys = requested_keys or sorted(available)
    return keys[:MAX_BIBLE_CONTEXT_ENTITIES]


def _entity_ids(vignette: Any | None) -> list[str]:
    if vignette is None:
        return []
    raw = getattr(vignette, "entities_present", []) or []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set)):
        return [str(item) for item in raw if item]
    return []


def relevant_bible_snapshot(bible: Bible, entity_ids: list[str] | None = None) -> dict[str, Any]:
    entity_ids = entity_ids or []
    characters = _entity_keys(set(bible.characters), entity_ids)
    locations = _entity_keys(set(bible.locations), entity_ids)
    return {
        "world_setting": _truncate(bible.world_setting.prose_card),
        "characters": {
            key: _truncate(bible.characters[key].blurb or bible.characters[key].display_name)
            for key in characters
        },
        "locations": {
            key: _truncate(bible.locations[key].physical or bible.locations[key].display_name)
            for key in locations
        },
    }


def _lora_to_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "to_dict"):
        try:
            value = item.to_dict()
            return value if isinstance(value, dict) else {"id": str(value)}
        except Exception:
            return {"id": str(item)}
    if isinstance(item, dict):
        return dict(item)
    return {"id": str(item)}


def build_error_context(
    technical_detail: str,
    bible: Bible,
    vignette: Any | None = None,
    error_type: str | None = None,
    last_action: str = "generating preview",
    resolution: tuple[int, int] | None = None,
    steps: int | None = None,
) -> ErrorContext:
    entity_ids = _entity_ids(vignette)
    return ErrorContext(
        error_type=error_type or classify_error(technical_detail),
        vignette_id=str(getattr(vignette, "id", getattr(vignette, "index", "")) or "") or None,
        chapter=getattr(vignette, "chapter", 1) if vignette is not None else None,
        loras_active=[_lora_to_dict(item) for item in (getattr(vignette, "loras_active", []) or [])],
        resolution=resolution,
        steps=steps,
        last_action=last_action,
        technical_detail=_truncate(technical_detail, MAX_TECHNICAL_DETAIL_CHARS),
        bible_snapshot=relevant_bible_snapshot(bible, entity_ids),
        prompt=_truncate(str(getattr(vignette, "image_prompt", "") or ""), MAX_TECHNICAL_DETAIL_CHARS),
        source_text=_truncate(str(getattr(vignette, "source_text", "") or ""), MAX_TECHNICAL_DETAIL_CHARS),
    )


def static_error_explanation(context: ErrorContext) -> tuple[str, str]:
    if context.error_type == "oom":
        return (
            "This preview was too heavy for the current local generation setup.",
            "Try fewer steps, a smaller model, or wait for the ROCm GPU path before rendering larger scenes.",
        )
    if context.error_type == "llm_timeout":
        return (
            "The text model ran out of room or time while preparing this scene.",
            "Try a shorter passage or run Bible analysis before generating the chapter.",
        )
    if context.error_type == "lora_conflict":
        return (
            "A referenced LoRA looks missing or incompatible with this generation.",
            "Open Settings > LoRAs and verify the registered file before regenerating.",
        )
    if context.error_type == "bad_prompt":
        return (
            "The scene prompt may be empty or too far from the selected passage.",
            "Edit the scene blurb with one concrete visual moment, then regenerate.",
        )
    if context.error_type == "invalid_image":
        return (
            "The model returned a blank or invalid image, so Napkin Art kept the previous preview.",
            "Revise the scene prompt or model inputs, then regenerate this vignette.",
        )
    return (
        "Generation failed before Napkin Art could save a preview.",
        "Review the technical detail, adjust the prompt or model setup, then try again.",
    )

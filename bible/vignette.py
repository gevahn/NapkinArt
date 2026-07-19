from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ._json import read_json, write_json


class VignetteStatus(str, Enum):
    PENDING = "pending"
    PREVIEW = "preview"
    RENDERED = "rendered"
    FAILED = "failed"


@dataclass
class VignetteLayers:
    setting: str = ""
    location: str = ""
    character: str = ""
    action: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "VignetteLayers":
        data = data or {}
        return cls(
            setting=str(data.get("setting", data.get("setting_layer", ""))),
            location=str(data.get("location", data.get("location_layer", ""))),
            character=str(data.get("character", data.get("character_layer", ""))),
            action=str(data.get("action", data.get("action_layer", ""))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "setting": self.setting,
            "location": self.location,
            "character": self.character,
            "action": self.action,
        }


@dataclass
class LoraActive:
    id: str
    weight: float
    sha256: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoraActive":
        return cls(
            id=str(data.get("id", "")),
            weight=float(data.get("weight", 0.0)),
            sha256=str(data.get("sha256", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "weight": self.weight, "sha256": self.sha256}


@dataclass
class LoraSuggestion:
    reason: str
    suggested_type: str
    suggested_tags: list[str]
    search_hint: str
    dismissed: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoraSuggestion":
        return cls(
            reason=str(data.get("reason", "")),
            suggested_type=str(data.get("suggested_type", "")),
            suggested_tags=list(data.get("suggested_tags", [])),
            search_hint=str(data.get("search_hint", "")),
            dismissed=bool(data.get("dismissed", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "suggested_type": self.suggested_type,
            "suggested_tags": self.suggested_tags,
            "search_hint": self.search_hint,
            "dismissed": self.dismissed,
        }


@dataclass
class VignetteVersion:
    version: int
    timestamp: str
    blurb: str
    layers: VignetteLayers
    image_prompt: str
    negative_prompt: str
    seed: int
    steps: int
    resolution: tuple[int, int]
    aspect_ratio: str = "square"
    loras_active: list[LoraActive] = field(default_factory=list)
    prompt_manual: bool = False
    is_preview: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VignetteVersion":
        resolution = data.get("resolution", [0, 0])
        width, height = int(resolution[0]), int(resolution[1])
        inferred_aspect_ratio = "portrait" if height > width else "landscape" if width > height else "square"
        return cls(
            version=int(data.get("version", 0)),
            timestamp=str(data.get("timestamp", "")),
            blurb=str(data.get("blurb", "")),
            layers=VignetteLayers.from_dict(data.get("layers")),
            image_prompt=str(data.get("image_prompt", "")),
            negative_prompt=str(data.get("negative_prompt", "")),
            seed=int(data.get("seed", 0)),
            steps=int(data.get("steps", 0)),
            resolution=(width, height),
            aspect_ratio=str(data.get("aspect_ratio", inferred_aspect_ratio)),
            loras_active=[LoraActive.from_dict(item) for item in data.get("loras_active", [])],
            prompt_manual=bool(data.get("prompt_manual", False)),
            is_preview=bool(data.get("is_preview", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "blurb": self.blurb,
            "layers": self.layers.to_dict(),
            "image_prompt": self.image_prompt,
            "negative_prompt": self.negative_prompt,
            "seed": self.seed,
            "steps": self.steps,
            "resolution": list(self.resolution),
            "aspect_ratio": self.aspect_ratio,
            "loras_active": [item.to_dict() for item in self.loras_active],
            "prompt_manual": self.prompt_manual,
            "is_preview": self.is_preview,
        }


@dataclass
class Vignette:
    id: str
    chapter: int
    index: int
    source_text: str = ""
    paragraph_range: tuple[int, int] = (0, 0)
    temporal_note: str | None = None
    narrative_weight: str = "significant"
    entities_present: list[str] = field(default_factory=list)
    blurb: str = ""
    layers: VignetteLayers = field(default_factory=VignetteLayers)
    image_prompt: str = ""
    last_applied_illustration_directions: str = ""
    animation_prompt: str = ""
    negative_prompt: str = ""
    last_generated_prompt: str = ""
    last_generated_negative_prompt: str = ""
    aspect_ratio: str = "square"
    shot_type: str | None = None
    loras_active: list[LoraActive] = field(default_factory=list)
    seed: int | None = None
    current_version: int = 0
    next_version: int = 1
    preview_path: str | None = None
    image_path: str | None = None
    animation_path: str | None = None
    status: VignetteStatus = VignetteStatus.PENDING
    dirty: bool = False
    locked: bool = False
    prompt_manual: bool = False
    lora_suggestions: list[LoraSuggestion] = field(default_factory=list)
    suggestion_dismissed: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Vignette":
        paragraph_range = data.get("paragraph_range", [0, 0])
        status_value = data.get("status", VignetteStatus.PENDING.value)
        image_prompt = str(data.get("image_prompt", ""))
        negative_prompt = str(data.get("negative_prompt", ""))
        has_current_image = bool(data.get("preview_path") or data.get("image_path"))
        is_dirty = bool(data.get("dirty", False))
        return cls(
            id=str(data.get("id", "")),
            chapter=int(data.get("chapter", 0)),
            index=int(data.get("index", 0)),
            source_text=str(data.get("source_text", "")),
            paragraph_range=(int(paragraph_range[0]), int(paragraph_range[1])),
            temporal_note=data.get("temporal_note"),
            narrative_weight=str(data.get("narrative_weight", "significant")),
            entities_present=list(data.get("entities_present", [])),
            blurb=str(data.get("blurb", "")),
            layers=VignetteLayers.from_dict(data.get("layers")),
            image_prompt=image_prompt,
            last_applied_illustration_directions=str(
                data.get("last_applied_illustration_directions", "")
            ),
            animation_prompt=str(data.get("animation_prompt", "")),
            negative_prompt=negative_prompt,
            last_generated_prompt=str(
                data.get("last_generated_prompt", image_prompt if has_current_image and not is_dirty else "")
            ),
            last_generated_negative_prompt=str(
                data.get(
                    "last_generated_negative_prompt",
                    negative_prompt if has_current_image and not is_dirty else "",
                )
            ),
            aspect_ratio=str(data.get("aspect_ratio", "square")),
            shot_type=data.get("shot_type"),
            loras_active=[LoraActive.from_dict(item) for item in data.get("loras_active", [])],
            seed=data.get("seed"),
            current_version=int(data.get("current_version", 0)),
            next_version=int(data.get("next_version", 1)),
            preview_path=data.get("preview_path"),
            image_path=data.get("image_path"),
            animation_path=data.get("animation_path"),
            status=VignetteStatus(status_value),
            dirty=bool(data.get("dirty", False)),
            locked=bool(data.get("locked", False)),
            prompt_manual=bool(data.get("prompt_manual", False)),
            lora_suggestions=[LoraSuggestion.from_dict(item) for item in data.get("lora_suggestions", [])],
            suggestion_dismissed=bool(data.get("suggestion_dismissed", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "chapter": self.chapter,
            "index": self.index,
            "source_text": self.source_text,
            "paragraph_range": list(self.paragraph_range),
            "temporal_note": self.temporal_note,
            "narrative_weight": self.narrative_weight,
            "entities_present": self.entities_present,
            "blurb": self.blurb,
            "layers": self.layers.to_dict(),
            "image_prompt": self.image_prompt,
            "last_applied_illustration_directions": self.last_applied_illustration_directions,
            "animation_prompt": self.animation_prompt,
            "negative_prompt": self.negative_prompt,
            "last_generated_prompt": self.last_generated_prompt,
            "last_generated_negative_prompt": self.last_generated_negative_prompt,
            "aspect_ratio": self.aspect_ratio,
            "shot_type": self.shot_type,
            "loras_active": [item.to_dict() for item in self.loras_active],
            "seed": self.seed,
            "current_version": self.current_version,
            "next_version": self.next_version,
            "preview_path": self.preview_path,
            "image_path": self.image_path,
            "animation_path": self.animation_path,
            "status": self.status.value,
            "dirty": self.dirty,
            "locked": self.locked,
            "prompt_manual": self.prompt_manual,
            "lora_suggestions": [item.to_dict() for item in self.lora_suggestions],
            "suggestion_dismissed": self.suggestion_dismissed,
        }


def vignettes_path(chapter_path: Path) -> Path:
    return Path(chapter_path) / "vignettes.json"


def load_vignettes(chapter_path: Path) -> list[Vignette]:
    data = read_json(vignettes_path(chapter_path), default=[])
    if isinstance(data, dict):
        data = data.get("vignettes", [])
    return [Vignette.from_dict(item) for item in data]


def save_vignettes(vignettes: list[Vignette], chapter_path: Path) -> None:
    write_json(vignettes_path(chapter_path), [item.to_dict() for item in vignettes])


def get_versions_dir(chapter_path: Path, vignette_index: int) -> Path:
    return Path(chapter_path) / "images" / f"v{vignette_index:03d}_versions"


def load_version(chapter_path: Path, vignette_index: int, version_num: int) -> VignetteVersion | None:
    path = get_versions_dir(chapter_path, vignette_index) / f"v{version_num}_prompt.json"
    if not path.exists():
        return None
    return VignetteVersion.from_dict(read_json(path, default={}))


def list_versions(chapter_path: Path, vignette_index: int) -> list[int]:
    versions_dir = get_versions_dir(chapter_path, vignette_index)
    if not versions_dir.exists():
        return []
    versions: set[int] = set()
    for path in versions_dir.glob("v*_prompt.json"):
        match = re.fullmatch(r"v(\d+)_prompt\.json", path.name)
        if match:
            versions.add(int(match.group(1)))
    return sorted(versions)


def mark_clean(vignette: Vignette) -> None:
    vignette.dirty = False


def mark_chapter_dirty(project_folder: Path, chapter_num: int, skip_locked: bool = True) -> None:
    chapter_path = Path(project_folder) / "chapters" / f"ch{chapter_num:02d}"
    vignettes = load_vignettes(chapter_path)
    for vignette in vignettes:
        if skip_locked and vignette.locked:
            continue
        vignette.dirty = True
    save_vignettes(vignettes, chapter_path)


def mark_project_dirty(project_folder: Path, skip_locked: bool = True) -> None:
    chapters_path = Path(project_folder) / "chapters"
    for chapter_path in sorted(chapters_path.glob("ch*")):
        if chapter_path.is_dir() and vignettes_path(chapter_path).exists():
            vignettes = load_vignettes(chapter_path)
            for vignette in vignettes:
                if skip_locked and vignette.locked:
                    continue
                vignette.dirty = True
            save_vignettes(vignettes, chapter_path)

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from ._json import read_json, utc_now, write_json


_UNLABELED_VISUAL_KEYS = {
    "description",
    "detail",
    "feature",
    "item",
    "text",
    "trait",
    "value",
}


def normalize_visual_text(value: object, separator: str = ", ") -> str:
    """Flatten model-emitted scalar/list/object text into prompt-safe plain language."""

    def flatten(item: object, depth: int = 0) -> str:
        if item is None or depth > 6:
            return ""
        if isinstance(item, str):
            cleaned = item.strip().strip("`\ufeff")
            if (
                len(cleaned) <= 8192
                and cleaned[:1] in {"[", "{"}
                and cleaned[-1:] in {"]", "}"}
            ):
                decoded: object | None = None
                try:
                    decoded = json.loads(cleaned)
                except (TypeError, ValueError):
                    try:
                        decoded = ast.literal_eval(cleaned)
                    except (SyntaxError, ValueError):
                        decoded = None
                if isinstance(decoded, (list, tuple, set, dict)):
                    return flatten(decoded, depth + 1)
            return " ".join(cleaned.strip("\"'").split())
        if isinstance(item, dict):
            parts: list[str] = []
            for raw_key, raw_value in item.items():
                child = flatten(raw_value, depth + 1)
                if not child:
                    continue
                key = " ".join(str(raw_key or "").replace("_", " ").split()).strip()
                if not key or key.casefold() in _UNLABELED_VISUAL_KEYS:
                    parts.append(child)
                else:
                    parts.append(f"{key}: {child}")
            return separator.join(dict.fromkeys(parts))
        if isinstance(item, (list, tuple, set)):
            source = sorted(item, key=str) if isinstance(item, set) else item
            parts = [flatten(child, depth + 1) for child in source]
            return separator.join(dict.fromkeys(part for part in parts if part))
        return " ".join(str(item).split())

    return flatten(value)


CHARACTER_BODY_BUILD_OPTIONS: tuple[tuple[str, str], ...] = (
    ("", "Not set"),
    ("slim", "Slim"),
    ("neutral", "Neutral"),
    ("wide", "Wide"),
)


def normalize_character_body_build(value: object) -> str:
    normalized = " ".join(str(value or "").strip().lower().replace("-", " ").split())
    if not normalized or normalized in {"not set", "unspecified", "unknown"}:
        return ""
    if normalized in {"slim", "slender", "lean", "narrow", "lanky"}:
        return "slim"
    if normalized in {"wide", "broad", "stocky", "heavyset", "heavy set"}:
        return "wide"
    if normalized in {"neutral", "average", "medium", "regular", "athletic"}:
        return "neutral"
    return normalized


def normalize_character_body_traits(body_build: object, body_features: object = "") -> tuple[str, str]:
    raw_build = normalize_visual_text(body_build)
    normalized_build = normalize_character_body_build(raw_build)
    normalized_features = normalize_visual_text(body_features)
    allowed_builds = {option for option, _label in CHARACTER_BODY_BUILD_OPTIONS}
    if normalized_build not in allowed_builds:
        normalized_features = ", ".join(part for part in (raw_build, normalized_features) if part)
        normalized_build = ""
    return normalized_build, normalized_features


@dataclass
class WorldSetting:
    prose_card: str = ""
    period: str = ""
    geography: str = ""
    register: str = ""
    visual_tone: str = ""
    art_style: str = ""
    palette: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            setattr(self, field_name, normalize_visual_text(getattr(self, field_name)))

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "WorldSetting":
        if data is not None and not isinstance(data, dict):
            return cls(prose_card=str(data))
        data = data or {}
        if "art_style" not in data:
            data = {**data, "art_style": data.get("style", data.get("style_suffix", ""))}
        return cls(**{field_name: data.get(field_name, "") for field_name in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        return {
            "prose_card": self.prose_card,
            "period": self.period,
            "geography": self.geography,
            "register": self.register,
            "visual_tone": self.visual_tone,
            "art_style": self.art_style,
            "palette": self.palette,
            "notes": self.notes,
        }


@dataclass
class CharacterHistoryEntry:
    chapter: int | str
    change: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterHistoryEntry":
        return cls(chapter=data.get("chapter", ""), change=str(data.get("change", "")))

    def to_dict(self) -> dict[str, Any]:
        return {"chapter": self.chapter, "change": self.change}


@dataclass
class Character:
    id: str
    display_name: str
    blurb: str = ""
    prompt_tokens: str = ""
    approximate_age: str = ""
    race_or_ethnicity: str = ""
    skin_tone: str = ""
    body_build: str = ""
    body_features: str = ""
    hair: str = ""
    eye_color: str = ""
    facial_features: str = ""
    face_lora: str | None = None
    portrait_path: str | None = None
    first_appears: str = ""
    appearance_history: list[CharacterHistoryEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        for field_name in (
            "blurb",
            "prompt_tokens",
            "approximate_age",
            "race_or_ethnicity",
            "skin_tone",
            "hair",
            "eye_color",
            "facial_features",
            "first_appears",
        ):
            setattr(self, field_name, normalize_visual_text(getattr(self, field_name)))
        self.body_build, self.body_features = normalize_character_body_traits(
            self.body_build,
            self.body_features,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Character":
        history_data = data.get("appearance_history", data.get("history", []))
        raw_body_build = data.get("body_build", data.get("build", ""))
        body_features = str(
            data.get(
                "body_features",
                data.get("body_traits", data.get("physical_features", "")),
            )
            or ""
        )
        return cls(
            id=str(data.get("id", "")),
            display_name=str(data.get("display_name", data.get("id", ""))),
            blurb=str(data.get("blurb", "")),
            prompt_tokens=str(data.get("prompt_tokens", "")),
            approximate_age=str(data.get("approximate_age", data.get("age", ""))),
            race_or_ethnicity=str(data.get("race_or_ethnicity", data.get("race", data.get("ethnicity", "")))),
            skin_tone=str(data.get("skin_tone", "")),
            body_build=str(raw_body_build or ""),
            body_features=body_features,
            hair=str(data.get("hair", data.get("hair_description", ""))),
            eye_color=str(data.get("eye_color", data.get("eyes", ""))),
            facial_features=str(data.get("facial_features", data.get("distinguishing_features", ""))),
            face_lora=data.get("face_lora"),
            portrait_path=data.get("portrait_path"),
            first_appears=str(data.get("first_appears", "")),
            appearance_history=[CharacterHistoryEntry.from_dict(item) for item in history_data],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "blurb": self.blurb,
            "prompt_tokens": self.prompt_tokens,
            "approximate_age": self.approximate_age,
            "race_or_ethnicity": self.race_or_ethnicity,
            "skin_tone": self.skin_tone,
            "body_build": normalize_character_body_build(self.body_build),
            "body_features": self.body_features,
            "hair": self.hair,
            "eye_color": self.eye_color,
            "facial_features": self.facial_features,
            "face_lora": self.face_lora,
            "portrait_path": self.portrait_path,
            "first_appears": self.first_appears,
            "history": [item.to_dict() for item in self.appearance_history],
        }

    def body_prompt(self) -> str:
        normalized_build = normalize_character_body_build(self.body_build)
        build_prompt = {
            "slim": "slim build",
            "neutral": "average build",
            "wide": "broad build",
        }.get(normalized_build, f"{normalized_build} build" if normalized_build else "")
        body_features = normalize_visual_text(self.body_features).strip(" ,.;:")
        return ", ".join(part for part in (build_prompt, body_features) if part)

    def appearance_prompt(self, *, include_body: bool = True) -> str:
        details = [
            self.approximate_age,
            self.race_or_ethnicity,
            self.skin_tone,
            self.body_prompt() if include_body else "",
            self.hair,
            f"{self.eye_color} eyes" if self.eye_color and "eye" not in self.eye_color.lower() else self.eye_color,
            self.facial_features,
            self.prompt_tokens,
        ]
        seen: set[str] = set()
        kept: list[str] = []
        for value in details:
            cleaned = normalize_visual_text(value).strip(" ,.;:")
            key = cleaned.casefold()
            if cleaned and key not in seen:
                seen.add(key)
                kept.append(cleaned)
        return ", ".join(kept)


@dataclass
class Location:
    id: str
    display_name: str
    type: str = ""
    physical: str = ""
    prompt_tokens: str = ""

    def __post_init__(self) -> None:
        for field_name in ("display_name", "type", "physical", "prompt_tokens"):
            setattr(self, field_name, normalize_visual_text(getattr(self, field_name)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Location":
        return cls(
            id=str(data.get("id", "")),
            display_name=str(data.get("display_name", data.get("id", ""))),
            type=str(data.get("type", "")),
            physical=str(data.get("physical", "")),
            prompt_tokens=str(data.get("prompt_tokens", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "type": self.type,
            "physical": self.physical,
            "prompt_tokens": self.prompt_tokens,
        }


@dataclass
class StoryObject:
    id: str
    display_name: str
    description: str = ""
    prompt_tokens: str = ""

    def __post_init__(self) -> None:
        for field_name in ("display_name", "description", "prompt_tokens"):
            setattr(self, field_name, normalize_visual_text(getattr(self, field_name)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StoryObject":
        return cls(
            id=str(data.get("id", "")),
            display_name=str(data.get("display_name", data.get("id", ""))),
            description=str(data.get("description", "")),
            prompt_tokens=str(data.get("prompt_tokens", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "prompt_tokens": self.prompt_tokens,
        }


@dataclass
class Bible:
    world_setting: WorldSetting = field(default_factory=WorldSetting)
    characters: dict[str, Character] = field(default_factory=dict)
    locations: dict[str, Location] = field(default_factory=dict)
    objects: dict[str, StoryObject] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Bible":
        data = data or {}
        return cls(
            world_setting=WorldSetting.from_dict(data.get("world_setting")),
            characters={key: Character.from_dict(value) for key, value in data.get("characters", {}).items()},
            locations={key: Location.from_dict(value) for key, value in data.get("locations", {}).items()},
            objects={key: StoryObject.from_dict(value) for key, value in data.get("objects", {}).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_setting": self.world_setting.to_dict(),
            "characters": {key: value.to_dict() for key, value in self.characters.items()},
            "locations": {key: value.to_dict() for key, value in self.locations.items()},
            "objects": {key: value.to_dict() for key, value in self.objects.items()},
        }


@dataclass
class BibleDiff:
    entity_type: str
    entity_id: str
    field: str
    old_value: str | None = None
    new_value: str | None = None
    chapter: int | str | None = None
    note: str = ""
    accepted: bool = False
    created_at: str = field(default_factory=utc_now)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BibleDiff":
        return cls(
            entity_type=str(data.get("entity_type", "")),
            entity_id=str(data.get("entity_id", "")),
            field=str(data.get("field", "")),
            old_value=data.get("old_value"),
            new_value=data.get("new_value"),
            chapter=data.get("chapter"),
            note=str(data.get("note", "")),
            accepted=bool(data.get("accepted", False)),
            created_at=str(data.get("created_at", utc_now())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "field": self.field,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "chapter": self.chapter,
            "note": self.note,
            "accepted": self.accepted,
            "created_at": self.created_at,
        }


def load_bible(folder: Path) -> Bible:
    return Bible.from_dict(read_json(Path(folder) / "bible.json", default={}))


def save_bible(bible: Bible, folder: Path) -> None:
    write_json(Path(folder) / "bible.json", bible.to_dict())


def load_bible_history(folder: Path) -> list[BibleDiff]:
    data = read_json(Path(folder) / "bible_history.json", default=[])
    return [BibleDiff.from_dict(item) for item in data]


def append_bible_history(diff: BibleDiff, folder: Path) -> None:
    path = Path(folder) / "bible_history.json"
    history = read_json(path, default=[])
    history.append(diff.to_dict())
    write_json(path, history)

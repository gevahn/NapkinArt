from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._json import read_json, utc_now, write_json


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

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "WorldSetting":
        if data is not None and not isinstance(data, dict):
            return cls(prose_card=str(data))
        data = data or {}
        if "art_style" not in data:
            data = {**data, "art_style": data.get("style", data.get("style_suffix", ""))}
        return cls(**{field_name: str(data.get(field_name, "")) for field_name in cls.__dataclass_fields__})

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
    hair: str = ""
    eye_color: str = ""
    facial_features: str = ""
    face_lora: str | None = None
    portrait_path: str | None = None
    first_appears: str = ""
    appearance_history: list[CharacterHistoryEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Character":
        history_data = data.get("appearance_history", data.get("history", []))
        return cls(
            id=str(data.get("id", "")),
            display_name=str(data.get("display_name", data.get("id", ""))),
            blurb=str(data.get("blurb", "")),
            prompt_tokens=str(data.get("prompt_tokens", "")),
            approximate_age=str(data.get("approximate_age", data.get("age", ""))),
            race_or_ethnicity=str(data.get("race_or_ethnicity", data.get("race", data.get("ethnicity", "")))),
            skin_tone=str(data.get("skin_tone", "")),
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
            "hair": self.hair,
            "eye_color": self.eye_color,
            "facial_features": self.facial_features,
            "face_lora": self.face_lora,
            "portrait_path": self.portrait_path,
            "first_appears": self.first_appears,
            "history": [item.to_dict() for item in self.appearance_history],
        }

    def appearance_prompt(self) -> str:
        details = [
            self.approximate_age,
            self.race_or_ethnicity,
            self.skin_tone,
            self.hair,
            f"{self.eye_color} eyes" if self.eye_color and "eye" not in self.eye_color.lower() else self.eye_color,
            self.facial_features,
            self.prompt_tokens,
        ]
        seen: set[str] = set()
        kept: list[str] = []
        for value in details:
            cleaned = " ".join(str(value or "").strip(" ,.;:").split())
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

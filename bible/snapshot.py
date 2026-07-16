from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._json import read_json, utc_now, write_json
from .bible import Bible, Character, Location, StoryObject, WorldSetting
from .project import NAPKIN_ART_VERSION


@dataclass
class BibleSnapshot:
    generated_at: str = field(default_factory=utc_now)
    napkin_art_version: str = NAPKIN_ART_VERSION
    world_setting: WorldSetting = field(default_factory=WorldSetting)
    characters: dict[str, Character] = field(default_factory=dict)
    locations: dict[str, Location] = field(default_factory=dict)
    objects: dict[str, StoryObject] = field(default_factory=dict)

    @classmethod
    def from_bible(cls, bible: Bible, napkin_art_version: str = NAPKIN_ART_VERSION) -> "BibleSnapshot":
        return cls(
            napkin_art_version=napkin_art_version,
            world_setting=bible.world_setting,
            characters=bible.characters,
            locations=bible.locations,
            objects=bible.objects,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BibleSnapshot":
        bible = Bible.from_dict(data)
        return cls(
            generated_at=str(data.get("generated_at", utc_now())),
            napkin_art_version=str(data.get("napkin_art_version", NAPKIN_ART_VERSION)),
            world_setting=bible.world_setting,
            characters=bible.characters,
            locations=bible.locations,
            objects=bible.objects,
        )

    def to_dict(self) -> dict[str, Any]:
        bible = Bible(
            world_setting=self.world_setting,
            characters=self.characters,
            locations=self.locations,
            objects=self.objects,
        ).to_dict()
        return {
            "generated_at": self.generated_at,
            "napkin_art_version": self.napkin_art_version,
            **bible,
        }


def snapshot_path(chapter_path: Path) -> Path:
    return Path(chapter_path) / "bible_snapshot.json"


def save_snapshot(bible: Bible, chapter_path: Path) -> BibleSnapshot:
    snapshot = BibleSnapshot.from_bible(bible)
    write_json(snapshot_path(chapter_path), snapshot.to_dict())
    return snapshot


def load_snapshot(chapter_path: Path) -> BibleSnapshot:
    data = read_json(snapshot_path(chapter_path), default=None)
    if data is None:
        raise FileNotFoundError(f"No bible_snapshot.json found in {chapter_path}")
    return BibleSnapshot.from_dict(data)


def snapshot_exists(chapter_path: Path) -> bool:
    return snapshot_path(chapter_path).is_file()

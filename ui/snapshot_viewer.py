from __future__ import annotations

from pathlib import Path

from bible.bible import Character, Location, StoryObject, WorldSetting
from bible.snapshot import BibleSnapshot, load_snapshot


def _line(label: str, value: str) -> str:
    value = " ".join(str(value or "").split())
    return f"{label}: {value}" if value else ""


def _world_lines(world: WorldSetting) -> list[str]:
    lines = [
        world.prose_card.strip(),
        _line("Period", world.period),
        _line("Geography", world.geography),
        _line("Register", world.register),
        _line("Visual tone", world.visual_tone),
        _line("Style", world.art_style),
        _line("Palette", world.palette),
        _line("Notes", world.notes),
    ]
    return [line for line in lines if line]


def _character_line(character: Character) -> str:
    parts = [character.display_name or character.id]
    if character.blurb:
        parts.append(character.blurb)
    appearance = character.appearance_prompt()
    if appearance:
        parts.append(f"Identity lock: {appearance}")
    if character.first_appears:
        parts.append(f"First appears: {character.first_appears}")
    return " - ".join(" ".join(part.split()) for part in parts if part)


def _location_line(location: Location) -> str:
    parts = [location.display_name or location.id]
    if location.type:
        parts.append(location.type)
    if location.physical:
        parts.append(location.physical)
    if location.prompt_tokens:
        parts.append(f"Prompt tokens: {location.prompt_tokens}")
    return " - ".join(" ".join(part.split()) for part in parts if part)


def _object_line(story_object: StoryObject) -> str:
    parts = [story_object.display_name or story_object.id]
    if story_object.description:
        parts.append(story_object.description)
    if story_object.prompt_tokens:
        parts.append(f"Prompt tokens: {story_object.prompt_tokens}")
    return " - ".join(" ".join(part.split()) for part in parts if part)


def snapshot_to_prose(snapshot: BibleSnapshot, chapter_title: str = "Chapter") -> str:
    sections = [
        f"{chapter_title} Bible (snapshot)",
        _line("Generated", snapshot.generated_at),
        _line("Napkin Art version", snapshot.napkin_art_version),
        "",
        "World Setting",
    ]

    world_lines = _world_lines(snapshot.world_setting)
    sections.extend(world_lines or ["No world setting was captured in this snapshot."])

    sections.extend(["", "Characters"])
    if snapshot.characters:
        for character in sorted(snapshot.characters.values(), key=lambda item: item.display_name.lower()):
            sections.append(f"- {_character_line(character)}")
    else:
        sections.append("No characters were captured in this snapshot.")

    sections.extend(["", "Locations"])
    if snapshot.locations:
        for location in sorted(snapshot.locations.values(), key=lambda item: item.display_name.lower()):
            sections.append(f"- {_location_line(location)}")
    else:
        sections.append("No locations were captured in this snapshot.")

    if snapshot.objects:
        sections.extend(["", "Objects"])
        for story_object in sorted(snapshot.objects.values(), key=lambda item: item.display_name.lower()):
            sections.append(f"- {_object_line(story_object)}")

    return "\n".join(sections)


def load_snapshot_prose(chapter_path: Path, chapter_title: str = "Chapter") -> str:
    return snapshot_to_prose(load_snapshot(chapter_path), chapter_title=chapter_title)

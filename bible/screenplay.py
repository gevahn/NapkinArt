from __future__ import annotations

import re
from dataclasses import dataclass, field


SCENE_HEADING_PATTERN = re.compile(
    r"(?im)^\s*((?:INT|EXT|EST|I/E|INT\.?/EXT|EXT\.?/INT)\.?\s+.+?)\s*$"
)


@dataclass(frozen=True)
class ScreenplayScene:
    heading: str
    location: str = ""
    time_of_day: str = ""
    interior: bool = False
    action_lines: list[str] = field(default_factory=list)
    dialogue: list[tuple[str, str]] = field(default_factory=list)
    shot_notes: list[str] = field(default_factory=list)


def is_scene_heading(line: str) -> bool:
    return bool(SCENE_HEADING_PATTERN.match(line.strip()))


def detect_screenplay_scene_entries(input_text: str) -> list[dict[str, object]]:
    matches = [match for match in SCENE_HEADING_PATTERN.finditer(input_text)]
    entries: list[dict[str, object]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(input_text)
        scene_text = input_text[match.end() : end]
        if not re.search(r"\b[\w'-]+\b", scene_text):
            continue
        scene_num = len(entries) + 1
        entries.append(
            {
                "chapter": scene_num,
                "title": " ".join(match.group(1).split()),
                "folder": f"ch{scene_num:02d}",
                "source": "screenplay",
                "_start": start,
                "_end": end,
            }
        )
    return entries


def parse_scene_heading(heading: str) -> tuple[str, str, bool]:
    clean = " ".join(heading.strip().split())
    match = re.match(
        r"(?i)^(?P<prefix>INT|EXT|EST|I/E|INT\.?/EXT|EXT\.?/INT)\.?\s+(?P<body>.+)$",
        clean,
    )
    if not match:
        return clean, "", False
    body = match.group("body")
    location = body
    time_of_day = ""
    if " - " in body:
        location, time_of_day = body.rsplit(" - ", 1)
    prefix = match.group("prefix").upper()
    return location.strip(), time_of_day.strip(), prefix.startswith("INT")


def extract_shot_notes(text: str) -> list[str]:
    return [" ".join(note.split()) for note in re.findall(r"\[([^\]]+)\]", text) if note.strip()]


def _chunks(lines: list[str]) -> list[list[str]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        stripped = line.rstrip()
        if stripped:
            current.append(stripped)
            continue
        if current:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def _is_character_cue(line: str) -> bool:
    stripped = line.strip()
    if not stripped or is_scene_heading(stripped) or len(stripped) > 36:
        return False
    if stripped.startswith("[") or stripped.startswith("("):
        return False
    return stripped.upper() == stripped and bool(re.search(r"[A-Z]", stripped))


def _dialogue_from_chunk(chunk: list[str]) -> str | None:
    if not chunk or not _is_character_cue(chunk[0]):
        return None
    dialogue = " ".join(line.strip() for line in chunk[1:] if line.strip() and not line.lstrip().startswith("("))
    return f"Dialogue: {chunk[0].strip()}: {dialogue}" if dialogue else None


def storyboard_passages_for_scene(scene_text: str) -> list[str]:
    lines = [line.rstrip() for line in scene_text.strip().splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    heading = lines[0].strip() if lines and is_scene_heading(lines[0]) else ""
    body_lines = lines[1:] if heading else lines
    chunks = _chunks(body_lines)

    blocks: list[dict[str, object]] = []
    pending_dialogue: list[str] = []
    for chunk in chunks:
        dialogue = _dialogue_from_chunk(chunk)
        if dialogue:
            if blocks:
                blocks[-1]["dialogue"] = [*blocks[-1].get("dialogue", []), dialogue]
            else:
                pending_dialogue.append(dialogue)
            continue
        text = "\n".join(line.strip() for line in chunk if line.strip())
        if not text:
            continue
        notes = extract_shot_notes(text)
        dialogue_for_block = pending_dialogue
        pending_dialogue = []
        blocks.append({"text": text, "shot_notes": notes, "dialogue": dialogue_for_block})

    if pending_dialogue and blocks:
        blocks[-1]["dialogue"] = [*blocks[-1].get("dialogue", []), *pending_dialogue]

    if not blocks:
        return [heading] if heading else []

    use_shot_blocks = any(block["shot_notes"] for block in blocks)
    selected_blocks = [block for block in blocks if block["shot_notes"]] if use_shot_blocks else blocks
    if not use_shot_blocks:
        merged = "\n\n".join(
            "\n".join([str(block["text"]), *[str(item) for item in block.get("dialogue", [])]])
            for block in selected_blocks
        )
        return ["\n".join(part for part in [heading, merged] if part)]

    passages: list[str] = []
    for block in selected_blocks:
        parts = [heading, str(block["text"]), *[str(item) for item in block.get("dialogue", [])]]
        passages.append("\n".join(part for part in parts if part))
    return passages


def storyboard_prompt(passage: str) -> str:
    lines = [line.strip() for line in passage.splitlines() if line.strip()]
    heading = lines[0] if lines and is_scene_heading(lines[0]) else ""
    body = "\n".join(lines[1:] if heading else lines)
    location, time_of_day, interior = parse_scene_heading(heading)
    shot_notes = extract_shot_notes(body)
    action = re.sub(r"\[[^\]]+\]", " ", body)
    action = re.sub(r"\s+", " ", action).strip()
    action = action[:220].rstrip(" ,.;")
    setting = "interior" if interior else "exterior"

    tokens = []
    if shot_notes:
        tokens.append(", ".join(note.lower() for note in shot_notes[:2]))
    if action:
        tokens.append(action)
    if location:
        tokens.append(location)
    if time_of_day:
        tokens.append(time_of_day.lower())
    tokens.extend(
        [
            f"{setting} cinematic storyboard frame",
            "black-and-white 1960s independent horror film look",
            "high contrast practical lighting",
            "clear staging and readable silhouettes",
        ]
    )
    return ", ".join(token for token in tokens if token)

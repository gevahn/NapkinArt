from __future__ import annotations

import re


def _roman_to_int(value: str) -> int | None:
    roman = value.upper()
    numerals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for char in reversed(roman):
        current = numerals.get(char)
        if current is None:
            return None
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    return total if total > 0 else None


def _chapter_number(value: str) -> int | None:
    value = value.strip()
    if value.isdigit():
        return int(value)
    return _roman_to_int(value)


def _gutenberg_body_bounds(text: str) -> tuple[int, int]:
    start = 0
    end = len(text)
    start_match = re.search(r"(?im)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .+ \*\*\*\s*$", text)
    end_matches = [
        match
        for pattern in (
            r"(?im)^End of the Project Gutenberg EBook\b.*$",
            r"(?im)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .+ \*\*\*\s*$",
        )
        for match in [re.search(pattern, text)]
        if match is not None
    ]
    if start_match:
        start = start_match.end()
    valid_end_matches = [match for match in end_matches if match.start() > start]
    if valid_end_matches:
        end = min(match.start() for match in valid_end_matches)
    return start, end


def detect_chapter_entries(input_text: str) -> list[dict[str, object]]:
    body_start, body_end = _gutenberg_body_bounds(input_text)
    body = input_text[body_start:body_end]
    heading_pattern = re.compile(r"(?im)^\s*chapter\s+([0-9]+|[ivxlcdm]+)\s*$")
    raw_matches = list(heading_pattern.finditer(body))
    candidates: list[dict[str, object]] = []
    for index, match in enumerate(raw_matches):
        chapter_num = _chapter_number(match.group(1))
        if chapter_num is None:
            continue
        start = body_start + match.start()
        content_start = body_start + match.end()
        content_end = body_start + raw_matches[index + 1].start() if index + 1 < len(raw_matches) else body_end
        section = input_text[content_start:content_end]
        if len(re.findall(r"\b[\w'-]+\b", section)) < 4:
            continue
        candidates.append(
            {
                "chapter": chapter_num,
                "title": f"Chapter {chapter_num}",
                "folder": f"ch{chapter_num:02d}",
                "_start": start,
            }
        )

    entries: list[dict[str, object]] = []
    seen: set[int] = set()
    for candidate in candidates:
        chapter_num = int(candidate["chapter"])
        if chapter_num in seen:
            continue
        seen.add(chapter_num)
        entries.append(candidate)

    for index, entry in enumerate(entries):
        entry["_end"] = int(entries[index + 1]["_start"]) if index + 1 < len(entries) else body_end
    return entries

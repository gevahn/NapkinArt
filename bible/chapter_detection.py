from __future__ import annotations

import bisect
import math
import re
from typing import Callable


FALLBACK_CHAPTER_TARGET_WORDS = 8000
FALLBACK_CHAPTER_CONTEXT_FRACTION = 0.70
FALLBACK_BOUNDARY_WINDOW_RATIO = 0.35

TokenOffsets = Callable[[str], list[tuple[int, int]]]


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


def _boundary_candidates(
    body: str,
    body_start: int,
    pattern: str,
    unit_starts: list[int],
) -> list[tuple[int, int]]:
    candidates: list[tuple[int, int]] = []
    for match in re.finditer(pattern, body):
        offset = match.end()
        unit_index = bisect.bisect_left(unit_starts, offset)
        if 0 < unit_index < len(unit_starts):
            candidates.append((unit_index, body_start + offset))
    return candidates


def _nearest_candidate(
    candidates: list[tuple[int, int]],
    target_word_index: int,
    previous_word_index: int,
    window: int,
    minimum_word_index: int,
    maximum_word_index: int,
) -> tuple[int, int] | None:
    eligible = [
        candidate
        for candidate in candidates
        if candidate[0] > previous_word_index
        and minimum_word_index <= candidate[0] <= maximum_word_index
        and abs(candidate[0] - target_word_index) <= window
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda candidate: (abs(candidate[0] - target_word_index), candidate[0]))


def _length_based_chapter_entries(
    input_text: str,
    body_start: int,
    body_end: int,
    *,
    token_offsets: TokenOffsets | None = None,
    target_tokens: int | None = None,
) -> list[dict[str, object]]:
    body = input_text[body_start:body_end]
    word_matches = list(re.finditer(r"\b[\w'-]+\b", body))
    if not word_matches:
        return []

    source = "auto-length"
    unit_starts = [match.start() for match in word_matches]
    target_size = FALLBACK_CHAPTER_TARGET_WORDS
    if token_offsets is not None and target_tokens is not None:
        try:
            offsets = token_offsets(body)
        except Exception:
            offsets = []
        if offsets:
            source = "auto-token"
            unit_starts = [start for start, end in offsets if end > start]
            target_size = max(512, int(target_tokens))

    total_units = len(unit_starts)
    if not total_units:
        return []

    # Balance the resulting chapters, but always use enough of them that no
    # chapter exceeds the tokenizer-derived source budget.
    chapter_count = max(1, math.ceil(total_units / target_size))
    if chapter_count == 1:
        return [
            {
                "chapter": 1,
                "title": "Chapter 1",
                "folder": "ch01",
                "source": source,
                "_start": body_start,
                "_end": body_end,
            }
        ]

    average_words = total_units / chapter_count
    window = max(250, int(average_words * FALLBACK_BOUNDARY_WINDOW_RATIO))
    paragraph_candidates = _boundary_candidates(body, body_start, r"\n[ \t]*\n+", unit_starts)
    sentence_candidates = _boundary_candidates(body, body_start, r"[.!?][\"')\]]*\s+", unit_starts)
    boundaries: list[tuple[int, int]] = [(0, body_start)]
    previous_word_index = 0
    for chapter_index in range(1, chapter_count):
        remaining_chapters = chapter_count - chapter_index
        target_word_index = round(total_units * chapter_index / chapter_count)
        minimum_word_index = max(previous_word_index + 1, total_units - target_size * remaining_chapters)
        maximum_word_index = min(total_units - remaining_chapters, previous_word_index + target_size)
        chosen = _nearest_candidate(
            paragraph_candidates,
            target_word_index,
            previous_word_index,
            window,
            minimum_word_index,
            maximum_word_index,
        ) or _nearest_candidate(
            sentence_candidates,
            target_word_index,
            previous_word_index,
            window,
            minimum_word_index,
            maximum_word_index,
        )
        if chosen is None:
            fallback_index = max(minimum_word_index, min(target_word_index, maximum_word_index))
            chosen = (fallback_index, body_start + unit_starts[fallback_index])
        boundaries.append(chosen)
        previous_word_index = chosen[0]
    boundaries.append((total_units, body_end))

    entries: list[dict[str, object]] = []
    for index, ((_, start), (_, end)) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        entries.append(
            {
                "chapter": index,
                "title": f"Chapter {index}",
                "folder": f"ch{index:02d}",
                "source": source,
                "_start": start,
                "_end": end,
            }
        )
    return entries


def detect_chapter_entries(
    input_text: str,
    *,
    token_offsets: TokenOffsets | None = None,
    target_tokens: int | None = None,
) -> list[dict[str, object]]:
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
    return entries or _length_based_chapter_entries(
        input_text,
        body_start,
        body_end,
        token_offsets=token_offsets,
        target_tokens=target_tokens,
    )

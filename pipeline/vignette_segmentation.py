from __future__ import annotations

from dataclasses import dataclass
import re
from types import SimpleNamespace
from typing import Any

from pipeline.model_lifecycle import runtime_config as load_global_config
from pipeline.llm import LLM, cached_text_llm, extract_json_object


@dataclass(frozen=True)
class TextUnit:
    index: int
    text: str


@dataclass(frozen=True)
class VignetteSegmentationResult:
    passages: list[str]
    source: str = "fallback"
    note: str = ""


SEGMENTATION_SYSTEM = """You are an illustration editor choosing distinct pictures from prose, not dividing text into equal chunks.
A vignette is one sustained, illustratable situation. Keep consecutive prose together while the main subject, central activity, setting, and dramatic state remain materially the same.
Create a boundary only when the next vignette would produce a noticeably different picture at thumbnail size: for example a location or time change, a cast change, a new central activity, a decisive interaction, or a major emotional/danger-state turn.
Mere continuation, another sentence, a small gesture, camera variation, or another step of the same activity is not a new vignette. Any stable visual state remains one vignette until something materially changes, whether someone is sitting or working in one room, traveling through one environment, or continuing one conversation.
Distinctness matters more than reaching a requested count. Combine tiny transitions with their surrounding situation. Do not rewrite the manuscript. Return only JSON using sentence unit numbers."""

MAX_UNIT_WORDS = 70
MAX_LLM_CHUNK_UNITS = 36
MAX_LLM_CHUNK_WORDS = 1100
FULL_CHAPTER_CONTEXT_MIN = 16384
FULL_CHAPTER_OUTPUT_RESERVE = 2048


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def normalize_prose_for_segmentation(text: str) -> str:
    """Collapse ebook hard-wraps so line breaks cannot become vignette boundaries."""
    lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = " ".join(raw_line.strip().split())
        if not line:
            continue
        if re.fullmatch(r"(?i)chapter\s+\d+", line):
            continue
        lines.append(line)
    return " ".join(lines).strip()


def _split_by_word_window(text: str, max_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[index : index + max_words]).strip() for index in range(0, len(words), max_words)]


def _split_long_unit(text: str, max_words: int = MAX_UNIT_WORDS) -> list[str]:
    text = " ".join(text.split())
    pieces = [piece.strip() for piece in re.split(r"(?<=[;:])\s+|(?<=--)\s+|\s+-\s+", text) if piece.strip()]
    if _word_count(text) <= max_words and len(pieces) < 3:
        return [text] if text else []
    if _word_count(text) <= max_words and len(pieces) >= 3:
        return pieces

    if len(pieces) <= 1:
        return _split_by_word_window(text, max_words)

    units: list[str] = []
    current: list[str] = []
    current_words = 0
    for piece in pieces:
        piece_words = _word_count(piece)
        if piece_words > max_words:
            if current:
                units.append(" ".join(current).strip())
                current = []
                current_words = 0
            units.extend(_split_by_word_window(piece, max_words))
            continue
        if current and current_words + piece_words > max_words:
            units.append(" ".join(current).strip())
            current = []
            current_words = 0
        current.append(piece)
        current_words += piece_words
    if current:
        units.append(" ".join(current).strip())
    return units or [text]


def text_units(text: str) -> list[TextUnit]:
    units: list[TextUnit] = []
    normalized = normalize_prose_for_segmentation(text)
    if not normalized:
        return []
    sentence_parts = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", normalized)
        if part.strip()
    ]
    if not sentence_parts:
        sentence_parts = [normalized]
    for sentence in sentence_parts:
        for unit_text in _split_long_unit(sentence):
            if unit_text:
                units.append(TextUnit(index=len(units) + 1, text=unit_text))
    return units


def _clamp_target_count(target_count: int | None, unit_count: int) -> int | None:
    if target_count is None or target_count <= 0 or unit_count <= 0:
        return None
    return max(1, min(int(target_count), unit_count))


def _fallback_segment_by_target(units: list[TextUnit], target_count: int) -> list[str]:
    target_count = _clamp_target_count(target_count, len(units)) or len(units)
    passages: list[str] = []
    cursor = 0
    for group_index in range(target_count):
        remaining_groups = target_count - group_index
        if remaining_groups == 1:
            passages.append(" ".join(unit.text for unit in units[cursor:]).strip())
            break

        remaining_units = units[cursor:]
        remaining_words = sum(max(1, _word_count(unit.text)) for unit in remaining_units)
        target_words = max(1.0, remaining_words / remaining_groups)
        current: list[str] = []
        current_words = 0
        while cursor < len(units):
            units_left_after_take = len(units) - (cursor + 1)
            if current and units_left_after_take < remaining_groups - 1:
                break
            current.append(units[cursor].text)
            current_words += max(1, _word_count(units[cursor].text))
            cursor += 1
            if current_words >= target_words and units_left_after_take >= remaining_groups - 1:
                break
        passages.append(" ".join(current).strip())
    return [passage for passage in passages if passage]


def _unit_groups_by_target(units: list[TextUnit], target_count: int) -> list[list[TextUnit]]:
    target_count = _clamp_target_count(target_count, len(units)) or len(units)
    groups: list[list[TextUnit]] = []
    cursor = 0
    for group_index in range(target_count):
        remaining_groups = target_count - group_index
        if remaining_groups == 1:
            groups.append(units[cursor:])
            break

        remaining_units = units[cursor:]
        remaining_words = sum(max(1, _word_count(unit.text)) for unit in remaining_units)
        target_words = max(1.0, remaining_words / remaining_groups)
        current: list[TextUnit] = []
        current_words = 0
        while cursor < len(units):
            units_left_after_take = len(units) - (cursor + 1)
            if current and units_left_after_take < remaining_groups - 1:
                break
            current.append(units[cursor])
            current_words += max(1, _word_count(units[cursor].text))
            cursor += 1
            if current_words >= target_words and units_left_after_take >= remaining_groups - 1:
                break
        groups.append(current)
    return [group for group in groups if group]


def _coalesce_passages_to_target(passages: list[str], target_count: int | None) -> list[str]:
    clamped_target = _clamp_target_count(target_count, len(passages))
    if clamped_target is None or len(passages) <= clamped_target:
        return passages
    passage_units = [
        TextUnit(index=index, text=passage)
        for index, passage in enumerate(passages, start=1)
        if passage.strip()
    ]
    return _fallback_segment_by_target(passage_units, clamped_target)


def _enforce_target_count(text: str, passages: list[str], target_count: int | None) -> tuple[list[str], bool]:
    units = text_units(text)
    clamped_target = _clamp_target_count(target_count, len(units))
    if clamped_target is None or len(passages) <= clamped_target:
        return passages, False
    return _coalesce_passages_to_target(passages, clamped_target), True


def fallback_segment_passages(
    text: str,
    target_words: int = 95,
    max_words: int = 150,
    target_count: int | None = None,
) -> list[str]:
    units = text_units(text)
    if not units:
        return []
    clamped_target = _clamp_target_count(target_count, len(units))

    passages: list[str] = []
    current: list[str] = []
    current_words = 0
    for unit in units:
        unit_words = _word_count(unit.text)
        should_flush = bool(current) and (
            current_words >= target_words
            or current_words + unit_words > max_words
            or _is_strong_visual_boundary(unit.text)
        )
        if should_flush:
            passages.append(" ".join(current).strip())
            current = []
            current_words = 0
        current.append(unit.text)
        current_words += unit_words
    if current:
        passages.append(" ".join(current).strip())
    if clamped_target is not None and len(passages) > clamped_target:
        return _coalesce_passages_to_target(passages, clamped_target)
    return passages


def _is_strong_visual_boundary(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "after this",
            "soon after",
            "in the meantime",
            "one day",
            "at length",
            "meanwhile",
            "when ",
            "but ",
        )
    )


def _chunks(
    units: list[TextUnit],
    max_units: int = MAX_LLM_CHUNK_UNITS,
    max_words: int = MAX_LLM_CHUNK_WORDS,
) -> list[list[TextUnit]]:
    chunks: list[list[TextUnit]] = []
    current: list[TextUnit] = []
    current_words = 0
    for unit in units:
        unit_words = _word_count(unit.text)
        if current and (len(current) >= max_units or current_words + unit_words > max_words):
            chunks.append(current)
            current = []
            current_words = 0
        current.append(unit)
        current_words += unit_words
    if current:
        chunks.append(current)
    return chunks


def _chunks_for_target(units: list[TextUnit], target_count: int | None) -> tuple[list[list[TextUnit]], bool]:
    chunks = _chunks(units)
    clamped_target = _clamp_target_count(target_count, len(units))
    if clamped_target is None or len(chunks) <= clamped_target:
        return chunks, False
    return _unit_groups_by_target(units, clamped_target), True


def _numbered_units(units: list[TextUnit]) -> str:
    return "\n".join(f"{unit.index}. {unit.text}" for unit in units)


def _range_payload(units: list[TextUnit], target_count: int | None = None) -> str:
    clamped_target = _clamp_target_count(target_count, len(units))
    count_rule = ""
    if clamped_target is not None:
        count_rule = (
            f"- Return at most {clamped_target} vignettes for this chunk. Treat that as a ceiling and planning goal, "
            "not a quota. Return fewer when there are fewer materially distinct pictures.\n"
        )
    return (
        "Split these numbered manuscript units into illustration vignettes.\n"
        "Return JSON exactly like this:\n"
        '{"vignettes":[{"start":1,"end":2,"reason":"one visual beat"}]}\n\n'
        "Rules:\n"
        "- Use contiguous ranges only.\n"
        "- Cover every unit exactly once, in order.\n"
        f"{count_rule}"
        "- First identify sustained visual situations, then place boundaries only between them. Do not start from word counts.\n"
        "- Before keeping a boundary, compare the pictures on both sides. If they have the same subject, central activity, "
        "setting, and dramatic state, remove the boundary.\n"
        "- Continuing pursuit, travel, conversation, work, or observation in the same place is normally one vignette, "
        "even across several sentences or paragraphs.\n"
        "- Lengths may vary dramatically; a coherent visual situation may be much shorter or longer than 100 words.\n"
        "- A one-sentence paragraph should usually join a neighbor unless it is visually decisive.\n"
        "- A long paragraph may become multiple vignettes.\n\n"
        f"Units:\n{_numbered_units(units)}"
    )


def _full_chapter_boundary_payload(units: list[TextUnit], target_count: int) -> str:
    target_count = _clamp_target_count(target_count, len(units)) or len(units)
    return (
        f"Choose up to {target_count} materially distinct illustration vignettes across this complete chapter. "
        "This is a maximum and planning goal, not a quota; fewer is the correct answer when the chapter contains fewer distinct pictures.\n"
        'Return only compact JSON in this form: {"vignettes":['
        '{"end":12,"beat":"brief visible beat"},{"end":37,"beat":"next visible beat"}]}\n\n'
        "Each end is the inclusive final unit of a vignette; the next vignette begins at the following unit. "
        "Each beat is a specific 3-10 word visual summary that proves the boundary follows the manuscript.\n"
        "Rules:\n"
        f"- Return between 1 and {target_count} entries with strictly increasing end values.\n"
        f"- The final end value must be {units[-1].index}.\n"
        "- Read the whole chapter and identify sustained visual situations before choosing any endpoints.\n"
        "- Keep each coherent activity, interaction, location, and dramatic state together.\n"
        "- A boundary is valid only if the illustrations immediately before and after it would be materially different at thumbnail size.\n"
        "- Same subject + same central activity + same setting + same dramatic state means one vignette. This includes stable "
        "situations such as someone sitting or working in the same office, continuing through the same environment, or remaining in "
        "the same conversation. Split only when an arrival, departure, discovery, interruption, location/time change, or dramatic turn "
        "would materially change the visible picture.\n"
        "- Do not split setup from its action: keep setting description and spatial context with the people acting there.\n"
        "- Do not create a new vignette for a new sentence, paragraph, gesture, camera angle, or incremental step in continuous action.\n"
        "- Vignette lengths may vary dramatically. Do not balance them mechanically by word count.\n"
        "- Do not use evenly spaced endpoints or an arithmetic progression. Every endpoint must coincide with an actual transition in the manuscript.\n"
        "- A long monologue may remain one vignette; a short but decisive setting or action may stand alone.\n"
        "- Final self-check: compare every adjacent pair of beat summaries. If they could produce near-identical image prompts, merge them, "
        "even if this leaves fewer entries than the maximum.\n"
        "- Do not rewrite or quote manuscript text in the response.\n\n"
        f"Units:\n{_numbered_units(units)}"
    )


def _estimated_full_chapter_tokens(units: list[TextUnit]) -> int:
    # Conservative for English prose under the Qwen tokenizer, including unit
    # numbers, instructions, and chat-template overhead.
    words = sum(_word_count(unit.text) for unit in units)
    return int(words * 1.55) + len(units) * 4 + 500


def _llm_context_size(llm: LLM) -> int:
    config = getattr(llm, "config", SimpleNamespace(n_ctx=4096))
    try:
        return int(getattr(config, "n_ctx", 4096))
    except (TypeError, ValueError):
        return 4096


def _can_segment_full_chapter(llm: LLM, units: list[TextUnit], target_count: int | None) -> bool:
    if target_count is None or target_count <= 0:
        return False
    context_size = _llm_context_size(llm)
    return context_size >= FULL_CHAPTER_CONTEXT_MIN and _estimated_full_chapter_tokens(units) <= (
        context_size - FULL_CHAPTER_OUTPUT_RESERVE
    )


def _chunk_target_counts(chunks: list[list[TextUnit]], target_count: int | None) -> list[int | None]:
    if target_count is None or target_count <= 0 or not chunks:
        return [None for _ in chunks]
    if len(chunks) == 1:
        return [_clamp_target_count(target_count, len(chunks[0]))]

    minimum_total = len(chunks)
    target_total = max(minimum_total, int(target_count))
    weights = [sum(max(1, _word_count(unit.text)) for unit in chunk) for chunk in chunks]
    total_weight = sum(weights) or len(chunks)
    raw_counts = [target_total * weight / total_weight for weight in weights]
    counts = [max(1, int(raw_count)) for raw_count in raw_counts]
    remainder = target_total - sum(counts)
    fractions = sorted(
        range(len(chunks)),
        key=lambda index: raw_counts[index] - int(raw_counts[index]),
        reverse=True,
    )
    while remainder > 0:
        for index in fractions:
            counts[index] += 1
            remainder -= 1
            if remainder == 0:
                break
    while remainder < 0:
        for index in reversed(fractions):
            if counts[index] <= 1:
                continue
            counts[index] -= 1
            remainder += 1
            if remainder == 0:
                break
        else:
            break
    return [_clamp_target_count(count, len(chunk)) for count, chunk in zip(counts, chunks)]


def _segmentation_max_tokens(target_count: int | None) -> int:
    if target_count is None or target_count <= 0:
        return 768
    return max(768, min(4096, 128 + int(target_count) * 96))


def _ranges_from_payload(payload: dict[str, Any], first_index: int, last_index: int) -> list[tuple[int, int]]:
    raw_vignettes = payload.get("vignettes")
    if not isinstance(raw_vignettes, list) or not raw_vignettes:
        raise ValueError("LLM segmentation did not return vignettes")

    ranges: list[tuple[int, int]] = []
    expected = first_index
    for item in raw_vignettes:
        if not isinstance(item, dict):
            raise ValueError("LLM segmentation returned a malformed vignette entry")
        start = int(item.get("start", 0))
        end = int(item.get("end", 0))
        if start != expected or end < start or end > last_index:
            raise ValueError("LLM segmentation returned non-contiguous ranges")
        ranges.append((start, end))
        expected = end + 1
    if expected != last_index + 1:
        raise ValueError("LLM segmentation did not cover every unit")
    return ranges


def _ranges_from_endpoints(payload: dict[str, Any], last_index: int, target_count: int) -> list[tuple[int, int]]:
    raw_ends = payload.get("ends")
    if not isinstance(raw_ends, list):
        raw_vignettes = payload.get("vignettes")
        if isinstance(raw_vignettes, list):
            raw_ends = [item.get("end") if isinstance(item, dict) else None for item in raw_vignettes]
    if not isinstance(raw_ends, list):
        raise ValueError("LLM full-chapter segmentation did not return endpoint indices")
    maximum_count = _clamp_target_count(target_count, last_index) or last_index
    if not raw_ends or len(raw_ends) > maximum_count:
        raise ValueError(
            f"LLM full-chapter segmentation returned {len(raw_ends)} endpoints; expected between 1 and {maximum_count}"
        )
    try:
        ends = [int(value) for value in raw_ends]
    except (TypeError, ValueError) as exc:
        raise ValueError("LLM full-chapter segmentation returned a non-integer endpoint") from exc
    if not ends or ends[-1] != last_index:
        raise ValueError(f"LLM full-chapter segmentation must end at unit {last_index}")
    if any(end < 1 or end > last_index for end in ends) or any(
        current >= following for current, following in zip(ends, ends[1:])
    ):
        raise ValueError("LLM full-chapter segmentation endpoints were not strictly increasing")
    segment_lengths = [ends[0], *(following - current for current, following in zip(ends, ends[1:]))]
    earlier_lengths = sorted(segment_lengths[:-1])
    median_earlier = earlier_lengths[len(earlier_lengths) // 2] if earlier_lengths else segment_lengths[-1]
    final_length = segment_lengths[-1]
    if (
        len(ends) >= 4
        and ends[-2] < int(last_index * 0.70)
        and final_length > max(int(last_index * 0.30), median_earlier * 5)
    ):
        raise ValueError(
            "LLM exhausted its vignette budget early and left a catch-all final segment "
            f"covering {final_length} of {last_index} units"
        )
    ranges: list[tuple[int, int]] = []
    start = 1
    for end in ends:
        ranges.append((start, end))
        start = end + 1
    return ranges


def _passages_from_ranges(units_by_index: dict[int, TextUnit], ranges: list[tuple[int, int]]) -> list[str]:
    passages: list[str] = []
    for start, end in ranges:
        passage = " ".join(units_by_index[index].text for index in range(start, end + 1)).strip()
        if passage:
            passages.append(passage)
    return passages


def segment_passages_with_llm(
    text: str,
    llm: LLM | None = None,
    target_count: int | None = None,
) -> VignetteSegmentationResult:
    units = text_units(text)
    if not units:
        return VignetteSegmentationResult([], source="fallback", note="no text units")

    if llm is None:
        llm = cached_text_llm(load_global_config().llm)

    units_by_index = {unit.index: unit for unit in units}
    full_chapter_error = ""
    if _can_segment_full_chapter(llm, units, target_count):
        assert target_count is not None
        base_prompt = _full_chapter_boundary_payload(units, target_count)
        full_errors: list[str] = []
        for attempt in range(2):
            correction = ""
            if attempt:
                correction = (
                    "\n\nCORRECTION REQUIRED:\n"
                    f"The previous boundary plan was rejected because: {full_errors[-1]}.\n"
                    "Re-read the entire chapter before answering. Reserve meaningful boundaries throughout the final "
                    "third of the manuscript; do not spend the vignette budget early or leave a catch-all ending."
                )
            try:
                output = llm.complete(
                    prompt=base_prompt + correction,
                    system_prompt=SEGMENTATION_SYSTEM,
                    max_tokens=max(512, min(2048, int(target_count) * 12 + 128)),
                    temperature=0.0,
                )
                ranges = _ranges_from_endpoints(extract_json_object(output), units[-1].index, target_count)
                return VignetteSegmentationResult(
                    _passages_from_ranges(units_by_index, ranges),
                    source="llm",
                    note=(
                        "single full-chapter context pass"
                        if attempt == 0
                        else "single full-chapter context pass corrected after catch-all rejection"
                    ),
                )
            except Exception as exc:
                full_errors.append(str(exc))
        full_chapter_error = "full-chapter pass failed: " + "; ".join(full_errors)

    all_passages: list[str] = []
    info_notes: list[str] = []
    error_notes: list[str] = [full_chapter_error] if full_chapter_error else []
    llm_used = False
    chunks, pregrouped = _chunks_for_target(units, target_count)
    if pregrouped:
        info_notes.append(f"pre-grouped large chapter into {len(chunks)} target regions")
    chunk_targets = _chunk_target_counts(chunks, target_count)
    for chunk, chunk_target in zip(chunks, chunk_targets):
        first_index = chunk[0].index
        last_index = chunk[-1].index
        if pregrouped and chunk_target == 1:
            all_passages.append(" ".join(unit.text for unit in chunk).strip())
            continue
        try:
            llm_used = True
            output = llm.complete(
                prompt=_range_payload(chunk, target_count=chunk_target),
                system_prompt=SEGMENTATION_SYSTEM,
                max_tokens=_segmentation_max_tokens(chunk_target),
                temperature=0.0,
            )
            payload = extract_json_object(output)
            ranges = _ranges_from_payload(payload, first_index, last_index)
            all_passages.extend(_passages_from_ranges(units_by_index, ranges))
        except Exception as exc:
            error_notes.append(str(exc))
            all_passages.extend(
                fallback_segment_passages(" ".join(unit.text for unit in chunk), target_count=chunk_target)
            )
    adjusted_passages, adjusted = _enforce_target_count(text, all_passages, target_count)
    if adjusted:
        info_notes.append(f"adjusted to {len(adjusted_passages)} requested vignettes")
    source = "mixed" if error_notes else "llm" if llm_used else "targeted"
    notes = error_notes + info_notes
    return VignetteSegmentationResult(adjusted_passages, source=source, note="; ".join(notes[:2]))


def segment_passages(
    text: str,
    use_llm: bool = True,
    target_count: int | None = None,
) -> VignetteSegmentationResult:
    if not use_llm:
        return VignetteSegmentationResult(fallback_segment_passages(text, target_count=target_count), source="fallback")
    try:
        return segment_passages_with_llm(text, target_count=target_count)
    except Exception as exc:
        return VignetteSegmentationResult(
            fallback_segment_passages(text, target_count=target_count),
            source="fallback",
            note=str(exc),
        )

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
When the request supplies an acceptable scene-count range, treat that range as an editorial density requirement. Choose the strongest source-grounded boundaries within it rather than ignoring the requested density or inventing events. Combine tiny transitions when another stronger boundary is available. Do not rewrite the manuscript. Return only JSON using sentence unit numbers."""

MAX_UNIT_WORDS = 70
MAX_LLM_CHUNK_UNITS = 160
MAX_LLM_CHUNK_WORDS = 2800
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


def _target_count_bounds(target_count: int | None, unit_count: int) -> tuple[int, int] | None:
    preferred = _clamp_target_count(target_count, unit_count)
    if preferred is None:
        return None
    margin = 0 if preferred <= 2 else max(1, round(preferred * 0.20))
    lower = max(1, preferred - margin)
    upper = max(lower, min(unit_count, preferred + margin))
    return lower, upper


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
    bounds = _target_count_bounds(target_count, len(units))
    if bounds is None or bounds[0] <= len(passages) <= bounds[1]:
        return passages, False
    if len(passages) > bounds[1]:
        return _coalesce_passages_to_target(passages, bounds[1]), True
    # This is a last-resort guard after the LLM correction pass. Prefer the
    # requested density over retaining a handful of extremely long catch-all
    # passages when the model repeatedly ignores the lower bound.
    preferred = _clamp_target_count(target_count, len(units)) or bounds[0]
    return _fallback_segment_by_target(units, preferred), True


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
    if clamped_target is not None:
        lower, upper = _target_count_bounds(clamped_target, len(units)) or (clamped_target, clamped_target)
        if len(passages) < lower:
            return _fallback_segment_by_target(units, clamped_target)
        if len(passages) > upper:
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


def _numbered_units(units: list[TextUnit]) -> str:
    return "\n".join(f"{unit.index}. {unit.text}" for unit in units)


def _clean_illustration_directions(value: object, max_words: int = 80) -> str:
    cleaned = " ".join(str(value or "").strip().strip("\"'`").split())
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(" ,;:")
    return cleaned


def _direction_block(illustration_directions: str) -> str:
    directions = _clean_illustration_directions(illustration_directions)
    if not directions:
        return ""
    return (
        "Optional project illustration direction:\n"
        f"{directions}\n"
        "Use this free-form direction only to decide which source-grounded visual moments deserve relative emphasis "
        "and vignette boundaries. It may change which real transitions are prioritized, but it cannot invent, omit, "
        "reorder, or rewrite manuscript events, and it is not a reason to split one continuous visual situation.\n\n"
    )


def _range_payload(
    units: list[TextUnit],
    target_count: int | None = None,
    illustration_directions: str = "",
) -> str:
    clamped_target = _clamp_target_count(target_count, len(units))
    count_rule = ""
    if clamped_target is not None:
        lower, upper = _target_count_bounds(clamped_target, len(units)) or (clamped_target, clamped_target)
        count_rule = (
            f"- Aim for about {clamped_target} vignettes in this chunk; {lower}-{upper} is the normal acceptable "
            f"range and you must return at least {lower} when this chunk contains enough numbered units. Treat the "
            "count as the requested illustration density: within a sustained situation, prefer the strongest real "
            "changes in action, staging, character focus, or dramatic state. Never invent an event merely to hit the number.\n"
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
        f"{_direction_block(illustration_directions)}"
        f"Units:\n{_numbered_units(units)}"
    )


def _full_chapter_boundary_payload(
    units: list[TextUnit],
    target_count: int,
    illustration_directions: str = "",
) -> str:
    target_count = _clamp_target_count(target_count, len(units)) or len(units)
    lower, upper = _target_count_bounds(target_count, len(units)) or (target_count, target_count)
    return (
        f"Choose approximately {target_count} materially distinct illustration vignettes across this complete "
        f"chapter. Aim for the preferred count; {lower}-{upper} is the required acceptable range. Treat this as the "
        "requested illustration density and choose the strongest source-grounded visual changes within that range.\n"
        'Return only compact JSON in this form: {"vignettes":['
        '{"end":12,"beat":"brief visible beat"},{"end":37,"beat":"next visible beat"}]}\n\n'
        "Each end is the inclusive final unit of a vignette; the next vignette begins at the following unit. "
        "Each beat is a specific 3-10 word visual summary that proves the boundary follows the manuscript.\n"
        "Rules:\n"
        f"- Return {lower}-{upper} entries, aiming closest to {target_count}, with strictly increasing end values.\n"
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
        "- Final self-check: compare every adjacent pair of beat summaries. If two are near-identical, move or replace that boundary with a "
        f"stronger source-grounded transition elsewhere; do not fall below {lower} entries.\n"
        "- Do not rewrite or quote manuscript text in the response.\n\n"
        f"{_direction_block(illustration_directions)}"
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


def _segmentation_chunk_word_budget(llm: LLM) -> int:
    context_size = _llm_context_size(llm)
    # Leave room for the chat template, segmentation rules, and JSON output.
    estimated = int(max(0, context_size - 1800) / 1.55)
    return max(900, min(MAX_LLM_CHUNK_WORDS, estimated))


def _map_chunk_target_counts(chunks: list[list[TextUnit]], target_count: int | None) -> list[int | None]:
    if target_count is None or target_count <= 0 or len(chunks) <= 1:
        return _chunk_target_counts(chunks, target_count)
    # Each map region needs room to identify a real internal transition. The
    # reducer will decide which adjacent candidates survive chapter-wide.
    candidate_total = max(int(target_count) + len(chunks) - 1, len(chunks) * 2)
    return _chunk_target_counts(chunks, candidate_total)


def _candidate_excerpt(passage: str, head_words: int = 18, tail_words: int = 12) -> str:
    words = passage.split()
    if len(words) <= head_words + tail_words:
        return " ".join(words)
    return f"{' '.join(words[:head_words])} ... {' '.join(words[-tail_words:])}"


def _reduce_candidate_passages(
    passages: list[str],
    llm: LLM,
    target_count: int,
    illustration_directions: str = "",
) -> list[str]:
    preferred = _clamp_target_count(target_count, len(passages)) or len(passages)
    lower, upper = _target_count_bounds(preferred, len(passages)) or (preferred, preferred)
    descriptions = "\n".join(
        f"{index}. {_candidate_excerpt(passage)}"
        for index, passage in enumerate(passages, start=1)
    )
    prompt = (
        f"Reduce these {len(passages)} ordered candidate illustration beats to approximately {preferred} final "
        f"vignettes by merging adjacent candidates. Aim closest to {preferred}; {lower}-{upper} is the required "
        "acceptable range. Each candidate is contiguous source prose chosen during a prior "
        "LLM map pass. Preserve order and coverage; never split, omit, or reorder candidates. Keep a boundary only "
        "when the pictures on its two sides materially differ in subject, central activity, setting, or dramatic state.\n"
        'Return only compact JSON in this form: {"ends":[3,7,12]}\n'
        f"The final end must be {len(passages)}. Return {lower}-{upper} strictly increasing endpoint numbers. If a "
        "candidate boundary is weak, merge there and retain a stronger boundary elsewhere without falling below the range.\n\n"
        f"{_direction_block(illustration_directions)}"
        f"Candidate beats:\n{descriptions}"
    )
    output = llm.complete(
        prompt=prompt,
        system_prompt=SEGMENTATION_SYSTEM,
        max_tokens=max(256, min(1024, preferred * 12 + 128)),
        temperature=0.0,
    )
    ranges = _ranges_from_endpoints(extract_json_object(output), len(passages), preferred)
    return [" ".join(passages[start - 1 : end]).strip() for start, end in ranges]


def _ranges_from_payload(
    payload: dict[str, Any],
    first_index: int,
    last_index: int,
    target_count: int | None = None,
) -> list[tuple[int, int]]:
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
    bounds = _target_count_bounds(target_count, last_index - first_index + 1)
    if bounds is not None and not bounds[0] <= len(ranges) <= bounds[1]:
        raise ValueError(
            f"LLM segmentation returned {len(ranges)} ranges; expected between {bounds[0]} and {bounds[1]}"
        )
    return ranges


def _ranges_from_endpoints(payload: dict[str, Any], last_index: int, target_count: int) -> list[tuple[int, int]]:
    raw_ends = payload.get("ends")
    if not isinstance(raw_ends, list):
        raw_vignettes = payload.get("vignettes")
        if isinstance(raw_vignettes, list):
            raw_ends = [item.get("end") if isinstance(item, dict) else None for item in raw_vignettes]
    if not isinstance(raw_ends, list):
        raise ValueError("LLM full-chapter segmentation did not return endpoint indices")
    preferred_count = _clamp_target_count(target_count, last_index) or last_index
    minimum_count, maximum_count = _target_count_bounds(preferred_count, last_index) or (
        preferred_count,
        preferred_count,
    )
    if not minimum_count <= len(raw_ends) <= maximum_count:
        raise ValueError(
            f"LLM full-chapter segmentation returned {len(raw_ends)} endpoints; expected between "
            f"{minimum_count} and {maximum_count}"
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
    illustration_directions: str = "",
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
        base_prompt = _full_chapter_boundary_payload(
            units,
            target_count,
            illustration_directions=illustration_directions,
        )
        full_errors: list[str] = []
        for attempt in range(2):
            correction = ""
            if attempt:
                target_bounds = _target_count_bounds(target_count, len(units)) or (target_count, target_count)
                correction = (
                    "\n\nCORRECTION REQUIRED:\n"
                    f"The previous boundary plan was rejected because: {full_errors[-1]}.\n"
                    f"Return between {target_bounds[0]} and {target_bounds[1]} boundaries, distributed across the "
                    "complete manuscript. Re-read the entire chapter before answering. Reserve meaningful boundaries "
                    "throughout the final third; do not ignore the requested density, spend the vignette budget early, "
                    "or leave a catch-all ending."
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
    chunks = _chunks(
        units,
        max_units=MAX_LLM_CHUNK_UNITS,
        max_words=_segmentation_chunk_word_budget(llm),
    )
    chunk_targets = _map_chunk_target_counts(chunks, target_count)
    if len(chunks) > 1:
        info_notes.append(f"mapped {len(chunks)} bounded chapter regions with LLM")
    for chunk, chunk_target in zip(chunks, chunk_targets):
        first_index = chunk[0].index
        last_index = chunk[-1].index
        base_prompt = _range_payload(
            chunk,
            target_count=chunk_target,
            illustration_directions=illustration_directions,
        )
        chunk_errors: list[str] = []
        chunk_passages: list[str] | None = None
        for attempt in range(2):
            correction = ""
            if attempt:
                chunk_bounds = _target_count_bounds(chunk_target, len(chunk))
                required = (
                    f" Return between {chunk_bounds[0]} and {chunk_bounds[1]} ranges."
                    if chunk_bounds is not None
                    else ""
                )
                correction = (
                    "\n\nCORRECTION REQUIRED:\n"
                    f"The previous range plan was rejected because: {chunk_errors[-1]}."
                    f"{required} Re-read the chunk and identify additional source-grounded changes in action, staging, "
                    "character focus, location, time, or dramatic state. Preserve complete ordered coverage."
                )
            try:
                llm_used = True
                output = llm.complete(
                    prompt=base_prompt + correction,
                    system_prompt=SEGMENTATION_SYSTEM,
                    max_tokens=_segmentation_max_tokens(chunk_target),
                    temperature=0.0,
                )
                payload = extract_json_object(output)
                ranges = _ranges_from_payload(payload, first_index, last_index, target_count=chunk_target)
                chunk_passages = _passages_from_ranges(units_by_index, ranges)
                break
            except Exception as exc:
                chunk_errors.append(str(exc))
        if chunk_passages is not None:
            all_passages.extend(chunk_passages)
        else:
            error_notes.append("; ".join(chunk_errors))
            all_passages.extend(
                fallback_segment_passages(" ".join(unit.text for unit in chunk), target_count=chunk_target)
            )
    clamped_target = _clamp_target_count(target_count, len(all_passages))
    if clamped_target is not None and len(all_passages) > clamped_target:
        try:
            all_passages = _reduce_candidate_passages(
                all_passages,
                llm,
                clamped_target,
                illustration_directions=illustration_directions,
            )
            info_notes.append(f"reduced candidate beats to {len(all_passages)} chapter vignettes with LLM")
        except Exception as exc:
            error_notes.append(f"LLM chapter reduce failed: {exc}")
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
    illustration_directions: str = "",
) -> VignetteSegmentationResult:
    if not use_llm:
        return VignetteSegmentationResult(fallback_segment_passages(text, target_count=target_count), source="fallback")
    try:
        return segment_passages_with_llm(
            text,
            target_count=target_count,
            illustration_directions=illustration_directions,
        )
    except Exception as exc:
        return VignetteSegmentationResult(
            fallback_segment_passages(text, target_count=target_count),
            source="fallback",
            note=str(exc),
        )

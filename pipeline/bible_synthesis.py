from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from bible.bible import Bible, Character, Location, WorldSetting, normalize_visual_text
from pipeline.model_lifecycle import runtime_config as load_global_config
from pipeline.llm import cached_text_llm, extract_json_object
from pipeline.image_backend import ProgressCallback, emit_image_progress


BIBLE_SYSTEM = """You build a detailed continuity bible and cast recurring characters for illustrated fiction.
Preserve every character fact grounded in the manuscript. Never contradict an explicit age, ancestry, complexion,
hair, eyes, body, clothing, relationship, period, or geography detail. When an identity-defining visual detail is
missing, make one specific, plausible creative-design choice and keep it internally consistent. These invented
details are continuity defaults for fictional illustration, not claims about real people. Do not rely on stereotypes.
For every named recurring character, supply an approximate age, race or ethnicity, skin tone, body_build, detailed
hair, eye color, and memorable facial features. body_build must be exactly slim, neutral, or wide and represents the
stable overall silhouette. Put other stable visible body details in body_features, such as broad shoulders, muscular
legs, a hooked hand, a prosthesis, or habitual posture. Preserve grounded disabilities, injuries, and asymmetries,
but do not invent them when the manuscript is silent. Hair must include color plus length, texture, and style. Facial
features should cover face shape and two or more stable traits such as brows, nose, mouth, freckles, scars, facial
hair, makeup, or piercings. Make prompt_tokens a compact, complete identity lock containing those stable traits.
Write natural prose blurbs for characters and locations. Every final descriptive field must be one plain string,
never a JSON array or object. Do not copy long manuscript sentences."""


BIBLE_EVIDENCE_SYSTEM = """You extract continuity evidence from one manuscript excerpt for a later reducer.
Return only facts grounded in the supplied excerpt. Do not invent missing appearance, relationships, setting,
art style, palette, or period details. The excerpt can begin or end during an ongoing scene and can overlap an
adjacent excerpt, so do not guess omitted context. Prefer named recurring characters and meaningful locations.
Use concise phrases rather than prose summaries."""


BIBLE_SCHEMA: dict[str, Any] = {
    "world_setting": {
        "prose_card": "2-4 sentences of visual setting prose",
        "period": "period or era",
        "geography": "global geography",
        "register": "literary/social register",
        "visual_tone": "visual mood and composition notes",
        "art_style": "visual art style if implied by the project or author note; otherwise blank",
        "palette": "stable palette words",
        "notes": "brief continuity notes",
    },
    "characters": [
        {
            "id": "snake_case_id",
            "display_name": "Character Name",
            "blurb": "2-4 prose sentences, visual and narrative role",
            "approximate_age": "specific age or range such as late 20s",
            "race_or_ethnicity": "specific fictional casting choice consistent with grounded facts and setting",
            "skin_tone": "specific visible complexion",
            "body_build": "exactly slim, neutral, or wide",
            "body_features": "other stable visible body traits grounded in the text; blank when none are established",
            "hair": "color, length, texture, hairline, and habitual style",
            "eye_color": "specific eye color",
            "facial_features": "face shape plus stable brows, nose, mouth, marks, facial hair, makeup, or piercings",
            "prompt_tokens": "compact complete identity lock repeating all stable appearance details",
            "first_appears": "chapter or passage label",
        }
    ],
    "locations": [
        {
            "id": "snake_case_id",
            "display_name": "Location Name",
            "type": "city/interior/exterior/etc",
            "physical": "prose physical description",
            "prompt_tokens": "short visual tokens for image prompts",
        }
    ],
}


MAX_SYNTHESIZED_CHARACTERS = 32
MAX_SYNTHESIZED_LOCATIONS = 32
BIBLE_EXCERPT_OVERLAP_WORDS = 180
BIBLE_MAP_MAX_TOKENS = 1024


ENTITY_NAME_BLOCKLIST = {
    "a",
    "an",
    "and",
    "as",
    "but",
    "chapter",
    "during",
    "everything",
    "everyone",
    "for",
    "from",
    "genevese",
    "having",
    "he",
    "heaven",
    "her",
    "his",
    "i",
    "it",
    "much",
    "my",
    "one",
    "overjoyed",
    "perhaps",
    "providence",
    "several",
    "she",
    "the",
    "there",
    "therefore",
    "these",
    "they",
    "this",
    "two",
    "when",
    "where",
    "whether",
    "while",
    "with",
}


@dataclass
class BibleSynthesisResult:
    bible: Bible
    source: str
    note: str = ""


def excerpt_text(text: str, max_words: int = 1800) -> str:
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def representative_excerpts(text: str, max_words: int, max_excerpts: int = 6) -> list[str]:
    """Build boundary-aware excerpts with overlap so later entities and cut scenes retain context."""
    max_words = max(1, int(max_words))
    overlap_words = min(BIBLE_EXCERPT_OVERLAP_WORDS, max(0, max_words // 3))
    units = _narrative_units(text, max_words)
    if not units:
        return []
    if sum(len(unit.split()) for unit in units) <= max_words:
        return [" ".join(units)]

    chunks: list[str] = []
    start = 0
    while start < len(units):
        end = start
        word_count = 0
        while end < len(units):
            unit_words = len(units[end].split())
            if end > start and word_count + unit_words > max_words:
                break
            word_count += unit_words
            end += 1
        chunks.append(" ".join(units[start:end]))
        if end >= len(units):
            break

        overlap_start = end
        overlap_count = 0
        while overlap_start > start + 1 and overlap_count < overlap_words:
            overlap_start -= 1
            overlap_count += len(units[overlap_start].split())
        start = max(start + 1, overlap_start)

    if len(chunks) <= max_excerpts:
        return chunks
    # Very long manuscripts remain representative rather than silently dropping
    # the ending. The selected windows themselves still respect narrative bounds.
    selected = {
        round(index * (len(chunks) - 1) / max(1, max_excerpts - 1))
        for index in range(max_excerpts)
    }
    return [chunks[index] for index in sorted(selected)]


def _narrative_units(text: str, max_words: int) -> list[str]:
    """Split on paragraph/sentence boundaries, using word cuts only for pathological sentences."""
    units: list[str] = []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", str(text or "")) if part.strip()]
    for paragraph in paragraphs:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
            if sentence.strip()
        ]
        for sentence in sentences or [paragraph]:
            words = sentence.split()
            if len(words) <= max_words:
                units.append(" ".join(words))
                continue
            for index in range(0, len(words), max_words):
                units.append(" ".join(words[index : index + max_words]))
    return units


def _clean_text(value: Any, max_chars: int = 900) -> str:
    text = normalize_visual_text(value)
    return text[:max_chars].strip()


def _slug(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or fallback


def _unique_slug(existing: set[str], value: str, fallback: str) -> str:
    base = _slug(value, fallback)
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    existing.add(candidate)
    return candidate


def _is_valid_entity_name(value: str) -> bool:
    normalized = _slug(value, "")
    return bool(normalized) and normalized not in ENTITY_NAME_BLOCKLIST and len(value.strip()) > 2


def _is_valid_person_name(value: str) -> bool:
    if not _is_valid_entity_name(value):
        return False
    return not any(part in ENTITY_NAME_BLOCKLIST for part in _slug(value, "").split("_"))


def _iter_entity_payload(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        items: list[dict[str, Any]] = []
        for key, value in data.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                items.append(item)
        return items
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def bible_from_payload(payload: dict[str, Any]) -> Bible:
    world_data = payload.get("world_setting") if isinstance(payload, dict) else {}
    if isinstance(world_data, dict):
        world = WorldSetting.from_dict(world_data)
    else:
        world = WorldSetting(prose_card=_clean_text(world_data))
    bible = Bible(world_setting=world)

    character_ids: set[str] = set()
    for item in _iter_entity_payload(payload.get("characters")):
        if len(bible.characters) >= MAX_SYNTHESIZED_CHARACTERS:
            break
        display_name = _clean_text(item.get("display_name") or item.get("name") or item.get("id"), 120)
        if not _is_valid_person_name(display_name):
            continue
        character_id = _unique_slug(character_ids, _clean_text(item.get("id") or display_name, 120), "character")
        bible.characters[character_id] = Character(
            id=character_id,
            display_name=display_name,
            blurb=_clean_text(item.get("blurb") or item.get("description"), 900),
            prompt_tokens=_clean_text(item.get("prompt_tokens") or item.get("visual_tokens"), 320),
            approximate_age=_clean_text(item.get("approximate_age") or item.get("age"), 80),
            race_or_ethnicity=_clean_text(
                item.get("race_or_ethnicity") or item.get("race") or item.get("ethnicity"),
                120,
            ),
            skin_tone=_clean_text(item.get("skin_tone") or item.get("complexion"), 120),
            body_build=_clean_text(item.get("body_build") or item.get("build"), 80),
            body_features=_clean_text(
                item.get("body_features") or item.get("body_traits") or item.get("physical_features"),
                260,
            ),
            hair=_clean_text(item.get("hair") or item.get("hair_description"), 220),
            eye_color=_clean_text(item.get("eye_color") or item.get("eyes"), 80),
            facial_features=_clean_text(
                item.get("facial_features") or item.get("distinguishing_features"),
                260,
            ),
            first_appears=_clean_text(item.get("first_appears"), 120),
        )

    location_ids: set[str] = set()
    for item in _iter_entity_payload(payload.get("locations")):
        if len(bible.locations) >= MAX_SYNTHESIZED_LOCATIONS:
            break
        display_name = _clean_text(item.get("display_name") or item.get("name") or item.get("id"), 120)
        if not _is_valid_entity_name(display_name):
            continue
        location_id = _unique_slug(location_ids, _clean_text(item.get("id") or display_name, 120), "location")
        bible.locations[location_id] = Location(
            id=location_id,
            display_name=display_name,
            type=_clean_text(item.get("type"), 120),
            physical=_clean_text(item.get("physical") or item.get("description"), 900),
            prompt_tokens=_clean_text(item.get("prompt_tokens") or item.get("visual_tokens"), 320),
        )

    return bible


def _bible_has_content(bible: Bible) -> bool:
    world = bible.world_setting
    has_world = any(
        getattr(world, field_name).strip()
        for field_name in (
            "prose_card",
            "period",
            "geography",
            "register",
            "visual_tone",
            "art_style",
            "palette",
            "notes",
        )
    )
    return has_world and (bool(bible.characters) or bool(bible.locations))


def merge_bible_supplement(primary: Bible, supplement: Bible) -> Bible:
    for field_name in ("prose_card", "period", "geography", "register", "visual_tone", "art_style", "palette", "notes"):
        primary_value = getattr(primary.world_setting, field_name).strip()
        supplement_value = getattr(supplement.world_setting, field_name)
        if not primary_value or (field_name == "prose_card" and len(primary_value.split()) < 8):
            setattr(primary.world_setting, field_name, supplement_value)

    character_names = {character.display_name.casefold() for character in primary.characters.values()}
    for character_id, character in supplement.characters.items():
        existing = primary.characters.get(character_id)
        if existing is None:
            existing = next(
                (
                    item
                    for item in primary.characters.values()
                    if item.display_name.casefold() == character.display_name.casefold()
                ),
                None,
            )
        if existing is not None:
            for field_name in (
                "approximate_age",
                "race_or_ethnicity",
                "skin_tone",
                "body_build",
                "body_features",
                "hair",
                "eye_color",
                "facial_features",
                "prompt_tokens",
                "first_appears",
            ):
                if not getattr(existing, field_name).strip():
                    setattr(existing, field_name, getattr(character, field_name))
            if len(existing.blurb.split()) < 12 and len(character.blurb.split()) > len(existing.blurb.split()):
                existing.blurb = character.blurb
            continue
        primary.characters[character_id] = character
        character_names.add(character.display_name.casefold())

    location_names = {location.display_name.casefold() for location in primary.locations.values()}
    for location_id, location in supplement.locations.items():
        if location_id in primary.locations or location.display_name.casefold() in location_names:
            continue
        primary.locations[location_id] = location
        location_names.add(location.display_name.casefold())

    geography = primary.world_setting.geography.strip()
    if geography:
        geography_names = {part.strip().casefold() for part in geography.split(",") if part.strip()}
        additions = [
            location.display_name
            for location in supplement.locations.values()
            if location.display_name.casefold() not in geography_names
        ]
        if additions:
            primary.world_setting.geography = ", ".join([geography, *additions])

    return primary


WORLD_EVIDENCE_FIELDS = (
    "period",
    "geography",
    "register",
    "visual_tone",
    "art_style",
    "palette",
    "facts",
)
CHARACTER_EVIDENCE_FIELDS = (
    "role_relationship_facts",
    "appearance_facts",
    "approximate_age",
    "race_or_ethnicity",
    "skin_tone",
    "body_build",
    "body_features",
    "hair",
    "eye_color",
    "facial_features",
    "clothing",
    "first_appears",
    "facts",
)
LOCATION_EVIDENCE_FIELDS = ("type", "physical", "facts")


def _evidence_values(value: Any, *, max_items: int = 4, max_chars: int = 220) -> list[str]:
    if isinstance(value, dict):
        source: list[Any] = [f"{key}: {item}" for key, item in value.items()]
    elif isinstance(value, (list, tuple, set)):
        source = list(value)
    else:
        source = [value]
    values: list[str] = []
    seen: set[str] = set()
    for item in source:
        cleaned = _clean_text(item, max_chars)
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        values.append(cleaned)
        if len(values) >= max_items:
            break
    return values


def _merge_evidence_values(target: dict[str, Any], field_name: str, value: Any) -> None:
    existing = target.setdefault(field_name, [])
    seen = {str(item).casefold() for item in existing}
    for item in _evidence_values(value):
        if item.casefold() in seen:
            continue
        existing.append(item)
        seen.add(item.casefold())
        if len(existing) >= 4:
            break


def _merge_evidence_entities(
    payloads: list[dict[str, Any]],
    payload_key: str,
    evidence_fields: tuple[str, ...],
    limit: int,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    alias_to_index: dict[str, int] = {}
    for payload in payloads:
        for item in _iter_entity_payload(payload.get(payload_key)):
            display_name = _clean_text(item.get("display_name") or item.get("name") or item.get("id"), 120)
            raw_aliases = _evidence_values(item.get("aliases"), max_items=8, max_chars=120)
            identity_values = [item.get("id"), display_name, *raw_aliases]
            aliases = [
                alias
                for alias in (_slug(_clean_text(value, 120), "") for value in identity_values)
                if alias
            ]
            if not display_name or not aliases:
                continue
            existing_indices = [alias_to_index[alias] for alias in aliases if alias in alias_to_index]
            if existing_indices:
                entry_index = existing_indices[0]
                entry = merged[entry_index]
            else:
                if len(merged) >= limit:
                    continue
                entry_index = len(merged)
                entry = {
                    "id": aliases[0],
                    "display_name": display_name,
                    "aliases": [],
                }
                merged.append(entry)
            for value in [display_name, *raw_aliases]:
                cleaned = _clean_text(value, 120)
                if cleaned and cleaned.casefold() != entry["display_name"].casefold():
                    known = {str(alias).casefold() for alias in entry["aliases"]}
                    if cleaned.casefold() not in known:
                        entry["aliases"].append(cleaned)
            for alias in aliases:
                alias_to_index[alias] = entry_index
            for field_name in evidence_fields:
                _merge_evidence_values(entry, field_name, item.get(field_name))
    return merged


def merge_bible_evidence(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically deduplicate overlapping excerpt facts before final synthesis."""
    world: dict[str, Any] = {}
    for payload in payloads:
        world_payload = payload.get("world") or payload.get("world_setting") or {}
        if not isinstance(world_payload, dict):
            world_payload = {"facts": world_payload}
        for field_name in WORLD_EVIDENCE_FIELDS:
            _merge_evidence_values(world, field_name, world_payload.get(field_name))
    return {
        "world": world,
        "characters": _merge_evidence_entities(
            payloads,
            "characters",
            CHARACTER_EVIDENCE_FIELDS,
            MAX_SYNTHESIZED_CHARACTERS,
        ),
        "locations": _merge_evidence_entities(
            payloads,
            "locations",
            LOCATION_EVIDENCE_FIELDS,
            MAX_SYNTHESIZED_LOCATIONS,
        ),
    }


def _direct_bible_prompt(excerpt: str) -> str:
    return (
        "Read this manuscript and return an illustration continuity Bible. "
        "Ground plot, relationships, period, geography, and any stated appearance in the text. "
        "For missing character appearance fields, make deliberate, plausible fictional casting choices that do not "
        "contradict the text or use stereotypes. Never write unspecified for a named character's approximate_age, "
        "race_or_ethnicity, skin_tone, body_build, hair, eye_color, or facial_features. "
        "Return one JSON object with keys: world_setting, characters, locations. "
        "world_setting needs prose_card, period, geography, register, visual_tone, art_style, palette, notes. "
        "art_style should describe the image-making style only when project context implies it; do not default to painterly. "
        "Every character needs id, display_name, blurb, approximate_age, race_or_ethnicity, skin_tone, body_build, "
        "body_features, hair, eye_color, facial_features, prompt_tokens, and first_appears. body_build must be slim, "
        "neutral, or wide. Preserve grounded body features; leave body_features blank rather than inventing an injury "
        "or disability. Hair needs color, length, texture, and style. "
        "Every descriptive field must be a plain JSON string, never an array or object. "
        "prompt_tokens must repeat the complete stable identity in compact visual language. "
        "Locations need id, display_name, type, physical, prompt_tokens.\n\n"
        f"{excerpt}"
    )


def _evidence_prompt(excerpt: str, excerpt_index: int, excerpt_count: int) -> str:
    return (
        f"Extract grounded continuity evidence from excerpt {excerpt_index} of {excerpt_count}. "
        "Other excerpts may overlap this one, and this excerpt may begin or end inside an ongoing scene. "
        "Do not infer who an unnamed pronoun refers to from missing context. Return JSON shaped as: "
        '{"world":{"period":[],"geography":[],"register":[],"visual_tone":[],"art_style":[],"palette":[],"facts":[]},'
        '"characters":[{"id":"","display_name":"","aliases":[],"role_relationship_facts":[],'
        '"appearance_facts":[],"approximate_age":[],"race_or_ethnicity":[],"skin_tone":[],"body_build":[],'
        '"body_features":[],"hair":[],"eye_color":[],"facial_features":[],"clothing":[],'
        '"first_appears":[],"facts":[]}],'
        '"locations":[{"id":"","display_name":"","aliases":[],"type":[],"physical":[],"facts":[]}]}. '
        "Use empty arrays for facts absent from this excerpt. Do not create visual defaults yet.\n\n"
        f"{excerpt}"
    )


def _final_bible_prompt(evidence: dict[str, Any]) -> str:
    schema = json.dumps(BIBLE_SCHEMA, ensure_ascii=False, separators=(",", ":"))
    ledger = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    return (
        "Reconcile this deduplicated evidence ledger into one coherent illustration Bible. Repeated facts can come "
        "from overlapping excerpts. Preserve grounded facts; resolve apparent conflicts conservatively, and never "
        "invent plot events, relationships, geography, or period claims. After reconciliation, make each missing "
        "identity-defining visual choice exactly once so recurring characters receive consistent fictional casting. "
        "Do not write unspecified for a named character's approximate_age, race_or_ethnicity, skin_tone, body_build, "
        "hair, eye_color, or facial_features. body_build must be slim, neutral, or wide. Preserve grounded body_features "
        "but leave that field blank rather than inventing an injury or disability. Every final descriptive field must "
        "be one plain string, never an array or object. Return only one JSON object matching "
        "this shape:\n"
        f"{schema}\n\nEvidence ledger:\n{ledger}"
    )


def _format_analysis_eta(seconds: float) -> str:
    total_seconds = max(1, int(seconds + 0.999))
    if total_seconds < 60:
        return f"{total_seconds}s"
    minutes, remaining_seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes}m {remaining_seconds:02d}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{hours}h {remaining_minutes:02d}m"


def _analysis_token_detail(
    generated_tokens: int,
    token_budget: int,
    remaining_token_budget: int,
    started_at: float,
) -> str:
    detail = f"{generated_tokens}/{token_budget} tokens"
    elapsed = max(0.0, time.monotonic() - started_at)
    if generated_tokens <= 0 or elapsed < 0.25:
        return detail
    tokens_per_second = generated_tokens / elapsed
    detail += f" - {tokens_per_second:.1f} tok/s"
    if remaining_token_budget > 0 and tokens_per_second > 0:
        detail += f" - ETA up to {_format_analysis_eta(remaining_token_budget / tokens_per_second)}"
    return detail


def synthesize_bible_with_llm(
    text: str,
    progress_callback: ProgressCallback | None = None,
) -> Bible:
    config = load_global_config()
    emit_image_progress(
        progress_callback,
        "bible_prepare",
        "Preparing manuscript analysis",
        current=2,
        total=100,
    )
    llm = cached_text_llm(config.llm)
    context_size = max(1024, int(config.llm.n_ctx))
    excerpt_words = 700 if context_size <= 2048 else 1200 if context_size <= 4096 else 1800
    max_output_tokens = min(1400, max(512, context_size // 3))
    excerpts = representative_excerpts(text, excerpt_words)
    if not excerpts:
        raise ValueError("Manuscript did not contain text for Bible analysis")
    if len(excerpts) == 1:
        started_at = time.monotonic()

        def direct_progress(current: int, total: int) -> None:
            budget = max(1, total)
            ratio = min(max(current / budget, 0.0), 1.0)
            emit_image_progress(
                progress_callback,
                "bible_read",
                "Reading manuscript and identifying continuity",
                current=5 + round(86 * ratio),
                total=100,
                detail=_analysis_token_detail(current, budget, max(0, budget - current), started_at),
            )

        completion_kwargs: dict[str, Any] = {}
        if progress_callback is not None:
            completion_kwargs["progress_callback"] = direct_progress
        output = llm.complete(
            prompt=_direct_bible_prompt(excerpts[0]),
            system_prompt=BIBLE_SYSTEM,
            max_tokens=max_output_tokens,
            temperature=0.0,
            **completion_kwargs,
        )
        emit_image_progress(
            progress_callback,
            "bible_finalize",
            "Finalizing characters, locations, and world details",
            current=94,
            total=100,
        )
        bible = bible_from_payload(extract_json_object(output))
    else:
        map_prompts = [
            _evidence_prompt(excerpt, excerpt_index, len(excerpts))
            for excerpt_index, excerpt in enumerate(excerpts, start=1)
        ]
        supports_batch = bool(getattr(llm, "supports_parallel_completions", False)) and callable(
            getattr(llm, "complete_batch", None)
        )
        map_max_tokens = min(BIBLE_MAP_MAX_TOKENS, max(384, context_size // 8))
        map_token_budget = map_max_tokens * len(map_prompts)
        map_started_at = time.monotonic()

        def map_progress(current: int, total: int) -> None:
            budget = max(1, total)
            ratio = min(max(current / budget, 0.0), 1.0)
            emit_image_progress(
                progress_callback,
                "bible_map",
                f"Reading {len(excerpts)} manuscript excerpts",
                current=5 + round(50 * ratio),
                total=100,
                detail=_analysis_token_detail(
                    current,
                    budget,
                    max(0, budget - current) + max_output_tokens,
                    map_started_at,
                ),
            )

        map_completion_kwargs: dict[str, Any] = {}
        if progress_callback is not None:
            map_completion_kwargs["progress_callback"] = map_progress
        if supports_batch:
            map_outputs = llm.complete_batch(
                map_prompts,
                system_prompt=BIBLE_EVIDENCE_SYSTEM,
                max_tokens=map_max_tokens,
                temperature=0.0,
                **map_completion_kwargs,
            )
        else:
            map_outputs = []
            for map_index, prompt in enumerate(map_prompts):
                completion_kwargs = {}
                if progress_callback is not None:

                    def sequential_map_progress(
                        current: int,
                        _total: int,
                        budget_offset: int = map_index * map_max_tokens,
                    ) -> None:
                        map_progress(budget_offset + current, map_token_budget)

                    completion_kwargs["progress_callback"] = sequential_map_progress
                map_outputs.append(
                    llm.complete(
                        prompt=prompt,
                        system_prompt=BIBLE_EVIDENCE_SYSTEM,
                        max_tokens=map_max_tokens,
                        temperature=0.0,
                        **completion_kwargs,
                    )
                )
        if len(map_outputs) != len(map_prompts):
            raise ValueError("LLM returned the wrong number of Bible evidence maps")
        evidence_payloads: list[dict[str, Any]] = []
        for excerpt_index, (prompt, output) in enumerate(zip(map_prompts, map_outputs), start=1):
            try:
                payload = extract_json_object(output)
            except Exception:
                retry_started_at = time.monotonic()

                def retry_progress(current: int, total: int) -> None:
                    budget = max(1, total)
                    emit_image_progress(
                        progress_callback,
                        "bible_repair",
                        f"Repairing excerpt {excerpt_index} evidence",
                        current=58,
                        total=100,
                        detail=_analysis_token_detail(
                            current,
                            budget,
                            max(0, budget - current) + max_output_tokens,
                            retry_started_at,
                        ),
                    )

                retry_kwargs: dict[str, Any] = {}
                if progress_callback is not None:
                    retry_kwargs["progress_callback"] = retry_progress
                retry = llm.complete(
                    prompt=prompt,
                    system_prompt=BIBLE_EVIDENCE_SYSTEM,
                    max_tokens=map_max_tokens,
                    temperature=0.0,
                    **retry_kwargs,
                )
                payload = extract_json_object(retry)
            evidence_payloads.append(payload)
        emit_image_progress(
            progress_callback,
            "bible_reduce_prepare",
            "Reconciling continuity evidence",
            current=60,
            total=100,
            detail=f"{len(evidence_payloads)} excerpts read",
        )
        evidence = merge_bible_evidence(evidence_payloads)
        reduce_started_at = time.monotonic()

        def reduce_progress(current: int, total: int) -> None:
            budget = max(1, total)
            ratio = min(max(current / budget, 0.0), 1.0)
            emit_image_progress(
                progress_callback,
                "bible_reduce",
                "Building the continuity Bible",
                current=63 + round(28 * ratio),
                total=100,
                detail=_analysis_token_detail(current, budget, max(0, budget - current), reduce_started_at),
            )

        final_completion_kwargs: dict[str, Any] = {}
        if progress_callback is not None:
            final_completion_kwargs["progress_callback"] = reduce_progress
        final_output = llm.complete(
            prompt=_final_bible_prompt(evidence),
            system_prompt=BIBLE_SYSTEM,
            max_tokens=max_output_tokens,
            temperature=0.0,
            **final_completion_kwargs,
        )
        emit_image_progress(
            progress_callback,
            "bible_finalize",
            "Finalizing characters, locations, and world details",
            current=94,
            total=100,
        )
        bible = bible_from_payload(extract_json_object(final_output))
    if not _bible_has_content(bible):
        raise ValueError("LLM returned an empty illustration bible")
    emit_image_progress(
        progress_callback,
        "bible_done",
        "Manuscript analysis complete",
        current=100,
        total=100,
    )
    return bible


def analyze_bible(
    text: str,
    use_llm: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> BibleSynthesisResult:
    if not use_llm:
        return BibleSynthesisResult(
            bible=Bible(),
            source="disabled",
            note="LLM Bible analysis is disabled; no heuristic fallback was used.",
        )
    try:
        if progress_callback is None:
            return BibleSynthesisResult(bible=synthesize_bible_with_llm(text), source="llm")
        return BibleSynthesisResult(
            bible=synthesize_bible_with_llm(text, progress_callback=progress_callback),
            source="llm",
        )
    except Exception as exc:
        return BibleSynthesisResult(
            bible=Bible(),
            source="failed",
            note=str(exc),
        )

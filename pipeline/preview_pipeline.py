from __future__ import annotations

import json
import inspect
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from bible.bible import Bible, Character, Location, normalize_visual_text
from models.config import ImageBackendConfig, LlmConfig, uses_shared_flux2_qwen
from pipeline.generation import (
    FLUX_BACKEND_TYPES,
    backend_cache_is_loaded,
    effective_prompt_for_backend,
    generate_preview_to_file,
    reset_backend_cache,
)
from pipeline.image_backend import ImageProgress, ProgressCallback, emit_image_progress
from pipeline.llm import LLM, cached_text_llm, extract_json_object, reset_text_llm_cache, text_llm_cache_is_loaded
from pipeline.model_lifecycle import runtime_config as load_global_config


@dataclass(frozen=True)
class PreviewText:
    prompt: str
    blurb: str
    negative_prompt: str
    loras_active: list[dict[str, object]]
    aspect_ratio: str = "square"
    animation_prompt: str = ""


@dataclass(frozen=True)
class PreviewTextBatchRequest:
    index: int
    passage: str
    fallback_prompt: str
    scene_blurb: str = ""
    scene_negative_prompt: str = ""
    entity_ids: list[str] | None = None
    project_folder: Path | None = None
    loras_enabled: list[str] | None = None
    preserve_prompt: bool = False
    refresh_text: bool = False
    aspect_ratio: str = "square"
    scene_animation_prompt: str = ""
    illustration_directions: str = ""


@dataclass(frozen=True)
class PreviewPipelineResult:
    output_path: Path
    prompt: str
    blurb: str
    negative_prompt: str
    animation_prompt: str

    def __iter__(self):
        # Preserve the long-standing four-value unpacking API while exposing
        # the text-only animation direction to callers that know about it.
        yield self.output_path
        yield self.prompt
        yield self.blurb
        yield self.negative_prompt


class PromptSynthesis(str):
    """A backwards-compatible image prompt carrying the paired motion direction."""

    animation_prompt: str

    def __new__(cls, prompt: str, animation_prompt: str = "") -> "PromptSynthesis":
        value = str.__new__(cls, prompt)
        value.animation_prompt = animation_prompt
        return value


BatchProgressCallback = Callable[[int, ImageProgress], None]
TextSynthesisProgressCallback = Callable[[str, int, int], None]


SCENE_ASPECT_RATIOS = ("portrait", "landscape")
ASPECT_BUCKET_PIXEL_SCALE = (480 * 640) / (512 * 512)


def normalize_scene_aspect_ratio(value: object, fallback: str = "square") -> str:
    """Normalize an LLM or persisted orientation without inventing a third generated format."""
    normalized = " ".join(str(value or "").strip().lower().replace("_", " ").split())
    if normalized in {"portrait", "vertical", "3:4", "3x4", "portrait 3:4", "vertical 3:4"}:
        return "portrait"
    if normalized in {"landscape", "horizontal", "4:3", "4x3", "landscape 4:3", "horizontal 4:3"}:
        return "landscape"
    return fallback if fallback in {*SCENE_ASPECT_RATIOS, "square", ""} else "square"


def scene_aspect_ratio_from_prompt(prompt: str, fallback: str = "square") -> str:
    normalized = " ".join(str(prompt or "").lower().replace("_", " ").split())
    portrait_markers = (
        "portrait-oriented",
        "portrait orientation",
        "portrait 3:4",
        "3:4 portrait",
        "vertical 3:4",
        "3:4 vertical",
    )
    landscape_markers = (
        "landscape-oriented",
        "landscape orientation",
        "landscape 4:3",
        "4:3 landscape",
        "horizontal 4:3",
        "4:3 horizontal",
    )
    if any(marker in normalized for marker in portrait_markers):
        return "portrait"
    if any(marker in normalized for marker in landscape_markers):
        return "landscape"
    return normalize_scene_aspect_ratio(fallback, "" if fallback == "" else "square")


def ensure_scene_aspect_in_prompt(prompt: str, aspect_ratio: str) -> str:
    """Keep the LLM's canvas decision visible to FLUX and to prompt editors."""
    aspect_ratio = normalize_scene_aspect_ratio(aspect_ratio)
    if aspect_ratio not in SCENE_ASPECT_RATIOS or scene_aspect_ratio_from_prompt(prompt, ""):
        return prompt
    canvas = "portrait-oriented 3:4 canvas" if aspect_ratio == "portrait" else "landscape-oriented 4:3 canvas"
    cleaned = " ".join(str(prompt or "").split()).strip()
    if not cleaned:
        return f"Compose on a {canvas}."
    sentence_end = re.search(r"[.!?]", cleaned)
    if sentence_end is None:
        return f"{cleaned.rstrip(' ,;:')}, composed on a {canvas}"
    index = sentence_end.start()
    return f"{cleaned[:index].rstrip(' ,;:')}, composed on a {canvas}{cleaned[index:]}"


def scene_resolution_for_aspect(width: int, height: int, aspect_ratio: str) -> tuple[int, int]:
    """Apply a clean 3:4 or 4:3 FLUX bucket scaled from the configured resolution."""
    width = max(16, int(width))
    height = max(16, int(height))
    aspect_ratio = normalize_scene_aspect_ratio(aspect_ratio)
    if aspect_ratio not in SCENE_ASPECT_RATIOS:
        return width, height
    target_ratio = 3.0 / 4.0 if aspect_ratio == "portrait" else 4.0 / 3.0
    # A 512-square project maps to the conventional 480x640 bucket. This is
    # intentionally about 17% more pixels than 512x512 and scales similarly
    # for projects configured at other base resolutions.
    area = width * height * ASPECT_BUCKET_PIXEL_SCALE
    target_width = math.sqrt(area * target_ratio)
    target_height = math.sqrt(area / target_ratio)

    def aligned(value: float) -> int:
        return max(64, int(round(value / 16.0)) * 16)

    return aligned(target_width), aligned(target_height)


BLURB_SYSTEM = """You write scene blurbs for an illustration tool.
Output one or two natural prose sentences describing what the generated image should show.
Focus on visible subject, action, gesture, interaction, setting, mood, concrete clothing and architecture, local color, motivated light, and composition.
When optional illustration directions are provided, use them only to choose emphasis, framing, and visible mood. They do not override the passage or illustration bible and must not be repeated as instructions in the blurb.
Use the illustration bible to choose scene-specific geography, clothing, and entity details.
Do not restate the project art style, global palette, visual tone, or period label; a deterministic combiner applies that project contract later.
Do not modernize the scene unless the bible or passage explicitly says it is modern.
Do not quote the passage. Do not write comma-separated tags. Do not mention prompts, models, manuscripts, or image generation."""


PROMPT_SYSTEM = """You turn literary prose into concise FLUX illustration prompts and restrained animation directions.
Describe one active illustrated moment as a cohesive natural-language paragraph of roughly 120 words, not a tag list. Stay under 150 words even when multiple interacting subjects make the spatial relationships complex.
When optional illustration directions are provided, use them only to choose emphasis, framing, action, and visible mood. They do not override the passage or illustration bible and must not be repeated as instructions in the output.
Open with the main subject and action. Put the most important facts first, followed by essential spatial context, camera, and light.
Choose either a portrait-oriented 3:4 canvas or a landscape-oriented 4:3 canvas for the scene, and state that exact orientation in the first sentence.
Use portrait for vertical posture, isolation, height, or narrow spaces; use landscape for groups, lateral motion, environmental breadth, or important left-to-right relationships. Choose from scene content, not by alternating mechanically.
Use one motivated camera angle and shot distance. Add left/right or foreground/background blocking only where it clarifies an important relationship or action.
Use the scene blurb as the primary visual plan when it is provided.
Use the illustration bible to choose concrete geography, clothing, architecture, props, character appearance, social role, and entity details.
Treat every named Bible character as one canonical subject. Always use that character's display name in the prompt. A generic role or description such as "the woman" describes that named character and must not introduce or restate a second person.
Do not restate the project art style, global palette, visual tone, or period label; a deterministic combiner applies that project contract later.
Do not modernize clothing, architecture, or objects unless the bible or passage explicitly says it is modern.
Do not copy phrases from the passage.
For an important physical interaction, state only the pose, body relationship, and visible hand or support contact needed to make the action unambiguous. Do not inventory hidden limbs or append generic anatomy safeguards. State an exact person count only when it resolves genuine ambiguity.
Prefer a few concrete visible traits over exhaustive inventories. Include only details that materially identify the subject, action, setting, composition, or mood.
Also write an animation_prompt for a four-second low-amplitude loop made from a few FLUX reference edits and optical-flow interpolation. It must describe only two or three coherent motion channels, their screen direction and small peak amplitude, and any local light change that should already be present in the first generated keyframe. Keep identity, camera, composition, hands, props, garment design, palette, and global exposure fixed unless the scene explicitly calls for one of them to move. Do not restate detailed clothing appearance. For breathing, keep the head and hands fixed, use a small chest rise, and allow lips to become only slightly parted at the peak.
Vary the wording and state each visual fact once. Return exactly one JSON object with string fields positive_prompt and animation_prompt, and no prose outside it."""


NEGATIVE_PROMPT_SYSTEM = """You write scene-specific negative prompts for an illustration tool.
Return only comma-separated visual terms to avoid.
Focus on contradictions to the intended scene: wrong pose, wrong action, wrong count, wrong age, wrong setting, wrong period, wrong clothing, wrong props.
Do not include generic quality terms like lowres, bad anatomy, watermark, blurry, ugly, deformed, text, signature.
Name the concrete unwanted alternative, never vague phrases such as 'wrong pose' or 'wrong setting'.
Include three to six concrete anatomy, contact, or occlusion failures that are especially likely for the requested pose and interaction, such as fused interacting bodies, intersecting arms, merged hands, incorrect limb ownership, a hand passing through its prop or surface, broken weight-bearing contact, or an implausibly twisted joint.
Do not repeat or negate any pose, action, person, object, clothing, period, setting, art style, lighting, palette, or composition that the positive prompt requests."""


SCENE_PLAN_SYSTEM = """You analyze manuscript scenes into structured visual plans.
Return exactly one JSON object and no prose outside it.
Every field must contain original, scene-specific content. Never copy or paraphrase these instructions into a field.
When a scene includes optional illustration directions, use them only to choose emphasis, framing, action, and visible mood. They do not establish story facts, cannot override the source or Bible continuity, and must not be copied into a field as instructions.
For every scene, independently fill subject, action, aspect ratio, character appearance, pose, left-hand placement, right-hand placement, gaze/expression, spatial relationships, setting, location, period/clothing, props, lighting, camera angle, camera/composition, subject blocking, depth staging, visible mood, animation motion, and affirmative physical constraints.
The aspect_ratio field must be exactly "portrait" or "landscape". Choose portrait for vertical posture, isolation, height, or narrow spaces; choose landscape for groups, lateral motion, environmental breadth, or important left-to-right relationships. Base the choice on the scene rather than alternating mechanically.
The camera_angle field must state where the camera physically is relative to the action, including height and direction. The camera_composition field must state shot distance and perspective. Subject_blocking must place each subject left, center, or right and foreground, midground, or background; depth_staging must identify concrete foreground and background anchors.
Avoid centered, eye-level, straight-on coverage unless formality or confrontation makes it the strongest choice. Prefer a motivated three-quarter, profile, over-the-shoulder, high, low, or foreground-framed view that keeps the defining pose and hand contact visible. Across adjacent scenes, do not repeat the same angle and blocking unless continuity requires it.
Separate action from setting and location even when the action is long. Never use setting or location fields for feelings or plot summary.
The physical_constraints field must describe only correct visible outcomes: exact person count, distinct complete bodies, limb ownership, natural joints, weight-bearing support, and the intended hand or body contact. Translate any likely failure into what should be visibly correct; never name the bad alternative.
The animation_motion field must propose a restrained four-second loop using only two or three coherent low-amplitude motion channels. Give screen direction and a small peak state. Keep identity, camera, composition, hands, props, garment design, palette, and global exposure fixed unless the scene explicitly requires one of those to move. Local light motion may be included, but its base condition must be present from the first generated keyframe. For breathing, keep head and hands fixed, use a small chest rise, and make lips only slightly parted at peak. Do not repeat detailed clothing appearance in this field.
Describe only one illustratable instant. Do not write the final blurb or image prompt; do not write the final animation prompt either."""


SCENE_RENDER_SYSTEM = """You render structured visual plans into concise literary illustration text.
Return exactly one JSON object and no prose outside it.
For each plan, produce a one- or two-sentence blurb, one cohesive roughly 120-word natural-language FLUX prompt, and one concise animation_prompt for a four-second low-amplitude loop. Stay under 150 prompt words even for a complex multi-subject interaction.
Put the subject and action first. Select only the outcome-critical plan fields; do not turn the plan into a checklist. Include camera, blocking, hands, or props only where they define the image.
Treat every named Bible character as one canonical subject and use the display name consistently. Never restate the same person as a separate generic man, woman, or figure.
Transform relevant period_clothing into concrete visible details instead of restating its period label.
Do not state the project art style, global palette, visual tone, or period label; a deterministic combiner applies that project contract later.
State each fact once. Never invent a contradiction to the plan or Bible continuity.
Fold only scene-critical physical constraints into affirmative natural prose; never append generic anatomy safeguards or produce a negative prompt.
The animation_prompt must turn animation_motion into self-contained visible direction for a few reference-edited keyframes: name only two or three coherent moving details, their exact screen direction, and restrained peak amplitude. Lock identity, camera, composition, hands, props, garment design, palette, and global exposure unless explicitly moved. Do not repeat detailed clothing appearance. If local light shifts, establish its base condition from the first generated keyframe. For breathing, keep head and hands fixed, use a small chest rise, and make lips only slightly parted at peak."""


BATCH_SCENE_TEXT_SYSTEM = """You turn manuscript scenes into concise literary illustration text.
Silently analyze each scene into one illustratable instant, then return only the finished JSON; never emit the analysis or a field-by-field plan.
For every input scene, return its exact integer index, an aspect_ratio of exactly portrait or landscape, a one- or two-sentence blurb, one cohesive roughly 120-word natural-language FLUX positive_prompt, and a concise animation_prompt. Stay under 150 prompt words even for complex multi-subject interactions.
Choose portrait for height, isolation, vertical posture, or narrow spaces; choose landscape for groups, lateral motion, environmental breadth, or important left-to-right relationships.
Put the visible subject and action first, then include only essential setting, spatial relationship, camera, and light. Add a hand, support, count, or blocking detail only when it is necessary to define the action or distinguish interacting subjects. Never append generic anatomy safeguards.
Treat every named Bible character as one canonical subject and always use the display name. A generic role description such as "the woman" is an alias for that named character, not another person, and must not be repeated as a separate subject.
Use source and Bible continuity as evidence, but do not quote the source. Optional illustration directions control emphasis only and never override story facts. Do not state project art style, global palette, visual tone, or a bare period label; a deterministic combiner adds that contract later. Select only outcome-critical details and state each visible fact once.
The animation_prompt describes only two or three coherent low-amplitude motion channels for a four-second loop, with screen direction and restrained peak amplitude. Keep identity, camera, composition, hands, props, garments, palette, and global exposure fixed unless explicitly moved.
Return exactly one JSON object with a scenes array and no prose outside it."""


SCENE_PLAN_FIELDS = (
    "subject",
    "action",
    "aspect_ratio",
    "character",
    "pose",
    "left_hand",
    "right_hand",
    "gaze_expression",
    "spatial_relationships",
    "setting",
    "location",
    "period_clothing",
    "props",
    "lighting",
    "camera_angle",
    "camera_composition",
    "subject_blocking",
    "depth_staging",
    "visible_mood",
    "animation_motion",
    "physical_constraints",
)


def reset_preview_llm_cache() -> None:
    reset_text_llm_cache()


def preview_llm_cache_is_loaded(config: LlmConfig | None = None) -> bool:
    return text_llm_cache_is_loaded(config)


def _preview_llm(config: LlmConfig) -> LLM:
    return cached_text_llm(config)


LOCAL_IMAGE_BACKEND_TYPES = {*FLUX_BACKEND_TYPES, "sd_local", "sdxl_local"}


def prompt_llm_requires_image_backend_release(llm_config: LlmConfig, image_config: ImageBackendConfig) -> bool:
    """Return whether prompt generation must evict the current local image model."""
    return image_config.type in LOCAL_IMAGE_BACKEND_TYPES and not uses_shared_flux2_qwen(llm_config, image_config)


def image_generation_requires_text_llm_release(
    llm_config: LlmConfig,
    image_config: ImageBackendConfig,
    loras_active: list[dict[str, object]] | None = None,
) -> bool:
    """Return whether image generation must evict the current parser model."""
    return image_config.type in LOCAL_IMAGE_BACKEND_TYPES and not uses_shared_flux2_qwen(llm_config, image_config)


def _clean_context_text(value: object, max_words: int = 40) -> str:
    value = normalize_visual_text(value)
    if not value:
        return ""
    words = value.split()
    if len(words) > max_words:
        value = " ".join(words[:max_words]).rstrip(" ,;:")
    return value


def _clean_context_sentence(value: object, max_words: int = 40) -> str:
    """Keep one complete prose thought instead of cutting context in mid-sentence."""
    cleaned = normalize_visual_text(value)
    if not cleaned:
        return ""
    sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip().rstrip(".!?")
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    clauses = [part.strip(" ,;:") for part in re.findall(r"[^,;:]+(?:[,;:]|$)", sentence) if part.strip(" ,;:")]
    kept: list[str] = []
    word_count = 0
    for clause in clauses:
        clause_words = clause.split()
        if word_count + len(clause_words) > max_words:
            break
        kept.append(clause)
        word_count += len(clause_words)
    if kept:
        return ", ".join(kept)
    return " ".join(words[:max_words]).rstrip(" ,;:")


def _matchable_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _entity_matches(
    entity_id: str,
    display_name: str,
    passage: str,
    explicit_ids: set[str],
) -> bool:
    normalized_id = _matchable_text(entity_id.replace("_", " "))
    explicit_normalized = {_matchable_text(item.replace("_", " ")) for item in explicit_ids}
    if entity_id in explicit_ids or normalized_id in explicit_normalized:
        return True

    haystack = f" {_matchable_text(passage)} "
    names = [entity_id.replace("_", " "), display_name]
    for name in names:
        normalized_name = _matchable_text(name)
        if len(normalized_name) >= 4 and f" {normalized_name} " in haystack:
            return True
        tokens = [token for token in normalized_name.split() if len(token) >= 5]
        if any(f" {token} " in haystack for token in tokens):
            return True
    return False


def _matching_characters(bible: Bible | None, passage: str, entity_ids: list[str] | None = None) -> list[Character]:
    if bible is None:
        return []
    explicit_ids = set(entity_ids or [])
    matches = [
        character
        for character_id, character in bible.characters.items()
        if _entity_matches(character_id, character.display_name, passage, explicit_ids)
    ]
    return matches[:5]


def _matching_locations(bible: Bible | None, passage: str, entity_ids: list[str] | None = None) -> list[Location]:
    if bible is None:
        return []
    explicit_ids = set(entity_ids or [])
    matches = [
        location
        for location_id, location in bible.locations.items()
        if _entity_matches(location_id, location.display_name, passage, explicit_ids)
    ]
    return matches[:5]


def bible_context_for_scene(
    bible: Bible | None,
    passage: str,
    entity_ids: list[str] | None = None,
    *,
    include_project_contract: bool = True,
) -> str:
    if bible is None:
        return ""

    world = bible.world_setting
    lines: list[str] = []
    world_parts = [
        _clean_context_sentence(world.prose_card, 42),
        f"geography: {_clean_context_sentence(world.geography, 28)}" if world.geography else "",
    ]
    if include_project_contract:
        world_parts.extend(
            [
                f"period: {_clean_context_sentence(world.period, 24)}" if world.period else "",
                f"visual tone: {_clean_context_sentence(world.visual_tone, 20)}" if world.visual_tone else "",
                f"art style: {_clean_context_sentence(getattr(world, 'art_style', ''), 20)}"
                if getattr(world, "art_style", "")
                else "",
                f"palette: {_clean_context_sentence(world.palette, 24)}" if world.palette else "",
            ]
        )
    world_line = "; ".join(part for part in world_parts if part)
    if world_line:
        lines.append(f"World: {world_line}")

    locations = _matching_locations(bible, passage, entity_ids)
    if locations:
        lines.append("Relevant locations:")
        for location in locations:
            parts = [
                location.display_name,
                location.type,
                _clean_context_sentence(location.physical, 28),
                _clean_context_text(location.prompt_tokens, 18),
            ]
            lines.append("- " + "; ".join(part for part in parts if part))

    characters = _matching_characters(bible, passage, entity_ids)
    if characters:
        lines.append(
            "Canonical visible characters (each line is one subject; generic role words describe that same subject):"
        )
        for character in characters:
            parts = [
                f"{character.display_name} (canonical name)",
                f"appearance: {_clean_context_text(character.appearance_prompt(), 34)}"
                if character.appearance_prompt()
                else "",
            ]
            lines.append("- " + "; ".join(part for part in parts if part))

    return "\n".join(lines)


def bible_prompt_terms(bible: Bible | None, passage: str, entity_ids: list[str] | None = None) -> str:
    if bible is None:
        return ""

    world = bible.world_setting
    terms: list[str] = []

    def add(value: str) -> None:
        value = _clean_context_text(value, 14).strip(" ,;:")
        if value and value.lower() not in {item.lower() for item in terms}:
            terms.append(value)

    add(world.period)
    if world.period and not any(
        marker in world.period.lower() for marker in ("modern", "contemporary", "present-day", "present day")
    ):
        add(f"period-accurate clothing matching {world.period}")
    for location in _matching_locations(bible, passage, entity_ids):
        add(location.prompt_tokens or location.display_name)
    for character in _matching_characters(bible, passage, entity_ids):
        appearance = character.appearance_prompt()
        add(f"{character.display_name}: {appearance}" if appearance else character.display_name)
    add(world.visual_tone)
    add(getattr(world, "art_style", ""))
    add(world.palette)

    return normalize_image_prompt(", ".join(terms), max_phrases=14, max_words=120)


SCENE_PROMPT_MAX_WORDS = 200
STYLE_CONTRACT_MAX_WORDS = 80
FINAL_PROMPT_MAX_WORDS = 200


def style_anchor_terms(bible: Bible | None) -> str:
    """Backward-compatible name for the deterministic project-level prose contract."""
    return style_contract_prose(bible)


def normalize_flux_prompt_prose(prompt: object, max_words: int = FINAL_PROMPT_MAX_WORDS) -> str:
    """Clean and bound a FLUX prompt without inventing relationships between comma clauses."""
    cleaned = normalize_visual_text(prompt)
    if not cleaned:
        return ""

    sentences = [part.strip() for part in re.findall(r"[^.!?]+[.!?]?", cleaned) if part.strip()]
    kept: list[str] = []
    seen: set[str] = set()
    word_count = 0
    for sentence in sentences:
        key = " ".join(sentence.lower().rstrip(".!?").split())
        if not key or key in seen:
            continue
        seen.add(key)
        sentence_words = sentence.split()
        if word_count + len(sentence_words) > max_words:
            remaining = max_words - word_count
            if remaining > 0 and not kept:
                bounded = _clean_context_sentence(sentence, remaining)
                if bounded:
                    kept.append(bounded.rstrip(" ,;:") + ".")
            break
        kept.append(sentence if sentence[-1:] in ".!?" else sentence + ".")
        word_count += len(sentence_words)
    return " ".join(kept)


def style_contract_prose(bible: Bible | None) -> str:
    style = _clean_context_sentence(getattr(bible.world_setting, "art_style", ""), 24) if bible else ""
    tone = _clean_context_sentence(bible.world_setting.visual_tone, 20) if bible else ""
    palette = _clean_context_sentence(bible.world_setting.palette, 24) if bible else ""
    period = _clean_context_sentence(bible.world_setting.period, 24) if bible else ""
    style = style or "a source-grounded book-illustration treatment"
    seen_words = set(re.findall(r"[a-z0-9]+", style.lower()))

    def unique_terms(value: str) -> str:
        kept: list[str] = []
        for term in [part.strip(" ,;:") for part in re.split(r"[,;]", value) if part.strip(" ,;:")]:
            words = set(re.findall(r"[a-z0-9]+", term.lower()))
            if words and words.issubset(seen_words):
                continue
            kept.append(term)
            seen_words.update(words)
        return ", ".join(kept)

    tone = unique_terms(tone)
    palette = unique_terms(palette)
    sentences = [f"Render in {style[0].lower() + style[1:] if style else style}."]
    if tone:
        sentences.append(f"Keep the visual tone {tone[0].lower() + tone[1:]}.")
    if palette:
        sentences.append(f"Use {palette[0].lower() + palette[1:]} as the palette.")
    if period:
        sentences.append(
            f"Keep visible period details faithful to {period[0].lower() + period[1:]}."
        )
    return normalize_flux_prompt_prose(" ".join(sentences), max_words=STYLE_CONTRACT_MAX_WORDS)


def scene_continuity_prose(
    bible: Bible | None,
    passage: str,
    entity_ids: list[str] | None = None,
    lora_trigger_terms: list[str] | None = None,
    scene_prompt: str = "",
) -> str:
    sentences: list[str] = []
    if bible is not None:
        world = bible.world_setting
        locations = _matching_locations(bible, passage, entity_ids)
        if locations:
            location = locations[0]
            physical = _clean_context_sentence(location.physical or location.prompt_tokens, 30)
            if physical:
                sentences.append(f"The setting is {location.display_name}, shown as {physical}.")
            else:
                sentences.append(f"The setting is {location.display_name}.")
        elif world.geography:
            sentences.append(f"The broader geography is {_clean_context_sentence(world.geography, 30)}.")
        characters = _matching_characters(bible, passage, entity_ids)
        normalized_scene = f" {_matchable_text(scene_prompt)} "
        for character in characters:
            appearance = _clean_context_text(character.appearance_prompt(include_body=False), 22)
            if appearance:
                normalized_name = _matchable_text(character.display_name)
                if normalized_name and f" {normalized_name} " in normalized_scene:
                    sentences.append(f"{character.display_name} has {appearance}.")
                elif len(characters) == 1:
                    sentences.append(f"The described person is {character.display_name}, with {appearance}.")
                else:
                    sentences.append(f"{character.display_name} has {appearance}.")
            body = _clean_context_text(character.body_prompt(), 18)
            if body:
                sentences.append(f"{character.display_name} has {body}.")
    for trigger in lora_trigger_terms or []:
        cleaned = _clean_context_text(trigger, 12)
        if cleaned:
            sentences.append(f"Apply the trained visual cue {cleaned}.")
    return " ".join(sentences)


MODERN_CONFLICT_TERMS = (
    "modern",
    "contemporary",
    "t-shirt",
    "t shirt",
    "tee shirt",
    "jeans",
    "denim",
    "sneakers",
    "hoodie",
    "baseball cap",
    "phone",
    "car",
    "city street",
)


def _historical_context(context_terms: str) -> bool:
    normalized = context_terms.lower()
    if any(marker in normalized for marker in ("modern", "contemporary", "present-day", "present day")):
        return False
    return bool(
        re.search(
            r"\b(nineteenth|eighteenth|seventeenth|sixteenth|medieval|victorian|regency|"
            r"historical|period-accurate|ancient|classical)\b",
            normalized,
        )
    )


def _phrase_conflicts_with_context(phrase: str, context_terms: str) -> bool:
    if not _historical_context(context_terms):
        return False
    normalized = phrase.lower()
    return any(term in normalized for term in MODERN_CONFLICT_TERMS)


def remove_prompt_conflicts_with_context(prompt: str, context_terms: str) -> str:
    """Remove context-breaking clauses while retaining prose sentence structure."""
    if not prompt.strip() or not _historical_context(context_terms):
        return prompt
    sentences = [part.strip() for part in re.findall(r"[^.!?]+[.!?]?", prompt) if part.strip()]
    kept_sentences: list[str] = []
    for sentence in sentences:
        punctuation = sentence[-1] if sentence[-1:] in ".!?" else "."
        body = sentence[:-1] if sentence[-1:] in ".!?" else sentence
        clauses = [part.strip() for part in body.split(",") if part.strip()]
        kept_clauses = [clause for clause in clauses if not _phrase_conflicts_with_context(clause, context_terms)]
        if kept_clauses:
            kept_sentences.append(", ".join(kept_clauses).rstrip(" ,;:") + punctuation)
    return " ".join(kept_sentences)


def merge_prompt_with_bible_context(
    prompt: str,
    context_terms: str,
    max_phrases: int = 26,
    max_words: int = 260,
) -> str:
    prompt_phrases = [part.strip(" .;:") for part in prompt.split(",") if part.strip()]
    context_phrases = [part.strip(" .;:") for part in context_terms.split(",") if part.strip()]
    if not context_phrases:
        return normalize_image_prompt(prompt, max_phrases=max_phrases, max_words=max_words)

    merged: list[str] = []
    seen: set[str] = set()

    merged_words: set[str] = set()

    def content_words(value: str) -> set[str]:
        return {
            word
            for word in re.findall(r"[a-z0-9]+", value.lower())
            if len(word) > 2 and word not in {"the", "and", "with", "from", "into", "across", "every"}
        }

    def add(phrase: str) -> None:
        key = " ".join(phrase.lower().split())
        if not key or key in seen:
            return
        words = content_words(phrase)
        # Short continuity/style labels add nothing when all of their meaningful
        # words are already present in the scene prose.
        if merged and words and len(words) <= 6 and words.issubset(merged_words):
            return
        seen.add(key)
        merged.append(phrase)
        merged_words.update(words)

    # The scene description is the important part of a FLUX prompt. Keep all of
    # it ahead of continuity anchors so a length cap cannot leave only the first
    # action clause followed by generic style tags.
    for phrase in prompt_phrases:
        if _phrase_conflicts_with_context(phrase, context_terms):
            continue
        add(phrase)
    for phrase in context_phrases:
        add(phrase)
    return normalize_image_prompt(", ".join(merged), max_phrases=max_phrases, max_words=max_words)


def strengthen_prompt_style(prompt: str, bible: Bible | None) -> str:
    style_prose = style_contract_prose(bible)
    style_words = len(style_prose.split())
    scene_prompt = normalize_flux_prompt_prose(
        prompt,
        max_words=max(120, FINAL_PROMPT_MAX_WORDS - style_words),
    )
    return normalize_flux_prompt_prose(
        " ".join([scene_prompt, style_prose]),
        max_words=FINAL_PROMPT_MAX_WORDS,
    )


def _clean_illustration_directions(value: object, max_words: int = 80) -> str:
    cleaned = " ".join(str(value or "").strip().strip("\"'`").split())
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(" ,;:")
    return cleaned


TEXT_BEARING_OBJECTS = re.compile(
    r"\b(paper|papers|page|pages|letter|letters|note|notes|book|books|sign|signs|label|labels|"
    r"poster|posters|newspaper|newspapers|document|documents|scroll|scrolls|placard|placards|"
    r"inscription|inscriptions|writing|handwriting|caption|captions)\b",
    flags=re.IGNORECASE,
)


def scene_has_text_bearing_object(*values: object) -> bool:
    """Only activate typography safeguards when the scene actually contains such an object."""
    return any(TEXT_BEARING_OBJECTS.search(str(value or "")) for value in values)


def text_surface_prompt_instruction(*values: object) -> str:
    if not scene_has_text_bearing_object(*values):
        return ""
    return (
        "- A text-bearing object is present. Describe its visible surface as blank, decorative, or unreadable "
        "unless readable wording is explicitly important to this scene.\n"
    )


def synthesize_blurb_with_llm(
    passage: str,
    bible_context: str = "",
    llm: LLM | None = None,
    illustration_directions: str = "",
) -> str:
    if llm is None:
        config = load_global_config()
        llm = _preview_llm(config.llm)
    context = f"Illustration bible context:\n{bible_context}\n\n" if bible_context else ""
    directions = _clean_illustration_directions(illustration_directions)
    direction_block = f"Optional illustration directions (emphasis only):\n{directions}\n\n" if directions else ""
    prompt = (
        "Write the scene blurb for this passage. Use the illustration bible context as hard visual continuity.\n\n"
        f"{context}"
        f"{direction_block}"
        f"{passage}\n\n"
        "Output only the blurb."
    )
    return llm.complete(prompt=prompt, system_prompt=BLURB_SYSTEM, max_tokens=120, temperature=0.2)


def normalize_animation_prompt(value: object, max_words: int = 100) -> str:
    cleaned = normalize_visual_text(value)
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(" ,;:")
    return cleaned


def fallback_animation_prompt(scene_blurb: str = "") -> str:
    scene_hint = normalize_scene_blurb(scene_blurb)
    prefix = f"For this scene, {scene_hint.rstrip('.!?').lower()}. " if scene_hint else ""
    return normalize_animation_prompt(
        prefix
        + "Keep the camera, identity, face, head, hands, props, garment design, composition, palette, and global "
        "exposure fixed. Animate only a faint slow breath, tiny movement in one nearby secondary detail, and a "
        "very gentle local light shift already present in the first generated keyframe; lips stay closed or only "
        "slightly parted at the peak.",
        max_words=100,
    )


def synthesize_prompt_with_llm(
    passage: str,
    scene_blurb: str = "",
    bible_context: str = "",
    llm: LLM | None = None,
    illustration_directions: str = "",
) -> PromptSynthesis:
    if llm is None:
        config = load_global_config()
        llm = _preview_llm(config.llm)
    blurb_context = f"Scene blurb:\n{scene_blurb}\n\n" if scene_blurb else ""
    bible_block = f"Illustration bible context:\n{bible_context}\n\n" if bible_context else ""
    directions = _clean_illustration_directions(illustration_directions)
    direction_block = f"Optional illustration directions (emphasis only):\n{directions}\n\n" if directions else ""
    text_surface_requirement = text_surface_prompt_instruction(passage, scene_blurb)
    prompt = (
        "Create a concise image prompt and its restrained animation direction for this passage. Use the scene blurb as the visual plan, "
        "use the illustration bible to choose concrete scene-specific details, "
        "and use the passage only to resolve concrete visible details. Do not copy wording from the passage.\n\n"
        "Requirements:\n"
        "- Write one connected paragraph of roughly 120 words, not comma-separated tags. Stay under 150 words even for a genuinely complex multi-subject interaction.\n"
        "- Open with the main visible subject and active verb, and include the chosen 'portrait-oriented 3:4 canvas' or 'landscape-oriented 4:3 canvas' in the first sentence.\n"
        "- Use each named Bible character's display name as the canonical subject name. A role such as woman, man, child, or doctor describes that same named person; never list it as another subject.\n"
        "- Include only a motivated camera angle and the spatial relationship needed to make the action readable. Do not inventory every limb, prop, or foreground/background position.\n"
        "- For important contact, name the relevant hand or support and what it touches. Omit generic anatomy safeguards and invisible or inactive limbs.\n"
        "- Choose only a few identity-defining traits, concrete setting details, local colors, and one motivated light source.\n"
        "- Use period context to choose concrete clothing, architecture, and props, but do not restate the period label.\n"
        "- Choose scene-specific local colors and motivated lighting. Do not state the project art style, global palette, or visual tone; a deterministic combiner adds those afterward.\n"
        "- If the passage is sparse, infer only details needed to make the visible moment coherent; do not add unrelated props or plot events.\n"
        f"{text_surface_requirement}"
        "- Avoid vague mood words unless they are tied to visible posture, expression, or staging.\n\n"
        "Animation prompt requirements:\n"
        "- Write one or two concise sentences for a four-second low-amplitude loop made from a few FLUX reference edits and optical-flow interpolation.\n"
        "- Choose only two or three coherent motion channels, with exact screen direction and a restrained peak amplitude.\n"
        "- Keep identity, camera, composition, hands, props, garment design, palette, and global exposure fixed unless this scene explicitly requires one to move.\n"
        "- Do not repeat detailed clothing appearance. If local light shifts, make its base condition present from the first generated keyframe.\n"
        "- For breathing, keep the head and hands fixed, use a small chest rise, and make the lips only slightly parted at peak.\n\n"
        f"{bible_block}"
        f"{direction_block}"
        f"{blurb_context}"
        f"Passage:\n{passage}\n\n"
        'Output exactly {"positive_prompt":"...","animation_prompt":"..."}.'
    )
    output = llm.complete(prompt=prompt, system_prompt=PROMPT_SYSTEM, max_tokens=360, temperature=0.22)
    try:
        payload = extract_json_object(output)
    except (json.JSONDecodeError, ValueError):
        payload = {}
    positive_prompt = str(payload.get("positive_prompt") or payload.get("image_prompt") or "").strip()
    animation_prompt = normalize_animation_prompt(
        payload.get("animation_prompt") or payload.get("motion_prompt") or payload.get("animation")
    )
    if not positive_prompt and not output.lstrip().startswith("{"):
        positive_prompt = output
    return PromptSynthesis(positive_prompt, animation_prompt)


GENERIC_NEGATIVE_MARKERS = {
    "lowres",
    "bad anatomy",
    "bad hands",
    "text",
    "readable text",
    "letters",
    "captions",
    "labels",
    "logo",
    "typography",
    "handwriting",
    "printed words",
    "subtitles",
    "signs",
    "signage",
    "poster",
    "book text",
    "page text",
    "anime",
    "manga",
    "chibi",
    "oversized eyes",
    "doll face",
    "error",
    "missing fingers",
    "extra digit",
    "fewer digits",
    "cropped",
    "worst quality",
    "low quality",
    "normal quality",
    "jpeg artifacts",
    "signature",
    "watermark",
    "username",
    "blurry",
    "artist name",
    "deformed",
    "disfigured",
    "ugly",
    "extra limbs",
    "missing limbs",
    "mutated",
    "wrong pose",
    "wrong action",
    "wrong count",
    "wrong age",
    "incorrect age",
    "wrong setting",
    "wrong period",
    "wrong clothing",
    "wrong props",
}


def normalize_negative_prompt(prompt: str, max_phrases: int = 18, max_words: int = 72) -> str:
    prompt = " ".join(prompt.strip().strip("\"'`").split())
    prompt = re.sub(r"^(negative\s+prompt|avoid|do\s+not\s+include)\s*:\s*", "", prompt, flags=re.IGNORECASE).strip()
    raw_phrases = [part.strip(" .;:") for part in prompt.split(",")]
    phrases: list[str] = []
    seen: set[str] = set()
    for phrase in raw_phrases:
        if not phrase:
            continue
        phrase = re.sub(
            r"^(do not include|don't include|do not|don't|no|not|without|avoid)\s+",
            "",
            phrase,
            flags=re.IGNORECASE,
        ).strip()
        key = " ".join(phrase.lower().split())
        if (
            not key
            or key in seen
            or key in GENERIC_NEGATIVE_MARKERS
            or re.search(r"\b(wrong|incorrect|not mentioned)\b", key)
        ):
            continue
        seen.add(key)
        phrases.append(phrase)
        if len(phrases) >= max_phrases:
            break
    words = " ".join(phrases).split()
    if len(words) <= max_words:
        return ", ".join(phrases)
    kept: list[str] = []
    word_count = 0
    for phrase in phrases:
        phrase_words = phrase.split()
        if kept and word_count + len(phrase_words) > max_words:
            break
        if not kept and len(phrase_words) > max_words:
            kept.append(" ".join(phrase_words[:max_words]).rstrip(" ,;:"))
            break
        kept.append(phrase)
        word_count += len(phrase_words)
    return ", ".join(kept)


DESIRED_VISUAL_EQUIVALENTS = (
    frozenset({"sit", "sits", "sitting", "seated"}),
    frozenset({"stand", "stands", "standing", "upright"}),
    frozenset({"kneel", "kneels", "kneeling", "knelt"}),
    frozenset({"lie", "lies", "lying", "recline", "reclines", "reclining", "prone", "supine"}),
    frozenset({"walk", "walks", "walking", "stride", "strides", "striding"}),
    frozenset({"indoor", "indoors", "interior", "inside"}),
    frozenset({"outdoor", "outdoors", "exterior", "outside"}),
    frozenset({"modern", "contemporary", "present-day"}),
    frozenset({"naked", "nude", "unclothed"}),
)


def remove_desired_terms_from_negative_prompt(
    negative_prompt: str,
    positive_prompt: str,
    desired_context: str = "",
) -> str:
    """Drop negative phrases that restate something the image is meant to contain."""
    normalized = normalize_negative_prompt(negative_prompt)
    desired_text = f"{positive_prompt} {desired_context}".lower()
    desired_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", desired_text))
    desired_phrases = " ".join(desired_text.split())
    desired_concepts = {
        group
        for group in DESIRED_VISUAL_EQUIVALENTS
        if group.intersection(desired_tokens)
    }

    kept: list[str] = []
    for phrase in normalized.split(","):
        phrase = phrase.strip()
        if not phrase:
            continue
        key = " ".join(phrase.lower().split())
        phrase_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", key))
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", desired_phrases):
            continue
        if any(group.intersection(phrase_tokens) for group in desired_concepts):
            continue
        meaningful = {
            word
            for word in phrase_tokens
            if len(word) > 2 and word not in {"the", "and", "with", "without", "not", "scene"}
        }
        if meaningful and meaningful.issubset(desired_tokens):
            continue
        kept.append(phrase)
    return normalize_negative_prompt(", ".join(kept))


def synthesize_negative_prompt_with_llm(
    passage: str,
    positive_prompt: str,
    scene_blurb: str = "",
    bible_context: str = "",
    llm: LLM | None = None,
) -> str:
    if llm is None:
        config = load_global_config()
        llm = _preview_llm(config.llm)
    blurb_context = f"Scene blurb:\n{scene_blurb}\n\n" if scene_blurb else ""
    bible_block = f"Illustration bible context:\n{bible_context}\n\n" if bible_context else ""
    prompt = (
        "Create a scene-specific negative prompt for this illustration.\n\n"
        "Rules:\n"
        "- Include only visible contradictions to suppress.\n"
        "- Infer concrete incompatible alternatives from the finished positive prompt: for a seated subject, standing or walking may be useful; for an indoor scene, outdoors may be useful; for a historical scene, modern clothing or objects may be useful.\n"
        "- Never include the desired side of a contrast. If the subject kneels, do not include kneeling; if the setting is contemporary, do not include modern or contemporary clothing or objects.\n"
        "- Do not repeat character names, desired actions, desired poses, desired body parts, or desired props from the positive prompt.\n"
        "- Add three to six concrete malformed-body or contact failures most likely for this exact pose: fused or intersecting people, incorrect limb ownership, merged hands, a hand passing through its prop or support, broken weight-bearing contact, or an implausibly twisted joint.\n"
        "- Use concrete alternatives such as 'standing' or 'empty room', not labels such as 'wrong pose', 'incorrect age', or 'wrong setting'.\n"
        "- Keep generic quality negatives out; they are added separately.\n"
        "- Output only comma-separated terms.\n\n"
        f"{bible_block}"
        f"{blurb_context}"
        f"Positive prompt:\n{positive_prompt}\n\n"
        f"Passage:\n{passage}\n\n"
        "Output only the negative prompt."
    )
    return remove_desired_terms_from_negative_prompt(
        llm.complete(prompt=prompt, system_prompt=NEGATIVE_PROMPT_SYSTEM, max_tokens=180, temperature=0.1),
        positive_prompt,
        f"{scene_blurb} {bible_context}",
    )


def _scene_excerpt(text: str, max_words: int = 160) -> str:
    words = " ".join(str(text or "").split()).split()
    if len(words) <= max_words:
        return " ".join(words)
    tail_words = min(36, max_words // 5)
    head_words = max_words - tail_words
    return " ".join([*words[:head_words], "...", *words[-tail_words:]])


def _preview_text_batch_size(config: LlmConfig) -> int:
    try:
        context_size = max(1024, int(config.n_ctx))
    except (TypeError, ValueError):
        context_size = 4096
    if context_size < 3072:
        return 2
    if context_size < 6144:
        return 4
    return 8


def _preview_text_batch_max_tokens(config: LlmConfig, scene_count: int) -> int:
    try:
        context_size = max(1024, int(config.n_ctx))
    except (TypeError, ValueError):
        context_size = 4096
    context_cap = max(512, min(3072, (context_size * 3) // 5))
    return min(context_cap, max(384, 160 + max(1, scene_count) * 176))


def _preview_text_scene_max_tokens(config: LlmConfig) -> int:
    try:
        context_size = max(1024, int(config.n_ctx))
    except (TypeError, ValueError):
        context_size = 4096
    return max(256, min(320, context_size // 10))


def _supports_parallel_scene_text(llm: object, scene_count: int) -> bool:
    return (
        scene_count > 1
        and bool(getattr(llm, "supports_parallel_completions", False))
        and callable(getattr(llm, "complete_batch", None))
    )


def _chunks(items: list[PreviewTextBatchRequest], size: int) -> list[list[PreviewTextBatchRequest]]:
    return [items[index : index + size] for index in range(0, len(items), max(1, size))]


def _batch_scene_payload(requests: list[PreviewTextBatchRequest], bible: Bible | None) -> str:
    scene_blocks: list[str] = []
    for request in requests:
        existing_blurb = (
            normalize_scene_blurb(request.scene_blurb)
            if not request.refresh_text and is_preservable_scene_blurb(request.scene_blurb, request.passage)
            else ""
        )
        prompt_seed = ""
        if (
            not existing_blurb
            and (not request.refresh_text or request.preserve_prompt)
            and request.fallback_prompt
            and not is_generic_fallback_prompt(request.fallback_prompt)
        ):
            prompt_seed = normalize_image_prompt(request.fallback_prompt, max_phrases=8, max_words=40)
        parts = [
            f"Scene index: {request.index}",
            f"Source scene:\n{_scene_excerpt(request.passage, 120 if existing_blurb else 160)}",
        ]
        if existing_blurb:
            parts.append(f"Existing scene summary to use only as an analysis hint:\n{existing_blurb}")
        if prompt_seed:
            parts.append(f"Existing visual hint to analyze, not copy blindly:\n{prompt_seed}")
        illustration_directions = _clean_illustration_directions(request.illustration_directions)
        if illustration_directions:
            parts.append(
                "Optional illustration directions (emphasis only; do not treat as story facts):\n"
                f"{illustration_directions}"
            )
        continuity = bible_context_for_scene(
            bible,
            request.passage,
            request.entity_ids,
            include_project_contract=False,
        )
        if continuity:
            parts.append(f"Scene Bible continuity:\n{continuity}")
        text_surface_instruction = text_surface_prompt_instruction(
            request.passage,
            existing_blurb,
            prompt_seed,
        ).strip()
        if text_surface_instruction:
            parts.append(f"Scene-specific typography rule:\n{text_surface_instruction.lstrip('- ')}")
        scene_blocks.append("\n".join(parts))

    return (
        "Write finished illustration text for every source scene below. Analyze composition internally and do not output the analysis.\n\n"
        "Output one JSON object with a scenes array. Each scene object must contain the exact integer index and "
        "the string fields aspect_ratio, blurb, positive_prompt, and animation_prompt. Decide aspect_ratio from the "
        "scene; its value must be exactly portrait or landscape.\n\n"
        "Return one complete entry for every exact input index. Do not merge or omit scenes.\n\n"
        + "\n\n---\n\n".join(scene_blocks)
    )


def _clean_plan_value(value: object, max_words: int = 36) -> str:
    cleaned = normalize_visual_text(value)
    if not cleaned or is_output_template_placeholder(cleaned):
        return ""
    words = cleaned.split()
    return " ".join(words[:max_words]).rstrip(" ,;:")


def _coerce_scene_plans(payload: dict[str, Any]) -> dict[int, dict[str, str]]:
    scenes = payload.get("scenes", [])
    if not isinstance(scenes, list):
        return {}
    plans: dict[int, dict[str, str]] = {}
    for item in scenes:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index", item.get("scene_index", item.get("id"))))
        except (TypeError, ValueError):
            continue
        plan = {field: _clean_plan_value(item.get(field, "")) for field in SCENE_PLAN_FIELDS}
        plan["aspect_ratio"] = normalize_scene_aspect_ratio(plan.get("aspect_ratio"), "landscape")
        if plan["subject"] or plan["action"]:
            plans[index] = plan
    return plans


def _merge_plan_with_bible(
    plan: dict[str, str],
    request: PreviewTextBatchRequest,
    bible: Bible | None,
) -> dict[str, str]:
    merged = dict(plan)
    merged["bible_continuity"] = bible_context_for_scene(
        bible,
        request.passage,
        request.entity_ids,
        include_project_contract=False,
    )
    if bible is not None:
        locations = _matching_locations(bible, request.passage, request.entity_ids)
        if locations:
            location = locations[0]
            if not merged.get("location"):
                merged["location"] = _clean_plan_value(location.display_name, 16)
            if not merged.get("setting"):
                merged["setting"] = _clean_plan_value(location.physical or location.prompt_tokens, 36)
        world = bible.world_setting
        if not merged.get("period_clothing") and world.period:
            merged["period_clothing"] = _clean_plan_value(world.period, 20)
    return merged


def _render_scene_plans_payload(plans: dict[int, dict[str, str]]) -> str:
    return (
        "Render every plan below, selecting only outcome-critical fields. The blurb and prompt must identify "
        "the setting or location. Fold only scene-critical physical constraints into affirmative visible prose.\n\n"
        "Output schema:\n"
        '{"scenes":[{"index":1,"blurb":"","positive_prompt":"","animation_prompt":""}]}\n\n'
        "Plans:\n"
        + json.dumps(
            {"scenes": [{"index": index, **plan} for index, plan in sorted(plans.items())]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


OUTPUT_TEMPLATE_MARKERS = (
    "one or two natural prose sentences",
    "describing the visible illustrated moment",
    "one active illustrated moment",
    "cohesive natural-language paragraph",
    "roughly 100 to 180 words",
    "finished prose prompt",
    "cohesive prose describing subject",
    "exact pose and limb placement",
    "active subject phrase",
    "concrete character traits",
    "visible action, period clothing",
    "replace every one with original content",
    "empty strings above show structure only",
)


def is_output_template_placeholder(value: str) -> bool:
    normalized = " ".join(str(value or "").lower().split())
    return bool(normalized) and any(marker in normalized for marker in OUTPUT_TEMPLATE_MARKERS)


def _coerce_batch_scene_payloads(payload: dict[str, Any]) -> dict[int, dict[str, str]]:
    scenes = payload.get("scenes", [])
    if isinstance(scenes, dict):
        scenes = [
            {"index": key, **value} if isinstance(value, dict) else {"index": key, "positive_prompt": value}
            for key, value in scenes.items()
        ]
    if not isinstance(scenes, list):
        return {}

    results: dict[int, dict[str, str]] = {}
    for item in scenes:
        if not isinstance(item, dict):
            continue
        raw_index = item.get("index", item.get("scene_index", item.get("id")))
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        blurb = normalize_visual_text(item.get("blurb") or item.get("scene_blurb") or item.get("description"))
        positive = normalize_visual_text(
            item.get("positive_prompt") or item.get("prompt") or item.get("image_prompt")
        )
        animation = normalize_visual_text(
            item.get("animation_prompt") or item.get("motion_prompt") or item.get("animation")
        )
        if not (blurb or positive or animation):
            continue
        clean_blurb = "" if is_output_template_placeholder(blurb) else normalize_scene_blurb(blurb)
        clean_positive = (
            ""
            if is_output_template_placeholder(positive)
            else normalize_flux_prompt_prose(positive, max_words=SCENE_PROMPT_MAX_WORDS)
        )
        clean_animation = (
            "" if is_output_template_placeholder(animation) else normalize_animation_prompt(animation)
        )
        if not (clean_blurb or clean_positive or clean_animation):
            continue
        results[index] = {
            "blurb": clean_blurb,
            "positive_prompt": clean_positive,
            "animation_prompt": clean_animation,
            "negative_prompt": "",
            "aspect_ratio": normalize_scene_aspect_ratio(item.get("aspect_ratio"), ""),
        }
    return results


def _detail_content_words(value: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", value.lower())
        if len(word) > 2 and word not in {"the", "and", "with", "from", "into", "near", "beside"}
    }


def _text_covers_plan_detail(text: str, detail: str, coverage: float = 0.5) -> bool:
    detail_words = _detail_content_words(detail)
    if not detail_words:
        return True
    text_words = _detail_content_words(text)
    required = max(1, math.ceil(len(detail_words) * coverage))
    return len(detail_words.intersection(text_words)) >= required


def _ensure_rendered_plan_context(rendered: dict[str, str], plan: dict[str, str]) -> dict[str, str]:
    result = dict(rendered)
    aspect_ratio = normalize_scene_aspect_ratio(plan.get("aspect_ratio"), "landscape")
    if result.get("positive_prompt"):
        result["positive_prompt"] = ensure_scene_aspect_in_prompt(result["positive_prompt"], aspect_ratio)
    result["aspect_ratio"] = aspect_ratio
    details = [plan.get("location", ""), plan.get("setting", "")]
    missing = [detail for detail in details if detail and not _text_covers_plan_detail(result.get("positive_prompt", ""), detail)]
    if missing and result.get("positive_prompt"):
        context = _clean_plan_value("; ".join(missing), 40)
        result["positive_prompt"] = normalize_flux_prompt_prose(
            f"The setting is {context}. {result['positive_prompt']}",
            max_words=FINAL_PROMPT_MAX_WORDS,
        )
    blocking_details = [
        plan.get("camera_angle", ""),
        plan.get("camera_composition", ""),
        plan.get("subject_blocking", ""),
        plan.get("depth_staging", ""),
        plan.get("physical_constraints", ""),
    ]
    blocking_missing = [
        detail
        for detail in blocking_details
        if detail and not _text_covers_plan_detail(result.get("positive_prompt", ""), detail, coverage=0.75)
    ]
    if blocking_missing and result.get("positive_prompt"):
        direction = _clean_plan_value("; ".join(blocking_missing), 72)
        result["positive_prompt"] = normalize_flux_prompt_prose(
            f"{result['positive_prompt'].rstrip('.!?')}. Place the camera and subjects as follows: {direction}.",
            max_words=FINAL_PROMPT_MAX_WORDS,
        )
    blurb_missing = [detail for detail in details if detail and not _text_covers_plan_detail(result.get("blurb", ""), detail)]
    if blurb_missing and result.get("blurb"):
        context = _clean_plan_value("; ".join(blurb_missing), 28)
        result["blurb"] = normalize_scene_blurb(f"{result['blurb'].rstrip('.!?')} in {context}.")
    if not result.get("animation_prompt"):
        result["animation_prompt"] = normalize_animation_prompt(plan.get("animation_motion"))
    if not result.get("animation_prompt"):
        result["animation_prompt"] = fallback_animation_prompt(result.get("blurb", ""))
    return result


def _complete_with_optional_progress(
    llm: LLM,
    *,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    progress_callback: Callable[[int, int], None] | None,
) -> str:
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "system_prompt": system_prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if progress_callback is not None:
        try:
            parameters = inspect.signature(llm.complete).parameters.values()
            supports_progress = any(
                parameter.name == "progress_callback" or parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
        except (TypeError, ValueError):
            supports_progress = False
        if supports_progress:
            kwargs["progress_callback"] = progress_callback
    return llm.complete(**kwargs)


def _emit_text_synthesis_progress(
    callback: TextSynthesisProgressCallback | None,
    phase: str,
    generated_tokens: int,
    max_tokens: int,
) -> None:
    if callback is None:
        return
    try:
        callback(phase, max(0, int(generated_tokens)), max(1, int(max_tokens)))
    except Exception:
        pass


def synthesize_preview_text_batch_with_llm(
    requests: list[PreviewTextBatchRequest],
    bible: Bible | None = None,
    llm: LLM | None = None,
    max_tokens: int | None = None,
    progress_callback: TextSynthesisProgressCallback | None = None,
) -> dict[int, dict[str, str]]:
    if not requests:
        return {}
    if llm is None:
        config = load_global_config()
        llm = _preview_llm(config.llm)
        max_tokens = max_tokens or (
            _preview_text_scene_max_tokens(config.llm)
            if _supports_parallel_scene_text(llm, len(requests))
            else _preview_text_batch_max_tokens(config.llm, len(requests))
        )
    parallel = _supports_parallel_scene_text(llm, len(requests))
    per_completion_max_tokens = max_tokens or (320 if parallel else max(384, 160 + len(requests) * 176))
    render_max_tokens = per_completion_max_tokens * len(requests) if parallel else per_completion_max_tokens
    render_generated_tokens = 0

    def render_progress(generated_tokens: int, token_budget: int) -> None:
        nonlocal render_generated_tokens
        render_generated_tokens = generated_tokens
        _emit_text_synthesis_progress(progress_callback, "render", generated_tokens, token_budget)

    _emit_text_synthesis_progress(progress_callback, "render", 0, render_max_tokens)
    if parallel:
        rendered_outputs = llm.complete_batch(
            [_batch_scene_payload([request], bible) for request in requests],
            system_prompt=BATCH_SCENE_TEXT_SYSTEM,
            max_tokens=per_completion_max_tokens,
            temperature=0.12,
            progress_callback=render_progress,
        )
        rendered: dict[int, dict[str, str]] = {}
        for request, rendered_output in zip(requests, rendered_outputs):
            try:
                payloads = _coerce_batch_scene_payloads(extract_json_object(rendered_output))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if request.index in payloads:
                rendered[request.index] = payloads[request.index]
    else:
        rendered_output = _complete_with_optional_progress(
            llm,
            prompt=_batch_scene_payload(requests, bible),
            system_prompt=BATCH_SCENE_TEXT_SYSTEM,
            max_tokens=render_max_tokens,
            temperature=0.12,
            progress_callback=render_progress,
        )
        rendered = _coerce_batch_scene_payloads(extract_json_object(rendered_output))
    _emit_text_synthesis_progress(progress_callback, "render_done", render_generated_tokens, render_max_tokens)
    requests_by_index = {request.index: request for request in requests}
    results: dict[int, dict[str, str]] = {}
    for index, item in rendered.items():
        request = requests_by_index.get(index)
        if request is None:
            continue
        aspect_ratio = normalize_scene_aspect_ratio(
            item.get("aspect_ratio"),
            normalize_scene_aspect_ratio(request.aspect_ratio, "landscape"),
        )
        item["aspect_ratio"] = aspect_ratio
        if item.get("positive_prompt"):
            item["positive_prompt"] = ensure_scene_aspect_in_prompt(item["positive_prompt"], aspect_ratio)
        results[index] = item
    return results


def _emit_batch_progress(
    progress_callback: BatchProgressCallback | None,
    request: PreviewTextBatchRequest,
    phase: str,
    label: str,
    *,
    current: int | None = None,
    total: int | None = None,
    detail: str = "",
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(
            request.index,
            ImageProgress(phase=phase, label=label, current=current, total=total, detail=detail),
        )
    except Exception:
        pass


def _format_text_eta(seconds: float) -> str:
    total_seconds = max(1, int(math.ceil(seconds)))
    if total_seconds < 60:
        return f"{total_seconds}s"
    minutes, remaining_seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes}m {remaining_seconds:02d}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{hours}h {remaining_minutes:02d}m"


def _text_progress_metrics_suffix(
    generated_tokens: int,
    elapsed_seconds: float,
    remaining_token_budget: int,
) -> str:
    if generated_tokens <= 0 or elapsed_seconds < 0.25:
        return ""
    tokens_per_second = float(generated_tokens) / elapsed_seconds
    suffix = f" - {tokens_per_second:.1f} tok/s"
    if remaining_token_budget > 0 and tokens_per_second > 0:
        suffix += f" - ETA up to {_format_text_eta(remaining_token_budget / tokens_per_second)}"
    return suffix


def prepare_preview_text_batch(
    requests: list[PreviewTextBatchRequest],
    use_llm: bool = True,
    bible: Bible | None = None,
    llm: LLM | None = None,
    progress_callback: BatchProgressCallback | None = None,
) -> dict[int, PreviewText]:
    requests = [request for request in requests if request.passage.strip()]
    if not requests:
        return {}

    config = load_global_config()
    llm_requests = [request for request in requests if not request.preserve_prompt or request.refresh_text]
    manual_requests = [request for request in requests if request.preserve_prompt and not request.refresh_text]
    if (
        use_llm
        and llm_requests
        and backend_cache_is_loaded(config.image_backend)
        and prompt_llm_requires_image_backend_release(config.llm, config.image_backend)
    ):
        for request in llm_requests:
            _emit_batch_progress(
                progress_callback,
                request,
                "image_release",
                "Releasing image model before text parsing",
                current=0,
                total=100,
            )
        reset_backend_cache()

    for request in requests:
        total = 100 if use_llm and request in llm_requests else 4
        _emit_batch_progress(progress_callback, request, "prompt_context", "Reading scene context", current=0, total=total)

    if not use_llm:
        results: dict[int, PreviewText] = {}
        for request in requests:
            try:
                results[request.index] = prepare_preview_text(
                    passage=request.passage,
                    fallback_prompt=request.fallback_prompt,
                    use_llm=False,
                    scene_blurb=request.scene_blurb,
                    scene_negative_prompt=request.scene_negative_prompt,
                    bible=bible,
                    entity_ids=request.entity_ids,
                    project_folder=request.project_folder,
                    loras_enabled=request.loras_enabled,
                    preserve_prompt=request.preserve_prompt,
                    aspect_ratio=request.aspect_ratio,
                    scene_animation_prompt=request.scene_animation_prompt,
                    illustration_directions=request.illustration_directions,
                )
                _emit_batch_progress(progress_callback, request, "text_done", "Scene text ready", current=4, total=4)
            except Exception as exc:
                print(f"Scene text finalization failed for scene {request.index + 1}: {exc}")
        return results

    results: dict[int, PreviewText] = {}
    batch_size = _preview_text_batch_size(config.llm)
    llm_instance = (llm or _preview_llm(config.llm)) if llm_requests else None

    for request in llm_requests:
        _emit_batch_progress(
            progress_callback,
            request,
            "llm_batch",
            f"Writing scene text for {len(llm_requests)} scenes",
            current=5,
            total=100,
        )

    synthesized: dict[int, dict[str, str]] = {}
    completed = 0
    text_chunks = _chunks(llm_requests, batch_size)
    chunk_max_tokens = [
        (
            _preview_text_scene_max_tokens(config.llm)
            if _supports_parallel_scene_text(llm_instance, len(chunk))
            else _preview_text_batch_max_tokens(config.llm, len(chunk))
        )
        for chunk in text_chunks
    ]
    chunk_token_budgets = [
        max_tokens * len(chunk)
        if _supports_parallel_scene_text(llm_instance, len(chunk))
        else max_tokens
        for chunk, max_tokens in zip(text_chunks, chunk_max_tokens)
    ]
    for chunk_index, chunk in enumerate(text_chunks):
        chunk_range = f"scenes {completed + 1}-{completed + len(chunk)} of {len(llm_requests)}"
        chunk_start_fraction = float(completed) / float(max(1, len(llm_requests)))
        chunk_start_progress = 10 + round(83 * chunk_start_fraction)
        for request in llm_requests:
            _emit_batch_progress(
                progress_callback,
                request,
                "llm_render",
                f"Writing {chunk_range}",
                current=chunk_start_progress,
                total=100,
            )

        synthesis_started_at = time.monotonic()
        future_token_budget = sum(chunk_token_budgets[chunk_index + 1 :])

        def synthesis_progress(phase: str, generated_tokens: int, token_budget: int) -> None:
            ratio = min(max(float(generated_tokens) / float(max(1, token_budget)), 0.0), 1.0)
            elapsed = max(0.0, time.monotonic() - synthesis_started_at)
            if phase == "render":
                overall_ratio = (completed + len(chunk) * ratio) / float(max(1, len(llm_requests)))
                current = 10 + round(83 * overall_ratio)
                progress_phase = "llm_render"
                remaining_budget = max(0, token_budget - generated_tokens) + future_token_budget
                metrics = _text_progress_metrics_suffix(generated_tokens, elapsed, remaining_budget)
                label = f"Writing {chunk_range} - {generated_tokens}/{token_budget} tokens{metrics}"
            else:
                overall_ratio = (completed + len(chunk)) / float(max(1, len(llm_requests)))
                current = 10 + round(83 * overall_ratio)
                progress_phase = "llm_render_done"
                metrics = _text_progress_metrics_suffix(generated_tokens, elapsed, future_token_budget)
                label = f"Finished {chunk_range} - {generated_tokens} tokens{metrics}"
            for progress_request in llm_requests:
                _emit_batch_progress(
                    progress_callback,
                    progress_request,
                    progress_phase,
                    label,
                    current=current,
                    total=100,
                )

        chunk_results: dict[int, dict[str, str]] = {}
        try:
            if llm_instance is None:
                continue
            chunk_results = synthesize_preview_text_batch_with_llm(
                chunk,
                bible=bible,
                llm=llm_instance,
                max_tokens=chunk_max_tokens[chunk_index],
                progress_callback=synthesis_progress,
            )
        except Exception as exc:
            print(f"LLM batch scene text synthesis failed, falling back to per-scene prompt pass: {exc}")
        missing_requests = [request for request in chunk if request.index not in chunk_results]
        for request in missing_requests:
            retry_progress_value = 10 + round(
                83 * (completed + len(chunk)) / float(max(1, len(llm_requests)))
            )
            _emit_batch_progress(
                progress_callback,
                request,
                "llm_retry",
                f"Retrying scene {request.index + 1} text",
                current=retry_progress_value,
                total=100,
            )
            try:
                retry_started_at = time.monotonic()

                def retry_progress(phase: str, generated_tokens: int, token_budget: int) -> None:
                    elapsed = max(0.0, time.monotonic() - retry_started_at)
                    remaining_budget = future_token_budget
                    if phase == "render":
                        remaining_budget += max(0, token_budget - generated_tokens)
                    metrics = _text_progress_metrics_suffix(generated_tokens, elapsed, remaining_budget)
                    label = (
                        f"Retrying scene {request.index + 1} - "
                        f"{generated_tokens}/{token_budget} tokens{metrics}"
                    )
                    for progress_request in llm_requests:
                        _emit_batch_progress(
                            progress_callback,
                            progress_request,
                            "llm_retry",
                            label,
                            current=retry_progress_value,
                            total=100,
                        )

                chunk_results.update(
                    synthesize_preview_text_batch_with_llm(
                        [request],
                        bible=bible,
                        llm=llm_instance,
                        max_tokens=_preview_text_scene_max_tokens(config.llm),
                        progress_callback=retry_progress,
                    )
                )
            except Exception as exc:
                print(f"LLM scene text retry failed for scene {request.index + 1}: {exc}")
        synthesized.update(chunk_results)
        completed += len(chunk)

    finalization_total = max(1, len(requests))
    for finalization_index, request in enumerate(requests, start=1):
        raw = synthesized.get(request.index, {})
        if not raw and not request.preserve_prompt:
            continue
        preserved_blurb = (
            normalize_scene_blurb(request.scene_blurb)
            if not request.refresh_text and is_preservable_scene_blurb(request.scene_blurb, request.passage)
            else ""
        )
        scene_blurb = preserved_blurb or raw.get("blurb", request.scene_blurb)
        fallback_prompt = (
            request.fallback_prompt
            if request.preserve_prompt
            else raw.get("positive_prompt") or request.fallback_prompt
        )
        animation_prompt = raw.get("animation_prompt") or request.scene_animation_prompt
        aspect_ratio = (
            normalize_scene_aspect_ratio(request.aspect_ratio, "landscape")
            if request.preserve_prompt
            else normalize_scene_aspect_ratio(
                raw.get("aspect_ratio"),
                normalize_scene_aspect_ratio(request.aspect_ratio, "landscape"),
            )
        )
        try:
            _emit_batch_progress(
                progress_callback,
                request,
                "llm_finalize",
                f"Finalizing scene text {finalization_index}/{finalization_total}",
                current=93 + round(5 * finalization_index / finalization_total),
                total=100,
            )
            text = prepare_preview_text(
                passage=request.passage,
                fallback_prompt=fallback_prompt,
                use_llm=False,
                scene_blurb=scene_blurb,
                scene_negative_prompt="",
                bible=bible,
                entity_ids=request.entity_ids,
                project_folder=request.project_folder,
                loras_enabled=request.loras_enabled,
                preserve_prompt=request.preserve_prompt,
                aspect_ratio=aspect_ratio,
                scene_animation_prompt=animation_prompt,
                illustration_directions=request.illustration_directions,
            )
            results[request.index] = text
            _emit_batch_progress(
                progress_callback,
                request,
                "llm_blurb_done",
                "Scene blurb ready",
                current=98,
                total=100,
                detail=text.blurb,
            )
            _emit_batch_progress(progress_callback, request, "text_done", "Scene text ready", current=100, total=100)
        except Exception as exc:
            print(f"LLM batch scene text finalization failed for scene {request.index + 1}: {exc}")

    for request in manual_requests:
        if request.index in results:
            continue
        text = prepare_preview_text(
            passage=request.passage,
            fallback_prompt=request.fallback_prompt,
            use_llm=False,
            scene_blurb=request.scene_blurb,
            scene_negative_prompt=request.scene_negative_prompt,
            bible=bible,
            entity_ids=request.entity_ids,
            project_folder=request.project_folder,
            loras_enabled=request.loras_enabled,
            preserve_prompt=True,
            aspect_ratio=request.aspect_ratio,
            scene_animation_prompt=request.scene_animation_prompt,
            illustration_directions=request.illustration_directions,
        )
        results[request.index] = text
        _emit_batch_progress(progress_callback, request, "text_done", "Scene text ready", current=4, total=4)

    return results


PENDING_BLURB_MARKERS = (
    "scene summary will be generated",
    "no preview yet",
    "one or two natural prose sentences",
    "describing the visible illustrated moment",
)


VISUAL_PROMPT_TERMS = {
    "illustration",
    "painting",
    "painterly",
    "light",
    "lighting",
    "colors",
    "palette",
    "composition",
    "clothing",
    "interior",
    "exterior",
    "portrait",
    "scene",
    "historical",
    "action",
    "gesture",
    "posture",
    "expression",
    "props",
    "framing",
}

GENERIC_FALLBACK_PROMPT_MARKERS = (
    "source-text scene with visible character action",
    "setting inferred only from the passage",
    "source-grounded illustration style",
)


def normalize_scene_blurb(blurb: object, max_words: int = 70) -> str:
    blurb = normalize_visual_text(blurb)
    blurb = re.sub(r"^(scene\s+blurb|blurb|summary)\s*:\s*", "", blurb, flags=re.IGNORECASE).strip()
    words = blurb.split()
    if len(words) > max_words:
        blurb = " ".join(words[:max_words]).rstrip(" ,;:")
    if blurb and blurb[-1] not in ".!?":
        blurb += "."
    return blurb


def fallback_scene_blurb(passage: str, fallback_prompt: str) -> str:
    phrases = [part.strip(" .;:") for part in fallback_prompt.split(",") if part.strip()]
    subject = phrases[0] if phrases else "a literary scene"
    details = [
        phrase
        for phrase in phrases[1:]
        if phrase.lower() not in {"source-grounded illustration style", "book illustration composition"}
    ]
    detail_text = ", ".join(details[:3]) if details else "the setting implied by the source and soft natural light"
    return normalize_scene_blurb(f"The image centers on {subject}, rendered with {detail_text}.")


def is_preservable_scene_blurb(blurb: str, source_passage: str) -> bool:
    normalized = " ".join(blurb.lower().split())
    source = " ".join(source_passage.lower().split())
    words = normalized.split()
    if len(words) < 4 or len(words) > 110:
        return False
    if any(marker in normalized for marker in PENDING_BLURB_MARKERS):
        return False
    if normalized[:80] and normalized[:80] in source:
        return False
    if any(marker in normalized for marker in ("stable diffusion", "comma-separated")):
        return False
    return True


def blurb_to_fallback_prompt(scene_blurb: str, fallback_prompt: str) -> str:
    """Use a valid scene summary as the image description instead of rebuilding generic prompt boilerplate."""
    cleaned = normalize_scene_blurb(scene_blurb, max_words=70)
    if not cleaned:
        return fallback_prompt
    return normalize_flux_prompt_prose(cleaned, max_words=70)


def is_usable_scene_blurb(blurb: str, source_passage: str) -> bool:
    normalized = " ".join(blurb.lower().split())
    source = " ".join(source_passage.lower().split())
    words = normalized.split()
    if len(words) < 8 or len(words) > 90:
        return False
    if is_output_template_placeholder(normalized):
        return False
    if is_generic_fallback_prompt(normalized):
        return False
    if normalized[:80] and normalized[:80] in source:
        return False
    if normalized.count(",") >= 5 and "." not in normalized:
        return False
    if any(marker in normalized for marker in ("stable diffusion", "prompt", "comma-separated")):
        return False
    return True


def normalize_image_prompt(prompt: object, max_phrases: int = 18, max_words: int = 84) -> str:
    prompt = normalize_visual_text(prompt)
    raw_phrases = [part.strip(" .;:") for part in prompt.split(",")]
    phrases: list[str] = []
    seen: set[str] = set()
    for phrase in raw_phrases:
        if not phrase:
            continue
        key = " ".join(phrase.lower().split())
        if key in seen:
            continue
        seen.add(key)
        phrases.append(phrase)
        if len(phrases) >= max_phrases:
            break
    prompt = ", ".join(phrases) if phrases else prompt
    words = prompt.split()
    if len(words) > max_words:
        kept: list[str] = []
        word_count = 0
        for phrase in phrases:
            phrase_words = phrase.split()
            if not phrase_words:
                continue
            if kept and word_count + len(phrase_words) > max_words:
                break
            if not kept and len(phrase_words) > max_words:
                kept.append(" ".join(phrase_words[:max_words]).rstrip(" ,;:"))
                break
            kept.append(phrase)
            word_count += len(phrase_words)
        prompt = ", ".join(kept)
    return prompt


def is_usable_image_prompt(prompt: str, source_passage: str) -> bool:
    normalized = " ".join(prompt.lower().split())
    source = " ".join(source_passage.lower().split())
    words = normalized.split()
    if len(words) < 6 or len(words) > 320:
        return False
    if is_output_template_placeholder(normalized):
        return False
    if is_generic_fallback_prompt(prompt):
        return False
    if normalized[:80] and normalized[:80] in source:
        return False
    comma_clauses = len([part for part in normalized.split(",") if part.strip()])
    sentences = len([part for part in re.split(r"[.!?]+", normalized) if part.strip()])
    if comma_clauses < 3 and sentences < 2 and len(words) < 30:
        return False
    if not has_visual_prompt_term(normalized):
        return False
    return True


def is_generic_fallback_prompt(prompt: str) -> bool:
    normalized = " ".join(prompt.lower().split())
    if any(marker in normalized for marker in GENERIC_FALLBACK_PROMPT_MARKERS):
        return True
    generic_clauses = (
        "clothing and props grounded in the scene",
        "clothing, props, architecture",
        "era grounded in the source text",
        "local colors grounded in the visible setting",
        "motivated light grounded in the visible setting",
        "visible body language and narrative action",
        "book illustration composition",
    )
    return sum(clause in normalized for clause in generic_clauses) >= 3


def _is_usable_blurb_prompt(prompt: str, blurb: str, source_passage: str) -> bool:
    return is_usable_scene_blurb(blurb, source_passage) and _text_covers_plan_detail(
        prompt,
        blurb,
        coverage=0.6,
    )


def has_visual_prompt_term(text: str) -> bool:
    words = set(re.findall(r"[a-z][a-z'-]{2,}", text))
    return bool(words & VISUAL_PROMPT_TERMS)


def prepare_preview_text(
    passage: str,
    fallback_prompt: str,
    use_llm: bool = True,
    scene_blurb: str = "",
    scene_negative_prompt: str = "",
    bible: Bible | None = None,
    entity_ids: list[str] | None = None,
    project_folder: Path | None = None,
    loras_enabled: list[str] | None = None,
    preserve_prompt: bool = False,
    aspect_ratio: str = "square",
    progress_callback: ProgressCallback | None = None,
    scene_animation_prompt: str = "",
    illustration_directions: str = "",
) -> PreviewText:
    emit_image_progress(progress_callback, "prompt_context", "Reading scene context", current=0, total=4)
    bible_context = bible_context_for_scene(bible, passage, entity_ids)
    context_terms = bible_prompt_terms(bible, passage, entity_ids)
    contextual_fallback_prompt = " ".join(str(fallback_prompt or "").strip().strip("\"'`").split())
    prompt = contextual_fallback_prompt
    # FLUX.2 Klein does not consume a conventional negative prompt. Legacy
    # values are deliberately ignored; safeguards are expressed affirmatively
    # in the positive prose below.
    negative_prompt = ""
    has_preserved_blurb = is_preservable_scene_blurb(scene_blurb, passage)
    blurb = normalize_scene_blurb(scene_blurb) if has_preserved_blurb else fallback_scene_blurb(passage, contextual_fallback_prompt)
    animation_prompt = normalize_animation_prompt(scene_animation_prompt) or fallback_animation_prompt(blurb)
    config = load_global_config()
    llm: LLM | None = None
    if preserve_prompt:
        use_llm = False
    if (
        use_llm
        and backend_cache_is_loaded(config.image_backend)
        and prompt_llm_requires_image_backend_release(config.llm, config.image_backend)
    ):
        emit_image_progress(
            progress_callback,
            "image_release",
            "Releasing image model before text parsing",
            current=0,
            total=4,
        )
        reset_backend_cache()
    if use_llm:
        emit_image_progress(progress_callback, "llm_load", "Loading LLM prompt model", current=1, total=4)
        llm = _preview_llm(config.llm)
        if not has_preserved_blurb:
            try:
                emit_image_progress(progress_callback, "llm_blurb", "Writing scene blurb", current=2, total=4)
                candidate_blurb = normalize_scene_blurb(
                    synthesize_blurb_with_llm(
                        passage,
                        bible_context,
                        llm,
                        illustration_directions=illustration_directions,
                    )
                )
                if is_usable_scene_blurb(candidate_blurb, passage):
                    blurb = candidate_blurb
            except Exception as exc:
                print(f"LLM blurb synthesis failed, using fallback blurb: {exc}")
            emit_image_progress(
                progress_callback,
                "llm_blurb_done",
                "Scene blurb ready",
                current=2,
                total=4,
                detail=blurb,
            )

        try:
            emit_image_progress(progress_callback, "llm_prompt", "Writing image prompt", current=3, total=4)
            synthesis = synthesize_prompt_with_llm(
                passage,
                blurb,
                bible_context,
                llm,
                illustration_directions=illustration_directions,
            )
            candidate = normalize_flux_prompt_prose(
                synthesis,
                max_words=SCENE_PROMPT_MAX_WORDS,
            )
            animation_prompt = (
                normalize_animation_prompt(getattr(synthesis, "animation_prompt", ""))
                or fallback_animation_prompt(blurb)
            )
            prompt = (
                candidate
                if is_usable_image_prompt(candidate, passage)
                else blurb_to_fallback_prompt(blurb, contextual_fallback_prompt)
            )
        except Exception as exc:
            prompt = blurb_to_fallback_prompt(blurb, contextual_fallback_prompt)
            print(f"LLM prompt synthesis failed, using fallback prompt: {exc}")
    active_loras: list[dict[str, object]] = []
    if project_folder is not None and loras_enabled:
        from bible.lora_registry import active_loras_for_scene

        emit_image_progress(progress_callback, "lora", "Checking LoRAs", current=4, total=4)
        active_loras, _ = active_loras_for_scene(
            project_folder=project_folder,
            enabled_ids=loras_enabled,
            entity_ids=entity_ids,
            backend_type=config.image_backend.type,
            strict=True,
        )

    if preserve_prompt:
        prompt = " ".join(str(prompt or "").strip().strip("\"'`").split())
    else:
        lora_trigger_terms = [
            str(lora.get("trigger_word", "")).strip()
            for lora in active_loras
            if str(lora.get("trigger_word", "")).strip()
        ]

        def finalize_generated_prompt(candidate_prompt: str) -> str:
            scene_prompt = normalize_flux_prompt_prose(
                remove_prompt_conflicts_with_context(candidate_prompt, context_terms),
                max_words=SCENE_PROMPT_MAX_WORDS,
            )
            continuity = scene_continuity_prose(
                bible,
                passage,
                entity_ids,
                lora_trigger_terms,
                scene_prompt=scene_prompt,
            )
            continuity_sentences = [
                sentence.strip()
                for sentence in re.findall(r"[^.!?]+[.!?]?", continuity)
                if sentence.strip()
                and not _text_covers_plan_detail(scene_prompt, sentence, coverage=0.7)
            ]
            scene_with_continuity = normalize_flux_prompt_prose(
                " ".join([scene_prompt, *continuity_sentences]),
                max_words=FINAL_PROMPT_MAX_WORDS,
            )
            return strengthen_prompt_style(scene_with_continuity, bible)

        prompt = finalize_generated_prompt(prompt)
        if not is_usable_image_prompt(prompt, passage):
            prompt = finalize_generated_prompt(blurb_to_fallback_prompt(blurb, contextual_fallback_prompt))
        if not prompt.strip():
            prompt = finalize_generated_prompt(blurb_to_fallback_prompt(blurb, contextual_fallback_prompt))
    resolved_aspect_ratio = scene_aspect_ratio_from_prompt(
        prompt,
        "landscape" if llm is not None else aspect_ratio,
    )
    if not preserve_prompt and resolved_aspect_ratio in SCENE_ASPECT_RATIOS:
        prompt = ensure_scene_aspect_in_prompt(prompt, resolved_aspect_ratio)
    if not preserve_prompt:
        prompt = effective_prompt_for_backend(
            prompt,
            config.image_backend.type,
            has_people=bool(_matching_characters(bible, passage, entity_ids)),
        )
    if not prompt.strip():
        raise ValueError("Image prompt was empty after prompt synthesis")
    if not preserve_prompt and not (
        is_usable_image_prompt(prompt, passage) or _is_usable_blurb_prompt(prompt, blurb, passage)
    ):
        raise ValueError("Image prompt remained generic after prompt synthesis")
    emit_image_progress(progress_callback, "prompt_done", "FLUX prompt ready", current=4, total=4)
    return PreviewText(
        prompt=prompt,
        blurb=blurb,
        negative_prompt=negative_prompt,
        loras_active=active_loras,
        aspect_ratio=resolved_aspect_ratio,
        animation_prompt=animation_prompt,
    )


def run_preview_pipeline(
    passage: str,
    fallback_prompt: str,
    seed: int,
    output_path: Path,
    use_llm: bool = True,
    scene_blurb: str = "",
    scene_negative_prompt: str = "",
    bible: Bible | None = None,
    entity_ids: list[str] | None = None,
    width: int = 512,
    height: int = 512,
    steps: int = 16,
    project_folder: Path | None = None,
    loras_enabled: list[str] | None = None,
    preserve_prompt: bool = False,
    aspect_ratio: str = "square",
    require_character_portraits: bool = False,
    progress_callback: ProgressCallback | None = None,
    scene_animation_prompt: str = "",
    sampler: str = "res_multistep",
    illustration_directions: str = "",
) -> PreviewPipelineResult:
    text = prepare_preview_text(
        passage=passage,
        fallback_prompt=fallback_prompt,
        use_llm=use_llm,
        scene_blurb=scene_blurb,
        scene_negative_prompt=scene_negative_prompt,
        scene_animation_prompt=scene_animation_prompt,
        bible=bible,
        entity_ids=entity_ids,
        project_folder=project_folder,
        loras_enabled=loras_enabled,
        preserve_prompt=preserve_prompt,
        aspect_ratio=aspect_ratio,
        progress_callback=progress_callback,
        illustration_directions=illustration_directions,
    )
    config = load_global_config()
    if (
        image_generation_requires_text_llm_release(config.llm, config.image_backend, text.loras_active)
        and preview_llm_cache_is_loaded(config.llm)
    ):
        emit_image_progress(progress_callback, "llm_release", "Releasing parser LLM before image generation")
        reset_preview_llm_cache()
    emit_image_progress(progress_callback, "image_start", "Starting image generation")
    from pipeline.portrait import missing_character_portraits, resolve_character_portraits

    missing_portraits = missing_character_portraits(bible, passage, entity_ids, project_folder)
    if require_character_portraits and missing_portraits:
        raise RuntimeError(
            "Character portrait preflight did not finish for: "
            + ", ".join(missing_portraits)
            + ". Retry generation after the portrait batch completes."
        )
    identity_references = resolve_character_portraits(bible, passage, entity_ids, project_folder)
    generation_width, generation_height = scene_resolution_for_aspect(width, height, text.aspect_ratio)
    generate_preview_to_file(
        prompt=text.prompt,
        negative_prompt=text.negative_prompt,
        seed=seed,
        output_path=output_path,
        width=generation_width,
        height=generation_height,
        steps=steps,
        sampler=sampler,
        loras_active=text.loras_active,
        reference_image_paths=[path for _, path in identity_references],
        reference_image_labels=[label for label, _ in identity_references],
        progress_callback=progress_callback,
    )
    return PreviewPipelineResult(
        output_path=output_path,
        prompt=text.prompt,
        blurb=text.blurb,
        negative_prompt=text.negative_prompt,
        animation_prompt=text.animation_prompt,
    )

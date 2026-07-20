from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import secrets
import shutil
import uuid

from bible.bible import Character
from pipeline.generation import generate_preview_to_file
from pipeline.preview_pipeline import normalize_flux_prompt_prose


PORTRAIT_SIZE = 128
PORTRAIT_COUNT = 4
PORTRAIT_STEPS = 25
PORTRAIT_MAX_SEED = 2_147_483_647


def random_portrait_seed() -> int:
    """Return a fresh positive seed for one portrait-generation request."""
    return secrets.randbelow(PORTRAIT_MAX_SEED) + 1


@dataclass(frozen=True)
class PortraitGenerationJob:
    project_folder: Path
    character_id: str
    display_name: str
    blurb: str = ""
    prompt_tokens: str = ""
    style_context: str = ""
    seed: int = 1
    count: int = PORTRAIT_COUNT
    steps: int = PORTRAIT_STEPS
    sampler: str = "res_multistep"


@dataclass(frozen=True)
class PortraitGenerationResult:
    character_id: str
    candidate_paths: list[Path] = field(default_factory=list)
    prompt: str = ""
    approved_path: Path | None = None


@dataclass(frozen=True)
class PortraitBatchGenerationJob:
    jobs: list[PortraitGenerationJob] = field(default_factory=list)


@dataclass(frozen=True)
class PortraitBatchGenerationResult:
    results: list[PortraitGenerationResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def safe_character_id(character_id: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", character_id.lower()).strip("_") or "character"


def portrait_prompt(
    display_name: str,
    blurb: str = "",
    prompt_tokens: str = "",
    style_context: str = "",
) -> str:
    identity_sentences: list[str] = []
    if display_name.strip():
        identity_sentences.append(f"The subject is {display_name.strip(' ,.') }.")
    if blurb.strip():
        identity_sentences.append(normalize_flux_prompt_prose(blurb, max_words=70))
    if prompt_tokens.strip():
        details = [part.strip(" ,.") for part in prompt_tokens.split(",") if part.strip(" ,.")]
        if len(details) == 1:
            detail_text = details[0]
        elif len(details) == 2:
            detail_text = f"{details[0]} and {details[1]}"
        else:
            detail_text = f"{', '.join(details[:-1])}, and {details[-1]}"
        identity_sentences.append(f"The defining appearance includes {detail_text}.")
    identity = " ".join(sentence for sentence in identity_sentences if sentence)
    prompt = (
        "Square character identity reference portrait, very tight head-and-shoulders crop, face centered and filling "
        "most of the frame, direct gaze, neutral relaxed expression, even soft frontal lighting, simple unobtrusive "
        f"background. {identity} Clearly define face shape, eyes, nose, mouth, skin details, hairline, hairstyle, "
        "facial makeup, scars, freckles, piercings, and other distinctive facial traits. One person only, no text, "
        "no frame, no hands, no dramatic camera angle."
    )
    if style_context.strip():
        prompt += f" Match the project's established illustration treatment. {style_context.strip()}"
    return normalize_flux_prompt_prose(prompt, max_words=220)


def portrait_candidates_dir(project_folder: Path, character_id: str) -> Path:
    return Path(project_folder) / "characters" / ".portrait_candidates" / safe_character_id(character_id)


def selected_portrait_path(project_folder: Path, character_id: str) -> Path:
    return Path(project_folder) / "characters" / f"{safe_character_id(character_id)}_portrait.png"


def generate_portrait_candidates(job: PortraitGenerationJob) -> PortraitGenerationResult:
    prompt = portrait_prompt(job.display_name, job.blurb, job.prompt_tokens, job.style_context)
    output_dir = portrait_candidates_dir(job.project_folder, job.character_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(max(1, job.count)):
        path = output_dir / f"option_{index + 1}.png"
        generate_preview_to_file(
            prompt=prompt,
            negative_prompt="multiple people, hands, full body, profile view, face obscured, face cropped",
            seed=job.seed + index * 9973,
            output_path=path,
            width=PORTRAIT_SIZE,
            height=PORTRAIT_SIZE,
            steps=max(1, int(job.steps)),
            sampler=job.sampler,
        )
        paths.append(path)
    return PortraitGenerationResult(character_id=job.character_id, candidate_paths=paths, prompt=prompt)


def promote_portrait(project_folder: Path, character_id: str, candidate_path: Path) -> Path:
    source = Path(candidate_path)
    if not source.is_file():
        raise FileNotFoundError(f"Portrait option does not exist: {source}")
    destination = selected_portrait_path(project_folder, character_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f"{destination.stem}.tmp-{uuid.uuid4().hex}{destination.suffix}")
    try:
        shutil.copy2(source, temp_path)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return destination


def approve_portrait(project_folder: Path, character: Character, candidate_path: Path) -> Path:
    destination = promote_portrait(project_folder, character.id, candidate_path)
    character.portrait_path = destination.relative_to(project_folder).as_posix()
    return destination


def generate_portrait_batch(job: PortraitBatchGenerationJob) -> PortraitBatchGenerationResult:
    results: list[PortraitGenerationResult] = []
    errors: list[str] = []
    for portrait_job in job.jobs:
        try:
            result = generate_portrait_candidates(portrait_job)
            if not result.candidate_paths:
                raise RuntimeError("portrait generator returned no image")
            approved_path = promote_portrait(
                portrait_job.project_folder,
                portrait_job.character_id,
                result.candidate_paths[0],
            )
            results.append(
                PortraitGenerationResult(
                    character_id=result.character_id,
                    candidate_paths=result.candidate_paths,
                    prompt=result.prompt,
                    approved_path=approved_path,
                )
            )
        except Exception as exc:
            errors.append(f"{portrait_job.display_name or portrait_job.character_id}: {exc}")
    return PortraitBatchGenerationResult(results=results, errors=errors)


def _visible_characters(
    bible: object,
    passage: str,
    entity_ids: list[str] | None,
) -> list[tuple[str, object]]:
    characters = getattr(bible, "characters", {}) or {}
    explicit_ids = set(entity_ids or [])
    passage_lower = passage.lower()
    visible: list[tuple[str, object]] = []
    for character_id, character in characters.items():
        is_present = character_id in explicit_ids
        if not is_present:
            names = [character_id.replace("_", " "), getattr(character, "display_name", "")]
            is_present = any(
                name and re.search(rf"\b{re.escape(name.lower())}\b", passage_lower)
                for name in names
            )
        if is_present:
            visible.append((character_id, character))
    return visible


def character_portrait_path(project_folder: Path, character_id: str, character: object) -> Path | None:
    portrait_value = getattr(character, "portrait_path", None)
    if portrait_value:
        portrait_path = Path(portrait_value)
        if not portrait_path.is_absolute():
            portrait_path = Path(project_folder) / portrait_path
        if portrait_path.is_file():
            return portrait_path
    canonical_path = selected_portrait_path(project_folder, character_id)
    return canonical_path if canonical_path.is_file() else None


def resolve_character_portraits(
    bible: object,
    passage: str,
    entity_ids: list[str] | None,
    project_folder: Path | None,
) -> list[tuple[str, Path]]:
    """Return ordered, existing portrait references for characters visible in a scene."""
    if bible is None or project_folder is None:
        return []
    references: list[tuple[str, Path]] = []
    for character_id, character in _visible_characters(bible, passage, entity_ids):
        portrait_path = character_portrait_path(Path(project_folder), character_id, character)
        if portrait_path is not None:
            references.append((getattr(character, "display_name", "") or character_id, portrait_path))
    return references


def missing_character_portraits(
    bible: object,
    passage: str,
    entity_ids: list[str] | None,
    project_folder: Path | None,
) -> list[str]:
    if bible is None or project_folder is None:
        return []
    return [
        getattr(character, "display_name", "") or character_id
        for character_id, character in _visible_characters(bible, passage, entity_ids)
        if character_portrait_path(Path(project_folder), character_id, character) is None
    ]

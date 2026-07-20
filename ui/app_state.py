from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from bible.bible import Bible, load_bible
from bible.chapter_detection import FALLBACK_CHAPTER_CONTEXT_FRACTION, detect_chapter_entries
from bible.project import (
    DEFAULT_TARGET_VIGNETTES_PER_CHAPTER,
    ImageGenSettings,
    get_chapter_path,
    load_project,
    save_project,
)
from bible.screenplay import detect_screenplay_scene_entries, storyboard_passages_for_scene, storyboard_prompt
from bible.vignette import (
    Vignette,
    VignetteStatus,
    list_versions as list_vignette_versions,
    load_vignettes,
    save_vignettes,
)
from pipeline.vignette_segmentation import VignetteSegmentationResult, fallback_segment_passages, segment_passages


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = ROOT / "samples" / "frankenstein_ch1"
DEFAULT_STORYBOARD_PROJECT = ROOT / "samples" / "night_of_living_dead_storyboard"
PENDING_SCENE_BLURB = "Scene summary will be generated with the preview."


@dataclass
class PreviewSpec:
    sky: tuple[int, int, int]
    ridge: tuple[int, int, int]
    land: tuple[int, int, int]
    accent: tuple[int, int, int]
    moon_x: float
    moon_y: float
    figure_x: float
    figure_height: float


@dataclass
class VignetteView:
    index: int
    source_text: str
    blurb: str
    image_prompt: str
    status: str
    dirty: bool
    locked: bool
    preview_path: Path | None = None
    image_path: Path | None = None
    animation_path: Path | None = None
    current_version: int = 0
    next_version: int = 1
    seed: int | None = None
    versions: list[int] = field(default_factory=list)
    narrative_weight: str = "significant"
    entities_present: list[str] = field(default_factory=list)
    prompt_manual: bool = False
    negative_prompt: str = ""
    last_generated_prompt: str = ""
    last_generated_negative_prompt: str = ""
    aspect_ratio: str = "square"
    prompt_token_count: int | None = None
    prompt_token_limit: int = 512
    prompt_truncated: bool = False
    last_applied_illustration_directions: str = ""
    animation_prompt: str = ""


@dataclass
class ChapterView:
    chapter: int
    title: str
    folder: str
    passages: list[str]
    vignettes: list[VignetteView]
    source: str = ""
    illustration_directions: str = ""

    @property
    def vignette_count(self) -> int:
        return len(self.vignettes)


@dataclass
class NapkinArtProjectView:
    folder: Path
    name: str
    mode: str
    chapter_title: str
    input_text: str
    passages: list[str]
    vignettes: list[VignetteView]
    vignette_count: int
    bible: Bible = field(default_factory=Bible)
    image_gen: ImageGenSettings = field(default_factory=ImageGenSettings)
    mode_options: dict[str, object] = field(default_factory=dict)
    loras_enabled: list[str] = field(default_factory=list)
    chapters: list[ChapterView] = field(default_factory=list)
    chapter_num: int = 1
    chapter_folder: str = "ch01"
    chapter_index: int = 0
    illustration_directions: str = ""

    @property
    def chapter_count(self) -> int:
        return len(self.chapters) or 1


def split_passages(text: str) -> list[str]:
    return fallback_segment_passages(text)


def target_vignettes_per_chapter(project: object) -> int:
    mode_options = getattr(project, "mode_options", {}) or {}
    illustrate_options = mode_options.get("illustrate", {}) if isinstance(mode_options, dict) else {}
    if not isinstance(illustrate_options, dict):
        return DEFAULT_TARGET_VIGNETTES_PER_CHAPTER
    try:
        value = int(illustrate_options.get("target_vignettes_per_chapter", DEFAULT_TARGET_VIGNETTES_PER_CHAPTER))
    except (TypeError, ValueError):
        return DEFAULT_TARGET_VIGNETTES_PER_CHAPTER
    return max(1, min(200, value))


def _chapter_text(input_text: str, chapter_title: str, chapter_num: int | None = None) -> str:
    headings = list(re.finditer(r"(?im)^\s*(chapter\s+\d+)\s*$", input_text))
    if not headings:
        return input_text

    target = " ".join(chapter_title.split()).casefold()
    numeric_target = f"chapter {chapter_num}".casefold() if chapter_num is not None else ""
    for index, heading in enumerate(headings):
        label = " ".join(heading.group(1).split()).casefold()
        if label not in {target, numeric_target}:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(input_text)
        return input_text[heading.start() : end].strip()
    return input_text


def chapter_text_for_title(input_text: str, chapter_title: str, chapter_num: int | None = None) -> str:
    return _chapter_text(input_text, chapter_title, chapter_num)


def _auto_chapter_entries(project_folder: Path, project: object, input_text: str) -> list[dict[str, object]]:
    if getattr(project, "mode", "illustrate") == "storyboard":
        return detect_screenplay_scene_entries(input_text)

    mode_options = getattr(project, "mode_options", {}) or {}
    illustrate_options = mode_options.get("illustrate", {}) if isinstance(mode_options, dict) else {}
    if isinstance(illustrate_options, dict) and illustrate_options.get("chapter_detection", "auto") != "auto":
        return []

    token_offsets = None
    target_tokens = None
    try:
        from pipeline.llm import cached_text_llm, text_llm_cache_is_loaded
        from pipeline.model_lifecycle import runtime_config

        llm_config = runtime_config().llm
        if text_llm_cache_is_loaded(llm_config):
            resident_llm = cached_text_llm(llm_config)
            token_offsets = resident_llm.token_offsets
            target_tokens = max(1024, int(llm_config.n_ctx * FALLBACK_CHAPTER_CONTEXT_FRACTION))
    except Exception:
        token_offsets = None
        target_tokens = None

    detected = detect_chapter_entries(
        input_text,
        token_offsets=token_offsets,
        target_tokens=target_tokens,
    )
    if not detected:
        return []

    configured_entries = [
        entry
        for entry in (getattr(project, "chapter_map", []) or [])
        if isinstance(entry, dict)
    ]
    if configured_entries and all(str(entry.get("source", "")).startswith("auto-") for entry in detected):
        return sorted(configured_entries, key=lambda entry: _chapter_num(entry, 1))

    configured = {
        _chapter_num(entry, index + 1): entry
        for index, entry in enumerate(configured_entries)
    }
    entries: list[dict[str, object]] = []
    for detected_entry in detected:
        chapter_num = int(detected_entry["chapter"])
        merged = dict(detected_entry)
        if chapter_num in configured:
            length_based = str(merged.get("source", "")).startswith("auto-")
            for key, value in configured[chapter_num].items():
                if key not in {"chapter", "title", "folder"} or length_based:
                    merged[key] = value
        entries.append(merged)
    return entries


def passage_prompt(passage: str) -> str:
    cleaned = re.sub(r"\s+", " ", passage).strip().lower()
    subject = _fallback_prompt_subject(cleaned)
    setting = _fallback_prompt_setting(cleaned)
    return ", ".join(
        [
            subject,
            setting,
            "clothing, props, architecture, and era grounded in the source text",
            "visible body language and narrative action",
            "local colors grounded in the visible setting",
            "motivated light grounded in the visible setting",
            "book illustration composition",
        ]
    )


def _fallback_prompt_subject(cleaned: str) -> str:
    if "public business" in cleaned or "counsellors" in cleaned or "syndics" in cleaned:
        return "civic figure reviewing public papers in an official interior"
    if "poverty" in cleaned and "beaufort" in cleaned:
        return "Beaufort in reduced circumstances inside a modest room"
    if "father" in cleaned and "mother" in cleaned and ("child" in cleaned or "infant" in cleaned):
        return "family gathered around an infant child"
    if "thunderstorm" in cleaned or "electricity" in cleaned or "galvanism" in cleaned:
        return "figure watching a violent storm illuminate scientific instruments"
    if "orphan" in cleaned:
        return "orphan child in a restrained domestic interior"
    return "source-text scene with visible character action"


def _fallback_prompt_setting(cleaned: str) -> str:
    if "genevese" in cleaned or "geneva" in cleaned:
        return "Geneva civic and family setting"
    if "lucerne" in cleaned or "reuss" in cleaned:
        return "Lucerne street near the Reuss"
    if "naples" in cleaned or "italy" in cleaned:
        return "warm Italian family setting"
    if "lake of como" in cleaned:
        return "Lake Como landscape and villa setting"
    if "jura" in cleaned or "belrive" in cleaned:
        return "Swiss lakeside landscape"
    return "setting inferred only from the passage"


def prompt_builder_for_mode(mode: str):
    return storyboard_prompt if mode == "storyboard" else passage_prompt


def preview_spec(prompt: str, seed: int) -> PreviewSpec:
    digest = hashlib.sha256(f"{seed}:{prompt}".encode("utf-8")).digest()

    def color(offset: int) -> tuple[int, int, int]:
        return digest[offset], digest[offset + 1], digest[offset + 2]

    return PreviewSpec(
        sky=color(0),
        ridge=color(3),
        land=color(6),
        accent=color(9),
        moon_x=0.18 + digest[12] / 255.0 * 0.62,
        moon_y=0.12 + digest[13] / 255.0 * 0.22,
        figure_x=0.38 + digest[14] / 255.0 * 0.25,
        figure_height=0.28 + digest[15] / 255.0 * 0.18,
    )


def _resolve_project_path(project_folder: Path, path_value: str | None) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    return path if path.is_absolute() else project_folder / path


def _chapter_num(entry: dict[str, object], fallback: int) -> int:
    try:
        return int(entry.get("chapter", fallback))
    except (TypeError, ValueError):
        return fallback


def _chapter_title(entry: dict[str, object], chapter_num: int) -> str:
    return str(entry.get("title") or f"Chapter {chapter_num}")


def _chapter_folder(entry: dict[str, object], chapter_num: int) -> str:
    return str(entry.get("folder") or f"ch{chapter_num:02d}")


def _chapter_path(project_folder: Path, folder: str, chapter_num: int) -> Path:
    return project_folder / "chapters" / (folder or f"ch{chapter_num:02d}")


def _drop_title_passage(passages: list[str], title: str) -> list[str]:
    if passages and passages[0].casefold() == title.casefold():
        return passages[1:]
    return passages


def segment_chapter_passages(
    chapter_text: str,
    chapter_title: str,
    *,
    is_storyboard: bool = False,
    use_llm: bool = True,
    target_count: int | None = None,
    illustration_directions: str = "",
) -> VignetteSegmentationResult:
    if is_storyboard:
        passages = storyboard_passages_for_scene(chapter_text)
        return VignetteSegmentationResult(_drop_title_passage(passages, chapter_title), source="screenplay")

    result = segment_passages(
        chapter_text,
        use_llm=use_llm,
        target_count=target_count,
        illustration_directions=illustration_directions,
    )
    passages = _drop_title_passage(result.passages, chapter_title)
    if passages:
        return VignetteSegmentationResult(passages, source=result.source, note=result.note)

    fallback = _drop_title_passage(fallback_segment_passages(chapter_text, target_count=target_count), chapter_title)
    return VignetteSegmentationResult(fallback, source="fallback", note=result.note or "empty LLM segmentation")


def save_pending_vignettes(
    project_folder: Path,
    chapter_num: int,
    chapter_folder: str,
    passages: list[str],
    prompt_builder=passage_prompt,
) -> None:
    chapter_path = _chapter_path(project_folder, chapter_folder, chapter_num)
    chapter_path.mkdir(parents=True, exist_ok=True)
    prefix = f"ch{chapter_num:02d}"
    save_vignettes(
        [
            Vignette(
                id=f"{prefix}_v{index:03d}",
                chapter=chapter_num,
                index=index,
                source_text=passage,
                blurb=PENDING_SCENE_BLURB,
                image_prompt=prompt_builder(passage),
                status=VignetteStatus.PENDING,
            )
            for index, passage in enumerate(passages, start=1)
        ],
        chapter_path,
    )


def _build_vignette_views(
    project_folder: Path,
    chapter_num: int,
    chapter_folder: str,
    passages: list[str],
    prompt_builder=passage_prompt,
) -> list[VignetteView]:
    chapter_path = _chapter_path(project_folder, chapter_folder, chapter_num)
    saved_vignettes = load_vignettes(chapter_path) if (chapter_path / "vignettes.json").exists() else []
    if saved_vignettes:
        views: list[VignetteView] = []
        for fallback_index, vignette in enumerate(saved_vignettes):
            index = vignette.index if vignette.index > 0 else fallback_index + 1
            fallback_text = passages[fallback_index] if fallback_index < len(passages) else ""
            source_text = vignette.source_text or fallback_text
            prompt = vignette.image_prompt or prompt_builder(source_text)
            views.append(
                VignetteView(
                    index=index,
                    source_text=source_text,
                    blurb=vignette.blurb or PENDING_SCENE_BLURB,
                    image_prompt=prompt,
                    negative_prompt=vignette.negative_prompt,
                    status=vignette.status.value,
                    dirty=vignette.dirty,
                    locked=vignette.locked,
                    preview_path=_resolve_project_path(project_folder, vignette.preview_path),
                    image_path=_resolve_project_path(project_folder, vignette.image_path),
                    animation_path=_resolve_project_path(project_folder, vignette.animation_path),
                    animation_prompt=vignette.animation_prompt,
                    last_applied_illustration_directions=vignette.last_applied_illustration_directions,
                    current_version=vignette.current_version,
                    next_version=vignette.next_version,
                    seed=vignette.seed,
                    versions=list_vignette_versions(chapter_path, index),
                    narrative_weight=vignette.narrative_weight,
                    entities_present=list(vignette.entities_present),
                    prompt_manual=vignette.prompt_manual,
                    last_generated_prompt=vignette.last_generated_prompt,
                    last_generated_negative_prompt=vignette.last_generated_negative_prompt,
                    aspect_ratio=vignette.aspect_ratio,
                )
            )
        return sorted(views, key=lambda view: view.index)

    return [
        VignetteView(
            index=index,
            source_text=passage,
            blurb=PENDING_SCENE_BLURB,
            image_prompt=prompt_builder(passage),
            negative_prompt="",
            status="pending",
            dirty=False,
            locked=False,
            versions=[],
        )
        for index, passage in enumerate(passages, start=1)
    ]


def save_vignette_lock(project_folder: Path, vignette_index: int, locked: bool, chapter_num: int = 1) -> bool:
    chapter_path = get_chapter_path(project_folder, chapter_num)
    if not (chapter_path / "vignettes.json").exists():
        return False
    vignettes = load_vignettes(chapter_path)
    for fallback_index, vignette in enumerate(vignettes):
        saved_index = vignette.index if vignette.index > 0 else fallback_index + 1
        if saved_index == vignette_index:
            vignette.locked = locked
            save_vignettes(vignettes, chapter_path)
            return True
    return False


def save_vignette_blurb(project_folder: Path, vignette_index: int, blurb: str, chapter_num: int = 1) -> bool:
    chapter_path = get_chapter_path(project_folder, chapter_num)
    if not (chapter_path / "vignettes.json").exists():
        return False
    vignettes = load_vignettes(chapter_path)
    for fallback_index, vignette in enumerate(vignettes):
        saved_index = vignette.index if vignette.index > 0 else fallback_index + 1
        if saved_index == vignette_index:
            vignette.blurb = blurb
            if not vignette.locked:
                vignette.dirty = True
            save_vignettes(vignettes, chapter_path)
            return True
    return False


def save_vignette_prompt(
    project_folder: Path,
    vignette_index: int,
    prompt: str,
    chapter_num: int = 1,
    prompt_manual: bool = True,
) -> bool:
    chapter_path = get_chapter_path(project_folder, chapter_num)
    if not (chapter_path / "vignettes.json").exists():
        return False
    vignettes = load_vignettes(chapter_path)
    for fallback_index, vignette in enumerate(vignettes):
        saved_index = vignette.index if vignette.index > 0 else fallback_index + 1
        if saved_index == vignette_index:
            vignette.image_prompt = prompt
            vignette.prompt_manual = prompt_manual
            if not vignette.locked:
                vignette.dirty = True
            save_vignettes(vignettes, chapter_path)
            return True
    return False


def save_project_illustration_directions(
    project_folder: Path,
    illustration_directions: str,
) -> bool:
    project = load_project(project_folder)
    project.illustration_directions = illustration_directions
    for entry in project.chapter_map:
        if isinstance(entry, dict):
            entry.pop("illustration_directions", None)
    save_project(project, project_folder)
    return True


def save_chapter_illustration_directions(
    project_folder: Path,
    chapter_num: int,
    illustration_directions: str,
    chapter_title: str = "",
    chapter_folder: str = "",
) -> bool:
    """Compatibility wrapper for projects that stored this setting per chapter."""
    del chapter_num, chapter_title, chapter_folder
    return save_project_illustration_directions(project_folder, illustration_directions)


def save_vignette_negative_prompt(
    project_folder: Path,
    vignette_index: int,
    negative_prompt: str,
    chapter_num: int = 1,
) -> bool:
    chapter_path = get_chapter_path(project_folder, chapter_num)
    if not (chapter_path / "vignettes.json").exists():
        return False
    vignettes = load_vignettes(chapter_path)
    for fallback_index, vignette in enumerate(vignettes):
        saved_index = vignette.index if vignette.index > 0 else fallback_index + 1
        if saved_index == vignette_index:
            vignette.negative_prompt = negative_prompt
            vignette.prompt_manual = True
            if not vignette.locked:
                vignette.dirty = True
            save_vignettes(vignettes, chapter_path)
            return True
    return False


def _chapter_entries(project_folder: Path) -> list[dict[str, object]]:
    project = load_project(project_folder)
    if project.chapter_map:
        return sorted(project.chapter_map, key=lambda entry: _chapter_num(entry, 1))
    return [{"chapter": 1, "title": "Chapter 1", "folder": "ch01"}]


def load_project_view(
    project_folder: Path = DEFAULT_PROJECT,
    chapter_num: int | None = None,
    *,
    segment_missing: bool = False,
    defer_missing_segmentation: bool = False,
    use_llm: bool = True,
) -> NapkinArtProjectView:
    project = load_project(project_folder)
    bible = load_bible(project_folder)
    input_text = (project_folder / "input.txt").read_text(encoding="utf-8")
    entries = _auto_chapter_entries(project_folder, project, input_text)
    if not entries:
        entries = sorted(project.chapter_map, key=lambda entry: _chapter_num(entry, 1)) if project.chapter_map else [
            {"chapter": 1, "title": "Chapter 1", "folder": "ch01"}
        ]

    chapters: list[ChapterView] = []
    selected_index = 0
    for index, entry in enumerate(entries):
        entry_chapter_num = _chapter_num(entry, index + 1)
        title = _chapter_title(entry, entry_chapter_num)
        folder = _chapter_folder(entry, entry_chapter_num)
        if "_start" in entry and "_end" in entry:
            chapter_text = input_text[int(entry["_start"]) : int(entry["_end"])].strip()
        else:
            chapter_text = _chapter_text(input_text, title, entry_chapter_num)
        is_storyboard = project.mode == "storyboard"
        prompt_builder = storyboard_prompt if is_storyboard else passage_prompt
        chapter_path = _chapter_path(project_folder, folder, entry_chapter_num)
        vignettes_file = chapter_path / "vignettes.json"
        if segment_missing and not vignettes_file.exists():
            segmentation = segment_chapter_passages(
                chapter_text,
                title,
                is_storyboard=is_storyboard,
                use_llm=use_llm,
                target_count=target_vignettes_per_chapter(project),
                illustration_directions=project.illustration_directions,
            )
            passages = segmentation.passages
            if passages:
                save_pending_vignettes(project_folder, entry_chapter_num, folder, passages, prompt_builder)
        elif defer_missing_segmentation and not vignettes_file.exists():
            passages = [chapter_text.strip() or title]
        else:
            passages = storyboard_passages_for_scene(chapter_text) if is_storyboard else split_passages(chapter_text)
            passages = _drop_title_passage(passages, title)
        vignettes = _build_vignette_views(project_folder, entry_chapter_num, folder, passages, prompt_builder)
        if vignettes:
            passages = [vignette.source_text for vignette in vignettes]
        chapters.append(
            ChapterView(
                chapter=entry_chapter_num,
                title=title,
                folder=folder,
                passages=passages,
                vignettes=vignettes,
                source=str(entry.get("source", "")),
                illustration_directions=project.illustration_directions,
            )
        )
        if chapter_num is not None and entry_chapter_num == chapter_num:
            selected_index = index

    active = chapters[selected_index]
    return NapkinArtProjectView(
        folder=project_folder,
        name=project.name,
        mode=project.mode,
        chapter_title=active.title,
        input_text=input_text,
        passages=active.passages,
        vignettes=active.vignettes,
        vignette_count=active.vignette_count,
        bible=bible,
        image_gen=project.image_gen,
        mode_options=dict(project.mode_options),
        loras_enabled=list(project.loras_enabled),
        chapters=chapters,
        chapter_num=active.chapter,
        chapter_folder=active.folder,
        chapter_index=selected_index,
        illustration_directions=project.illustration_directions,
    )

from __future__ import annotations

import argparse
import math
import re
import shutil
import threading
import textwrap
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from queue import Empty, Queue

from imgui_bundle import ImVec2, ImVec4, hello_imgui, imgui
from PIL import Image

from bible.bible import CHARACTER_BODY_BUILD_OPTIONS, Bible, Character, Location, save_bible
from bible.project import (
    DEFAULT_IMAGE_SAMPLER,
    IMAGE_SAMPLERS,
    add_recent_project,
    init_project_folder,
    is_napkin_art_project,
    load_project,
    save_project,
)
from bible.vignette import LoraActive, Vignette, VignetteStatus, load_version, load_vignettes, save_vignettes
from pipeline.animation import (
    ANIMATION_FPS,
    DEFAULT_ANIMATION_SECONDS,
    DEFAULT_MOTION_PROMPT,
    AnimationJob,
    AnimationResult,
    clamp_animation_duration,
    generate_animation,
)
from pipeline.image_backend import ImageProgress
from pipeline.vignette_segmentation import VignetteSegmentationResult
from pipeline.versions import (
    best_version_image_path,
    clear_vignette,
    delete_version,
    list_versions as list_saved_versions,
    make_current,
    replace_current_image,
    save_version,
)
from pipeline.worker import BackgroundWorker, TaskPriority, WorkerTask

from .app_state import (
    ChapterView,
    DEFAULT_PROJECT,
    DEFAULT_STORYBOARD_PROJECT,
    NapkinArtProjectView,
    PENDING_SCENE_BLURB,
    VignetteView,
    chapter_text_for_title,
    load_project_view,
    passage_prompt,
    preview_spec,
    prompt_builder_for_mode,
    save_vignette_blurb,
    save_project_illustration_directions,
    save_vignette_lock,
    save_vignette_negative_prompt,
    save_vignette_prompt,
    save_pending_vignettes,
    segment_chapter_passages,
    target_vignettes_per_chapter,
)
from .branding import APP_NAME, ensure_native_app_icon, toolbar_icon_path
from .fonts import load_napkin_art_fonts, push_manuscript_font
from .hints import hint_text
from .launcher import LauncherEvent, LauncherState, copy_sample_project, draw_project_launcher, starter_project_text
from .texture import (
    AnimatedTexture,
    Texture,
    advance_animated_texture,
    display_texture,
    load_animated_texture,
    load_texture,
    release_texture,
    texture_display_size,
)


TOOLBAR_WIDTH = 56.0
TOOLBAR_BUTTON_SIZE = ImVec2(44.0, 44.0)
TOOLBAR_ICON_SIZE = 26.0
INLINE_ICON_BUTTON_SIZE = ImVec2(24.0, 24.0)
GENERATION_STEP_MIN = 1
GENERATION_STEP_MAX = 50
GENERATION_RESOLUTION_PRESETS: tuple[tuple[int, int], ...] = (
    (384, 384),
    (512, 512),
    (640, 640),
    (768, 768),
    (1024, 1024),
    (1152, 1152),
    (1280, 1280),
)
GENERATION_SAMPLER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("res_multistep", "RES multistep"),
    ("flow_match_euler", "Flow-match Euler"),
)

STARTUP_STAGE_WINDOWS: dict[str, tuple[float, float, float]] = {
    "preparing": (0.00, 0.03, 0.8),
    "combined_start": (0.03, 0.06, 1.0),
    "shared_qwen_load": (0.06, 0.24, 18.0),
    "transformer_load_single_file": (0.24, 0.82, 45.0),
    "transformer_load_prequantized_fp8": (0.24, 0.82, 45.0),
    "quant_transformer_load": (0.06, 0.45, 28.0),
    "quant_transformer_to_cuda": (0.45, 0.52, 6.0),
    "vae_load": (0.82, 0.91, 8.0),
    "scheduler_load": (0.91, 0.94, 2.0),
    "pipeline_assemble": (0.94, 0.98, 3.0),
    "disable_progress_bar": (0.98, 0.985, 0.5),
    "connecting_text": (0.985, 0.995, 1.0),
    "ready": (1.0, 1.0, 1.0),
}
INLINE_ICON_SIZE = 15.0

LEFT_TOOLBAR_ITEMS = (
    ("chapters", "chapters", "Chapters"),
    ("manuscript", "manuscript", "Manuscript text"),
    ("assistant", "assistant", "Assistant"),
    ("settings", "settings", "Project settings"),
)

RIGHT_TOOLBAR_ITEMS = (
    ("world", "world", "World setting"),
    ("characters", "characters", "Characters"),
    ("locations", "locations", "Locations"),
)

GenerationKey = tuple[int, int]


class TextPrepFollowup(str, Enum):
    NONE = "none"
    QUEUE_IMAGES = "queue_images"


@dataclass
class PreviewGenerationJob:
    index: int
    vignette_index: int = 0
    chapter_num: int = 1
    chapter_folder: str = "ch01"
    chapter_title: str = "Chapter 1"
    project_folder: Path | None = None
    passage: str = ""
    fallback_prompt: str = ""
    negative_prompt: str = ""
    scene_blurb: str = ""
    illustration_directions: str = ""
    seed: int = 0
    output_path: Path | None = None
    force: bool = False
    use_llm: bool = True
    steps: int = 16
    width: int = 512
    height: int = 512
    sampler: str = DEFAULT_IMAGE_SAMPLER
    bible: Bible | None = None
    entity_ids: list[str] = field(default_factory=list)
    loras_enabled: list[str] = field(default_factory=list)
    preserve_prompt: bool = False
    refresh_text: bool = False
    prompt_manual: bool = False
    aspect_ratio: str = "square"
    animation_prompt: str = ""


@dataclass
class ChapterTextPrepJob:
    chapter_num: int
    chapter_folder: str
    chapter_title: str
    jobs: list[PreviewGenerationJob] = field(default_factory=list)
    followup: TextPrepFollowup = TextPrepFollowup.NONE


@dataclass
class ChapterTextPrepResult:
    chapter_num: int
    chapter_folder: str
    chapter_title: str
    results: list["PreviewGenerationResult"] = field(default_factory=list)
    followup: TextPrepFollowup = TextPrepFollowup.NONE


@dataclass
class ChapterSegmentationJob:
    chapter_num: int
    chapter_folder: str
    chapter_title: str
    chapter_text: str
    is_storyboard: bool = False
    use_llm: bool = True
    target_count: int | None = None
    illustration_directions: str = ""
    generation_epoch: int = 0
    manuscript_text: str | None = None
    show_cover_page_on_success: bool = False
    queue_after_success: bool = False


@dataclass
class ChapterSegmentationResult:
    chapter_num: int
    chapter_folder: str
    chapter_title: str
    segmentation: VignetteSegmentationResult
    generation_epoch: int = 0
    manuscript_text: str | None = None
    show_cover_page_on_success: bool = False
    queue_after_success: bool = False


@dataclass
class PreviewGenerationResult:
    index: int
    vignette_index: int = 0
    chapter_num: int = 1
    chapter_folder: str = "ch01"
    chapter_title: str = "Chapter 1"
    source_text: str = ""
    image_path: Path | None = None
    prompt: str = ""
    negative_prompt: str = ""
    blurb: str = ""
    seed: int = 0
    steps: int = 16
    width: int = 512
    height: int = 512
    loras_active: list[dict[str, object]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    backend_metadata: dict[str, object] = field(default_factory=dict)
    prompt_manual: bool = False
    aspect_ratio: str = "square"
    animation_prompt: str = ""
    applied_illustration_directions: str | None = None
    error: str | None = None


@dataclass
class PipelineHealthTestResult:
    pipeline_key: str
    text_output: str
    text_seconds: float
    text_tokens_per_second: float
    image_path: Path
    image_seconds: float
    image_stats: dict[str, object] = field(default_factory=dict)


@dataclass
class AppState:
    project: NapkinArtProjectView
    selected_passage: int = 0
    prompt: str = ""
    seed: int = 1847
    preview_ready: bool = False
    status: str = "idle"
    active_panel: str | None = None
    show_overview: bool = False
    blurb: str = ""
    blurb_draft: str = ""
    blurb_editing: bool = False
    blurb_pending: bool = False
    prompt_draft: str = ""
    prompt_editing: bool = False
    prompt_pending: bool = False
    negative_prompt: str = ""
    negative_prompt_draft: str = ""
    negative_prompt_editing: bool = False
    negative_prompt_pending: bool = False
    use_llm: bool = True
    show_generation_options: bool = False
    auto_queue_missing: bool = False
    generation_worker: BackgroundWorker | None = None
    generation_jobs: list[PreviewGenerationJob] = field(default_factory=list)
    generation_queued: set[GenerationKey] = field(default_factory=set)
    generation_results: Queue[PreviewGenerationResult] = field(default_factory=Queue)
    generation_progress_updates: Queue[
        tuple[GenerationKey, ImageProgress]
        | tuple[int, GenerationKey, ImageProgress]
        | tuple[int, str | None, GenerationKey, ImageProgress]
    ] = field(default_factory=Queue)
    generation_progress_by_key: dict[GenerationKey, ImageProgress] = field(default_factory=dict)
    generation_task_ids: dict[GenerationKey, str] = field(default_factory=dict)
    generation_index_by_task: dict[str, int] = field(default_factory=dict)
    generation_key_by_task: dict[str, GenerationKey] = field(default_factory=dict)
    text_prep_queued: set[GenerationKey] = field(default_factory=set)
    text_prep_task_keys: dict[str, list[GenerationKey]] = field(default_factory=dict)
    active_generation_index: int | None = None
    active_generation_key: GenerationKey | None = None
    generation_error: str | None = None
    generation_epoch: int = 0
    show_error_technical: bool = False
    generated_image_path: Path | None = None
    texture: Texture | None = None
    scroll_to_passage: bool = False
    viewing_version: int | None = None
    viewing_version_blurb: str = ""
    viewing_version_prompt: str = ""
    viewing_version_negative_prompt: str = ""
    right_tool: str | None = None
    selected_character_id: str = ""
    selected_location_id: str = ""
    bible_status: str = ""
    bible_analysis_task_id: str | None = None
    bible_analysis_progress_updates: Queue[tuple[str, ImageProgress]] = field(default_factory=Queue)
    bible_analysis_progress: ImageProgress | None = None
    segment_task_id: str | None = None
    segment_task_chapter_num: int | None = None
    segment_task_chapters: dict[str, int] = field(default_factory=dict)
    sanity_flags: list[object] = field(default_factory=list)
    show_sanity_modal: bool = False
    pending_sanity_generation: bool = False
    pending_sanity_regen_all: bool = False
    pending_sanity_use_llm: bool | None = None
    pending_sanity_preserve_prompt: bool | None = None
    sanity_acknowledged: bool = False
    show_resegment_confirmation: bool = False
    resegment_confirmation_reasons: list[str] = field(default_factory=list)
    show_reparse_confirmation: bool = False
    reparse_clear_protected_prompts: bool = False
    manuscript_draft: str = ""
    manuscript_status: str = ""
    show_cover_page: bool = False
    lora_source_path: str = ""
    lora_display_name: str = ""
    lora_scope: str = "style"
    lora_trigger_word: str = ""
    lora_description: str = ""
    lora_character_bible_id: str = ""
    lora_strength: float = 0.8
    lora_status: str = ""
    lora_error: str = ""
    lora_test_results: dict[str, str] = field(default_factory=dict)
    model_settings_loaded: bool = False
    model_pipeline_key: str = ""
    model_llm_key: str = ""
    model_llm_backend: str = ""
    model_llm_path: str = ""
    model_llm_n_ctx: int = 4096
    model_llm_n_gpu_layers: int = 0
    model_image_key: str = ""
    model_image_quality_key: str = ""
    model_image_backend: str = ""
    model_image_path: str = ""
    model_transformer_path: str = ""
    model_status: str = ""
    model_error: str = ""
    pipeline_test_task_id: str | None = None
    pipeline_test_progress_updates: Queue[tuple[str, str, float | None]] = field(default_factory=Queue)
    pipeline_test_progress: float | None = None
    pipeline_test_status: str = ""
    pipeline_test_error: str = ""
    pipeline_test_result: PipelineHealthTestResult | None = None
    ui_text_scale: float = 1.0
    ui_settings_error: str = ""
    toolbar_icons: dict[str, Texture] = field(default_factory=dict)
    portrait_textures: dict[str, Texture] = field(default_factory=dict)
    portrait_task_id: str | None = None
    automatic_portrait_task_id: str | None = None
    portrait_character_id: str = ""
    portrait_candidate_paths: list[Path] = field(default_factory=list)
    portrait_selected_index: int = -1
    portrait_status: str = ""
    portrait_error: str = ""
    expanded_chapters: set[int] = field(default_factory=set)
    snapshot_chapter_num: int | None = None
    backend_label: str = "image backend"
    target_vignettes_per_chapter: int = 10
    generation_request_seq: int = 0
    show_animation_options: bool = False
    animation_motion_prompt: str = DEFAULT_MOTION_PROMPT
    animation_duration_seconds: int = DEFAULT_ANIMATION_SECONDS
    animation_last_motion_plan: tuple[str, ...] = ()
    animation_task_id: str | None = None
    animation_progress_updates: Queue[tuple[str, ImageProgress]] = field(default_factory=Queue)
    animation_progress: ImageProgress | None = None
    animation_status: str = ""
    animation_error: str = ""
    animation_texture: AnimatedTexture | None = None

    def __post_init__(self) -> None:
        self.load_ui_settings()
        self.manuscript_draft = self.project.input_text
        self.target_vignettes_per_chapter = target_vignettes_per_chapter(self.project)
        self.expanded_chapters.update(chapter.chapter for chapter in self.project.chapters)
        self.backend_label = self._load_backend_label()
        self.select_passage(0, queue_missing=False)
        if self.auto_queue_missing:
            self._prepare_project_on_load()

    def current_vignette(self) -> VignetteView:
        if not self.project.vignettes:
            return VignetteView(
                index=0,
                source_text="",
                blurb=PENDING_SCENE_BLURB,
                image_prompt="",
                status="segmenting" if self._chapter_segmentation_is_running() else "pending",
                dirty=False,
                locked=False,
            )
        return self.project.vignettes[self.selected_passage]

    def load_ui_settings(self) -> None:
        try:
            from models.config import load_global_config

            self.ui_text_scale = load_global_config().ui.text_scale
            self.ui_settings_error = ""
        except Exception as exc:
            self.ui_text_scale = 1.0
            self.ui_settings_error = f"Could not load appearance settings: {exc}"

    def set_ui_text_scale(self, value: float, *, persist: bool = True) -> bool:
        from models.config import clamp_ui_text_scale

        self.ui_text_scale = clamp_ui_text_scale(value)
        if not persist:
            return True
        try:
            from models.config import load_global_config, save_global_config

            config = load_global_config()
            config.ui.text_scale = self.ui_text_scale
            save_global_config(config)
            self.ui_settings_error = ""
            return True
        except Exception as exc:
            self.ui_settings_error = f"Could not save appearance settings: {exc}"
            return False

    def _load_backend_label(self) -> str:
        try:
            from models.config import find_generation_pipeline_preset, find_image_quality_preset
            from pipeline.model_lifecycle import runtime_config

            config = runtime_config()
            pipeline = find_generation_pipeline_preset(config.llm, config.image_backend)
            if pipeline is not None:
                return pipeline.label
            quality = find_image_quality_preset(config.image_backend)
            if quality is not None:
                return f"{quality.label} quality"
            backend_type = config.image_backend.type
        except Exception:
            return "image backend"
        if backend_type == "flux_local":
            return "Flux local"
        if backend_type == "flux2_klein_local":
            return "FLUX.2 Klein"
        if backend_type == "flux2_klein_base_local":
            return "FLUX.2 Klein Base 9B"
        if backend_type == "flux2_klein_base_shared_qwen_local":
            return "FLUX.2 Klein Base 9B + shared Qwen"
        if backend_type == "flux2_klein_layerwise_fp8_local":
            return "FLUX.2 Klein layerwise FP8"
        if backend_type == "flux2_klein_fp8_local":
            return "FLUX.2 Klein FP8"
        if backend_type == "flux2_klein_kv_fp8_local":
            return "FLUX.2 Klein KV FP8"
        if backend_type == "flux2_klein_qint8_local":
            return "FLUX.2 Klein qint8"
        if backend_type == "flux2_klein_4b_int8_local":
            return "FLUX.2 Klein 4B int8"
        if backend_type == "flux2_klein_4b_int8_shared_qwen_local":
            return "FLUX.2 Klein 4B INT8 + shared Qwen"
        if backend_type == "sd_local":
            return "SD local"
        if backend_type == "sdxl_local":
            return "SDXL local"
        return backend_type

    def model_residency(self) -> tuple[bool, bool]:
        try:
            from pipeline.generation import backend_cache_is_loaded
            from pipeline.llm import text_llm_cache_is_loaded

            return text_llm_cache_is_loaded(), backend_cache_is_loaded()
        except Exception:
            return False, False

    def recommended_workflow_step(self) -> str | None:
        """Return the next top-bar action that advances the active chapter."""
        if not self.project.input_text.strip():
            return "load_text"
        if self.bible_analysis_task_id is not None or self.bible_is_empty():
            return "analyze"
        if self._chapter_segmentation_is_running() or self._chapter_needs_segmentation():
            return "segment"
        chapter = self._active_chapter()
        if chapter is None or not chapter.vignettes:
            return "segment"
        current_chapter_key = self.project.chapter_num
        if any(chapter_num == current_chapter_key for chapter_num, _index in self.text_prep_queued):
            return "parse"
        if not self.current_chapter_is_fully_parsed():
            return "parse"
        if any(chapter_num == current_chapter_key for chapter_num, _index in self.generation_queued):
            return "image_gen"
        if any(
            not vignette.locked
            and (vignette.dirty or self._best_image_path(vignette) is None)
            for vignette in chapter.vignettes
        ):
            return "image_gen"
        return None

    def _chapter_by_num(self, chapter_num: int) -> ChapterView | None:
        for chapter in self.project.chapters:
            if chapter.chapter == chapter_num:
                return chapter
        if chapter_num == self.project.chapter_num:
            return ChapterView(
                chapter=self.project.chapter_num,
                title=self.project.chapter_title,
                folder=self.project.chapter_folder,
                passages=self.project.passages,
                vignettes=self.project.vignettes,
                illustration_directions=self.project.illustration_directions,
            )
        return None

    def _active_chapter(self) -> ChapterView | None:
        return self._chapter_by_num(self.project.chapter_num)

    def _chapter_segmentation_is_running(self, chapter_num: int | None = None) -> bool:
        target_chapter = chapter_num or self.project.chapter_num
        return target_chapter in self.segment_task_chapters.values()

    def _chapter_path(self, chapter_num: int | None = None, chapter_folder: str | None = None) -> Path:
        chapter_num = chapter_num or self.project.chapter_num
        folder = chapter_folder
        if folder is None:
            chapter = self._chapter_by_num(chapter_num)
            folder = chapter.folder if chapter is not None else f"ch{chapter_num:02d}"
        return self.project.folder / "chapters" / folder

    def _chapter_prefix(self, chapter_num: int | None = None) -> str:
        return f"ch{(chapter_num or self.project.chapter_num):02d}"

    def _generation_key(self, index: int, chapter_num: int | None = None) -> GenerationKey:
        return (chapter_num or self.project.chapter_num, index)

    def _job_key(self, job: PreviewGenerationJob) -> GenerationKey:
        return (job.chapter_num, job.index)

    def _result_key(self, result: PreviewGenerationResult) -> GenerationKey:
        return (result.chapter_num, result.index)

    def _generation_label(self, key: GenerationKey) -> str:
        chapter_num, index = key
        chapter = self._chapter_by_num(chapter_num)
        title = chapter.title if chapter is not None else f"Chapter {chapter_num}"
        unit = "panel" if self.project.mode == "storyboard" else "vignette"
        vignette_number = index + 1
        if chapter is not None and 0 <= index < len(chapter.vignettes):
            vignette_number = chapter.vignettes[index].index
        if chapter_num == self.project.chapter_num:
            return f"{unit} {vignette_number}"
        return f"{title} {unit} {vignette_number}"

    def _backend_status_suffix(self, result: PreviewGenerationResult) -> str:
        metadata = result.backend_metadata
        if not metadata:
            return ""
        label = str(metadata.get("placement") or metadata.get("device") or metadata.get("execution") or "").strip()
        load_elapsed = metadata.get("load_elapsed_seconds")
        if isinstance(load_elapsed, (int, float)) and load_elapsed > 0:
            load_text = f"load {load_elapsed:.1f}s"
            label = f"{label}, {load_text}" if label else load_text
        loras_active = metadata.get("loras_active")
        if isinstance(loras_active, list) and loras_active:
            lora_text = f"{len(loras_active)} LoRA" if len(loras_active) == 1 else f"{len(loras_active)} LoRAs"
            label = f"{label}, {lora_text}" if label else lora_text
        actual_steps = metadata.get("actual_steps")
        if isinstance(actual_steps, int):
            step_text = f"{actual_steps} steps"
            label = f"{label}, {step_text}" if label else step_text
        prompt_token_count = metadata.get("prompt_token_count")
        prompt_token_limit = metadata.get("prompt_token_limit")
        if isinstance(prompt_token_count, int) and isinstance(prompt_token_limit, int):
            token_text = f"prompt {prompt_token_count}/{prompt_token_limit} tokens"
            label = f"{label}, {token_text}" if label else token_text
        return f" - {label}" if label else ""

    def _empty_result_for_key(self, key: GenerationKey, error: str | None = None) -> PreviewGenerationResult:
        chapter_num, index = key
        chapter = self._chapter_by_num(chapter_num)
        vignette = chapter.vignettes[index] if chapter is not None and 0 <= index < len(chapter.vignettes) else None
        return PreviewGenerationResult(
            index=index,
            vignette_index=vignette.index if vignette is not None else index + 1,
            chapter_num=chapter_num,
            chapter_folder=chapter.folder if chapter is not None else f"ch{chapter_num:02d}",
            chapter_title=chapter.title if chapter is not None else f"Chapter {chapter_num}",
            source_text=vignette.source_text if vignette is not None else "",
            seed=vignette.seed or self.seed + index if vignette is not None else self.seed + index,
            error=error,
        )

    def _resolve_project_path(self, path_value: str | None) -> Path | None:
        if not path_value:
            return None
        path = Path(path_value)
        return path if path.is_absolute() else self.project.folder / path

    def _best_image_path(self, vignette: VignetteView) -> Path | None:
        for path in (vignette.image_path, vignette.preview_path):
            if path and path.exists():
                return path
        return None

    def _image_meets_target_resolution(self, path: Path, vignette: VignetteView) -> bool:
        from pipeline.preview_pipeline import scene_resolution_for_aspect

        target_width, target_height = scene_resolution_for_aspect(
            *self.project.image_gen.resolution,
            vignette.aspect_ratio,
        )
        try:
            from PIL import Image

            with Image.open(path) as image:
                width, height = image.size
        except Exception:
            return False
        return width >= target_width and height >= target_height

    def _image_needs_refresh(self, vignette: VignetteView) -> bool:
        if vignette.dirty:
            return True
        path = self._best_image_path(vignette)
        return path is None or not self._image_meets_target_resolution(path, vignette)

    def is_browsing_history(self) -> bool:
        current = self.current_vignette()
        return self.viewing_version is not None and self.viewing_version != current.current_version

    def _display_image_path(self) -> Path | None:
        current = self.current_vignette()
        if self.viewing_version is not None:
            version_path = best_version_image_path(self._chapter_path(), current.index, self.viewing_version)
            if version_path:
                return version_path
        return self._best_image_path(current)

    def _sync_preview_to_selection(self) -> None:
        path = self._display_image_path()
        self.generated_image_path = path
        self.clear_texture()
        self.clear_animation_texture()
        self.preview_ready = path is not None

    def clear_texture(self) -> None:
        if isinstance(self.texture, Texture):
            release_texture(self.texture)
        self.texture = None

    def clear_animation_texture(self) -> None:
        if isinstance(self.animation_texture, AnimatedTexture):
            release_texture(self.animation_texture)
        self.animation_texture = None

    def clear_toolbar_icons(self) -> None:
        for texture in self.toolbar_icons.values():
            release_texture(texture)
        self.toolbar_icons.clear()

    def clear_portrait_textures(self) -> None:
        for texture in self.portrait_textures.values():
            release_texture(texture)
        self.portrait_textures.clear()

    def close_project(self, *, wait_for_inference: bool = False) -> None:
        """Stop project work without touching process-owned model memory."""
        if self.generation_worker is not None:
            self.generation_worker.stop(
                wait=wait_for_inference,
                cancel_pending=True,
                timeout_seconds=None if wait_for_inference else 5.0,
            )
        self.segment_task_id = None
        self.segment_task_chapter_num = None
        self.segment_task_chapters.clear()
        self.clear_texture()
        self.clear_animation_texture()
        self.clear_toolbar_icons()
        self.clear_portrait_textures()

    def shutdown(self) -> None:
        self.close_project(wait_for_inference=True)
        try:
            from pipeline.model_lifecycle import shutdown_models

            shutdown_models()
        except Exception:
            pass

    def set_generation_error(self, message: str | None) -> None:
        if message != self.generation_error:
            self.show_error_technical = False
        self.generation_error = message
        if message is None:
            self.show_error_technical = False

    def _load_viewing_version_metadata(self) -> None:
        self.viewing_version_blurb = ""
        self.viewing_version_prompt = ""
        self.viewing_version_negative_prompt = ""
        current = self.current_vignette()
        if self.viewing_version is None:
            return
        version = load_version(self._chapter_path(), current.index, self.viewing_version)
        if version:
            self.viewing_version_blurb = version.blurb
            self.viewing_version_prompt = version.image_prompt
            self.viewing_version_negative_prompt = version.negative_prompt

    def set_viewing_version(self, version_num: int | None) -> None:
        current = self.current_vignette()
        if version_num is not None and version_num not in current.versions:
            return
        self.viewing_version = version_num
        self._load_viewing_version_metadata()
        self._sync_preview_to_selection()

    def step_viewing_version(self, delta: int) -> None:
        versions = self.current_vignette().versions
        if not versions:
            return
        current_version = self.viewing_version or self.current_vignette().current_version
        if current_version in versions:
            position = versions.index(current_version)
        else:
            self.set_viewing_version(versions[-1])
            return
        position = max(0, min(position + delta, len(versions) - 1))
        self.set_viewing_version(versions[position])

    def _saved_vignette_for_index(
        self,
        index: int,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
    ):
        chapter_num = chapter_num or self.project.chapter_num
        chapter_path = self._chapter_path(chapter_num, chapter_folder)
        vignettes = load_vignettes(chapter_path) if (chapter_path / "vignettes.json").exists() else []
        chapter = self._chapter_by_num(chapter_num)
        views = chapter.vignettes if chapter is not None else self.project.vignettes
        view = views[index]
        for fallback_index, vignette in enumerate(vignettes):
            saved_index = vignette.index if vignette.index > 0 else fallback_index + 1
            if saved_index == view.index:
                return vignette, vignettes
        return None, vignettes

    def _ensure_saved_vignette_for_index(
        self,
        index: int,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
    ):
        chapter_num = chapter_num or self.project.chapter_num
        saved_vignette, vignettes = self._saved_vignette_for_index(index, chapter_num, chapter_folder)
        if saved_vignette is not None:
            return saved_vignette, vignettes

        chapter = self._chapter_by_num(chapter_num)
        views = chapter.vignettes if chapter is not None else self.project.vignettes
        view = views[index]
        saved_vignette = Vignette(
            id=f"{self._chapter_prefix(chapter_num)}_v{view.index:03d}",
            chapter=chapter_num,
            index=view.index,
            source_text=view.source_text,
            blurb=view.blurb,
            image_prompt=view.image_prompt,
            last_applied_illustration_directions=view.last_applied_illustration_directions,
            animation_prompt=view.animation_prompt,
            negative_prompt=view.negative_prompt,
            seed=view.seed,
            current_version=view.current_version,
            next_version=view.next_version,
            status=VignetteStatus.PENDING,
            dirty=view.dirty,
            locked=view.locked,
            entities_present=list(view.entities_present),
            prompt_manual=view.prompt_manual,
            last_generated_prompt=view.last_generated_prompt,
            last_generated_negative_prompt=view.last_generated_negative_prompt,
            aspect_ratio=view.aspect_ratio,
        )
        vignettes.append(saved_vignette)
        return saved_vignette, vignettes

    def _saved_vignette_for_current(self):
        return self._saved_vignette_for_index(self.selected_passage)

    def _refresh_view_from_saved(self, view: VignetteView, saved_vignette: Vignette, chapter_path: Path) -> None:
        view.blurb = saved_vignette.blurb or view.blurb
        view.image_prompt = saved_vignette.image_prompt or view.image_prompt
        view.last_applied_illustration_directions = saved_vignette.last_applied_illustration_directions
        view.animation_prompt = saved_vignette.animation_prompt
        view.negative_prompt = saved_vignette.negative_prompt
        view.status = saved_vignette.status.value
        view.dirty = saved_vignette.dirty
        view.locked = saved_vignette.locked
        view.prompt_manual = saved_vignette.prompt_manual
        view.last_generated_prompt = saved_vignette.last_generated_prompt
        view.last_generated_negative_prompt = saved_vignette.last_generated_negative_prompt
        view.aspect_ratio = saved_vignette.aspect_ratio
        view.preview_path = self._resolve_project_path(saved_vignette.preview_path)
        view.image_path = self._resolve_project_path(saved_vignette.image_path)
        view.animation_path = self._resolve_project_path(saved_vignette.animation_path)
        view.current_version = saved_vignette.current_version
        view.next_version = saved_vignette.next_version
        view.seed = saved_vignette.seed
        view.versions = list_saved_versions(saved_vignette, chapter_path)
        view.entities_present = list(saved_vignette.entities_present)

    def _refresh_vignette_from_saved(
        self,
        index: int,
        saved_vignette: Vignette,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
    ) -> None:
        chapter_num = chapter_num or self.project.chapter_num
        chapter_path = self._chapter_path(chapter_num, chapter_folder)
        chapter = self._chapter_by_num(chapter_num)
        views = chapter.vignettes if chapter is not None else self.project.vignettes
        current = views[index]
        current.blurb = saved_vignette.blurb or current.blurb
        current.image_prompt = saved_vignette.image_prompt or current.image_prompt
        current.last_applied_illustration_directions = saved_vignette.last_applied_illustration_directions
        current.animation_prompt = saved_vignette.animation_prompt
        current.negative_prompt = saved_vignette.negative_prompt
        current.status = saved_vignette.status.value
        current.dirty = saved_vignette.dirty
        current.locked = saved_vignette.locked
        current.prompt_manual = saved_vignette.prompt_manual
        current.last_generated_prompt = saved_vignette.last_generated_prompt
        current.last_generated_negative_prompt = saved_vignette.last_generated_negative_prompt
        current.aspect_ratio = saved_vignette.aspect_ratio
        current.preview_path = self._resolve_project_path(saved_vignette.preview_path)
        current.image_path = self._resolve_project_path(saved_vignette.image_path)
        current.animation_path = self._resolve_project_path(saved_vignette.animation_path)
        current.current_version = saved_vignette.current_version
        current.next_version = saved_vignette.next_version
        current.seed = saved_vignette.seed
        current.versions = list_saved_versions(saved_vignette, chapter_path)
        current.entities_present = list(saved_vignette.entities_present)

    def _refresh_current_from_saved(self, saved_vignette: Vignette) -> None:
        self._refresh_vignette_from_saved(self.selected_passage, saved_vignette)

    def make_viewing_version_current(self) -> None:
        if self.viewing_version is None:
            return
        saved_vignette, vignettes = self._saved_vignette_for_current()
        if saved_vignette is None:
            return
        make_current(saved_vignette, self.viewing_version, self._chapter_path())
        save_vignettes(vignettes, self._chapter_path())
        saved_vignette, _ = self._saved_vignette_for_current()
        self._refresh_current_from_saved(saved_vignette)
        self.current_vignette().versions = sorted(self.current_vignette().versions)
        self.viewing_version = self.current_vignette().current_version
        self._load_viewing_version_metadata()
        self._sync_preview_to_selection()
        self.blurb = self.current_vignette().blurb
        self.prompt = self.current_vignette().image_prompt
        self.prompt_draft = self.prompt
        self.negative_prompt = self.current_vignette().negative_prompt
        self.negative_prompt_draft = self.negative_prompt

    def delete_viewing_version(self) -> None:
        if self.viewing_version is None or self.viewing_version == self.current_vignette().current_version:
            return
        saved_vignette, vignettes = self._saved_vignette_for_current()
        if saved_vignette is None:
            return
        delete_version(saved_vignette, self.viewing_version, self._chapter_path())
        save_vignettes(vignettes, self._chapter_path())
        current = self.current_vignette()
        current.versions = [version for version in current.versions if version != self.viewing_version]
        self.viewing_version = current.current_version if current.current_version in current.versions else None
        self._load_viewing_version_metadata()
        self._sync_preview_to_selection()

    def _preview_output_path(
        self,
        vignette: VignetteView,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
        request_seq: int | None = None,
    ) -> Path:
        suffix = f"_q{request_seq:06d}" if request_seq is not None else ""
        return (
            self._chapter_path(chapter_num, chapter_folder)
            / "images"
            / f"ui_preview_e{self.generation_epoch:04d}{suffix}_v{vignette.index:03d}.png"
        )

    def _next_preview_output_path(
        self,
        vignette: VignetteView,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
    ) -> Path:
        self.generation_request_seq += 1
        return self._preview_output_path(vignette, chapter_num, chapter_folder, self.generation_request_seq)

    def _animation_output_path(
        self,
        vignette: VignetteView,
        chapter_num: int | None = None,
        chapter_folder: str | None = None,
    ) -> Path:
        return self._chapter_path(chapter_num, chapter_folder) / "images" / f"v{vignette.index:03d}.apng"

    def _ensure_generation_worker(self) -> BackgroundWorker:
        if self.generation_worker is None:
            self.generation_worker = BackgroundWorker(self._run_generation_task)
        return self.generation_worker

    def _drain_queue(self, queue_obj: Queue) -> None:
        while True:
            try:
                queue_obj.get_nowait()
            except Empty:
                break

    def _clear_generation_runtime_state(self) -> None:
        self.generation_epoch += 1
        if self.generation_worker is not None:
            self.generation_worker.stop(wait=False, cancel_pending=True)
            self.generation_worker = None
        self.generation_jobs.clear()
        self.generation_queued.clear()
        self.generation_task_ids.clear()
        self.generation_index_by_task.clear()
        self.generation_key_by_task.clear()
        self.text_prep_queued.clear()
        self.text_prep_task_keys.clear()
        self.generation_progress_by_key.clear()
        self.active_generation_index = None
        self.active_generation_key = None
        self.bible_analysis_task_id = None
        self.bible_analysis_progress = None
        self.segment_task_id = None
        self.segment_task_chapter_num = None
        self.segment_task_chapters.clear()
        self.portrait_task_id = None
        self.automatic_portrait_task_id = None
        self.animation_task_id = None
        self.animation_progress = None
        self.animation_status = ""
        self.animation_error = ""
        self.pipeline_test_task_id = None
        self.pipeline_test_progress = None
        self.pipeline_test_status = ""
        self.pipeline_test_error = ""
        self.pipeline_test_result = None
        self._drain_queue(self.generation_results)
        self._drain_queue(self.generation_progress_updates)
        self._drain_queue(self.bible_analysis_progress_updates)
        self._drain_queue(self.animation_progress_updates)
        self._drain_queue(self.pipeline_test_progress_updates)

    def _cancel_generation_for_index(self, index: int, chapter_num: int | None = None) -> None:
        key = self._generation_key(index, chapter_num)
        task_id = self.generation_task_ids.pop(key, None)
        if task_id is not None:
            self.generation_index_by_task.pop(task_id, None)
            self.generation_key_by_task.pop(task_id, None)
            if self.generation_worker is not None:
                self.generation_worker.cancel_pending(task_ids={task_id})
        self.generation_queued.discard(key)
        self.generation_jobs = [job for job in self.generation_jobs if self._job_key(job) != key]

    def _queue_counts(self) -> tuple[GenerationKey | None, int]:
        worker = self.generation_worker
        active = self.active_generation_key
        queued = len(self.generation_jobs) + len(self.text_prep_queued)
        if worker is not None:
            active_task = worker.active_task()
            worker_pending = worker.pending_count()
            if active_task is not None:
                active = self.generation_key_by_task.get(active_task.task_id, active)
                if active is None and active_task.task_id in self.text_prep_task_keys:
                    prep_keys = self.text_prep_task_keys[active_task.task_id]
                    active = next(iter(prep_keys), None)
                    queued = max(worker_pending, max(0, len(self.text_prep_queued) - 1))
                else:
                    queued = worker_pending + len(self.text_prep_queued)
            else:
                queued = max(worker_pending, len(self.text_prep_queued))
        return active, queued

    def _queue_status_text(self) -> str:
        if self.segment_task_chapters:
            count = len(self.segment_task_chapters)
            return "segmenting chapter" if count == 1 else f"segmenting {count} chapters"
        active, queued = self._queue_counts()
        if active is not None:
            progress = self.generation_progress_by_key.get(active)
            if progress is not None:
                label = self._progress_text(active, progress)
                return f"{label}, {queued} queued" if queued else label
            return f"generating {self._generation_label(active)}, {queued} queued"
        if queued:
            return f"{queued} queued"
        return "ready" if self.status.startswith(("generating", "queued")) else self.status

    def _progress_text(self, key: GenerationKey, progress: ImageProgress | None = None) -> str:
        progress = progress or self.generation_progress_by_key.get(key)
        scene = self._generation_label(key)
        if progress is None:
            return f"generating {scene}"
        label = progress.label.strip() or "Working"
        if progress.current is not None and progress.total:
            if progress.total == 100:
                return f"{scene}: {label} {progress.current}%"
            return f"{scene}: {label} {progress.current}/{progress.total}"
        return f"{scene}: {label}"

    def _progress_fraction(self, key: GenerationKey) -> float | None:
        progress = self.generation_progress_by_key.get(key)
        return progress.fraction if progress is not None else None

    def _apply_generation_progress_payload(self, key: GenerationKey, progress: ImageProgress) -> None:
        if progress.phase != "llm_blurb_done":
            return
        blurb = progress.detail.strip()
        if not blurb:
            return
        chapter = self._chapter_by_num(key[0])
        if chapter is None or not (0 <= key[1] < len(chapter.vignettes)):
            return
        vignette = chapter.vignettes[key[1]]
        vignette.blurb = blurb
        is_selected = key[0] == self.project.chapter_num and key[1] == self.selected_passage
        if is_selected and not self.blurb_editing and not self.is_browsing_history():
            self.blurb = blurb
            self.blurb_draft = blurb

    def _drain_generation_progress_updates(self) -> None:
        while True:
            try:
                update = self.generation_progress_updates.get_nowait()
            except Empty:
                break
            task_id: str | None = None
            if len(update) == 4:
                epoch, task_id, key, progress = update
                if epoch != self.generation_epoch:
                    continue
            elif len(update) == 3:
                epoch, key, progress = update
                if epoch != self.generation_epoch:
                    continue
            else:
                key, progress = update
            if self._progress_update_is_current(task_id, key):
                self._apply_generation_progress_payload(key, progress)
                self.generation_progress_by_key[key] = progress
                if key == self.active_generation_key or key in self.text_prep_queued:
                    self.status = self._progress_text(key, progress)

    def _progress_update_is_current(self, task_id: str | None, key: GenerationKey) -> bool:
        if task_id is None:
            return key in self.generation_queued or key in self.text_prep_queued or key == self.active_generation_key
        if self.generation_key_by_task.get(task_id) == key:
            return self.generation_task_ids.get(key) == task_id
        prep_keys = self.text_prep_task_keys.get(task_id)
        if prep_keys is not None:
            return key in prep_keys and key in self.text_prep_queued
        return False

    def _chapter_missing_generation_indexes(
        self,
        chapter_num: int | None = None,
        prioritize_current: bool = True,
    ) -> list[int]:
        target_chapter_num = chapter_num or self.project.chapter_num
        chapter = self._chapter_by_num(target_chapter_num)
        if chapter is None:
            return []
        ordered: list[int] = []

        def add_if_missing(index: int, allow_locked: bool = False) -> None:
            if index in ordered or not (0 <= index < len(chapter.vignettes)):
                return
            vignette = chapter.vignettes[index]
            key = self._generation_key(index, target_chapter_num)
            if vignette.locked and not allow_locked:
                return
            if key in self.generation_queued or key in self.text_prep_queued:
                return
            if self._image_needs_refresh(vignette):
                ordered.append(index)

        if prioritize_current and target_chapter_num == self.project.chapter_num:
            add_if_missing(self.selected_passage, allow_locked=True)
        for index in range(len(chapter.vignettes)):
            add_if_missing(index)
        return ordered

    def _vignette_needs_text_prep(
        self,
        vignette: VignetteView,
        allow_locked: bool = False,
        illustration_directions: str | None = None,
    ) -> bool:
        from pipeline.preview_pipeline import is_generic_fallback_prompt, is_output_template_placeholder

        if vignette.locked and not allow_locked:
            return False
        if not vignette.source_text.strip():
            return False
        active_directions = (
            self.project.illustration_directions
            if illustration_directions is None
            else illustration_directions
        )
        if (
            not vignette.prompt_manual
            and active_directions.strip()
            != vignette.last_applied_illustration_directions.strip()
        ):
            return True
        if not vignette.image_prompt.strip():
            return True
        if not vignette.prompt_manual and is_output_template_placeholder(vignette.image_prompt):
            return True
        if not vignette.prompt_manual and is_generic_fallback_prompt(vignette.image_prompt):
            return True
        if not vignette.animation_prompt.strip():
            return True
        if (
            not vignette.blurb.strip()
            or vignette.blurb == PENDING_SCENE_BLURB
            or is_output_template_placeholder(vignette.blurb)
        ):
            return True
        return False

    def _chapter_missing_text_prep_indexes(
        self,
        chapter_num: int | None = None,
        prioritize_current: bool = True,
    ) -> list[int]:
        target_chapter_num = chapter_num or self.project.chapter_num
        chapter = self._chapter_by_num(target_chapter_num)
        if chapter is None:
            return []
        ordered: list[int] = []

        def add_if_missing(index: int, allow_locked: bool = False) -> None:
            if index in ordered or not (0 <= index < len(chapter.vignettes)):
                return
            key = self._generation_key(index, target_chapter_num)
            if key in self.generation_queued or key in self.text_prep_queued:
                return
            if self._vignette_needs_text_prep(
                chapter.vignettes[index],
                allow_locked=allow_locked,
                illustration_directions=self.project.illustration_directions,
            ):
                ordered.append(index)

        if prioritize_current and target_chapter_num == self.project.chapter_num:
            add_if_missing(self.selected_passage, allow_locked=True)
        for index in range(len(chapter.vignettes)):
            add_if_missing(index)
        return ordered

    def _prepare_project_on_load(self) -> None:
        missing_chapters = [chapter for chapter in self.project.chapters if self._chapter_needs_segmentation(chapter.chapter)]
        if missing_chapters:
            self._queue_chapter_segmentations(missing_chapters)
            return
        active_chapter = self._active_chapter()
        if active_chapter is not None and self._chapter_exceeds_target_vignette_count(active_chapter.chapter):
            self._mark_chapter_needs_resegment(active_chapter)
            return
        if self._bible_required_before_text_prep():
            self.analyze_bible()
            return
        self._enqueue_chapter_text_prep(
            self.project.chapter_num,
            prioritize_current=True,
            followup=TextPrepFollowup.QUEUE_IMAGES,
        )

    def _chapter_needs_segmentation(self, chapter_num: int | None = None) -> bool:
        chapter = self._chapter_by_num(chapter_num or self.project.chapter_num)
        if chapter is None:
            return False
        return not (self._chapter_path(chapter.chapter, chapter.folder) / "vignettes.json").exists()

    def _chapter_exceeds_target_vignette_count(self, chapter_num: int | None = None) -> bool:
        if self.project.mode == "storyboard":
            return False
        chapter = self._chapter_by_num(chapter_num or self.project.chapter_num)
        if chapter is None:
            return False
        return chapter.vignette_count > max(self.target_vignettes_per_chapter * 2, self.target_vignettes_per_chapter + 8)

    def _mark_chapter_needs_resegment(self, chapter: ChapterView) -> None:
        self.status = "chapter needs segment"
        self.manuscript_status = (
            f"{chapter.vignette_count} saved scenes; click Segment to rebuild around "
            f"{self.target_vignettes_per_chapter}"
        )

    def _submit_chapter_segmentation(
        self,
        chapter: ChapterView,
        *,
        chapter_text: str | None = None,
        priority: TaskPriority = TaskPriority.CHAPTER,
        manuscript_text: str | None = None,
        show_cover_page_on_success: bool = False,
        queue_after_success: bool = False,
    ) -> str:
        job = ChapterSegmentationJob(
            chapter_num=chapter.chapter,
            chapter_folder=chapter.folder,
            chapter_title=chapter.title,
            chapter_text=chapter_text
            if chapter_text is not None
            else chapter_text_for_title(self.project.input_text, chapter.title, chapter.chapter),
            is_storyboard=self.project.mode == "storyboard",
            use_llm=self.use_llm,
            target_count=self.target_vignettes_per_chapter,
            illustration_directions=self.project.illustration_directions,
            generation_epoch=self.generation_epoch,
            manuscript_text=manuscript_text,
            show_cover_page_on_success=show_cover_page_on_success,
            queue_after_success=queue_after_success,
        )
        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="chapter_segmentation",
            payload={"job": job},
            priority=priority,
            description=f"Segment {chapter.title}",
        )
        task_id = worker.submit(task)
        self.segment_task_chapters[task_id] = chapter.chapter
        if self.segment_task_id is None or chapter.chapter == self.project.chapter_num:
            self.segment_task_id = task_id
            self.segment_task_chapter_num = chapter.chapter
        return task_id

    def _queue_chapter_segmentations(self, chapters: list[ChapterView], start_worker: bool = True) -> None:
        if not chapters:
            return
        ordered = sorted(chapters, key=lambda chapter: 0 if chapter.chapter == self.project.chapter_num else 1)
        for chapter in ordered:
            priority = TaskPriority.IMMEDIATE if chapter.chapter == self.project.chapter_num else TaskPriority.CHAPTER
            self._submit_chapter_segmentation(chapter, priority=priority)
        count = len(ordered)
        chapter_word = "chapter" if count == 1 else "chapters"
        self.manuscript_status = f"segmenting {count} {chapter_word} with LLM"
        self.status = "segmenting chapter"
        if start_worker and self.generation_worker is not None:
            self.generation_worker.start()

    def _bible_required_before_text_prep(self) -> bool:
        return self.use_llm and self.bible_is_empty()

    def _ensure_bible_before_text_prep(self, start_worker: bool = True) -> bool:
        if not self._bible_required_before_text_prep():
            return True
        if self.bible_status.startswith("analysis failed"):
            self.status = "Bible analysis failed"
            return False
        if self.bible_analysis_task_id is None and not self.bible_status.startswith("analysis failed"):
            self.analyze_bible(start_worker=start_worker)
        self.status = "waiting for Bible analysis"
        return False

    def _enqueue_chapter_text_prep(
        self,
        chapter_num: int | None = None,
        prioritize_current: bool = True,
        start_worker: bool = True,
        followup: TextPrepFollowup = TextPrepFollowup.NONE,
        reparse_all: bool = False,
        clear_protected_prompts: bool = False,
    ) -> int:
        if not self._ensure_bible_before_text_prep(start_worker=start_worker):
            return 0
        target_chapter_num = chapter_num or self.project.chapter_num
        chapter = self._chapter_by_num(target_chapter_num)
        if chapter is None:
            return 0
        if reparse_all:
            indexes = []
            preferred = [self.selected_passage] if target_chapter_num == self.project.chapter_num else []
            for index in [*preferred, *range(len(chapter.vignettes))]:
                if index in indexes or not (0 <= index < len(chapter.vignettes)):
                    continue
                vignette = chapter.vignettes[index]
                key = self._generation_key(index, target_chapter_num)
                if (vignette.locked and not clear_protected_prompts) or not vignette.source_text.strip():
                    continue
                if key in self.generation_queued or key in self.text_prep_queued:
                    continue
                indexes.append(index)
        elif followup == TextPrepFollowup.QUEUE_IMAGES:
            indexes = self._chapter_missing_generation_indexes(
                target_chapter_num,
                prioritize_current=prioritize_current,
            )
        else:
            indexes = self._chapter_missing_text_prep_indexes(
                target_chapter_num,
                prioritize_current=prioritize_current,
            )
        if not indexes:
            return 0
        if not self.use_llm:
            if followup == TextPrepFollowup.QUEUE_IMAGES:
                for index in indexes:
                    self._enqueue_generation(
                        index,
                        chapter_num=target_chapter_num,
                        start_worker=start_worker,
                        use_llm=False,
                    )
                return len(indexes)
            self.status = "LLM disabled; no scene text parsed"
            return 0

        width, height = self.project.image_gen.resolution
        bible_snapshot = Bible.from_dict(self.project.bible.to_dict())
        jobs: list[PreviewGenerationJob] = []
        keys: list[GenerationKey] = []
        for index in indexes:
            vignette = chapter.vignettes[index]
            key = self._generation_key(index, target_chapter_num)
            is_selected_scene = target_chapter_num == self.project.chapter_num and index == self.selected_passage
            prompt = self.prompt if is_selected_scene else vignette.image_prompt or passage_prompt(vignette.source_text)
            negative_prompt = ""
            scene_blurb = self.blurb if is_selected_scene else vignette.blurb
            animation_prompt = vignette.animation_prompt
            seed = vignette.seed or self.seed + index
            needs_text_prep = reparse_all or self._vignette_needs_text_prep(
                vignette,
                allow_locked=is_selected_scene,
                illustration_directions=self.project.illustration_directions,
            )
            prompt_is_manual = vignette.prompt_manual and not (reparse_all and clear_protected_prompts)
            preserve_existing_prompt = prompt_is_manual or not needs_text_prep
            if reparse_all:
                scene_blurb = ""
                animation_prompt = ""
                if not prompt_is_manual:
                    prompt = passage_prompt(vignette.source_text)
            jobs.append(
                PreviewGenerationJob(
                    index=index,
                    vignette_index=vignette.index,
                    chapter_num=target_chapter_num,
                    chapter_folder=chapter.folder,
                    chapter_title=chapter.title,
                    project_folder=self.project.folder,
                    passage=vignette.source_text,
                    fallback_prompt=prompt,
                    negative_prompt=negative_prompt,
                    scene_blurb=scene_blurb,
                    illustration_directions=self.project.illustration_directions,
                    seed=seed,
                    output_path=self._next_preview_output_path(vignette, target_chapter_num, chapter.folder),
                    use_llm=self.use_llm and (reparse_all or not preserve_existing_prompt),
                    steps=self.project.image_gen.steps,
                    width=width,
                    height=height,
                    sampler=self.project.image_gen.sampler,
                    bible=bible_snapshot,
                    entity_ids=list(vignette.entities_present),
                    loras_enabled=list(self.project.loras_enabled),
                    preserve_prompt=preserve_existing_prompt,
                    refresh_text=reparse_all,
                    prompt_manual=prompt_is_manual,
                    aspect_ratio=vignette.aspect_ratio,
                    animation_prompt=animation_prompt,
                )
            )
            keys.append(key)
            self.text_prep_queued.add(key)
            if vignette.status == "pending":
                vignette.status = "queued"

        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="chapter_text_prep",
            payload={
                "job": ChapterTextPrepJob(
                    target_chapter_num,
                    chapter.folder,
                    chapter.title,
                    jobs,
                    followup=followup,
                )
            },
            priority=TaskPriority.IMMEDIATE if target_chapter_num == self.project.chapter_num else TaskPriority.CHAPTER,
            description=f"Prepare prompts for {chapter.title}",
        )
        task_id = worker.submit(task)
        self.text_prep_task_keys[task_id] = keys
        # Keep the model transition one-way: finish any real LLM work first,
        # then let portraits and scene images reuse the same loaded FLUX model.
        self._enqueue_missing_character_portraits(start_worker=False)
        if start_worker:
            worker.start()
        count = len(jobs)
        scene_word = "scene" if count == 1 else "scenes"
        self.status = f"preparing text for {count} {scene_word}"
        return count

    def _enqueue_generation(
        self,
        index: int,
        chapter_num: int | None = None,
        force: bool = False,
        front: bool = False,
        allow_locked: bool = False,
        start_worker: bool = True,
        use_llm: bool | None = None,
        preserve_prompt: bool | None = None,
        prompt_manual: bool | None = None,
    ) -> None:
        target_chapter_num = chapter_num or self.project.chapter_num
        chapter = self._chapter_by_num(target_chapter_num)
        if chapter is None or not (0 <= index < len(chapter.vignettes)):
            return
        chapter_is_selected = target_chapter_num == self.project.chapter_num
        key = self._generation_key(index, target_chapter_num)
        vignette = chapter.vignettes[index]
        if vignette.locked and not allow_locked:
            return
        if not force and not self._image_needs_refresh(vignette):
            return
        if not force and key in self.generation_queued:
            return
        if not force and key in self.text_prep_queued:
            return
        if force:
            self._cancel_generation_for_index(index, target_chapter_num)
        if vignette.status == "pending":
            vignette.status = "queued"

        seed = vignette.seed or self.seed + index
        is_selected_scene = chapter_is_selected and index == self.selected_passage
        prompt = self.prompt if is_selected_scene else vignette.image_prompt or passage_prompt(vignette.source_text)
        negative_prompt = ""
        scene_blurb = self.blurb if is_selected_scene else vignette.blurb
        preserve_prompt_value = vignette.prompt_manual if preserve_prompt is None else preserve_prompt
        prompt_manual_value = vignette.prompt_manual if prompt_manual is None else prompt_manual
        self._enqueue_missing_character_portraits(start_worker=False)
        width, height = self.project.image_gen.resolution
        bible_snapshot = Bible.from_dict(self.project.bible.to_dict())
        job = PreviewGenerationJob(
            index=index,
            vignette_index=vignette.index,
            chapter_num=target_chapter_num,
            chapter_folder=chapter.folder,
            chapter_title=chapter.title,
            project_folder=self.project.folder,
            passage=vignette.source_text,
            fallback_prompt=prompt,
            negative_prompt=negative_prompt,
            scene_blurb=scene_blurb,
            illustration_directions=self.project.illustration_directions,
            animation_prompt=vignette.animation_prompt,
            seed=seed,
            output_path=self._next_preview_output_path(vignette, target_chapter_num, chapter.folder),
            force=force,
            use_llm=self.use_llm if use_llm is None else use_llm,
            steps=self.project.image_gen.steps,
            width=width,
            height=height,
            sampler=self.project.image_gen.sampler,
            bible=bible_snapshot,
            entity_ids=list(vignette.entities_present),
            loras_enabled=list(self.project.loras_enabled),
            preserve_prompt=preserve_prompt_value,
            prompt_manual=prompt_manual_value,
            aspect_ratio=vignette.aspect_ratio,
        )
        priority = TaskPriority.IMMEDIATE if front or force or is_selected_scene else TaskPriority.CHAPTER
        task = WorkerTask(
            kind="preview",
            payload={"job": job},
            priority=priority,
            description=f"Preview {self._generation_label(key)}",
        )
        worker = self._ensure_generation_worker()
        task_id = worker.submit(task)
        self.generation_task_ids[key] = task_id
        self.generation_index_by_task[task_id] = index
        self.generation_key_by_task[task_id] = key
        self.generation_jobs = [queued_job for queued_job in self.generation_jobs if self._job_key(queued_job) != key]
        if front:
            self.generation_jobs.insert(0, job)
        else:
            self.generation_jobs.append(job)
        self.generation_queued.add(key)
        if start_worker:
            worker.start()
        self.status = self._queue_status_text()

    def enqueue_missing_previews(
        self,
        prioritize_current: bool = True,
        start_worker: bool = True,
        prepare_text_first: bool = False,
    ) -> None:
        if not self._ensure_bible_before_text_prep(start_worker=start_worker):
            return
        if prepare_text_first:
            self._enqueue_chapter_text_prep(
                prioritize_current=prioritize_current,
                start_worker=start_worker,
                followup=TextPrepFollowup.QUEUE_IMAGES,
            )
            return
        if prioritize_current:
            self._enqueue_generation(self.selected_passage, front=True, allow_locked=True, start_worker=start_worker)
        for index, vignette in enumerate(self.project.vignettes):
            if index == self.selected_passage:
                continue
            if self._image_needs_refresh(vignette):
                self._enqueue_generation(index, start_worker=start_worker)

    def load_input_text_step(self) -> None:
        input_path = self.project.folder / "input.txt"
        try:
            text = input_path.read_text(encoding="utf-8")
        except Exception as exc:
            self.manuscript_status = f"could not load input text: {str(exc)[:80]}"
            self.status = "load text failed"
            return
        self.project.input_text = text
        self.manuscript_draft = text
        self.active_panel = "manuscript"
        self.status = "input text loaded"
        self.manuscript_status = "input text loaded"

    def current_chapter_is_fully_parsed(self) -> bool:
        chapter = self._active_chapter()
        if chapter is None or not chapter.vignettes:
            return False
        parseable = [vignette for vignette in chapter.vignettes if vignette.source_text.strip()]
        return bool(parseable) and all(
            not self._vignette_needs_text_prep(vignette, allow_locked=True) for vignette in parseable
        )

    def request_parse_current_chapter(self, start_worker: bool = True) -> bool:
        if self.current_chapter_is_fully_parsed():
            self.reparse_clear_protected_prompts = False
            self.show_reparse_confirmation = True
            self.status = "confirm reparse"
            return False
        return self.parse_current_chapter(start_worker=start_worker)

    def confirm_reparse_current_chapter(
        self,
        start_worker: bool = True,
        clear_protected_prompts: bool | None = None,
    ) -> bool:
        clear_protected = (
            self.reparse_clear_protected_prompts
            if clear_protected_prompts is None
            else clear_protected_prompts
        )
        self.show_reparse_confirmation = False
        self.reparse_clear_protected_prompts = False
        return self.parse_current_chapter(
            start_worker=start_worker,
            reparse_all=True,
            clear_protected_prompts=clear_protected,
        )

    def cancel_reparse_confirmation(self) -> None:
        self.show_reparse_confirmation = False
        self.reparse_clear_protected_prompts = False
        self.status = "ready"

    def _mark_reparse_blurbs_pending(
        self,
        chapter_num: int,
        clear_protected_prompts: bool = False,
    ) -> int:
        chapter = self._chapter_by_num(chapter_num)
        if chapter is None:
            return 0
        changed = 0
        selected_changed = False
        for index, vignette in enumerate(chapter.vignettes):
            if (vignette.locked and not clear_protected_prompts) or not vignette.source_text.strip():
                continue
            vignette.blurb = PENDING_SCENE_BLURB
            if not vignette.locked:
                vignette.dirty = True
            save_vignette_blurb(
                self.project.folder,
                vignette.index,
                PENDING_SCENE_BLURB,
                chapter_num,
            )
            if clear_protected_prompts:
                vignette.image_prompt = passage_prompt(vignette.source_text)
                vignette.prompt_manual = False
                save_vignette_prompt(
                    self.project.folder,
                    vignette.index,
                    vignette.image_prompt,
                    chapter_num,
                    prompt_manual=False,
                )
            changed += 1
            if chapter_num == self.project.chapter_num and index == self.selected_passage:
                selected_changed = True
        if selected_changed:
            self.blurb = PENDING_SCENE_BLURB
            self.blurb_draft = PENDING_SCENE_BLURB
            self.blurb_editing = False
            self.blurb_pending = False
            if clear_protected_prompts:
                selected = chapter.vignettes[self.selected_passage]
                self.prompt = selected.image_prompt
                self.prompt_draft = self.prompt
                self.prompt_editing = False
                self.prompt_pending = False
        return changed

    def parse_current_chapter(
        self,
        start_worker: bool = True,
        reparse_all: bool = False,
        clear_protected_prompts: bool = False,
    ) -> bool:
        if self.segment_task_chapters:
            self.status = "wait for segmentation"
            return False
        if self._chapter_exceeds_target_vignette_count(self.project.chapter_num):
            chapter = self._active_chapter()
            if chapter is not None:
                self._mark_chapter_needs_resegment(chapter)
            return False
        if self._bible_required_before_text_prep():
            self.bible_status = "analysis needed"
            self.status = "run Analyze first"
            return False
        queued_count = self._enqueue_chapter_text_prep(
            self.project.chapter_num,
            prioritize_current=True,
            start_worker=start_worker,
            followup=TextPrepFollowup.NONE,
            reparse_all=reparse_all,
            clear_protected_prompts=clear_protected_prompts,
        )
        if not queued_count:
            if self.status != "LLM disabled; no scene text parsed":
                self.status = "no scenes need parsing"
            return False
        if reparse_all:
            self._mark_reparse_blurbs_pending(
                self.project.chapter_num,
                clear_protected_prompts=clear_protected_prompts,
            )
        return True

    def generate_current_chapter_images(self, start_worker: bool = True) -> bool:
        if self.segment_task_chapters:
            self.status = "wait for segmentation"
            return False
        if self._chapter_exceeds_target_vignette_count(self.project.chapter_num):
            chapter = self._active_chapter()
            if chapter is not None:
                self._mark_chapter_needs_resegment(chapter)
            return False
        indexes = self._chapter_missing_generation_indexes(self.project.chapter_num, prioritize_current=True)
        if not indexes:
            self.status = "images already generated"
            return False
        for index in indexes:
            vignette = self.project.vignettes[index]
            self._enqueue_generation(
                index,
                chapter_num=self.project.chapter_num,
                start_worker=False,
                use_llm=False,
                preserve_prompt=True,
                prompt_manual=vignette.prompt_manual,
            )
        if start_worker and self.generation_worker is not None:
            self.generation_worker.start()
        count = len(indexes)
        scene_word = "scene" if count == 1 else "scenes"
        self.status = f"queued {count} {scene_word} for image generation"
        return True

    def refresh_generation_progress(self) -> None:
        self._drain_generation_progress_updates()
        self._drain_bible_analysis_progress_updates()
        self._drain_animation_progress_updates()
        self._drain_pipeline_test_progress_updates()
        worker = self.generation_worker
        if worker is None:
            self.active_generation_index = None
            self.active_generation_key = None
            return
        active_task = worker.active_task()
        if active_task is None:
            self.active_generation_index = None
            self.active_generation_key = None
            return
        if active_task.kind == "pipeline_health_test":
            self.active_generation_index = None
            self.active_generation_key = None
            self.status = self.pipeline_test_status or "Testing active pipeline"
            return
        if active_task.kind == "bible_analysis":
            self.active_generation_index = None
            self.active_generation_key = None
            progress = self.bible_analysis_progress
            self.status = progress.label if progress is not None else "Preparing manuscript analysis"
            return
        if active_task.kind == "chapter_segmentation":
            self.active_generation_index = None
            self.active_generation_key = None
            self.status = "segmenting chapter"
            return
        if active_task.kind == "animation_generation":
            self.active_generation_index = None
            self.active_generation_key = None
            if self.animation_progress is not None:
                progress = self.animation_progress
                self.animation_status = progress.label
                self.status = progress.label
            else:
                self.animation_status = "Preparing animation"
                self.status = self.animation_status
            return
        if active_task.kind == "portrait_generation":
            self.active_generation_index = None
            self.active_generation_key = None
            self.portrait_status = "generating 4 face options"
            return
        if active_task.kind == "portrait_batch_generation":
            self.active_generation_index = None
            self.active_generation_key = None
            self.portrait_status = "creating missing character portraits"
            return
        active_key = self.generation_key_by_task.get(active_task.task_id)
        active_is_text_prep = False
        if active_key is None:
            job = active_task.payload.get("job") if isinstance(active_task.payload, dict) else None
            active_key = self._job_key(job) if isinstance(job, PreviewGenerationJob) else None
        if active_key is None and active_task.task_id in self.text_prep_task_keys:
            active_key = next(iter(self.text_prep_task_keys[active_task.task_id]), None)
            active_is_text_prep = True
        self.active_generation_key = active_key
        self.active_generation_index = active_key[1] if active_key is not None else None
        if active_key is None:
            return
        progress = self.generation_progress_by_key.get(active_key)
        if progress is not None:
            self.status = self._progress_text(active_key, progress)
        chapter = self._chapter_by_num(active_key[0])
        if chapter is not None and 0 <= active_key[1] < len(chapter.vignettes):
            chapter.vignettes[active_key[1]].status = "queued" if active_is_text_prep else "generating"

    def _drain_animation_progress_updates(self) -> None:
        while True:
            try:
                task_id, progress = self.animation_progress_updates.get_nowait()
            except Empty:
                break
            if task_id != self.animation_task_id:
                continue
            self.animation_progress = progress
            self.animation_status = progress.label

    def _drain_bible_analysis_progress_updates(self) -> None:
        while True:
            try:
                task_id, progress = self.bible_analysis_progress_updates.get_nowait()
            except Empty:
                break
            if task_id != self.bible_analysis_task_id:
                continue
            previous_fraction = self.bible_analysis_progress.fraction if self.bible_analysis_progress else None
            if previous_fraction is not None and progress.fraction is not None and progress.fraction < previous_fraction:
                progress = ImageProgress(
                    phase=progress.phase,
                    label=progress.label,
                    current=self.bible_analysis_progress.current,
                    total=self.bible_analysis_progress.total,
                    detail=progress.detail,
                )
            self.bible_analysis_progress = progress
            self.bible_status = progress.label

    @staticmethod
    def _release_image_model_for_text_task() -> None:
        """Release an incompatible image model before a text task."""
        from pipeline.model_lifecycle import runtime_config, shared_pipeline_is_managed
        from pipeline.generation import backend_cache_is_loaded, reset_backend_cache

        if shared_pipeline_is_managed():
            return
        config = runtime_config()
        if backend_cache_is_loaded(config.image_backend):
            reset_backend_cache()

    @staticmethod
    def _release_text_model_for_image_task() -> None:
        """Release an incompatible parser model before an image task."""
        from pipeline.model_lifecycle import runtime_config, shared_pipeline_is_managed
        from pipeline.llm import reset_text_llm_cache, text_llm_cache_is_loaded

        if shared_pipeline_is_managed():
            return
        config = runtime_config()
        if text_llm_cache_is_loaded(config.llm):
            reset_text_llm_cache()

    @staticmethod
    def _chapter_text_prep_uses_llm(job: ChapterTextPrepJob) -> bool:
        """Return whether this batch contains prompt work that will load the text model."""
        return any(scene_job.use_llm and not scene_job.preserve_prompt for scene_job in job.jobs)

    def _run_generation_task(self, task: WorkerTask) -> object:
        payload = task.payload if isinstance(task.payload, dict) else {}
        if task.kind == "bible_analysis" and bool(payload.get("use_llm", True)):
            self._release_image_model_for_text_task()
        elif task.kind == "chapter_segmentation":
            segment_job = payload.get("job")
            if isinstance(segment_job, ChapterSegmentationJob) and segment_job.use_llm:
                self._release_image_model_for_text_task()
        elif task.kind == "chapter_text_prep":
            text_job = payload.get("job")
            if isinstance(text_job, ChapterTextPrepJob) and self._chapter_text_prep_uses_llm(text_job):
                self._release_image_model_for_text_task()
        elif task.kind in {"preview", "portrait_generation", "portrait_batch_generation"}:
            self._release_text_model_for_image_task()
        elif task.kind == "animation_generation":
            self._release_image_model_for_text_task()
            self._release_text_model_for_image_task()

        if task.kind == "bible_analysis":
            return self._run_bible_analysis_task(task)
        if task.kind == "pipeline_health_test":
            return self._run_pipeline_health_test_task(task)
        if task.kind == "chapter_segmentation":
            return self._run_chapter_segmentation_task(task)
        if task.kind == "chapter_text_prep":
            return self._run_chapter_text_prep_task(task)
        if task.kind == "animation_generation":
            job = task.payload.get("job") if isinstance(task.payload, dict) else None
            if not isinstance(job, AnimationJob):
                raise ValueError("Animation task missing generation job payload")

            def progress_callback(progress: ImageProgress) -> None:
                self.animation_progress_updates.put((task.task_id, progress))

            return generate_animation(job, progress_callback=progress_callback)
        if task.kind == "portrait_generation":
            from pipeline.portrait import PortraitGenerationJob, generate_portrait_candidates

            job = task.payload.get("job") if isinstance(task.payload, dict) else None
            if not isinstance(job, PortraitGenerationJob):
                raise ValueError("Portrait task missing generation job payload")
            return generate_portrait_candidates(job)
        if task.kind == "portrait_batch_generation":
            from pipeline.portrait import PortraitBatchGenerationJob, generate_portrait_batch

            job = task.payload.get("job") if isinstance(task.payload, dict) else None
            if not isinstance(job, PortraitBatchGenerationJob):
                raise ValueError("Portrait batch task missing generation job payload")
            return generate_portrait_batch(job)
        job = task.payload.get("job") if isinstance(task.payload, dict) else None
        if not isinstance(job, PreviewGenerationJob):
            raise ValueError("Preview task missing generation job payload")
        return self._run_generation_job(job, task.task_id)

    def _run_bible_analysis_task(self, task: WorkerTask) -> object:
        text = ""
        use_llm = True
        if isinstance(task.payload, dict):
            text = str(task.payload.get("text") or "")
            use_llm = bool(task.payload.get("use_llm", True))
        if not text.strip():
            raise ValueError("No manuscript text was available for Bible analysis")
        if use_llm:
            self._release_image_model_for_text_task()
        from pipeline.bible_synthesis import analyze_bible

        def progress_callback(progress: ImageProgress) -> None:
            self.bible_analysis_progress_updates.put((task.task_id, progress))

        return analyze_bible(
            text,
            use_llm=use_llm,
            progress_callback=progress_callback,
        )

    def _run_chapter_segmentation_task(self, task: WorkerTask) -> ChapterSegmentationResult:
        job = task.payload.get("job") if isinstance(task.payload, dict) else None
        if not isinstance(job, ChapterSegmentationJob):
            raise ValueError("Segmentation task missing chapter job payload")
        if job.use_llm:
            self._release_image_model_for_text_task()
        segmentation = segment_chapter_passages(
            job.chapter_text,
            job.chapter_title,
            is_storyboard=job.is_storyboard,
            use_llm=job.use_llm,
            target_count=job.target_count,
            illustration_directions=job.illustration_directions,
        )
        return ChapterSegmentationResult(
            chapter_num=job.chapter_num,
            chapter_folder=job.chapter_folder,
            chapter_title=job.chapter_title,
            segmentation=segmentation,
            generation_epoch=job.generation_epoch,
            manuscript_text=job.manuscript_text,
            show_cover_page_on_success=job.show_cover_page_on_success,
            queue_after_success=job.queue_after_success,
        )

    def _run_chapter_text_prep_task(self, task: WorkerTask) -> ChapterTextPrepResult:
        job = task.payload.get("job") if isinstance(task.payload, dict) else None
        if not isinstance(job, ChapterTextPrepJob):
            raise ValueError("Text prep task missing chapter job payload")
        return self._run_chapter_text_prep_job(job, task.task_id)

    def _run_chapter_text_prep_job(
        self,
        job: ChapterTextPrepJob,
        task_id: str | None = None,
    ) -> ChapterTextPrepResult:
        if self._chapter_text_prep_uses_llm(job):
            self._release_image_model_for_text_task()
        from pipeline.preview_pipeline import (
            PreviewText,
            PreviewTextBatchRequest,
            prepare_preview_text,
            prepare_preview_text_batch,
            reset_preview_llm_cache,
            scene_resolution_for_aspect,
        )

        epoch = self.generation_epoch
        results_by_index: dict[int, PreviewGenerationResult] = {}
        started_at_by_index: dict[int, float] = {}
        jobs_by_index: dict[int, PreviewGenerationJob] = {}

        def result_from_text(scene_job: PreviewGenerationJob, text: PreviewText) -> PreviewGenerationResult:
            started_at = started_at_by_index.get(scene_job.index)
            elapsed_seconds = time.perf_counter() - started_at if started_at is not None else 0.0
            result_width, result_height = scene_resolution_for_aspect(
                scene_job.width,
                scene_job.height,
                text.aspect_ratio,
            )
            return PreviewGenerationResult(
                index=scene_job.index,
                vignette_index=scene_job.vignette_index,
                chapter_num=scene_job.chapter_num,
                chapter_folder=scene_job.chapter_folder,
                chapter_title=scene_job.chapter_title,
                source_text=scene_job.passage,
                prompt=text.prompt,
                negative_prompt=text.negative_prompt,
                blurb=text.blurb,
                animation_prompt=text.animation_prompt,
                seed=scene_job.seed,
                steps=scene_job.steps,
                width=result_width,
                height=result_height,
                loras_active=text.loras_active,
                elapsed_seconds=elapsed_seconds,
                prompt_manual=scene_job.prompt_manual,
                aspect_ratio=text.aspect_ratio,
                applied_illustration_directions=(
                    scene_job.illustration_directions
                    if scene_job.use_llm and not scene_job.preserve_prompt
                    else None
                ),
            )

        def result_from_error(scene_job: PreviewGenerationJob, started_at: float, error: str) -> PreviewGenerationResult:
            return PreviewGenerationResult(
                index=scene_job.index,
                vignette_index=scene_job.vignette_index,
                chapter_num=scene_job.chapter_num,
                chapter_folder=scene_job.chapter_folder,
                chapter_title=scene_job.chapter_title,
                source_text=scene_job.passage,
                seed=scene_job.seed,
                steps=scene_job.steps,
                width=scene_job.width,
                height=scene_job.height,
                elapsed_seconds=time.perf_counter() - started_at,
                error=error,
                prompt_manual=scene_job.prompt_manual,
            )

        def progress_for_index(index: int, progress: ImageProgress) -> None:
            scene_job = jobs_by_index.get(index)
            if scene_job is None:
                return
            self.generation_progress_updates.put((epoch, task_id, (scene_job.chapter_num, scene_job.index), progress))

        try:
            batch_requests: list[PreviewTextBatchRequest] = []
            single_jobs: list[PreviewGenerationJob] = []
            for scene_job in job.jobs:
                started_at = time.perf_counter()
                started_at_by_index[scene_job.index] = started_at
                jobs_by_index[scene_job.index] = scene_job
                key = (scene_job.chapter_num, scene_job.index)
                text_progress_total = 100 if scene_job.use_llm else 4
                self.generation_progress_updates.put(
                    (
                        epoch,
                        task_id,
                        key,
                        ImageProgress("text_start", "Preparing scene text", 0, text_progress_total),
                    )
                )

                if not scene_job.passage.strip():
                    results_by_index[scene_job.index] = result_from_error(scene_job, started_at, "Scene text was empty")
                    continue
                if scene_job.use_llm:
                    batch_requests.append(
                        PreviewTextBatchRequest(
                            index=scene_job.index,
                            passage=scene_job.passage,
                            fallback_prompt=scene_job.fallback_prompt or passage_prompt(scene_job.passage),
                            scene_blurb=scene_job.scene_blurb,
                            illustration_directions=scene_job.illustration_directions,
                            scene_animation_prompt=scene_job.animation_prompt,
                            scene_negative_prompt=scene_job.negative_prompt,
                            entity_ids=scene_job.entity_ids,
                            project_folder=scene_job.project_folder,
                            loras_enabled=scene_job.loras_enabled,
                            preserve_prompt=scene_job.preserve_prompt,
                            refresh_text=scene_job.refresh_text,
                            aspect_ratio=scene_job.aspect_ratio,
                        )
                    )
                else:
                    single_jobs.append(scene_job)

            batch_text_by_index = prepare_preview_text_batch(
                batch_requests,
                use_llm=True,
                bible=job.jobs[0].bible if job.jobs else None,
                progress_callback=progress_for_index,
            )
            handled_indexes = set(batch_text_by_index)
            for scene_job in job.jobs:
                text = batch_text_by_index.get(scene_job.index)
                if text is None:
                    continue
                results_by_index[scene_job.index] = result_from_text(scene_job, text)

            fallback_jobs = [
                scene_job
                for scene_job in [*single_jobs, *job.jobs]
                if scene_job.passage.strip() and scene_job.index not in handled_indexes
            ]
            seen_fallback_indexes: set[int] = set()
            for scene_job in fallback_jobs:
                if scene_job.index in seen_fallback_indexes:
                    continue
                seen_fallback_indexes.add(scene_job.index)
                key = (scene_job.chapter_num, scene_job.index)
                started_at = started_at_by_index.get(scene_job.index, time.perf_counter())

                def progress_callback(progress: ImageProgress, progress_key: GenerationKey = key) -> None:
                    self.generation_progress_updates.put((epoch, task_id, progress_key, progress))

                try:
                    text = prepare_preview_text(
                        passage=scene_job.passage,
                        fallback_prompt=scene_job.fallback_prompt or passage_prompt(scene_job.passage),
                        use_llm=scene_job.use_llm,
                        scene_blurb=scene_job.scene_blurb,
                        illustration_directions=scene_job.illustration_directions,
                        scene_animation_prompt=scene_job.animation_prompt,
                        scene_negative_prompt=scene_job.negative_prompt,
                        bible=scene_job.bible,
                        entity_ids=scene_job.entity_ids,
                        project_folder=scene_job.project_folder,
                        loras_enabled=scene_job.loras_enabled,
                        preserve_prompt=scene_job.preserve_prompt,
                        aspect_ratio=scene_job.aspect_ratio,
                        progress_callback=progress_callback,
                    )
                    results_by_index[scene_job.index] = result_from_text(scene_job, text)
                    self.generation_progress_updates.put(
                        (epoch, task_id, key, ImageProgress("text_done", "Scene text ready", 4, 4))
                    )
                except Exception as exc:
                    results_by_index[scene_job.index] = result_from_error(scene_job, started_at, str(exc))
        finally:
            if job.followup == TextPrepFollowup.QUEUE_IMAGES:
                from pipeline.model_lifecycle import shared_pipeline_is_managed

                if not shared_pipeline_is_managed():
                    reset_preview_llm_cache()
        results = [
            results_by_index[scene_job.index]
            for scene_job in job.jobs
            if scene_job.index in results_by_index
        ]
        return ChapterTextPrepResult(
            chapter_num=job.chapter_num,
            chapter_folder=job.chapter_folder,
            chapter_title=job.chapter_title,
            results=results,
            followup=job.followup,
        )

    def _run_generation_job(
        self,
        job: PreviewGenerationJob,
        task_id: str | None = None,
    ) -> PreviewGenerationResult | None:
        if not job.passage.strip():
            return None
        if not job.force and job.output_path is not None and job.output_path.exists():
            return None
        started_at = time.perf_counter()
        if job.output_path is None:
            return PreviewGenerationResult(
                index=job.index,
                vignette_index=job.vignette_index,
                chapter_num=job.chapter_num,
                chapter_folder=job.chapter_folder,
                chapter_title=job.chapter_title,
                source_text=job.passage,
                seed=job.seed,
                elapsed_seconds=time.perf_counter() - started_at,
                error="Preview output path was not set",
            )
        try:
            from pipeline.generation import get_last_backend_metadata
            from pipeline.preview_pipeline import (
                run_preview_pipeline,
                scene_aspect_ratio_from_prompt,
                scene_resolution_for_aspect,
            )

            key = (job.chapter_num, job.index)
            epoch = self.generation_epoch

            def progress_callback(progress: ImageProgress) -> None:
                self.generation_progress_updates.put((epoch, task_id, key, progress))

            pipeline_result = run_preview_pipeline(
                passage=job.passage,
                fallback_prompt=job.fallback_prompt or passage_prompt(job.passage),
                scene_negative_prompt=job.negative_prompt,
                seed=job.seed,
                output_path=job.output_path,
                use_llm=job.use_llm,
                scene_blurb=job.scene_blurb,
                bible=job.bible,
                entity_ids=job.entity_ids,
                width=job.width,
                height=job.height,
                steps=job.steps,
                sampler=job.sampler,
                project_folder=job.project_folder,
                loras_enabled=job.loras_enabled,
                preserve_prompt=job.preserve_prompt,
                aspect_ratio=job.aspect_ratio,
                scene_animation_prompt=job.animation_prompt,
                illustration_directions=job.illustration_directions,
                require_character_portraits=True,
                progress_callback=progress_callback,
            )
            image_path, generated_prompt, generated_blurb, generated_negative_prompt = pipeline_result
            result_aspect_ratio = scene_aspect_ratio_from_prompt(generated_prompt, job.aspect_ratio)
            result_width, result_height = scene_resolution_for_aspect(job.width, job.height, result_aspect_ratio)
            backend_metadata = get_last_backend_metadata()
            actual_steps = backend_metadata.get("actual_steps")
            result_steps = actual_steps if isinstance(actual_steps, int) else job.steps
            return PreviewGenerationResult(
                index=job.index,
                vignette_index=job.vignette_index,
                chapter_num=job.chapter_num,
                chapter_folder=job.chapter_folder,
                chapter_title=job.chapter_title,
                source_text=job.passage,
                image_path=image_path,
                prompt=generated_prompt,
                negative_prompt=generated_negative_prompt,
                blurb=generated_blurb,
                animation_prompt=pipeline_result.animation_prompt,
                seed=job.seed,
                steps=result_steps,
                width=result_width,
                height=result_height,
                loras_active=list(backend_metadata.get("loras_active", []))
                if isinstance(backend_metadata.get("loras_active"), list)
                else [],
                elapsed_seconds=time.perf_counter() - started_at,
                backend_metadata=backend_metadata,
                prompt_manual=job.prompt_manual,
                aspect_ratio=result_aspect_ratio,
                applied_illustration_directions=(
                    job.illustration_directions if job.use_llm and not job.preserve_prompt else None
                ),
            )
        except Exception as exc:
            return PreviewGenerationResult(
                index=job.index,
                vignette_index=job.vignette_index,
                chapter_num=job.chapter_num,
                chapter_folder=job.chapter_folder,
                chapter_title=job.chapter_title,
                source_text=job.passage,
                seed=job.seed,
                steps=job.steps,
                width=job.width,
                height=job.height,
                elapsed_seconds=time.perf_counter() - started_at,
                error=str(exc),
            )

    def _persist_preview_result(self, result: PreviewGenerationResult) -> Path | None:
        if result.image_path is None or not result.image_path.exists():
            return result.image_path
        chapter = self._chapter_by_num(result.chapter_num)
        if chapter is not None and not (0 <= result.index < len(chapter.vignettes)):
            return result.image_path
        view = chapter.vignettes[result.index] if chapter is not None else None
        chapter_path = self._chapter_path(result.chapter_num, result.chapter_folder)
        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(
            result.index,
            result.chapter_num,
            result.chapter_folder,
        )
        saved_vignette.source_text = result.source_text or (view.source_text if view is not None else "")
        saved_vignette.blurb = result.blurb or (view.blurb if view is not None else saved_vignette.blurb)
        saved_vignette.image_prompt = result.prompt or (
            view.image_prompt if view is not None else saved_vignette.image_prompt
        )
        if result.applied_illustration_directions is not None:
            saved_vignette.last_applied_illustration_directions = result.applied_illustration_directions
        saved_vignette.animation_prompt = result.animation_prompt or (
            view.animation_prompt if view is not None else saved_vignette.animation_prompt
        )
        saved_vignette.negative_prompt = ""
        saved_vignette.last_generated_prompt = saved_vignette.image_prompt
        saved_vignette.last_generated_negative_prompt = ""
        saved_vignette.aspect_ratio = result.aspect_ratio
        saved_vignette.prompt_manual = result.prompt_manual
        saved_vignette.seed = result.seed
        saved_vignette.loras_active = [
            LoraActive(
                id=str(item.get("id", "")),
                weight=float(item.get("weight", 0.0)),
                sha256=str(item.get("sha256", "")),
            )
            for item in result.loras_active
            if isinstance(item, dict)
        ]

        try:
            from PIL import Image

            with Image.open(result.image_path) as image:
                replace_current_image(saved_vignette, image.copy(), chapter_path, is_preview=True, steps=result.steps)
            save_vignettes(vignettes, chapter_path)
            if view is not None:
                self._refresh_view_from_saved(view, saved_vignette, chapter_path)
            canonical_path = self._best_image_path(view) if view is not None else self._resolve_project_path(
                saved_vignette.preview_path or saved_vignette.image_path
            )
            if canonical_path and canonical_path.resolve() != result.image_path.resolve():
                try:
                    result.image_path.unlink()
                except OSError:
                    pass
            return canonical_path or result.image_path
        except Exception as exc:
            self.set_generation_error(f"Could not save preview: {exc}")
            return result.image_path

    def _remove_stale_preview_output(self, image_path: Path | None) -> None:
        if image_path is None:
            return
        try:
            resolved = image_path.resolve()
            resolved.relative_to(self.project.folder.resolve())
        except (OSError, ValueError):
            return
        if not resolved.is_file() or not resolved.name.startswith("ui_preview_e"):
            return
        try:
            resolved.unlink()
        except OSError:
            pass

    def _discard_stale_generation_payload(self, payload: object) -> None:
        if isinstance(payload, PreviewGenerationResult):
            self._remove_stale_preview_output(payload.image_path)

    def save_current_preview_version(self) -> bool:
        if self.is_browsing_history():
            self.status = "use history first"
            return False
        if self.blurb_editing:
            self.accept_blurb_edit()
        if self.prompt_editing:
            self.accept_prompt_edit()
        if self.negative_prompt_editing:
            self.accept_negative_prompt_edit()
        current = self.current_vignette()
        image_path = self._best_image_path(current)
        if image_path is None or not image_path.exists():
            self.status = "nothing to save"
            return False

        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(self.selected_passage)
        saved_vignette.source_text = current.source_text
        saved_vignette.blurb = self.blurb or current.blurb
        saved_vignette.image_prompt = self.prompt or current.image_prompt
        saved_vignette.animation_prompt = current.animation_prompt
        saved_vignette.negative_prompt = ""
        saved_vignette.aspect_ratio = current.aspect_ratio
        saved_vignette.prompt_manual = current.prompt_manual
        saved_vignette.seed = current.seed or self.seed
        saved_vignette.loras_active = [
            LoraActive(id=item.id, weight=item.weight, sha256=item.sha256) for item in saved_vignette.loras_active
        ]

        try:
            from PIL import Image

            with Image.open(image_path) as image:
                version_num = save_version(saved_vignette, image.copy(), self._chapter_path(), is_preview=True)
            save_vignettes(vignettes, self._chapter_path())
            self._refresh_current_from_saved(saved_vignette)
            self.viewing_version = None
            self._sync_preview_to_selection()
            current = self.current_vignette()
            self.generated_image_path = self._best_image_path(current)
            self.preview_ready = self.generated_image_path is not None
            self.status = f"saved v{version_num}"
            return True
        except Exception as exc:
            self.set_generation_error(f"Could not save version: {exc}")
            self.status = "save failed"
            return False

    def _apply_generation_result(self, result: PreviewGenerationResult) -> None:
        chapter = self._chapter_by_num(result.chapter_num)
        if chapter is None or not (0 <= result.index < len(chapter.vignettes)):
            return
        vignette = chapter.vignettes[result.index]
        is_selected = result.chapter_num == self.project.chapter_num and result.index == self.selected_passage
        vignette.seed = result.seed
        if result.error:
            vignette.status = "failed"
            if is_selected:
                self.set_generation_error(result.error)
                self.preview_ready = False
            return
        if result.prompt:
            vignette.image_prompt = result.prompt
            vignette.prompt_manual = result.prompt_manual
        if result.animation_prompt:
            vignette.animation_prompt = result.animation_prompt
        vignette.aspect_ratio = result.aspect_ratio
        vignette.negative_prompt = ""
        prompt_token_count = result.backend_metadata.get("prompt_token_count")
        prompt_token_limit = result.backend_metadata.get("prompt_token_limit")
        vignette.prompt_token_count = prompt_token_count if isinstance(prompt_token_count, int) else None
        if isinstance(prompt_token_limit, int) and prompt_token_limit > 0:
            vignette.prompt_token_limit = prompt_token_limit
        vignette.prompt_truncated = bool(result.backend_metadata.get("prompt_truncated", False))
        if result.blurb:
            vignette.blurb = result.blurb
        prior_error = self.generation_error
        image_path = self._persist_preview_result(result)
        persist_error = self.generation_error != prior_error
        if image_path:
            vignette = chapter.vignettes[result.index]
            vignette.preview_path = image_path
            vignette.status = "preview"
            vignette.dirty = False
        if is_selected:
            vignette = chapter.vignettes[result.index]
            self.clear_animation_texture()
            self.prompt = vignette.image_prompt
            self.prompt_draft = self.prompt
            self.prompt_editing = False
            self.prompt_pending = False
            self.negative_prompt = vignette.negative_prompt
            self.negative_prompt_draft = self.negative_prompt
            self.negative_prompt_editing = False
            self.negative_prompt_pending = False
            self.blurb = vignette.blurb
            self.blurb_draft = self.blurb
            self.animation_motion_prompt = vignette.animation_prompt or DEFAULT_MOTION_PROMPT
            self.generated_image_path = self._best_image_path(vignette)
            self.preview_ready = self.generated_image_path is not None
            if result.elapsed_seconds > 0:
                self.status = (
                    f"preview {result.width}x{result.height} in {result.elapsed_seconds:.1f}s"
                    f"{self._backend_status_suffix(result)}"
                )
        elif result.elapsed_seconds > 0:
            self.status = (
                f"{self._generation_label(self._result_key(result))} ready in {result.elapsed_seconds:.1f}s"
                f"{self._backend_status_suffix(result)}"
            )
        if not persist_error:
            self.set_generation_error(None)

    def _mark_generation_finished(self, task_id: str | None, key: GenerationKey) -> None:
        self._drain_generation_progress_updates()
        if task_id is not None:
            self.generation_index_by_task.pop(task_id, None)
            self.generation_key_by_task.pop(task_id, None)
        if task_id is None or self.generation_task_ids.get(key) == task_id:
            self.generation_task_ids.pop(key, None)
            self.generation_queued.discard(key)
            self.generation_progress_by_key.pop(key, None)
            self.generation_jobs = [job for job in self.generation_jobs if self._job_key(job) != key]

    def _apply_bible_analysis_result(self, result: object) -> bool:
        bible = getattr(result, "bible", None)
        if bible is None:
            self.bible_status = "analysis failed"
            return False
        source = str(getattr(result, "source", "") or "").lower()
        note = str(getattr(result, "note", "") or "")
        if source != "llm":
            if source == "disabled":
                self.bible_status = "analysis disabled"
                self.set_generation_error(note or "Bible analysis requires the local LLM; no fallback Bible was created.")
            else:
                self.bible_status = "analysis failed"
                self.set_generation_error(f"Bible LLM failed: {note[:160]}" if note else "Bible LLM failed")
            return False
        chosen_art_style = self.project.bible.world_setting.art_style.strip()
        if chosen_art_style:
            bible.world_setting.art_style = chosen_art_style
        self.project.bible = bible
        self.selected_character_id = sorted(bible.characters)[0] if bible.characters else ""
        self.selected_location_id = sorted(bible.locations)[0] if bible.locations else ""
        save_bible(self.project.bible, self.project.folder)
        self.bible_status = "LLM populated"
        self.set_generation_error(None)
        return True

    def _handle_bible_analysis_worker_result(self, task_id: str, payload: object, error: str | None) -> None:
        if self.bible_analysis_task_id != task_id:
            return
        self._drain_bible_analysis_progress_updates()
        self.bible_analysis_task_id = None
        self.bible_analysis_progress = None
        if error:
            self.bible_status = f"analysis failed: {error[:80]}"
            return
        if self._apply_bible_analysis_result(payload) and self.auto_queue_missing:
            for chapter in self.project.chapters:
                self._enqueue_chapter_text_prep(
                    chapter.chapter,
                    prioritize_current=chapter.chapter == self.project.chapter_num,
                    followup=TextPrepFollowup.QUEUE_IMAGES,
                )

    def _handle_chapter_segmentation_worker_result(
        self,
        task_id: str,
        payload: object,
        error: str | None,
    ) -> None:
        if task_id not in self.segment_task_chapters:
            return
        self.segment_task_chapters.pop(task_id, None)
        if self.segment_task_id == task_id:
            next_task_id = next(iter(self.segment_task_chapters), None)
            self.segment_task_id = next_task_id
            self.segment_task_chapter_num = (
                self.segment_task_chapters[next_task_id] if next_task_id is not None else None
            )
        if error:
            self.manuscript_status = f"segment failed: {error[:100]}"
            self.status = "segment failed"
            self.set_generation_error(f"Segmentation failed: {error[:160]}")
            return
        if not isinstance(payload, ChapterSegmentationResult):
            self.manuscript_status = "segment failed: malformed worker result"
            self.status = "segment failed"
            self.set_generation_error("Segmentation failed: malformed worker result")
            return
        if payload.generation_epoch != self.generation_epoch:
            return
        passages = payload.segmentation.passages
        if not passages:
            self.manuscript_status = "no passages found"
            self.status = "segment failed"
            return

        if payload.manuscript_text is not None:
            text = payload.manuscript_text.strip()
            (self.project.folder / "input.txt").write_text(text + "\n", encoding="utf-8")
            self.project.input_text = text
            self.manuscript_draft = text
        self._reset_chapter_to_passages(payload.chapter_num, payload.chapter_folder, passages)
        self.status = "chapter segmented"
        self.manuscript_status = self._segmentation_status_text(payload.segmentation, len(passages))
        if payload.show_cover_page_on_success:
            self.status = "manuscript saved"
            self.show_cover_page = True
        if payload.queue_after_success and self.auto_queue_missing:
            self._enqueue_chapter_text_prep(
                payload.chapter_num,
                prioritize_current=True,
                followup=TextPrepFollowup.QUEUE_IMAGES,
            )

    def _apply_text_prep_result(self, result: PreviewGenerationResult) -> bool:
        chapter = self._chapter_by_num(result.chapter_num)
        if chapter is None or not (0 <= result.index < len(chapter.vignettes)):
            return False
        vignette = chapter.vignettes[result.index]
        is_selected = result.chapter_num == self.project.chapter_num and result.index == self.selected_passage
        if result.error:
            vignette.status = "failed"
            if is_selected:
                self.set_generation_error(result.error)
            return False
        preserve_manual_prompt = vignette.prompt_manual and not result.prompt_manual
        if result.prompt and not preserve_manual_prompt:
            vignette.image_prompt = result.prompt
        if result.applied_illustration_directions is not None and not preserve_manual_prompt:
            vignette.last_applied_illustration_directions = result.applied_illustration_directions
        if result.animation_prompt:
            vignette.animation_prompt = result.animation_prompt
        vignette.aspect_ratio = result.aspect_ratio
        vignette.negative_prompt = ""
        vignette.prompt_token_count = None
        vignette.prompt_truncated = False
        if result.blurb:
            vignette.blurb = result.blurb
        if not preserve_manual_prompt:
            vignette.prompt_manual = result.prompt_manual
        vignette.seed = result.seed
        vignette.dirty = True
        if vignette.status == "pending":
            vignette.status = "queued"

        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(
            result.index,
            result.chapter_num,
            result.chapter_folder,
        )
        saved_vignette.source_text = result.source_text or vignette.source_text
        saved_vignette.blurb = vignette.blurb
        saved_vignette.image_prompt = vignette.image_prompt
        saved_vignette.last_applied_illustration_directions = vignette.last_applied_illustration_directions
        saved_vignette.animation_prompt = vignette.animation_prompt
        saved_vignette.negative_prompt = ""
        saved_vignette.aspect_ratio = vignette.aspect_ratio
        saved_vignette.prompt_manual = vignette.prompt_manual
        saved_vignette.seed = vignette.seed
        saved_vignette.dirty = True
        save_vignettes(vignettes, self._chapter_path(result.chapter_num, result.chapter_folder))

        if is_selected and not self.is_browsing_history():
            if not self.prompt_editing:
                self.prompt = vignette.image_prompt
                self.prompt_draft = self.prompt
                self.prompt_pending = False
            if not self.negative_prompt_editing:
                self.negative_prompt = vignette.negative_prompt
                self.negative_prompt_draft = self.negative_prompt
                self.negative_prompt_pending = False
            if not self.blurb_editing:
                self.blurb = vignette.blurb
                self.blurb_draft = self.blurb
                self.blurb_pending = False
            self.animation_motion_prompt = vignette.animation_prompt or DEFAULT_MOTION_PROMPT
        return True

    def _handle_chapter_text_prep_worker_result(
        self,
        task_id: str,
        payload: object,
        error: str | None,
    ) -> None:
        keys = self.text_prep_task_keys.pop(task_id, [])
        for key in keys:
            self.text_prep_queued.discard(key)
            self.generation_progress_by_key.pop(key, None)
        if error:
            self.set_generation_error(f"Text prep failed: {error[:120]}")
            return
        if not isinstance(payload, ChapterTextPrepResult):
            self.set_generation_error("Text prep failed: malformed worker result")
            return

        image_indexes: list[int] = []
        for result in payload.results:
            if self._apply_text_prep_result(result):
                image_indexes.append(result.index)

        count = len(image_indexes)
        if payload.followup == TextPrepFollowup.QUEUE_IMAGES:
            for index in image_indexes:
                chapter = self._chapter_by_num(payload.chapter_num)
                if chapter is None or not (0 <= index < len(chapter.vignettes)):
                    continue
                vignette = chapter.vignettes[index]
                self._enqueue_generation(
                    index,
                    chapter_num=payload.chapter_num,
                    start_worker=False,
                    use_llm=False,
                    preserve_prompt=True,
                    prompt_manual=vignette.prompt_manual,
                )
            if image_indexes and self.generation_worker is not None:
                self.generation_worker.start()
        if count and payload.followup == TextPrepFollowup.QUEUE_IMAGES:
            scene_word = "scene" if count == 1 else "scenes"
            self.status = f"queued {count} {scene_word} for image generation"
        elif count:
            scene_word = "scene" if count == 1 else "scenes"
            self.status = f"parsed {count} {scene_word}"

    def _handle_animation_worker_result(self, task_id: str, payload: object, error: str | None) -> None:
        if task_id != self.animation_task_id:
            return
        self._drain_animation_progress_updates()
        self.animation_task_id = None
        self.animation_progress = None
        if error:
            self.animation_error = error
            self.animation_status = "animation failed"
            self.status = self.animation_status
            return
        if not isinstance(payload, AnimationResult):
            self.animation_error = "Animation generator returned an invalid result."
            self.animation_status = "animation failed"
            self.status = self.animation_status
            return
        if not payload.output_path.is_file():
            self.animation_error = "Animation generator did not create an output file."
            self.animation_status = "animation failed"
            self.status = self.animation_status
            return

        chapter = self._chapter_by_num(payload.chapter_num)
        if chapter is None:
            return
        view_index = next(
            (index for index, view in enumerate(chapter.vignettes) if view.index == payload.vignette_index),
            None,
        )
        if view_index is None:
            return
        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(
            view_index,
            payload.chapter_num,
            payload.chapter_folder,
        )
        try:
            saved_vignette.animation_path = payload.output_path.relative_to(self.project.folder).as_posix()
        except ValueError:
            saved_vignette.animation_path = str(payload.output_path)
        save_vignettes(vignettes, self._chapter_path(payload.chapter_num, payload.chapter_folder))
        self._refresh_view_from_saved(
            chapter.vignettes[view_index],
            saved_vignette,
            self._chapter_path(payload.chapter_num, payload.chapter_folder),
        )
        is_selected = payload.chapter_num == self.project.chapter_num and view_index == self.selected_passage
        if is_selected:
            self.clear_animation_texture()
        self.animation_error = ""
        self.animation_last_motion_plan = payload.motion_plan
        visual_keyframes = payload.visual_keyframes or payload.generated_keyframes + 1
        self.animation_status = (
            f"animation saved: {payload.duration_seconds}s at {payload.fps} FPS "
            f"({visual_keyframes} mood keyframes, {payload.generated_keyframes} phase-guided FLUX edits, "
            "CPU optical flow)"
        )
        self.status = self.animation_status

    def drain_generation_results(self) -> None:
        self.refresh_generation_progress()
        saw_result = False
        while True:
            try:
                result = self.generation_results.get_nowait()
            except Empty:
                break
            saw_result = True
            self._mark_generation_finished(None, self._result_key(result))
            self._apply_generation_result(result)

        worker = self.generation_worker
        if worker is not None:
            for worker_result in worker.drain_results():
                saw_result = True
                if worker_result.kind == "bible_analysis":
                    self._handle_bible_analysis_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "pipeline_health_test":
                    self._handle_pipeline_health_test_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "chapter_segmentation":
                    self._handle_chapter_segmentation_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "chapter_text_prep":
                    self._handle_chapter_text_prep_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "animation_generation":
                    self._handle_animation_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "portrait_generation":
                    self._handle_portrait_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                if worker_result.kind == "portrait_batch_generation":
                    self._handle_automatic_portrait_worker_result(
                        worker_result.task_id,
                        worker_result.payload,
                        worker_result.error,
                    )
                    continue
                key = self.generation_key_by_task.get(worker_result.task_id)
                if key is None:
                    self._discard_stale_generation_payload(worker_result.payload)
                    continue
                if self.generation_task_ids.get(key) != worker_result.task_id:
                    self._discard_stale_generation_payload(worker_result.payload)
                    self.generation_index_by_task.pop(worker_result.task_id, None)
                    self.generation_key_by_task.pop(worker_result.task_id, None)
                    continue
                if worker_result.error:
                    result = self._empty_result_for_key(key, error=worker_result.error)
                elif isinstance(worker_result.payload, PreviewGenerationResult):
                    result = worker_result.payload
                else:
                    result = self._empty_result_for_key(key)
                self._mark_generation_finished(worker_result.task_id, key)
                self._apply_generation_result(result)
            self.refresh_generation_progress()
        if saw_result:
            self.status = self._queue_status_text()

    def switch_chapter(self, chapter_num: int, passage_index: int = 0) -> None:
        chapter = self._chapter_by_num(chapter_num)
        if chapter is None:
            return
        chapter_position = next(
            (index for index, item in enumerate(self.project.chapters) if item.chapter == chapter_num),
            self.project.chapter_index,
        )
        self.project.chapter_num = chapter.chapter
        self.project.chapter_folder = chapter.folder
        self.project.chapter_title = chapter.title
        self.project.chapter_index = chapter_position
        self.project.passages = chapter.passages
        self.project.vignettes = chapter.vignettes
        self.project.vignette_count = chapter.vignette_count
        self.expanded_chapters.add(chapter.chapter)
        self.select_passage(passage_index, queue_missing=False)
        if self.auto_queue_missing:
            if self._chapter_exceeds_target_vignette_count(chapter.chapter):
                self._mark_chapter_needs_resegment(chapter)
                return
            if self._ensure_bible_before_text_prep():
                self._enqueue_chapter_text_prep(
                    chapter.chapter,
                    prioritize_current=True,
                    followup=TextPrepFollowup.QUEUE_IMAGES,
                )

    def select_previous_chapter(self) -> None:
        if self.project.chapter_index <= 0:
            return
        previous = self.project.chapters[self.project.chapter_index - 1]
        self.switch_chapter(previous.chapter, max(0, previous.vignette_count - 1))

    def select_next_chapter(self) -> None:
        if self.project.chapter_index >= len(self.project.chapters) - 1:
            return
        self.switch_chapter(self.project.chapters[self.project.chapter_index + 1].chapter, 0)

    def open_chapter_snapshot(self, chapter_num: int) -> None:
        self.snapshot_chapter_num = chapter_num
        self.right_tool = "snapshot"

    def select_passage(self, index: int, queue_missing: bool = True) -> None:
        if not self.project.vignettes:
            return
        if index < 0:
            if self.project.chapter_index > 0:
                self.select_previous_chapter()
                return
            index = 0
        elif index >= len(self.project.vignettes):
            if self.project.chapter_index < len(self.project.chapters) - 1:
                self.select_next_chapter()
                return
            index = len(self.project.vignettes) - 1
        next_passage = max(0, min(index, len(self.project.vignettes) - 1))
        self.scroll_to_passage = next_passage != self.selected_passage
        self.selected_passage = next_passage
        vignette = self.current_vignette()
        self.prompt = vignette.image_prompt or passage_prompt(vignette.source_text)
        self.prompt_draft = self.prompt
        self.prompt_editing = False
        self.prompt_pending = False
        self.negative_prompt = vignette.negative_prompt
        self.negative_prompt_draft = self.negative_prompt
        self.negative_prompt_editing = False
        self.negative_prompt_pending = False
        self.blurb = vignette.blurb or vignette.source_text
        self.blurb_draft = self.blurb
        self.blurb_editing = False
        self.blurb_pending = False
        self.animation_motion_prompt = vignette.animation_prompt or DEFAULT_MOTION_PROMPT
        self.set_generation_error(None)
        self.viewing_version = None
        self.viewing_version_blurb = ""
        self.viewing_version_prompt = ""
        self.viewing_version_negative_prompt = ""
        if self.animation_task_id is None:
            self.animation_progress = None
            self.animation_status = ""
            self.animation_error = ""
        self._sync_preview_to_selection()
        if queue_missing and self.auto_queue_missing and self._image_needs_refresh(vignette):
            self._enqueue_chapter_text_prep(
                self.project.chapter_num,
                prioritize_current=True,
                followup=TextPrepFollowup.QUEUE_IMAGES,
            )

    def generation_sanity_flags(self) -> list[object]:
        from pipeline.sanity_check import check_pipeline_output

        return check_pipeline_output(self.project.bible, self.project.vignettes, input_text=self.project.input_text)

    def generate_preview(
        self,
        skip_sanity: bool = False,
        use_llm: bool | None = None,
        preserve_prompt: bool | None = None,
    ) -> None:
        if not self._ensure_bible_before_text_prep():
            return
        if not skip_sanity and not self.sanity_acknowledged:
            flags = self.generation_sanity_flags()
            if flags:
                self.sanity_flags = flags
                self.show_sanity_modal = True
                self.pending_sanity_generation = True
                self.pending_sanity_regen_all = False
                self.pending_sanity_use_llm = use_llm
                self.pending_sanity_preserve_prompt = preserve_prompt
                self.status = "needs review"
                return
        if self.blurb_editing:
            self.accept_blurb_edit()
        if self.prompt_editing:
            self.accept_prompt_edit()
        if self.negative_prompt_editing:
            self.accept_negative_prompt_edit()
        if self.blurb_pending:
            save_vignette_blurb(
                self.project.folder,
                self.current_vignette().index,
                self.blurb,
                chapter_num=self.project.chapter_num,
            )
            self.blurb_pending = False
        if self.prompt_pending:
            self.prompt_pending = not save_vignette_prompt(
                self.project.folder,
                self.current_vignette().index,
                self.prompt,
                chapter_num=self.project.chapter_num,
            )
        if self.negative_prompt_pending:
            self.negative_prompt_pending = not save_vignette_negative_prompt(
                self.project.folder,
                self.current_vignette().index,
                self.negative_prompt,
                chapter_num=self.project.chapter_num,
            )
        self.preview_ready = False
        if self.generated_image_path is not None:
            self.preview_ready = True
        else:
            self.clear_texture()
        self.set_generation_error(None)
        current = self.current_vignette()
        current.image_prompt = self.prompt
        current.negative_prompt = self.negative_prompt
        current.seed = self.seed
        self._enqueue_generation(
            self.selected_passage,
            force=True,
            front=True,
            allow_locked=True,
            use_llm=use_llm,
            preserve_prompt=preserve_prompt,
        )

    def regenerate_all_previews(self, skip_sanity: bool = False, start_worker: bool = True) -> None:
        if not self._ensure_bible_before_text_prep(start_worker=start_worker):
            return
        if not skip_sanity and not self.sanity_acknowledged:
            flags = self.generation_sanity_flags()
            if flags:
                self.sanity_flags = flags
                self.show_sanity_modal = True
                self.pending_sanity_generation = False
                self.pending_sanity_regen_all = True
                self.status = "needs review"
                return
        if self.blurb_editing:
            self.accept_blurb_edit()
        if self.prompt_editing:
            self.accept_prompt_edit()
        if self.negative_prompt_editing:
            self.accept_negative_prompt_edit()
        if self.blurb_pending:
            save_vignette_blurb(
                self.project.folder,
                self.current_vignette().index,
                self.blurb,
                chapter_num=self.project.chapter_num,
            )
            self.blurb_pending = False
        if self.prompt_pending:
            self.prompt_pending = not save_vignette_prompt(
                self.project.folder,
                self.current_vignette().index,
                self.prompt,
                chapter_num=self.project.chapter_num,
            )
        if self.negative_prompt_pending:
            self.negative_prompt_pending = not save_vignette_negative_prompt(
                self.project.folder,
                self.current_vignette().index,
                self.negative_prompt,
                chapter_num=self.project.chapter_num,
            )
        self.set_generation_error(None)
        unlocked_count = sum(1 for vignette in self.project.vignettes if not vignette.locked)
        unit = "panels" if self.project.mode == "storyboard" else "vignettes"
        run_unit = "storyboard" if self.project.mode == "storyboard" else "chapter"
        if unlocked_count == 0:
            self.status = f"no unlocked {unit}"
            return
        self._enqueue_generation(
            self.selected_passage,
            force=True,
            front=True,
            allow_locked=False,
            start_worker=False,
        )
        for index in range(len(self.project.vignettes)):
            if index == self.selected_passage:
                continue
            self._enqueue_generation(index, force=True, allow_locked=False, start_worker=False)
        skipped_locked = sum(1 for vignette in self.project.vignettes if vignette.locked)
        worker = self._ensure_generation_worker()
        if start_worker:
            worker.start()
        suffix = f", skipped {skipped_locked} locked" if skipped_locked else ""
        self.status = f"queued {run_unit} regen{suffix}"

    def continue_after_sanity(self) -> None:
        self.show_sanity_modal = False
        pending_generation = self.pending_sanity_generation
        pending_regen_all = self.pending_sanity_regen_all
        pending_use_llm = self.pending_sanity_use_llm
        pending_preserve_prompt = self.pending_sanity_preserve_prompt
        self.pending_sanity_generation = False
        self.pending_sanity_regen_all = False
        self.pending_sanity_use_llm = None
        self.pending_sanity_preserve_prompt = None
        self.sanity_acknowledged = True
        if pending_regen_all:
            self.regenerate_all_previews(skip_sanity=True)
        elif pending_generation:
            self.generate_preview(
                skip_sanity=True,
                use_llm=pending_use_llm,
                preserve_prompt=pending_preserve_prompt,
            )

    def cancel_sanity_review(self) -> None:
        self.show_sanity_modal = False
        self.pending_sanity_generation = False
        self.pending_sanity_regen_all = False
        self.pending_sanity_use_llm = None
        self.pending_sanity_preserve_prompt = None
        self.status = "review"

    def _segmentation_status_text(self, segmentation, count: int) -> str:
        if segmentation is None:
            return f"{count} passages"
        if segmentation.source == "llm":
            return f"{count} LLM vignettes"
        if segmentation.source == "mixed":
            return f"{count} vignettes, partial LLM fallback"
        if segmentation.source == "targeted":
            return f"{count} targeted vignettes"
        if segmentation.source == "screenplay":
            return f"{count} storyboard panels"
        return f"{count} fallback vignettes"

    def _current_chapter_resegment_data_reasons(self) -> list[str]:
        chapter = self._active_chapter()
        if chapter is None:
            return []

        reasons: list[str] = []
        has_saved_text = any(
            vignette.image_prompt.strip()
            or vignette.negative_prompt.strip()
            or vignette.animation_prompt.strip()
            or vignette.last_generated_prompt.strip()
            or (vignette.blurb.strip() and vignette.blurb.strip() != PENDING_SCENE_BLURB)
            for vignette in chapter.vignettes
        )
        if has_saved_text:
            reasons.append("saved scene prompts or summaries")

        has_image_metadata = any(
            vignette.preview_path is not None
            or vignette.image_path is not None
            or vignette.animation_path is not None
            or vignette.versions
            for vignette in chapter.vignettes
        )
        images_dir = self._chapter_path(chapter.chapter, chapter.folder) / "images"
        has_image_files = images_dir.exists() and any(path.is_file() for path in images_dir.rglob("*"))
        if has_image_metadata or has_image_files:
            reasons.append("generated images or saved versions")
        return reasons

    def request_resegment_current_chapter(self, *, start_worker: bool = True) -> bool:
        reasons = self._current_chapter_resegment_data_reasons()
        if reasons:
            self.resegment_confirmation_reasons = reasons
            self.show_resegment_confirmation = True
            self.status = "confirm segment reset"
            return False
        return self.resegment_current_chapter(force=True, start_worker=start_worker)

    def confirm_resegment_current_chapter(self, *, start_worker: bool = True) -> bool:
        self.show_resegment_confirmation = False
        self.resegment_confirmation_reasons = []
        return self.resegment_current_chapter(force=True, start_worker=start_worker)

    def cancel_resegment_confirmation(self) -> None:
        self.show_resegment_confirmation = False
        self.resegment_confirmation_reasons = []
        self.status = "segment canceled"

    def _clear_current_chapter_generation_artifacts(self) -> None:
        images_dir = self._chapter_path() / "images"
        if images_dir.exists():
            shutil.rmtree(images_dir)

    def _clear_chapter_scenes_for_segmentation(self, chapter: ChapterView) -> None:
        chapter_path = self._chapter_path(chapter.chapter, chapter.folder)
        (chapter_path / "vignettes.json").unlink(missing_ok=True)
        chapter.passages = []
        chapter.vignettes = []

        if chapter.chapter != self.project.chapter_num:
            return
        self.project.passages = []
        self.project.vignettes = []
        self.project.vignette_count = 0
        self.selected_passage = 0
        self.prompt = ""
        self.prompt_draft = ""
        self.prompt_editing = False
        self.prompt_pending = False
        self.negative_prompt = ""
        self.negative_prompt_draft = ""
        self.negative_prompt_editing = False
        self.negative_prompt_pending = False
        self.blurb = PENDING_SCENE_BLURB
        self.blurb_draft = self.blurb
        self.blurb_editing = False
        self.blurb_pending = False
        self.viewing_version = None
        self.viewing_version_blurb = ""
        self.viewing_version_prompt = ""
        self.viewing_version_negative_prompt = ""
        self.generated_image_path = None
        self.clear_texture()
        self.clear_animation_texture()
        self.preview_ready = False

    def _reset_chapter_to_passages(
        self,
        chapter_num: int,
        chapter_folder: str,
        passages: list[str],
    ) -> None:
        prompt_builder = prompt_builder_for_mode(self.project.mode)
        save_pending_vignettes(
            self.project.folder,
            chapter_num,
            chapter_folder,
            passages,
            prompt_builder,
        )

        vignettes = [
            VignetteView(
                index=index,
                source_text=passage,
                blurb=PENDING_SCENE_BLURB,
                image_prompt=prompt_builder(passage),
                status="pending",
                dirty=False,
                locked=False,
            )
            for index, passage in enumerate(passages, start=1)
        ]

        chapter = self._chapter_by_num(chapter_num)
        if chapter is not None:
            chapter.passages = passages
            chapter.vignettes = vignettes

        if chapter_num == self.project.chapter_num:
            self.project.passages = passages
            self.project.vignettes = vignettes
            self.project.vignette_count = len(passages)
            self.selected_passage = 0
            self.prompt = vignettes[0].image_prompt
            self.prompt_draft = self.prompt
            self.prompt_editing = False
            self.prompt_pending = False
            self.negative_prompt = vignettes[0].negative_prompt
            self.negative_prompt_draft = self.negative_prompt
            self.negative_prompt_editing = False
            self.negative_prompt_pending = False
            self.blurb = vignettes[0].blurb
            self.blurb_draft = self.blurb
            self.generated_image_path = None
            self.clear_texture()
            self.clear_animation_texture()
            self.preview_ready = False
        self.set_generation_error(None)
        self.generation_jobs.clear()
        self.generation_queued.clear()
        self.generation_task_ids.clear()
        self.generation_index_by_task.clear()
        self.generation_key_by_task.clear()
        self.text_prep_queued.clear()
        self.text_prep_task_keys.clear()
        self.generation_progress_by_key.clear()
        self.active_generation_index = None
        self.active_generation_key = None
        self.sanity_acknowledged = False

    def _reset_current_chapter_to_passages(self, passages: list[str]) -> None:
        self._reset_chapter_to_passages(self.project.chapter_num, self.project.chapter_folder, passages)

    def set_target_vignettes_per_chapter(self, value: int) -> None:
        value = max(1, min(200, int(value)))
        self.target_vignettes_per_chapter = value
        mode_options = dict(self.project.mode_options)
        illustrate_options = dict(mode_options.get("illustrate", {}))
        illustrate_options["target_vignettes_per_chapter"] = value
        mode_options["illustrate"] = illustrate_options
        self.project.mode_options = mode_options
        try:
            project_data = load_project(self.project.folder)
            project_data.mode_options = mode_options
            save_project(project_data, self.project.folder)
            self.manuscript_status = "scene target saved"
        except Exception as exc:
            self.manuscript_status = f"scene target not saved: {str(exc)[:80]}"

    def _save_generation_options(self) -> None:
        try:
            project_data = load_project(self.project.folder)
            project_data.image_gen.steps = self.project.image_gen.steps
            project_data.image_gen.resolution = self.project.image_gen.resolution
            project_data.image_gen.sampler = self.project.image_gen.sampler
            save_project(project_data, self.project.folder)
            self.status = "generation options saved"
        except Exception as exc:
            self.status = f"generation options not saved: {str(exc)[:80]}"

    def set_generation_steps(self, value: int) -> None:
        self.project.image_gen.steps = max(GENERATION_STEP_MIN, min(GENERATION_STEP_MAX, int(value)))
        self._save_generation_options()

    def set_generation_resolution(self, width: int, height: int) -> None:
        self.project.image_gen.resolution = (max(64, int(width)), max(64, int(height)))
        self._save_generation_options()

    def set_generation_sampler(self, sampler: str) -> None:
        normalized = str(sampler).strip().lower()
        self.project.image_gen.sampler = normalized if normalized in IMAGE_SAMPLERS else DEFAULT_IMAGE_SAMPLER
        self._save_generation_options()

    def resegment_current_chapter(
        self,
        force: bool = False,
        *,
        start_worker: bool = True,
        clear_artifacts: bool = True,
    ) -> bool:
        if not force:
            return self.request_resegment_current_chapter()
        chapter = self._active_chapter()
        if chapter is None:
            self.manuscript_status = "no chapter selected"
            return False

        self._clear_generation_runtime_state()
        if clear_artifacts:
            self._clear_current_chapter_generation_artifacts()
        self._clear_chapter_scenes_for_segmentation(chapter)

        self._submit_chapter_segmentation(chapter, priority=TaskPriority.IMMEDIATE)
        target = f", aiming for {self.target_vignettes_per_chapter} scenes" if self.project.mode != "storyboard" else ""
        self.manuscript_status = f"segmenting with LLM{target}"
        self.status = "segmenting chapter"
        if start_worker and self.generation_worker is not None:
            self.generation_worker.start()
        return True

    def apply_manuscript_draft(self, *, start_worker: bool = True) -> bool:
        text = self.manuscript_draft.strip()
        if not text:
            self.manuscript_status = "empty manuscript"
            return False
        active, queued = self._queue_counts()
        if active is not None or queued:
            self.manuscript_status = "wait for generation queue"
            return False
        if self.segment_task_chapters:
            self.manuscript_status = "wait for chapter segmentation"
            return False

        chapter_text = chapter_text_for_title(text, self.project.chapter_title, self.project.chapter_num)
        self._clear_generation_runtime_state()
        chapter = self._active_chapter()
        if chapter is None:
            self.manuscript_status = "no chapter selected"
            return False
        self._submit_chapter_segmentation(
            chapter,
            chapter_text=chapter_text,
            priority=TaskPriority.IMMEDIATE,
            manuscript_text=text,
            show_cover_page_on_success=True,
        )
        target = f", aiming for {self.target_vignettes_per_chapter} scenes" if self.project.mode != "storyboard" else ""
        self.manuscript_status = f"segmenting with LLM{target}"
        self.status = "segmenting chapter"
        if start_worker and self.generation_worker is not None:
            self.generation_worker.start()
        return True

    def close_cover_page(self) -> None:
        self.show_cover_page = False

    def analyze_from_cover_page(self) -> None:
        self.show_cover_page = False
        self.analyze_bible_from_ui()

    def edit_from_cover_page(self) -> None:
        self.show_cover_page = False
        self.active_panel = "manuscript"

    def reroll(self) -> None:
        self.seed += 1
        self.generate_preview(use_llm=False, preserve_prompt=True)

    def regenerate_current(self) -> None:
        current = self.current_vignette()
        prompt_changed = self.prompt.strip() != current.last_generated_prompt.strip()
        if not prompt_changed:
            self.seed += 1
        self.generate_preview(use_llm=False, preserve_prompt=True)

    def toggle_animation_options(self) -> None:
        self.show_animation_options = not self.show_animation_options

    def close_animation_options(self) -> None:
        self.show_animation_options = False

    def generate_current_animation(self, start_worker: bool = True) -> bool:
        if self.is_browsing_history():
            self.animation_error = "Make this image current before animating it."
            self.animation_status = "animation not started"
            return False
        if self.animation_task_id is not None:
            self.animation_status = "animation already queued"
            return False
        current = self.current_vignette()
        source_path = self._best_image_path(current)
        if source_path is None or not source_path.is_file():
            self.animation_error = "Generate a still image before animating this scene."
            self.animation_status = "animation needs an image"
            return False
        try:
            from pipeline.generation import FLUX_REFERENCE_BACKEND_TYPES
            from pipeline.model_lifecycle import runtime_config

            backend_type = runtime_config().image_backend.type
        except Exception as exc:
            self.animation_error = f"Could not inspect the image backend: {exc}"
            self.animation_status = "animation not started"
            return False
        if backend_type not in FLUX_REFERENCE_BACKEND_TYPES:
            self.animation_error = (
                "Animate requires a FLUX.2 Klein pipeline. Select Low or High in Settings, then try again."
            )
            self.animation_status = "FLUX.2 Klein required"
            return False

        duration = clamp_animation_duration(self.animation_duration_seconds)
        self.animation_duration_seconds = duration
        animation_prompt = self.animation_motion_prompt.strip() or current.animation_prompt or DEFAULT_MOTION_PROMPT
        self.animation_motion_prompt = animation_prompt
        current.animation_prompt = animation_prompt
        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(self.selected_passage)
        saved_vignette.animation_prompt = animation_prompt
        save_vignettes(vignettes, self._chapter_path())
        from pipeline.portrait import resolve_character_portraits

        identity_references = resolve_character_portraits(
            self.project.bible,
            current.source_text,
            current.entities_present,
            self.project.folder,
        )
        job = AnimationJob(
            chapter_num=self.project.chapter_num,
            chapter_folder=self.project.chapter_folder,
            vignette_index=current.index,
            source_image_path=source_path,
            output_path=self._animation_output_path(current),
            scene_prompt=self.prompt or current.image_prompt,
            motion_prompt=animation_prompt,
            identity_reference_paths=tuple(path for _, path in identity_references),
            identity_reference_labels=tuple(f"{label} identity reference portrait" for label, _ in identity_references),
            seed=current.seed or self.seed,
            duration_seconds=duration,
            fps=ANIMATION_FPS,
            steps=max(4, min(8, int(self.project.image_gen.steps))),
        )
        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="animation_generation",
            payload={"job": job},
            priority=TaskPriority.IMMEDIATE,
            description=f"Animate vignette {current.index}",
        )
        self.animation_task_id = worker.submit(task)
        self.animation_progress = None
        self.animation_last_motion_plan = ()
        self.animation_error = ""
        self.animation_status = "animation queued"
        self.status = self.animation_status
        if start_worker:
            worker.start()
        return True

    def clear_current_animation(self) -> bool:
        current = self.current_vignette()
        if self.animation_task_id is not None:
            self.animation_status = "wait for animation generation"
            return False
        saved_vignette, vignettes = self._saved_vignette_for_current()
        if saved_vignette is None or not saved_vignette.animation_path:
            current.animation_path = None
            self.clear_animation_texture()
            self.animation_status = "no animation to clear"
            return False
        path = self._resolve_project_path(saved_vignette.animation_path)
        if path is not None:
            path.unlink(missing_ok=True)
        saved_vignette.animation_path = None
        save_vignettes(vignettes, self._chapter_path())
        current.animation_path = None
        self.clear_animation_texture()
        self.animation_last_motion_plan = ()
        self.animation_status = "animation cleared"
        self.animation_error = ""
        self.status = self.animation_status
        return True

    def clear_current_vignette(self, regenerate: bool = False, start_worker: bool = True) -> None:
        index = self.selected_passage
        saved_vignette, vignettes = self._ensure_saved_vignette_for_index(index)
        clear_vignette(saved_vignette, self._chapter_path())
        save_vignettes(vignettes, self._chapter_path())
        self._refresh_vignette_from_saved(index, saved_vignette)
        self._cancel_generation_for_index(index)
        self.viewing_version = None
        self.viewing_version_blurb = ""
        self.viewing_version_prompt = ""
        self.viewing_version_negative_prompt = ""
        self.negative_prompt = self.current_vignette().negative_prompt
        self.negative_prompt_draft = self.negative_prompt
        self.negative_prompt_editing = False
        self.negative_prompt_pending = False
        self.generated_image_path = None
        self.clear_texture()
        self.clear_animation_texture()
        self.preview_ready = False
        self.set_generation_error(None)
        self.status = "cleared"
        if regenerate:
            if not self._ensure_bible_before_text_prep(start_worker=start_worker):
                return
            self._enqueue_generation(index, force=True, front=True, allow_locked=True, start_worker=start_worker)

    def set_current_locked(self, locked: bool) -> None:
        vignette = self.current_vignette()
        vignette.locked = locked
        save_vignette_lock(self.project.folder, vignette.index, locked, chapter_num=self.project.chapter_num)

    def set_project_illustration_directions(self, value: str) -> None:
        self.project.illustration_directions = value
        for chapter in self.project.chapters:
            chapter.illustration_directions = value
            for vignette in chapter.vignettes:
                if not vignette.locked:
                    vignette.dirty = True
            chapter_path = self._chapter_path(chapter.chapter, chapter.folder)
            if (chapter_path / "vignettes.json").exists():
                saved_vignettes = load_vignettes(chapter_path)
                for vignette in saved_vignettes:
                    if not vignette.locked:
                        vignette.dirty = True
                save_vignettes(saved_vignettes, chapter_path)
        save_project_illustration_directions(self.project.folder, value)
        self.status = "project illustration direction saved"

    def set_chapter_illustration_directions(self, value: str) -> None:
        """Compatibility alias for callers from projects with chapter-scoped directions."""
        self.set_project_illustration_directions(value)

    def begin_blurb_edit(self) -> None:
        self.blurb_draft = textwrap.fill(" ".join(self.blurb.split()), width=72)
        self.blurb_editing = True

    def accept_blurb_edit(self) -> None:
        self.blurb = " ".join(self.blurb_draft.split())
        current = self.current_vignette()
        current.blurb = self.blurb
        if not current.locked:
            current.dirty = True
        self.blurb_pending = not save_vignette_blurb(
            self.project.folder,
            current.index,
            self.blurb,
            chapter_num=self.project.chapter_num,
        )
        self.blurb_editing = False
        self.status = "edited"

    def cancel_blurb_edit(self) -> None:
        self.blurb_draft = self.blurb
        self.blurb_editing = False

    def begin_prompt_edit(self) -> None:
        self.prompt_draft = textwrap.fill(" ".join(self.prompt.split()), width=88)
        self.prompt_editing = True

    def accept_prompt_edit(self) -> None:
        prompt = " ".join(self.prompt_draft.split()).strip()
        if not prompt:
            self.prompt_draft = self.prompt
            self.prompt_editing = False
            self.status = "prompt unchanged"
            return
        self.prompt = prompt
        current = self.current_vignette()
        # An older queued/running image result must not replace a newly accepted
        # manual prompt when it eventually completes.
        self._cancel_generation_for_index(self.selected_passage, self.project.chapter_num)
        current.image_prompt = self.prompt
        current.prompt_manual = True
        current.prompt_token_count = None
        current.prompt_truncated = False
        if not current.locked:
            current.dirty = True
        self.prompt_pending = not save_vignette_prompt(
            self.project.folder,
            current.index,
            self.prompt,
            chapter_num=self.project.chapter_num,
            prompt_manual=True,
        )
        self.prompt_editing = False
        self.status = "prompt edited"

    def cancel_prompt_edit(self) -> None:
        self.prompt_draft = self.prompt
        self.prompt_editing = False

    def begin_negative_prompt_edit(self) -> None:
        self.negative_prompt_draft = textwrap.fill(" ".join(self.negative_prompt.split()), width=88)
        self.negative_prompt_editing = True

    def accept_negative_prompt_edit(self) -> None:
        self.negative_prompt = " ".join(self.negative_prompt_draft.split()).strip()
        current = self.current_vignette()
        current.negative_prompt = self.negative_prompt
        current.prompt_manual = True
        if not current.locked:
            current.dirty = True
        self.negative_prompt_pending = not save_vignette_negative_prompt(
            self.project.folder,
            current.index,
            self.negative_prompt,
            chapter_num=self.project.chapter_num,
        )
        self.negative_prompt_editing = False
        self.use_llm = False
        self.status = "negative prompt edited"

    def cancel_negative_prompt_edit(self) -> None:
        self.negative_prompt_draft = self.negative_prompt
        self.negative_prompt_editing = False

    def save_bible(self) -> None:
        save_bible(self.project.bible, self.project.folder)
        self.bible_status = "saved"
        self.sanity_acknowledged = False

    def sync_portrait_candidates(self, character_id: str) -> None:
        if self.portrait_character_id == character_id:
            return
        from pipeline.portrait import portrait_candidates_dir

        self.clear_portrait_textures()
        self.portrait_character_id = character_id
        self.portrait_candidate_paths = sorted(
            portrait_candidates_dir(self.project.folder, character_id).glob("option_*.png")
        )
        self.portrait_selected_index = -1
        self.portrait_error = ""

    def _enqueue_missing_character_portraits(self, start_worker: bool = True) -> int:
        from pipeline.portrait import (
            PortraitBatchGenerationJob,
            PortraitGenerationJob,
            character_portrait_path,
            random_portrait_seed,
        )
        from pipeline.preview_pipeline import style_contract_prose

        if self.automatic_portrait_task_id is not None:
            return 0
        missing = [
            (character_id, character)
            for character_id, character in sorted(self.project.bible.characters.items())
            if character_portrait_path(self.project.folder, character_id, character) is None
        ]
        if not missing:
            return 0
        style_context = style_contract_prose(self.project.bible)
        batch_seed = random_portrait_seed()
        jobs = [
            PortraitGenerationJob(
                project_folder=self.project.folder,
                character_id=character_id,
                display_name=character.display_name,
                blurb=character.blurb,
                prompt_tokens=character.appearance_prompt(include_body=False),
                style_context=style_context,
                seed=batch_seed + index * 7919,
                count=1,
                steps=self.project.image_gen.steps,
                sampler=self.project.image_gen.sampler,
            )
            for index, (character_id, character) in enumerate(missing)
        ]
        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="portrait_batch_generation",
            payload={"job": PortraitBatchGenerationJob(jobs=jobs)},
            priority=TaskPriority.IMMEDIATE,
            description=f"Create {len(jobs)} missing character portraits",
        )
        self.automatic_portrait_task_id = worker.submit(task)
        character_word = "character" if len(jobs) == 1 else "characters"
        self.portrait_status = f"creating portraits for {len(jobs)} {character_word}"
        self.portrait_error = ""
        if start_worker:
            worker.start()
        return len(jobs)

    def generate_character_portraits(self, character_id: str | None = None, start_worker: bool = True) -> bool:
        from pipeline.portrait import PORTRAIT_COUNT, PortraitGenerationJob, random_portrait_seed
        from pipeline.preview_pipeline import style_contract_prose

        character_id = character_id or self.selected_character_id
        character = self.project.bible.characters.get(character_id)
        if character is None or self.portrait_task_id is not None or self.automatic_portrait_task_id is not None:
            return False
        self.clear_portrait_textures()
        self.portrait_character_id = character_id
        self.portrait_candidate_paths = []
        self.portrait_selected_index = -1
        self.portrait_error = ""
        job = PortraitGenerationJob(
            project_folder=self.project.folder,
            character_id=character.id,
            display_name=character.display_name,
            blurb=character.blurb,
            prompt_tokens=character.appearance_prompt(include_body=False),
            style_context=style_contract_prose(self.project.bible),
            seed=random_portrait_seed(),
            count=PORTRAIT_COUNT,
            steps=self.project.image_gen.steps,
            sampler=self.project.image_gen.sampler,
        )
        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="portrait_generation",
            payload={"job": job},
            priority=TaskPriority.IMMEDIATE,
            description=f"Generate portrait options for {character.display_name or character.id}",
        )
        self.portrait_task_id = worker.submit(task)
        self.portrait_status = "generating 4 face options"
        if start_worker:
            worker.start()
        return True

    def _handle_portrait_worker_result(self, task_id: str, payload: object, error: str | None) -> None:
        if task_id != self.portrait_task_id:
            return
        self.portrait_task_id = None
        if error:
            self.portrait_error = error
            self.portrait_status = "portrait generation failed"
            return
        from pipeline.portrait import PortraitGenerationResult

        if not isinstance(payload, PortraitGenerationResult):
            self.portrait_error = "Portrait generator returned an invalid result."
            self.portrait_status = "portrait generation failed"
            return
        self.portrait_status = "choose a face"
        if self.selected_character_id == payload.character_id:
            self.clear_portrait_textures()
            self.portrait_character_id = payload.character_id
            self.portrait_candidate_paths = list(payload.candidate_paths)
            self.portrait_selected_index = -1

    def _handle_automatic_portrait_worker_result(
        self,
        task_id: str,
        payload: object,
        error: str | None,
    ) -> None:
        if task_id != self.automatic_portrait_task_id:
            return
        self.automatic_portrait_task_id = None
        if error:
            self.portrait_error = error
            self.portrait_status = "automatic portrait generation failed"
            return
        from pipeline.portrait import PortraitBatchGenerationResult

        if not isinstance(payload, PortraitBatchGenerationResult):
            self.portrait_error = "Portrait batch returned an invalid result."
            self.portrait_status = "automatic portrait generation failed"
            return
        for result in payload.results:
            character = self.project.bible.characters.get(result.character_id)
            if character is None or result.approved_path is None:
                continue
            character.portrait_path = result.approved_path.relative_to(self.project.folder).as_posix()
            if self.selected_character_id == result.character_id:
                self.clear_portrait_textures()
                self.portrait_character_id = result.character_id
                self.portrait_candidate_paths = list(result.candidate_paths)
                self.portrait_selected_index = 0
        if payload.results:
            save_bible(self.project.bible, self.project.folder)
        count = len(payload.results)
        character_word = "character" if count == 1 else "characters"
        self.portrait_status = f"created identity portraits for {count} {character_word}"
        self.portrait_error = "; ".join(payload.errors[:3])

    def _vignette_mentions_character(self, vignette: object, character: Character) -> bool:
        entity_ids = set(getattr(vignette, "entities_present", []) or [])
        if character.id in entity_ids:
            return True
        source = str(getattr(vignette, "source_text", "") or "").lower()
        names = (character.id.replace("_", " "), character.display_name)
        return any(name and re.search(rf"\b{re.escape(name.lower())}\b", source) for name in names)

    def _mark_character_scenes_dirty(self, character: Character) -> int:
        changed = 0
        for chapter in self.project.chapters:
            changed_views: set[int] = set()
            for view in chapter.vignettes:
                if not view.locked and self._vignette_mentions_character(view, character):
                    if not view.dirty:
                        changed += 1
                    view.dirty = True
                    changed_views.add(view.index)
            chapter_path = self._chapter_path(chapter.chapter, chapter.folder)
            vignette_path = chapter_path / "vignettes.json"
            if not changed_views or not vignette_path.is_file():
                continue
            saved_vignettes = load_vignettes(chapter_path)
            for saved in saved_vignettes:
                if saved.index in changed_views and not saved.locked:
                    saved.dirty = True
            save_vignettes(saved_vignettes, chapter_path)
        return changed

    def approve_character_portrait(self, candidate_index: int | None = None) -> bool:
        from pipeline.portrait import approve_portrait

        index = self.portrait_selected_index if candidate_index is None else candidate_index
        character = self.project.bible.characters.get(self.portrait_character_id)
        if character is None or not (0 <= index < len(self.portrait_candidate_paths)):
            return False
        try:
            approve_portrait(self.project.folder, character, self.portrait_candidate_paths[index])
            self.save_bible()
            dirty_count = self._mark_character_scenes_dirty(character)
        except Exception as exc:
            self.portrait_error = str(exc)
            self.portrait_status = "could not save portrait"
            return False
        self.portrait_selected_index = index
        scene_word = "scene" if dirty_count == 1 else "scenes"
        self.portrait_status = f"portrait saved; {dirty_count} {scene_word} marked stale"
        self.portrait_error = ""
        return True

    def lora_library_path(self) -> Path:
        from models.config import napkin_art_home

        return napkin_art_home() / "lora_library"

    def _save_lora_enabled_ids(self, enabled_ids: list[str]) -> None:
        from bible.project import load_project, save_project

        project = load_project(self.project.folder)
        project.loras_enabled = enabled_ids
        save_project(project, self.project.folder)
        self.project.loras_enabled = list(enabled_ids)
        self.sanity_acknowledged = False

    def set_lora_enabled(self, lora_id: str, enabled: bool) -> None:
        current = list(dict.fromkeys(self.project.loras_enabled))
        if enabled and lora_id not in current:
            current.append(lora_id)
        elif not enabled:
            current = [entry_id for entry_id in current if entry_id != lora_id]
        self._save_lora_enabled_ids(current)
        self.lora_status = f"{'Enabled' if enabled else 'Disabled'} {lora_id}"
        self.lora_error = ""

    def _mark_lora_scenes_dirty(self, entry: object) -> int:
        from bible.lora_registry import lora_applies_to_scene

        affected = 0
        for chapter in self.project.chapters:
            changed_views: set[int] = set()
            for view in chapter.vignettes:
                if view.locked or not lora_applies_to_scene(entry, view.entities_present):
                    continue
                affected += 1
                if view.dirty:
                    continue
                view.dirty = True
                changed_views.add(view.index)
            chapter_path = self._chapter_path(chapter.chapter, chapter.folder)
            vignette_path = chapter_path / "vignettes.json"
            if not changed_views or not vignette_path.is_file():
                continue
            saved_vignettes = load_vignettes(chapter_path)
            for saved in saved_vignettes:
                if (
                    saved.index in changed_views
                    and not saved.locked
                    and lora_applies_to_scene(entry, saved.entities_present)
                ):
                    saved.dirty = True
            save_vignettes(saved_vignettes, chapter_path)
        return affected

    def set_lora_strength(self, lora_id: str, strength: float) -> bool:
        from bible.lora_registry import load_registry, save_registry, validate_lora_strength

        try:
            strength = round(validate_lora_strength(strength), 2)
            registry = load_registry(self.project.folder)
            entry = registry.get(lora_id)
            if entry is None:
                raise KeyError(f"LoRA '{lora_id}' is missing from the project registry.")
            entry.recommended_weight = strength
            save_registry(registry, self.project.folder)
            dirty_count = self._mark_lora_scenes_dirty(entry)
        except Exception as exc:
            self.lora_error = str(exc)
            self.lora_status = ""
            return False

        self.sanity_acknowledged = False
        scene_word = "scene" if dirty_count == 1 else "scenes"
        self.lora_status = (
            f"{entry.display_name or entry.id} strength set to {strength:.2f}; "
            f"{dirty_count} {scene_word} marked stale"
        )
        self.lora_error = ""
        return True

    def register_lora_from_form(self) -> bool:
        from bible.lora_registry import DEFAULT_LORA_STRENGTH, register_lora_file

        source = self.lora_source_path.strip().strip("\"'")
        if not source:
            self.lora_error = "Choose a .safetensors file or PEFT adapter folder first."
            self.lora_status = ""
            return False
        try:
            entry = register_lora_file(
                self.project.folder,
                Path(source).expanduser(),
                scope=self.lora_scope,
                display_name=self.lora_display_name.strip() or None,
                trigger_word=self.lora_trigger_word.strip(),
                description=self.lora_description.strip(),
                character_bible_id=self.lora_character_bible_id.strip() or None,
                copy_to=self.lora_library_path(),
                recommended_weight=self.lora_strength,
            )
            enabled = list(dict.fromkeys([*self.project.loras_enabled, entry.id]))
            self._save_lora_enabled_ids(enabled)
        except Exception as exc:
            self.lora_error = str(exc)
            self.lora_status = ""
            return False

        self.lora_source_path = ""
        self.lora_display_name = ""
        self.lora_trigger_word = ""
        self.lora_description = ""
        self.lora_character_bible_id = ""
        self.lora_strength = DEFAULT_LORA_STRENGTH
        self.lora_status = f"Added and enabled {entry.display_name} ({entry.sha256[:12]})"
        self.lora_error = ""
        return True

    def check_lora_compatibility(self, lora_id: str | None = None) -> bool:
        from bible.lora_registry import (
            inspect_lora_file,
            load_registry,
            lora_compatibility_message,
            resolve_lora_weight_path,
        )
        try:
            registry = load_registry(self.project.folder)
            from pipeline.model_lifecycle import runtime_config

            backend_type = runtime_config().image_backend.type
        except Exception as exc:
            self.lora_error = f"LoRA check failed: {exc}"
            self.lora_status = ""
            return False

        ids = [lora_id] if lora_id else sorted(registry)
        ok = True
        for entry_id in ids:
            entry = registry.get(entry_id)
            if entry is None:
                self.lora_test_results[entry_id] = "FAIL: missing from registry"
                ok = False
                continue
            path = resolve_lora_weight_path(entry, self.lora_library_path())
            if path is None:
                self.lora_test_results[entry.id] = "FAIL: local LoRA source missing"
                ok = False
                continue
            try:
                inspection = inspect_lora_file(path)
                compatible, message = lora_compatibility_message(inspection, backend_type)
            except Exception as exc:
                self.lora_test_results[entry.id] = f"FAIL: {exc}"
                ok = False
                continue
            if inspection.sha256 != entry.sha256:
                self.lora_test_results[entry.id] = (
                    f"FAIL: hash changed ({inspection.sha256[:12]} != {entry.sha256[:12]})"
                )
                ok = False
                continue
            prefix = "OK" if compatible else "FAIL"
            self.lora_test_results[entry.id] = (
                f"{prefix}: {inspection.adapter_type}, {inspection.target_family} - {message}"
            )
            ok = ok and compatible

        checked = len(ids)
        self.lora_status = f"Checked {checked} LoRA" if checked == 1 else f"Checked {checked} LoRAs"
        self.lora_error = "" if ok else "One or more LoRAs are incompatible."
        return ok

    def bible_is_empty(self) -> bool:
        bible = self.project.bible
        world = bible.world_setting
        has_world = any(
            getattr(world, field_name).strip()
            for field_name in (
                "prose_card",
                "period",
                "geography",
                "register",
                "visual_tone",
                "notes",
            )
        )
        return not has_world and not bible.characters and not bible.locations

    def analyze_bible(self, force: bool = False, start_worker: bool = True) -> None:
        if self.bible_analysis_task_id is not None:
            return
        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="bible_analysis",
            payload={"text": self.project.input_text, "use_llm": True},
            priority=TaskPriority.IMMEDIATE,
            description="Analyze manuscript Bible",
        )
        self.bible_analysis_task_id = worker.submit(task)
        self.bible_analysis_progress = ImageProgress(
            "bible_queued",
            "Manuscript analysis queued",
            current=0,
            total=100,
            detail="Waiting for the text model",
        )
        self.bible_status = self.bible_analysis_progress.label
        if start_worker:
            worker.start()
        self.status = self._queue_status_text()

    def analyze_bible_from_ui(self, start_worker: bool = True) -> None:
        """Shared action for every visible Analyze control."""
        if self.right_tool is None:
            self.right_tool = "world"
        self.analyze_bible(force=True, start_worker=start_worker)

    def ensure_bible_analysis(self) -> None:
        if self.bible_is_empty() and not self.bible_status.startswith("analysis failed"):
            self.analyze_bible()

    def snapshot_view_text(self) -> tuple[str, str | None]:
        snapshot_chapter_num = self.snapshot_chapter_num or self.project.chapter_num
        snapshot_chapter = self._chapter_by_num(snapshot_chapter_num)
        chapter_title = snapshot_chapter.title if snapshot_chapter is not None else f"Chapter {snapshot_chapter_num}"
        chapter_folder = snapshot_chapter.folder if snapshot_chapter is not None else f"ch{snapshot_chapter_num:02d}"
        try:
            from ui.snapshot_viewer import load_snapshot_prose

            return load_snapshot_prose(self._chapter_path(snapshot_chapter_num, chapter_folder), chapter_title), None
        except FileNotFoundError:
            return (
                f"{chapter_title} Bible (snapshot)\n\n"
                "No bible snapshot has been captured for this chapter yet.",
                None,
            )
        except Exception as exc:
            return "", str(exc)

    def assistant_context_text(self) -> str:
        from pipeline.assistant import assistant_context_text, build_assistant_context
        from pipeline.error_context import build_error_context

        error_context = None
        if self.generation_error:
            error_context = build_error_context(
                technical_detail=self.generation_error,
                bible=self.project.bible,
                vignette=self.current_vignette(),
                last_action="generating preview",
            )
        context = build_assistant_context(
            self.project,
            self.current_vignette(),
            queue_status=self._queue_status_text(),
            error_context=error_context,
        )
        return assistant_context_text(context)

    def assistant_static_suggestion(self) -> str:
        from pipeline.error_context import build_error_context, static_error_explanation

        if self.generation_error:
            context = build_error_context(self.generation_error, self.project.bible, self.current_vignette())
            message, action = static_error_explanation(context)
            return f"{message} {action}"
        current = self.current_vignette()
        unit = "panel" if self.project.mode == "storyboard" else "vignette"
        run_unit = "storyboard" if self.project.mode == "storyboard" else "chapter"
        if not self.project.bible.characters:
            return f"Analyze the Bible before a full {run_unit} run so recurring people have stable cards."
        if current.dirty:
            return f"This {unit} is dirty. Regenerate it when the blurb and prompt look right."
        if not self._best_image_path(current):
            return f"No preview is saved for this {unit} yet. Regen will queue this scene first."
        if self._image_needs_refresh(current):
            return "This preview is below the project resolution. Napkin Art will refresh it in the background."
        return "This scene has a saved preview. Regen makes a fresh image from the current scene notes."

    def _unique_bible_id(self, existing: set[str], label: str, fallback: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or fallback
        candidate = base
        suffix = 2
        while candidate in existing:
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def add_character(self) -> None:
        character_id = self._unique_bible_id(set(self.project.bible.characters), "new character", "character")
        self.project.bible.characters[character_id] = Character(id=character_id, display_name="New Character")
        self.selected_character_id = character_id
        self.right_tool = "characters"
        self.save_bible()

    def add_location(self) -> None:
        location_id = self._unique_bible_id(set(self.project.bible.locations), "new location", "location")
        self.project.bible.locations[location_id] = Location(id=location_id, display_name="New Location")
        self.selected_location_id = location_id
        self.right_tool = "locations"
        self.save_bible()

    def load_model_settings(self, force: bool = False) -> None:
        if self.model_settings_loaded and not force:
            return
        try:
            from models.config import (
                find_generation_pipeline_preset,
                find_image_model_preset,
                find_image_quality_preset,
                find_llm_preset,
                load_global_config,
            )

            config = load_global_config()
            pipeline_preset = find_generation_pipeline_preset(config.llm, config.image_backend)
            llm_preset = find_llm_preset(config.llm)
            image_preset = find_image_model_preset(config.image_backend)
            image_quality = find_image_quality_preset(config.image_backend)
            self.model_pipeline_key = pipeline_preset.key if pipeline_preset else "custom"
            self.model_llm_key = llm_preset.key if llm_preset else "custom"
            self.model_llm_backend = config.llm.backend
            self.model_llm_path = config.llm.model_path
            self.model_llm_n_ctx = config.llm.n_ctx
            self.model_llm_n_gpu_layers = config.llm.n_gpu_layers
            self.model_image_key = image_preset.key if image_preset else "custom"
            self.model_image_quality_key = image_quality.key if image_quality else "custom"
            self.model_image_backend = config.image_backend.type
            self.model_image_path = config.image_backend.model_path or ""
            self.model_transformer_path = config.image_backend.transformer_path or ""
            self.model_error = ""
            self.model_settings_loaded = True
        except Exception as exc:
            self.model_error = f"Could not load model settings: {exc}"
            self.model_settings_loaded = True

    def select_generation_pipeline_preset(self, key: str) -> None:
        from models.config import generation_pipeline_configs, get_generation_pipeline_preset

        preset = get_generation_pipeline_preset(key)
        if preset is None:
            self.model_error = f"Unknown generation pipeline: {key}"
            self.model_status = ""
            return
        llm, image = generation_pipeline_configs(preset)
        self.model_pipeline_key = preset.key
        self.model_llm_key = preset.llm_preset_key
        self.model_llm_backend = llm.backend
        self.model_llm_path = llm.model_path
        self.model_llm_n_ctx = llm.n_ctx
        self.model_llm_n_gpu_layers = llm.n_gpu_layers
        self.model_image_key = preset.image_model_preset_key
        self.model_image_quality_key = preset.quality_key
        self.model_image_backend = image.type
        self.model_image_path = image.model_path or ""
        self.model_transformer_path = image.transformer_path or ""
        self.model_status = f"Selected {preset.label}. Apply and restart to use it."
        self.model_error = ""
        self.pipeline_test_status = ""
        self.pipeline_test_error = ""
        self.pipeline_test_result = None

    def _select_shared_qwen_flux_pair(
        self,
        *,
        llm_key: str | None = None,
        image_key: str | None = None,
    ) -> None:
        """Keep the resident Qwen and FLUX presets paired in model settings."""
        from models.config import (
            IMAGE_MODEL_PRESETS,
            IMAGE_QUALITY_PRESETS,
            LLM_MODEL_PRESETS,
            uses_shared_flux2_qwen,
        )

        llm_preset = next((preset for preset in LLM_MODEL_PRESETS if preset.key == llm_key), None)
        image_preset = next((preset for preset in IMAGE_MODEL_PRESETS if preset.key == image_key), None)
        if image_preset is not None and llm_preset is None:
            llm_preset = next(
                (
                    preset
                    for preset in LLM_MODEL_PRESETS
                    if uses_shared_flux2_qwen(preset.to_config(), image_preset.to_config())
                ),
                None,
            )
        if llm_preset is not None and image_preset is None:
            image_preset = next(
                (
                    preset
                    for preset in IMAGE_MODEL_PRESETS
                    if uses_shared_flux2_qwen(llm_preset.to_config(), preset.to_config())
                ),
                None,
            )
        if llm_preset is None or image_preset is None:
            raise ValueError("Shared Qwen and FLUX presets do not form a configured resident pair.")
        self.model_llm_key = llm_preset.key
        self.model_llm_backend = llm_preset.backend
        self.model_llm_path = llm_preset.model_path
        self.model_llm_n_ctx = llm_preset.n_ctx
        self.model_llm_n_gpu_layers = llm_preset.n_gpu_layers
        self.model_image_key = image_preset.key
        self.model_image_backend = image_preset.backend_type
        self.model_image_path = image_preset.model_path
        self.model_transformer_path = image_preset.transformer_path or ""
        self.model_image_quality_key = next(
            (
                quality.key
                for quality in IMAGE_QUALITY_PRESETS
                if quality.model_preset_key == image_preset.key
            ),
            "custom",
        )

    def select_llm_model_preset(self, key: str) -> None:
        from models.config import LLM_MODEL_PRESETS, SHARED_FLUX2_QWEN_LLM_BACKEND

        for preset in LLM_MODEL_PRESETS:
            if preset.key != key:
                continue
            self.model_llm_key = preset.key
            self.model_llm_backend = preset.backend
            self.model_llm_path = preset.model_path
            self.model_llm_n_ctx = preset.n_ctx
            self.model_llm_n_gpu_layers = preset.n_gpu_layers
            if preset.backend == SHARED_FLUX2_QWEN_LLM_BACKEND:
                self._select_shared_qwen_flux_pair(llm_key=preset.key)
            self.model_status = f"Selected {preset.label}. Apply to use it."
            self.model_error = ""
            return

    def select_image_model_preset(self, key: str) -> None:
        from models.config import IMAGE_MODEL_PRESETS, IMAGE_QUALITY_PRESETS, SHARED_FLUX2_QWEN_IMAGE_BACKENDS

        for preset in IMAGE_MODEL_PRESETS:
            if preset.key != key:
                continue
            self.model_image_key = preset.key
            self.model_image_backend = preset.backend_type
            self.model_image_path = preset.model_path
            self.model_transformer_path = preset.transformer_path or ""
            self.model_image_quality_key = "custom"
            for quality in IMAGE_QUALITY_PRESETS:
                if quality.model_preset_key == preset.key:
                    self.model_image_quality_key = quality.key
                    break
            if preset.backend_type in SHARED_FLUX2_QWEN_IMAGE_BACKENDS:
                self._select_shared_qwen_flux_pair(image_key=preset.key)
            self.model_status = f"Selected {preset.label}. Apply to use it."
            self.model_error = ""
            return

    def select_image_quality_preset(self, key: str) -> None:
        from models.config import GENERATION_PIPELINE_PRESETS

        pipeline = next((preset for preset in GENERATION_PIPELINE_PRESETS if preset.quality_key == key), None)
        if pipeline is not None:
            self.select_generation_pipeline_preset(pipeline.key)
            return

        from models.config import SHARED_FLUX2_QWEN_IMAGE_BACKENDS, get_image_model_preset, get_image_quality_preset

        quality = get_image_quality_preset(key)
        if quality is None:
            self.model_error = f"Unknown image quality preset: {key}"
            self.model_status = ""
            return
        preset = get_image_model_preset(quality.model_preset_key)
        if preset is None:
            self.model_error = f"Image model preset not found for {quality.label} quality."
            self.model_status = ""
            return
        self.model_image_quality_key = quality.key
        self.model_image_key = preset.key
        self.model_image_backend = preset.backend_type
        self.model_image_path = preset.model_path
        self.model_transformer_path = preset.transformer_path or ""
        if preset.backend_type in SHARED_FLUX2_QWEN_IMAGE_BACKENDS:
            self._select_shared_qwen_flux_pair(image_key=preset.key)
        self.model_status = f"Selected {quality.label} quality. Apply to use it."
        self.model_error = ""

    def _drain_pipeline_test_progress_updates(self) -> None:
        while True:
            try:
                task_id, label, fraction = self.pipeline_test_progress_updates.get_nowait()
            except Empty:
                break
            if task_id != self.pipeline_test_task_id:
                continue
            self.pipeline_test_status = label
            if fraction is None:
                continue
            self.pipeline_test_progress = max(float(self.pipeline_test_progress or 0.0), fraction)

    def request_pipeline_health_test(self) -> bool:
        """Queue a text-comprehension check and a small real image generation."""
        from models.config import find_generation_pipeline_preset, load_global_config
        from pipeline.model_lifecycle import lifecycle_state, runtime_config

        self.load_model_settings()
        if self.pipeline_test_task_id is not None:
            self.pipeline_test_error = "A pipeline test is already queued or running."
            return False
        active_config = runtime_config()
        active_pipeline = find_generation_pipeline_preset(active_config.llm, active_config.image_backend)
        if active_pipeline is None:
            self.pipeline_test_error = "The active model configuration is not a supported generation pipeline."
            self.pipeline_test_status = ""
            return False
        saved_config = load_global_config()
        saved_models_match = (
            saved_config.llm.to_dict() == active_config.llm.to_dict()
            and saved_config.image_backend.to_dict() == active_config.image_backend.to_dict()
        )
        if self.model_pipeline_key != active_pipeline.key or not saved_models_match:
            self.pipeline_test_error = "Apply the selected pipeline and restart Napkin Art before testing it."
            self.pipeline_test_status = ""
            return False
        if lifecycle_state() != "resident":
            self.pipeline_test_error = "The active pipeline is not resident. Restart Napkin Art and retry."
            self.pipeline_test_status = ""
            return False

        worker = self._ensure_generation_worker()
        task = WorkerTask(
            kind="pipeline_health_test",
            payload={"pipeline_key": active_pipeline.key},
            priority=TaskPriority.IMMEDIATE,
            description=f"Test {active_pipeline.label}",
        )
        self.pipeline_test_task_id = worker.submit(task)
        self.pipeline_test_progress = 0.0
        self.pipeline_test_status = "Queued pipeline test"
        self.pipeline_test_error = ""
        self.pipeline_test_result = None
        worker.start()
        return True

    @staticmethod
    def _validate_pipeline_test_text(output: str) -> None:
        from pipeline.llm import extract_json_object

        try:
            payload = extract_json_object(output)
        except ValueError as exc:
            raise RuntimeError("Text model did not return the requested JSON object.") from exc
        subject = str(payload.get("subject") or "").casefold()
        carried_object = str(payload.get("object") or "").casefold()
        setting = str(payload.get("setting") or "").casefold()
        if "fox" not in subject or "key" not in carried_object or "bridge" not in setting:
            raise RuntimeError("Text model missed required details in the comprehension check.")

    def _run_pipeline_health_test_task(self, task: WorkerTask) -> PipelineHealthTestResult:
        from models.config import find_generation_pipeline_preset, get_generation_pipeline_preset, napkin_art_home
        from pipeline.generation import generate_preview_to_file
        from pipeline.image_backend import validate_generated_image
        from pipeline.llm import cached_text_llm
        from pipeline.model_lifecycle import runtime_config

        config = runtime_config()
        active_pipeline = find_generation_pipeline_preset(config.llm, config.image_backend)
        requested_key = str(task.payload.get("pipeline_key") or "") if isinstance(task.payload, dict) else ""
        if active_pipeline is None or requested_key != active_pipeline.key:
            raise RuntimeError("The active pipeline changed before its health test started.")
        preset = get_generation_pipeline_preset(requested_key)
        if preset is None:
            raise RuntimeError(f"Unknown generation pipeline: {requested_key}")

        def text_progress(current: int, total: int) -> None:
            fraction = 0.3 * max(0.0, min(float(current) / float(max(1, total)), 1.0))
            self.pipeline_test_progress_updates.put((task.task_id, "Testing text comprehension", fraction))

        self.pipeline_test_progress_updates.put((task.task_id, "Testing text comprehension", 0.02))
        llm = cached_text_llm(config.llm)
        text_started = time.perf_counter()
        text_output = llm.complete(
            (
                "Read this scene: A red fox carrying a brass key crosses a snowy stone bridge at dawn. "
                "Return one compact JSON object with exactly these keys: subject, object, setting. "
                "Use short literal phrases from the scene."
            ),
            system_prompt="Follow the requested output format exactly. Return JSON only.",
            max_tokens=64,
            temperature=0.0,
            thinking=False,
            progress_callback=text_progress,
        )
        text_seconds = time.perf_counter() - text_started
        self._validate_pipeline_test_text(text_output)
        completion_stats = getattr(llm, "last_completion_stats", None)
        text_tokens_per_second = float(getattr(completion_stats, "tokens_per_second", 0.0) or 0.0)
        self.pipeline_test_progress_updates.put((task.task_id, "Text passed; testing image generation", 0.32))

        def image_progress(progress: ImageProgress) -> None:
            if progress.phase == "done":
                fraction = 1.0
            elif progress.phase == "save":
                fraction = 0.97
            elif progress.fraction is not None:
                fraction = 0.35 + 0.6 * progress.fraction
            else:
                fraction = 0.35
            self.pipeline_test_progress_updates.put((task.task_id, progress.label, fraction))

        image_path = napkin_art_home() / "diagnostics" / "pipeline-health.png"
        image_started = time.perf_counter()
        generate_preview_to_file(
            prompt=(
                "A red fox carrying a brass key crosses a snow-covered stone bridge at dawn, "
                "full body in motion, bridge and winter landscape clearly visible, cinematic storybook illustration."
            ),
            seed=1847,
            output_path=image_path,
            width=512,
            height=512,
            steps=preset.health_test_steps,
            progress_callback=image_progress,
            sampler="res_multistep",
        )
        image_seconds = time.perf_counter() - image_started
        with Image.open(image_path) as generated:
            image_stats = validate_generated_image(generated, backend_name=preset.label)
        return PipelineHealthTestResult(
            pipeline_key=preset.key,
            text_output=text_output,
            text_seconds=text_seconds,
            text_tokens_per_second=text_tokens_per_second,
            image_path=image_path,
            image_seconds=image_seconds,
            image_stats=image_stats,
        )

    def _handle_pipeline_health_test_result(
        self,
        task_id: str,
        payload: object,
        error: str | None,
    ) -> None:
        if task_id != self.pipeline_test_task_id:
            return
        self.pipeline_test_task_id = None
        self.pipeline_test_progress = None
        if error:
            self.pipeline_test_result = None
            self.pipeline_test_error = error
            self.pipeline_test_status = "Pipeline test failed"
            return
        if not isinstance(payload, PipelineHealthTestResult):
            self.pipeline_test_result = None
            self.pipeline_test_error = "Pipeline test returned an invalid result."
            self.pipeline_test_status = "Pipeline test failed"
            return
        self.pipeline_test_result = payload
        self.pipeline_test_error = ""
        speed = (
            f" at {payload.text_tokens_per_second:.1f} tok/s"
            if payload.text_tokens_per_second > 0
            else ""
        )
        self.pipeline_test_status = (
            f"Passed: text {payload.text_seconds:.1f}s{speed}; image {payload.image_seconds:.1f}s"
        )

    def apply_model_settings(self) -> bool:
        from models.config import (
            ImageBackendConfig,
            LlmConfig,
            load_global_config,
            save_global_config,
        )

        try:
            n_ctx = max(512, int(self.model_llm_n_ctx))
            n_gpu_layers = int(self.model_llm_n_gpu_layers)
            image_backend = self.model_image_backend.strip() or "flux_local"
            image_model_path = self.model_image_path.strip()
            image_model = Path(image_model_path).expanduser() if image_model_path else None
            if (
                image_model is not None
                and image_model.suffix.lower() == ".safetensors"
                and image_backend.startswith("flux2_klein")
                and image_backend not in {"flux2_klein_fp8_local", "flux2_klein_kv_fp8_local"}
            ):
                image_backend = "flux2_klein_fp8_local"
                self.model_image_backend = image_backend
                self.model_image_key = "custom"
            config = load_global_config()
            config.llm = LlmConfig(
                backend=self.model_llm_backend.strip() or "llama_cpp",
                model_path=self.model_llm_path.strip(),
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
            )
            config.image_backend = ImageBackendConfig(
                type=image_backend,
                model_path=image_model_path or None,
                transformer_path=self.model_transformer_path.strip() or None,
                endpoint_url=config.image_backend.endpoint_url,
                api_key=config.image_backend.api_key,
            )
            config.pipeline_key = self.model_pipeline_key if self.model_pipeline_key != "custom" else None
            save_global_config(config)
            self.model_llm_n_ctx = n_ctx
            self.model_llm_n_gpu_layers = n_gpu_layers
            self.backend_label = self._load_backend_label()
            self.model_settings_loaded = False
            self.load_model_settings(force=True)
            self.model_status = "Pipeline settings saved. Restart Napkin Art to use them."
            self.model_error = ""
            return True
        except Exception as exc:
            self.model_error = f"Could not save model settings: {exc}"
            self.model_status = ""
            return False


def _rgb(color: tuple[int, int, int], alpha: int = 255) -> int:
    return imgui.IM_COL32(color[0], color[1], color[2], alpha)


def _begin_auto_height_child(label: str, width: float, bordered: bool = True) -> bool:
    child_flags = (
        imgui.ChildFlags_.auto_resize_y.value
        | imgui.ChildFlags_.always_use_window_padding.value
    )
    if bordered:
        child_flags |= imgui.ChildFlags_.borders.value
    window_flags = imgui.WindowFlags_.no_scrollbar.value | imgui.WindowFlags_.no_scroll_with_mouse.value
    return imgui.begin_child(label, ImVec2(width, 0.0), child_flags, window_flags)


def _multiline_editor_height(text: str, minimum: float) -> float:
    line_count = max(1, str(text or "").count("\n") + 1)
    padding = imgui.get_style().frame_padding.y * 2.0 + 8.0
    return max(minimum, line_count * imgui.get_text_line_height_with_spacing() + padding)


def _wrapped_panel(
    label: str,
    text: str,
    size: ImVec2,
    muted: bool = False,
    auto_height: bool = False,
) -> None:
    if auto_height:
        _begin_auto_height_child(label, size.x)
    else:
        imgui.begin_child(label, size, True)
    if muted:
        imgui.push_style_color(imgui.Col_.text.value, (0.58, 0.58, 0.58, 1.0))
    imgui.text_wrapped(text)
    if muted:
        imgui.pop_style_color()
    imgui.end_child()


def _input_labeled(label: str, value: str, width: float, field_id: str) -> tuple[bool, str]:
    imgui.text_disabled(label)
    imgui.set_next_item_width(width)
    return imgui.input_text(f"##{field_id}", value)


def _soft_wrap_editor_text(value: str, width: float) -> str:
    if not value.strip():
        return value
    wrap_cols = max(24, int(width / 7.0))
    lines = []
    for paragraph in value.splitlines() or [value]:
        if not paragraph.strip():
            lines.append("")
            continue
        lines.append(textwrap.fill(" ".join(paragraph.split()), width=wrap_cols))
    return "\n".join(lines)


def _input_multiline_labeled(label: str, value: str, width: float, height: float, field_id: str) -> tuple[bool, str]:
    imgui.text_disabled(label)
    display_value = _soft_wrap_editor_text(value, width)
    edited, edited_value = imgui.input_text_multiline(f"##{field_id}", display_value, ImVec2(width, height))
    return edited, edited_value


def _hint_marker(hint_id: str) -> None:
    hint = hint_text(hint_id)
    if not hint:
        return
    imgui.same_line()
    size = 16.0
    cursor = imgui.get_cursor_screen_pos()
    imgui.invisible_button(f"##hint_{hint_id}", ImVec2(size, size))
    hovered = imgui.is_item_hovered()
    center = ImVec2(cursor.x + size * 0.5, cursor.y + size * 0.5)
    color = imgui.IM_COL32(154, 168, 166, 255) if hovered else imgui.IM_COL32(108, 118, 118, 255)
    draw_list = imgui.get_window_draw_list()
    draw_list.add_circle(center, 6.0, color, 20, 1.4)
    draw_list.add_circle_filled(ImVec2(center.x, center.y - 3.0), 1.1, color)
    draw_list.add_line(ImVec2(center.x, center.y), ImVec2(center.x, center.y + 4.0), color, 1.4)
    if imgui.is_item_hovered():
        imgui.set_tooltip(hint)


def _passage_flow_item(state: AppState, index: int, text: str, width: float) -> None:
    with push_manuscript_font(state.project):
        selected = index == state.selected_passage
        # The chapter pane can become quite narrow while the splitter is being
        # dragged. Keep both the card and its padding within the real content
        # width instead of relying on a minimum width that can overflow it.
        width = max(1.0, width)
        pad_x = min(12.0, max(2.0, width * 0.12))
        pad_y = 10.0
        text_width = max(1.0, width - pad_x * 2.0)
        text_size = imgui.calc_text_size(text, None, False, text_width)
        height = max(38.0, text_size.y + pad_y * 2.0)
        draw_list = imgui.get_window_draw_list()

        cursor = imgui.get_cursor_screen_pos()
        imgui.invisible_button(f"##passage_flow_{index}", ImVec2(width, height))
        clicked = imgui.is_item_clicked()
        hovered = imgui.is_item_hovered()
        rect_min = imgui.get_item_rect_min()
        rect_max = imgui.get_item_rect_max()

        if selected:
            draw_list.add_rect_filled(
                rect_min,
                rect_max,
                imgui.IM_COL32(52, 74, 70, 210),
                6.0,
            )
            draw_list.add_rect_filled(
                rect_min,
                ImVec2(rect_min.x + 4.0, rect_max.y),
                imgui.IM_COL32(124, 198, 174, 255),
                6.0,
            )
        elif hovered:
            draw_list.add_rect_filled(
                rect_min,
                rect_max,
                imgui.IM_COL32(255, 255, 255, 18),
                6.0,
            )

        if selected and state.scroll_to_passage:
            imgui.set_scroll_here_y(0.35)
            state.scroll_to_passage = False
        if clicked:
            state.select_passage(index)

        imgui.set_cursor_screen_pos(ImVec2(cursor.x + pad_x, cursor.y + pad_y))
        if selected:
            imgui.push_style_color(imgui.Col_.text.value, (0.92, 0.98, 0.95, 1.0))
        # push_text_wrap_pos() takes a window-local x coordinate, not a screen
        # coordinate. Using cursor.x here made the rendered lines wider than
        # the width used by calc_text_size(), so their right edge was clipped.
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + text_width)
        imgui.text_unformatted(text)
        imgui.pop_text_wrap_pos()
        if selected:
            imgui.pop_style_color()

        imgui.set_cursor_screen_pos(ImVec2(cursor.x, cursor.y + height + 12.0))


def _chapter_flow(state: AppState, size: ImVec2) -> None:
    imgui.begin_child("ChapterFlow", size, False)
    width = max(1.0, imgui.get_content_region_avail().x - 8.0)
    for index, vignette in enumerate(state.project.vignettes):
        _passage_flow_item(state, index, vignette.source_text, width)
    imgui.dummy(ImVec2(width, 12.0))
    imgui.end_child()


def _status_color(status: str) -> tuple[int, int, int]:
    colors = {
        "pending": (122, 127, 132),
        "queued": (154, 138, 89),
        "generating": (192, 156, 74),
        "preview": (86, 142, 202),
        "rendered": (104, 166, 126),
        "failed": (197, 84, 76),
    }
    return colors.get(status, colors["pending"])


def _shorten_words(text: str, max_chars: int = 120) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    clipped = text[: max(0, max_chars - 3)].rstrip()
    return f"{clipped}..."


def _vignette_tree_marker(vignette: VignetteView, selected: bool) -> str:
    if selected:
        return ">"
    markers = {
        "failed": "!",
        "rendered": "R",
        "preview": "P",
        "generating": "G",
        "queued": "Q",
    }
    return markers.get(vignette.status, "o")


def _chapter_status_summary(chapter: ChapterView, item_label: str = "vignettes") -> str:
    total = chapter.vignette_count
    ready = sum(1 for vignette in chapter.vignettes if vignette.status in {"preview", "rendered"})
    queued = sum(1 for vignette in chapter.vignettes if vignette.status in {"queued", "generating"})
    failed = sum(1 for vignette in chapter.vignettes if vignette.status == "failed")
    parts = [f"{total} {item_label}", f"{ready} ready"]
    if queued:
        parts.append(f"{queued} queued")
    if failed:
        parts.append(f"{failed} failed")
    return " - ".join(parts)


def _is_storyboard_mode(state: AppState) -> bool:
    return state.project.mode == "storyboard"


def _chapter_label(state: AppState) -> str:
    return "Scene" if _is_storyboard_mode(state) else "Chapter"


def _chapter_label_plural(state: AppState) -> str:
    return "Scenes" if _is_storyboard_mode(state) else "Chapters"


def _vignette_label(state: AppState) -> str:
    return "Panel" if _is_storyboard_mode(state) else "Vignette"


def _vignette_label_plural(state: AppState) -> str:
    return "panels" if _is_storyboard_mode(state) else "vignettes"


def _vignette_word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _chapter_navigation_strip(state: AppState, width: float) -> None:
    chapter_label = _chapter_label(state)
    vignette_label = _vignette_label(state)
    prev_chapter = "Sc-" if _is_storyboard_mode(state) else "Ch-"
    next_chapter = "Sc+" if _is_storyboard_mode(state) else "Ch+"
    label = (
        f"{state.project.chapter_title} - "
        f"{vignette_label} {state.selected_passage + 1} of {state.project.vignette_count}"
    )
    spacing = imgui.get_style().item_spacing.x
    label_w = imgui.calc_text_size(label).x
    controls_w = 30.0 + spacing + label_w + spacing + 30.0
    if state.project.chapter_count > 1:
        controls_w += spacing * 2.0 + 56.0
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (width - controls_w) * 0.5))
    if state.project.chapter_count > 1:
        if imgui.button(f"{prev_chapter}##bottom_prev_chapter", ImVec2(28, 26)):
            state.select_previous_chapter()
        imgui.same_line()
    if imgui.button("<##bottom_prev_vignette", ImVec2(30, 26)):
        state.select_passage(state.selected_passage - 1)
    imgui.same_line()
    imgui.text_disabled(label)
    imgui.same_line()
    if imgui.button(">##bottom_next_vignette", ImVec2(30, 26)):
        state.select_passage(state.selected_passage + 1)
    if state.project.chapter_count > 1:
        imgui.same_line()
        if imgui.button(f"{next_chapter}##bottom_next_chapter", ImVec2(28, 26)):
            state.select_next_chapter()


def _chapter_tree_panel(state: AppState) -> None:
    imgui.text(_chapter_label_plural(state))
    imgui.separator()
    if not state.project.chapters:
        imgui.text_disabled(f"No {_chapter_label_plural(state).lower()} found.")
        return

    for chapter in state.project.chapters:
        expanded = chapter.chapter in state.expanded_chapters
        active = chapter.chapter == state.project.chapter_num
        toggle_label = f"{'v' if expanded else '>'}##toggle_chapter_{chapter.chapter}"
        if imgui.button(toggle_label, ImVec2(24, 24)):
            if expanded:
                state.expanded_chapters.discard(chapter.chapter)
            else:
                state.expanded_chapters.add(chapter.chapter)
            expanded = not expanded
        imgui.same_line()
        if imgui.selectable(f"{chapter.title}##select_chapter_{chapter.chapter}", active)[0]:
            state.switch_chapter(chapter.chapter, min(state.selected_passage, max(0, chapter.vignette_count - 1)))
        imgui.same_line()
        if imgui.button(f"Bible##chapter_bible_{chapter.chapter}", ImVec2(56, 24)):
            state.open_chapter_snapshot(chapter.chapter)
        imgui.text_disabled(_chapter_status_summary(chapter, _vignette_label_plural(state)))

        if not expanded:
            imgui.spacing()
            continue

        imgui.indent(14.0)
        for index, vignette in enumerate(chapter.vignettes):
            selected = active and index == state.selected_passage
            marker = _vignette_tree_marker(vignette, selected)
            flags = ""
            if vignette.locked:
                flags += " L"
            if vignette.dirty and not vignette.locked:
                flags += " *"
            label = (
                f"{marker} {_vignette_label(state)} {vignette.index:02d}{flags}  "
                f"{_shorten_words(vignette.source_text, 54)}##chapter_{chapter.chapter}_vignette_{index}"
            )
            if imgui.selectable(label, selected)[0]:
                state.switch_chapter(chapter.chapter, index)
        imgui.unindent(14.0)
        imgui.spacing()


def _overview_card(state: AppState, index: int, vignette: VignetteView, size: ImVec2) -> None:
    selected = index == state.selected_passage
    draw_list = imgui.get_window_draw_list()
    origin = imgui.get_cursor_screen_pos()
    max_pos = ImVec2(origin.x + size.x, origin.y + size.y)
    thumb_min = ImVec2(origin.x + 8.0, origin.y + 32.0)
    thumb_max = ImVec2(origin.x + size.x - 8.0, origin.y + 108.0)

    imgui.invisible_button(f"##overview_card_{index}", size)
    clicked = imgui.is_item_clicked()
    hovered = imgui.is_item_hovered()
    double_clicked = hovered and (
        imgui.is_mouse_double_clicked(imgui.MouseButton_.left.value)
        or imgui.get_mouse_clicked_count(imgui.MouseButton_.left.value) >= 2
    )

    bg = imgui.IM_COL32(33, 36, 38, 255)
    if selected:
        bg = imgui.IM_COL32(42, 56, 54, 255)
    elif hovered:
        bg = imgui.IM_COL32(39, 43, 45, 255)
    draw_list.add_rect_filled(origin, max_pos, bg, 6.0)
    draw_list.add_rect(origin, max_pos, imgui.IM_COL32(90, 95, 98, 255), 6.0, 0, 1.0)
    if selected:
        draw_list.add_rect(origin, max_pos, imgui.IM_COL32(124, 198, 174, 255), 6.0, 0, 2.0)

    status_color = _status_color(vignette.status)
    draw_list.add_rect_filled(thumb_min, thumb_max, imgui.IM_COL32(55, 58, 59, 255), 4.0)
    draw_list.add_rect(thumb_min, thumb_max, imgui.IM_COL32(76, 80, 82, 255), 4.0)
    draw_list.add_circle_filled(
        ImVec2((thumb_min.x + thumb_max.x) * 0.5, (thumb_min.y + thumb_max.y) * 0.48),
        20.0,
        imgui.IM_COL32(status_color[0], status_color[1], status_color[2], 180),
    )
    draw_list.add_rect_filled(
        ImVec2(thumb_min.x, thumb_max.y - 24.0),
        thumb_max,
        imgui.IM_COL32(18, 20, 21, 130),
        4.0,
    )

    if vignette.dirty and not vignette.locked:
        draw_list.add_rect_filled(origin, max_pos, imgui.IM_COL32(12, 12, 12, 92), 6.0)
        draw_list.add_rect_filled(
            ImVec2(origin.x + 8.0, origin.y + 8.0),
            ImVec2(origin.x + 72.0, origin.y + 26.0),
            imgui.IM_COL32(157, 121, 56, 235),
            4.0,
        )

    imgui.set_cursor_screen_pos(ImVec2(origin.x + 10.0, origin.y + 8.0))
    imgui.text(f"{vignette.index:02d}")
    imgui.same_line()
    imgui.text_disabled(vignette.status.upper())
    if vignette.locked:
        imgui.same_line()
        imgui.text_disabled("LOCK")

    if vignette.dirty and not vignette.locked:
        imgui.set_cursor_screen_pos(ImVec2(origin.x + 16.0, origin.y + 9.0))
        imgui.text("OUTDATED")

    imgui.set_cursor_screen_pos(ImVec2(origin.x + 14.0, origin.y + 116.0))
    with push_manuscript_font(state.project):
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + max(1.0, size.x - 26.0))
        imgui.text_unformatted(_shorten_words(vignette.blurb or vignette.source_text, 142))
        imgui.pop_text_wrap_pos()

    imgui.set_cursor_screen_pos(ImVec2(origin.x, origin.y + size.y + 10.0))

    if clicked:
        state.select_passage(index)
    if double_clicked:
        state.select_passage(index)
        state.show_overview = False


def _overview_grid(state: AppState, size: ImVec2) -> None:
    imgui.begin_child("OverviewGrid", size, False)
    imgui.text(state.project.chapter_title)
    imgui.same_line()
    chapter_label = _chapter_label(state).lower()
    vignette_label = _vignette_label_plural(state)
    imgui.text_disabled(
        f"{chapter_label} {state.project.chapter_index + 1} of {state.project.chapter_count} - "
        f"{state.project.vignette_count} {vignette_label}"
    )
    if state.project.chapter_count > 1:
        imgui.same_line()
        if imgui.button(f"< {_chapter_label(state)}##overview_prev_chapter", ImVec2(88, 26)):
            state.select_previous_chapter()
        imgui.same_line()
        if imgui.button(f"{_chapter_label(state)} >##overview_next_chapter", ImVec2(88, 26)):
            state.select_next_chapter()
    imgui.same_line()
    if imgui.button("Bible##overview_chapter_bible", ImVec2(58, 26)):
        state.open_chapter_snapshot(state.project.chapter_num)
    imgui.same_line()
    if imgui.button("Queue Missing##overview_queue_missing", ImVec2(112, 26)):
        state.enqueue_missing_previews(prioritize_current=True, prepare_text_first=True)
    imgui.separator()

    available = imgui.get_content_region_avail()
    card_w = 188.0
    card_h = 188.0
    gap = 12.0
    columns = max(1, int((available.x + gap) // (card_w + gap)))
    grid_origin = imgui.get_cursor_screen_pos()
    for index, vignette in enumerate(state.project.vignettes):
        row = index // columns
        column = index % columns
        imgui.set_cursor_screen_pos(
            ImVec2(
                grid_origin.x + column * (card_w + gap),
                grid_origin.y + row * (card_h + gap),
            )
        )
        _overview_card(state, index, vignette, ImVec2(card_w, card_h))

    rows = (len(state.project.vignettes) + columns - 1) // columns
    imgui.set_cursor_screen_pos(ImVec2(grid_origin.x, grid_origin.y + rows * (card_h + gap)))
    imgui.dummy(ImVec2(1.0, 12.0))
    imgui.end_child()


def _keyboard_shortcuts_captured() -> bool:
    try:
        io = imgui.get_io()
        if getattr(io, "want_text_input", False) or getattr(io, "want_capture_keyboard", False):
            return True
    except Exception:
        pass
    return imgui.is_any_item_active()


def _handle_shortcuts(state: AppState) -> None:
    if _keyboard_shortcuts_captured():
        return
    if imgui.is_key_pressed(imgui.Key.left_arrow.value):
        state.select_passage(state.selected_passage - 1)
    if imgui.is_key_pressed(imgui.Key.right_arrow.value):
        state.select_passage(state.selected_passage + 1)
    if imgui.is_key_pressed(imgui.Key.escape.value):
        state.show_overview = True
    if state.show_overview and imgui.is_key_pressed(imgui.Key.enter.value):
        state.show_overview = False


def _draw_mock_preview(state: AppState, size: ImVec2) -> None:
    draw_list = imgui.get_window_draw_list()
    origin = imgui.get_cursor_screen_pos()
    width = max(size.x, 260.0)
    height = max(size.y, 180.0)
    max_pos = ImVec2(origin.x + width, origin.y + height)

    if not state.preview_ready:
        draw_list.add_rect_filled(origin, max_pos, imgui.IM_COL32(223, 226, 220, 255), 8.0)
        draw_list.add_rect(origin, max_pos, imgui.IM_COL32(178, 184, 177, 255), 8.0)
        imgui.dummy(ImVec2(width, height))
        current_status = state.current_vignette().status
        if current_status == "generating":
            title = "Generating preview"
            subtitle = "This scene is being illustrated in the background."
        elif current_status == "queued":
            title = "Queued for preview"
            subtitle = "Napkin Art will generate this scene when the worker reaches it."
        else:
            title = "No preview yet"
            subtitle = f"Generate a preview from the current {_vignette_label(state).lower()}."
        imgui.set_cursor_screen_pos(ImVec2(origin.x + 24, origin.y + height * 0.45))
        imgui.text(title)
        imgui.set_cursor_screen_pos(ImVec2(origin.x + 24, origin.y + height * 0.45 + 24))
        imgui.text_disabled(subtitle)
        imgui.set_cursor_screen_pos(ImVec2(origin.x, origin.y + height))
        return

    spec = preview_spec(state.prompt, state.seed)
    draw_list.add_rect_filled(origin, max_pos, _rgb(spec.sky), 8.0)

    moon = ImVec2(origin.x + width * spec.moon_x, origin.y + height * spec.moon_y)
    draw_list.add_circle_filled(moon, min(width, height) * 0.075, imgui.IM_COL32(245, 239, 205, 235))

    ridge_y = origin.y + height * 0.52
    points = [
        ImVec2(origin.x, ridge_y - height * 0.10),
        ImVec2(origin.x + width * 0.16, ridge_y + height * 0.08),
        ImVec2(origin.x + width * 0.33, ridge_y - height * 0.02),
        ImVec2(origin.x + width * 0.52, ridge_y + height * 0.06),
        ImVec2(origin.x + width * 0.70, ridge_y - height * 0.03),
        ImVec2(origin.x + width, ridge_y + height * 0.07),
        ImVec2(origin.x + width, origin.y + height),
        ImVec2(origin.x, origin.y + height),
    ]
    draw_list.add_convex_poly_filled(points, _rgb(spec.ridge, 210))

    land_top = origin.y + height * 0.72
    draw_list.add_rect_filled(ImVec2(origin.x, land_top), max_pos, _rgb(spec.land), 0.0)

    figure_x = origin.x + width * spec.figure_x
    figure_bottom = origin.y + height * 0.82
    figure_top = figure_bottom - height * spec.figure_height
    accent = _rgb(spec.accent)
    draw_list.add_circle_filled(ImVec2(figure_x, figure_top - 18), 18, accent)
    draw_list.add_ellipse_filled(
        ImVec2(figure_x, (figure_top + figure_bottom) * 0.5),
        ImVec2(30, (figure_bottom - figure_top) * 0.5),
        accent,
    )
    draw_list.add_ellipse_filled(
        ImVec2(figure_x, figure_bottom + 16),
        ImVec2(64, 14),
        imgui.IM_COL32(20, 24, 24, 70),
    )

    draw_list.add_rect(origin, max_pos, imgui.IM_COL32(255, 255, 255, 80), 8.0, 0, 2.0)
    imgui.dummy(ImVec2(width, height))


def _centered_text(text: str, width: float, muted: bool = False) -> None:
    text_width = imgui.calc_text_size(text).x
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (width - text_width) * 0.5))
    if muted:
        imgui.text_disabled(text)
    else:
        imgui.text(text)


def _draw_pending_image_overlay(image_min: ImVec2, image_max: ImVec2, label: str) -> None:
    draw_list = imgui.get_window_draw_list()
    pulse = 0.5 + 0.5 * math.sin(time.perf_counter() * 2.6)
    overlay_alpha = 104 + int(30 * pulse)
    draw_list.add_rect_filled(image_min, image_max, imgui.IM_COL32(8, 10, 12, overlay_alpha), 3.0)
    draw_list.add_rect(image_min, image_max, imgui.IM_COL32(238, 231, 213, 96), 3.0, 0, 1.0)

    text_size = imgui.calc_text_size(label)
    pad_x = 12.0
    pad_y = 7.0
    badge_w = text_size.x + pad_x * 2.0
    badge_h = text_size.y + pad_y * 2.0
    badge_min = ImVec2(
        image_min.x + max(0.0, (image_max.x - image_min.x - badge_w) * 0.5),
        image_min.y + max(0.0, (image_max.y - image_min.y - badge_h) * 0.5),
    )
    badge_max = ImVec2(badge_min.x + badge_w, badge_min.y + badge_h)
    draw_list.add_rect_filled(badge_min, badge_max, imgui.IM_COL32(23, 25, 26, 220), 4.0)
    draw_list.add_rect(badge_min, badge_max, imgui.IM_COL32(124, 198, 174, 180), 4.0, 0, 1.0)
    draw_list.add_text(
        ImVec2(badge_min.x + pad_x, badge_min.y + pad_y),
        imgui.IM_COL32(238, 241, 236, 245),
        label,
    )


def _draw_centered_generated_image(
    state: AppState,
    texture: Texture | AnimatedTexture | None,
    width: float,
    height: float,
    pending_label: str = "",
) -> None:
    cursor = imgui.get_cursor_pos()
    if texture is None:
        _draw_mock_preview(state, ImVec2(width, height))
        return

    display_size = texture_display_size(texture, ImVec2(width, height))
    imgui.set_cursor_pos_x(cursor.x + max(0.0, (width - display_size.x) * 0.5))
    image_min = imgui.get_cursor_screen_pos()
    display_texture(texture, display_size)
    image_max = ImVec2(image_min.x + display_size.x, image_min.y + display_size.y)
    if pending_label:
        _draw_pending_image_overlay(image_min, image_max, pending_label)
    imgui.set_cursor_pos(ImVec2(cursor.x, cursor.y + height))


def _pending_image_overlay_label(state: AppState, current: VignetteView, browsing_history: bool) -> str:
    if browsing_history or state.generated_image_path is None:
        return ""
    key = state._generation_key(state.selected_passage)
    if state.active_generation_key == key or current.status == "generating":
        progress = state.generation_progress_by_key.get(key)
        if progress is not None:
            label = progress.label.strip() or "Generating new image"
            if progress.current is not None and progress.total:
                if progress.total == 100:
                    return f"{label} {progress.current}%"
                return f"{label} {progress.current}/{progress.total}"
            return label
        return "Generating new image"
    if key in state.generation_queued or current.status == "queued":
        return "Queued for update"
    if current.dirty:
        return "Edited - needs regen"
    if current.status == "pending":
        return "Pending update"
    return ""


def _same_texture_source(texture: Texture, path: Path) -> bool:
    try:
        return texture.source_path.resolve() == path.resolve()
    except OSError:
        return texture.source_path == path


def _texture_matches_file(texture: Texture | None, path: Path) -> bool:
    if texture is None:
        return False
    if not _same_texture_source(texture, path):
        return False
    try:
        return texture.loaded_mtime_ns == path.stat().st_mtime_ns
    except OSError:
        return False


def _refresh_generated_texture(state: AppState, current: VignetteView, browsing_history: bool) -> None:
    path = state.generated_image_path
    if path is None or not path.exists():
        return
    pending_label = _pending_image_overlay_label(state, current, browsing_history)
    if _texture_matches_file(state.texture, path):
        state.preview_ready = True
        if not browsing_history and not pending_label:
            current.preview_path = path
            current.status = "preview"
            current.dirty = False
        return

    old_texture = state.texture if isinstance(state.texture, Texture) else None
    try:
        next_texture = load_texture(path)
    except Exception as exc:
        state.preview_ready = old_texture is not None
        state.status = "texture load delayed" if old_texture is not None else "preview fallback"
        if old_texture is None:
            state.set_generation_error(f"Texture load failed: {exc}")
        return

    state.texture = next_texture
    state.preview_ready = True
    if old_texture is not None and old_texture.texture_id != next_texture.texture_id:
        release_texture(old_texture)
    if not browsing_history and not pending_label:
        current.preview_path = path
        current.status = "preview"
        current.dirty = False
    state.set_generation_error(None)


def _refresh_animation_texture(state: AppState, current: VignetteView, browsing_history: bool) -> None:
    path = current.animation_path
    if browsing_history or path is None or not path.is_file():
        state.clear_animation_texture()
        return
    texture = state.animation_texture
    matches = False
    if isinstance(texture, AnimatedTexture):
        try:
            matches = texture.source_path.resolve() == path.resolve() and texture.loaded_mtime_ns == path.stat().st_mtime_ns
        except OSError:
            matches = False
    if not matches:
        state.clear_animation_texture()
        try:
            state.animation_texture = load_animated_texture(path)
        except Exception as exc:
            state.animation_error = f"Animation preview could not be loaded: {exc}"
            return
        state.animation_error = ""
    if state.animation_texture is not None:
        advance_animated_texture(state.animation_texture)


def _toolbar_icon_texture(state: AppState, icon_name: str) -> Texture | None:
    cached = state.toolbar_icons.get(icon_name)
    if cached is not None:
        return cached
    path = toolbar_icon_path(icon_name)
    if not path.exists():
        return None
    try:
        texture = load_texture(path)
    except Exception:
        return None
    state.toolbar_icons[icon_name] = texture
    return texture


def _icon_button(
    state: AppState,
    icon_name: str,
    button_id: str,
    tooltip: str,
    *,
    selected: bool = False,
    button_size: ImVec2 = TOOLBAR_BUTTON_SIZE,
    icon_size: float = TOOLBAR_ICON_SIZE,
) -> bool:
    cursor = imgui.get_cursor_screen_pos()
    clicked = imgui.invisible_button(f"##{button_id}", button_size)
    hovered = imgui.is_item_hovered()
    rect_min = imgui.get_item_rect_min()
    rect_max = imgui.get_item_rect_max()
    draw_list = imgui.get_window_draw_list()

    if selected:
        fill = imgui.IM_COL32(51, 97, 89, 255)
        border = imgui.IM_COL32(124, 198, 174, 255)
    elif hovered:
        fill = imgui.IM_COL32(58, 61, 63, 255)
        border = imgui.IM_COL32(98, 104, 106, 255)
    else:
        fill = imgui.IM_COL32(43, 46, 48, 255)
        border = imgui.IM_COL32(72, 77, 79, 255)
    draw_list.add_rect_filled(rect_min, rect_max, fill, 4.0)
    draw_list.add_rect(rect_min, rect_max, border, 4.0, 0, 1.0)

    texture = _toolbar_icon_texture(state, icon_name)
    icon_min = ImVec2(
        cursor.x + (button_size.x - icon_size) * 0.5,
        cursor.y + (button_size.y - icon_size) * 0.5,
    )
    icon_max = ImVec2(icon_min.x + icon_size, icon_min.y + icon_size)
    if texture is not None:
        tint = imgui.IM_COL32(255, 255, 255, 255) if selected or hovered else imgui.IM_COL32(226, 232, 229, 245)
        draw_list.add_image(texture.texture_id, icon_min, icon_max, ImVec2(0, 0), ImVec2(1, 1), tint)
    else:
        draw_list.add_text(
            ImVec2(cursor.x + 8.0, cursor.y + max(4.0, (button_size.y - 16.0) * 0.5)),
            imgui.IM_COL32(226, 232, 229, 245),
            tooltip[:1].upper(),
        )

    if hovered:
        imgui.set_tooltip(tooltip)
    return clicked


def _toolbar_icon_button(state: AppState, icon_name: str, selected: bool, tooltip: str) -> bool:
    return _icon_button(
        state,
        icon_name,
        f"toolbar_{icon_name}",
        tooltip,
        selected=selected,
        button_size=TOOLBAR_BUTTON_SIZE,
        icon_size=TOOLBAR_ICON_SIZE,
    )


def _inline_icon_button(
    state: AppState,
    icon_name: str,
    button_id: str,
    tooltip: str,
    *,
    selected: bool = False,
) -> bool:
    return _icon_button(
        state,
        icon_name,
        button_id,
        tooltip,
        selected=selected,
        button_size=INLINE_ICON_BUTTON_SIZE,
        icon_size=INLINE_ICON_SIZE,
    )


def _icon_bar(state: AppState, height: float) -> None:
    imgui.begin_child("IconBar", ImVec2(TOOLBAR_WIDTH, height), True)
    for icon_name, panel, tooltip in LEFT_TOOLBAR_ITEMS:
        selected = state.active_panel == panel
        if _toolbar_icon_button(state, icon_name, selected, tooltip):
            state.active_panel = None if selected else panel
        imgui.spacing()
    imgui.end_child()


def _right_tool_button(state: AppState, tool: str, icon_name: str, tooltip: str) -> None:
    selected = state.right_tool == tool
    if _toolbar_icon_button(state, icon_name, selected, tooltip):
        state.right_tool = None if selected else tool
        if state.right_tool is not None:
            state.ensure_bible_analysis()


def _world_setting_panel(state: AppState, width: float) -> None:
    world = state.project.bible.world_setting
    changed = False

    imgui.text("World Setting")
    imgui.text_disabled("Shared visual context and illustration priorities for this project")
    imgui.spacing()

    imgui.text("Illustration direction")
    imgui.same_line()
    imgui.text_disabled("optional, project-wide")
    if imgui.is_item_hovered():
        imgui.set_tooltip(
            "Guides which source-grounded moments Segment prioritizes and how Parse frames scenes throughout this "
            "project. It does not go directly to the image model or override the manuscript and Bible."
        )
    changed_directions, illustration_directions = imgui.input_text_multiline(
        "##project_illustration_directions",
        state.project.illustration_directions,
        ImVec2(width, _multiline_editor_height(state.project.illustration_directions, 72.0)),
    )
    if changed_directions:
        state.project.illustration_directions = illustration_directions
    if imgui.is_item_deactivated_after_edit():
        state.set_project_illustration_directions(state.project.illustration_directions)
    imgui.text_disabled('Examples: "Focus on action" or "Focus on mood and setting."')
    project_vignettes = [
        vignette
        for chapter in state.project.chapters
        for vignette in chapter.vignettes
    ] or list(state.project.vignettes)
    project_directions = state.project.illustration_directions.strip()
    if any(
        not vignette.prompt_manual
        and project_directions != vignette.last_applied_illustration_directions.strip()
        for vignette in project_vignettes
    ):
        imgui.text_disabled(
            "Run Parse to rewrite prompts; run Segment first if this direction should also reconsider scene boundaries."
        )
    if any(vignette.prompt_manual for vignette in project_vignettes):
        imgui.text_disabled("Manual positive prompts remain unchanged.")
    imgui.separator()
    imgui.spacing()

    edited, world.prose_card = _input_multiline_labeled("Prose card", world.prose_card, width, 104, "world_prose_card")
    changed = changed or edited
    edited, world.period = _input_labeled("Period", world.period, width, "world_period")
    changed = changed or edited
    edited, world.geography = _input_multiline_labeled("Geography", world.geography, width, 46, "world_geography")
    changed = changed or edited
    edited, world.register = _input_multiline_labeled("Register", world.register, width, 46, "world_register")
    changed = changed or edited
    edited, world.visual_tone = _input_multiline_labeled("Visual tone", world.visual_tone, width, 46, "world_visual_tone")
    changed = changed or edited
    edited, world.art_style = _input_multiline_labeled("Style", world.art_style, width, 46, "world_art_style")
    changed = changed or edited
    edited, world.palette = _input_multiline_labeled("Palette", world.palette, width, 46, "world_palette")
    changed = changed or edited
    edited, world.notes = _input_multiline_labeled("Notes", world.notes, width, 72, "world_notes")
    changed = changed or edited

    if changed:
        state.bible_status = "edited"
    if imgui.button("Save Bible", ImVec2(120, 30)):
        state.save_bible()


def _select_entity(current_id: str, ids: list[str]) -> str:
    if current_id in ids:
        return current_id
    return ids[0] if ids else ""


def _portrait_texture_for_path(state: AppState, path: Path) -> Texture | None:
    key = str(path.resolve())
    texture = state.portrait_textures.get(key)
    if _texture_matches_file(texture, path):
        return texture
    try:
        next_texture = load_texture(path)
    except Exception:
        return texture
    if texture is not None and texture.texture_id != next_texture.texture_id:
        release_texture(texture)
    state.portrait_textures[key] = next_texture
    return next_texture


def _scene_portrait_references(state: AppState, vignette: VignetteView) -> list[tuple[str, Path]]:
    """Return the identity references that scene generation will pass to FLUX.2."""
    from pipeline.portrait import resolve_character_portraits

    return resolve_character_portraits(
        state.project.bible,
        vignette.source_text,
        vignette.entities_present,
        state.project.folder,
    )


def _draw_scene_portrait_references(state: AppState, vignette: VignetteView, width: float) -> None:
    references = _scene_portrait_references(state, vignette)
    imgui.spacing()
    imgui.separator()
    imgui.text("Portraits in this scene")
    if not references:
        imgui.text_disabled("No identity portrait will be sent with this scene.")
        imgui.separator()
        imgui.spacing()
        return

    imgui.text_disabled("These face references are passed to FLUX.2 with the scene prompt.")
    thumbnail_size = 52.0
    item_spacing = max(1.0, imgui.get_style().item_spacing.x)
    columns = max(1, int(max(thumbnail_size, width) // (thumbnail_size + item_spacing)))
    labels: list[str] = []
    for index, (label, path) in enumerate(references):
        texture = _portrait_texture_for_path(state, path)
        if texture is None:
            continue
        display_texture(texture, ImVec2(thumbnail_size, thumbnail_size))
        if imgui.is_item_hovered():
            imgui.set_tooltip(f"{label}\nIdentity reference for this scene")
        labels.append(label)
        if index + 1 < len(references) and (index + 1) % columns:
            imgui.same_line()
    if labels:
        imgui.text_disabled(", ".join(labels))
    imgui.separator()
    imgui.spacing()


def _draw_character_portrait_section(state: AppState, character: Character, width: float) -> None:
    state.sync_portrait_candidates(character.id)
    imgui.separator()
    imgui.spacing()
    imgui.text("Add portrait")
    imgui.text_disabled(
        f"Four 128 x 128 face options at {state.project.image_gen.steps} steps; "
        "the chosen face anchors future scenes."
    )

    portrait_path: Path | None = None
    if character.portrait_path:
        portrait_path = Path(character.portrait_path)
        if not portrait_path.is_absolute():
            portrait_path = state.project.folder / portrait_path
    if portrait_path is not None and portrait_path.is_file():
        texture = _portrait_texture_for_path(state, portrait_path)
        if texture is not None:
            display_texture(texture, ImVec2(96, 96))
            imgui.same_line()
            imgui.text_wrapped("Selected identity reference\nUsed whenever this character appears.")

    imgui.begin_disabled(state.portrait_task_id is not None or state.automatic_portrait_task_id is not None)
    button_label = "Regenerate 4 options" if character.portrait_path else "Generate 4 portrait options"
    if imgui.button(f"{button_label}##portrait_generate_{character.id}", ImVec2(min(width, 220), 30)):
        state.generate_character_portraits(character.id)
    imgui.end_disabled()

    if state.portrait_status and state.portrait_character_id == character.id:
        imgui.text_disabled(state.portrait_status)
    if state.portrait_error and state.portrait_character_id == character.id:
        imgui.text_colored((0.88, 0.30, 0.24, 1.0), state.portrait_error[:160])

    if not state.portrait_candidate_paths:
        return
    imgui.spacing()
    option_size = min(128.0, max(80.0, (width - 14.0) / 2.0))
    for index, path in enumerate(state.portrait_candidate_paths):
        if not path.is_file():
            continue
        texture = _portrait_texture_for_path(state, path)
        if texture is None:
            continue
        selected = index == state.portrait_selected_index
        if selected:
            imgui.push_style_color(imgui.Col_.button.value, (0.18, 0.48, 0.42, 1.0))
        clicked = imgui.image_button(
            f"portrait_option_{character.id}_{index}",
            texture.texture_id,
            ImVec2(option_size, option_size),
        )
        if selected:
            imgui.pop_style_color()
        if clicked:
            state.portrait_selected_index = index
        if index % 2 == 0 and index + 1 < len(state.portrait_candidate_paths):
            imgui.same_line()

    imgui.begin_disabled(not (0 <= state.portrait_selected_index < len(state.portrait_candidate_paths)))
    if imgui.button(f"Use selected face##portrait_approve_{character.id}", ImVec2(min(width, 180), 30)):
        state.approve_character_portrait()
    imgui.end_disabled()


def _character_panel(state: AppState, width: float) -> None:
    bible = state.project.bible
    ids = sorted(bible.characters)
    state.selected_character_id = _select_entity(state.selected_character_id, ids)

    imgui.text("Characters")
    imgui.same_line()
    if imgui.button("+ Character"):
        state.add_character()
        ids = sorted(bible.characters)
    imgui.text_disabled(f"{len(ids)} entries")
    imgui.spacing()

    if not ids:
        imgui.text_wrapped("No characters yet. The text pipeline will populate this section; you can also add one manually.")
        return

    list_height = min(124.0, max(56.0, len(ids) * 28.0 + 8.0))
    imgui.begin_child("CharacterList", ImVec2(width, list_height), True)
    for character_id in ids:
        character = bible.characters[character_id]
        label = character.display_name or character.id
        if imgui.selectable(label, character_id == state.selected_character_id)[0]:
            state.selected_character_id = character_id
    imgui.end_child()

    character = bible.characters[state.selected_character_id]
    changed = False
    edited, character.display_name = _input_labeled("Name", character.display_name, width, "character_name")
    changed = changed or edited
    edited, character.blurb = _input_multiline_labeled("Blurb", character.blurb, width, 112, "character_blurb")
    changed = changed or edited
    edited, character.approximate_age = _input_labeled(
        "Approximate age", character.approximate_age, width, "character_approximate_age"
    )
    changed = changed or edited
    edited, character.race_or_ethnicity = _input_labeled(
        "Race / ethnicity", character.race_or_ethnicity, width, "character_race_or_ethnicity"
    )
    changed = changed or edited
    edited, character.skin_tone = _input_labeled("Skin tone", character.skin_tone, width, "character_skin_tone")
    changed = changed or edited
    imgui.spacing()
    imgui.text("Body traits")
    imgui.text_disabled("Stable silhouette and distinctive physical features used in every scene.")
    build_labels = dict(CHARACTER_BODY_BUILD_OPTIONS)
    current_build_label = build_labels.get(character.body_build, character.body_build.title() or "Not set")
    imgui.text_disabled("Build")
    imgui.set_next_item_width(width)
    if imgui.begin_combo("##character_body_build", current_build_label):
        for build_key, build_label in CHARACTER_BODY_BUILD_OPTIONS:
            selected = character.body_build == build_key
            clicked, _ = imgui.selectable(build_label, selected)
            if clicked:
                character.body_build = build_key
                changed = True
            if selected:
                imgui.set_item_default_focus()
        imgui.end_combo()
    edited, character.body_features = _input_multiline_labeled(
        "Body features",
        character.body_features,
        width,
        68,
        "character_body_features",
    )
    changed = changed or edited
    if imgui.is_item_hovered():
        imgui.set_tooltip("Stable visible traits such as a hooked left hand, muscular legs, or broad shoulders.")
    imgui.spacing()
    imgui.text("Face and hair")
    edited, character.hair = _input_multiline_labeled("Hair", character.hair, width, 58, "character_hair")
    changed = changed or edited
    edited, character.eye_color = _input_labeled("Eye color", character.eye_color, width, "character_eye_color")
    changed = changed or edited
    edited, character.facial_features = _input_multiline_labeled(
        "Facial features", character.facial_features, width, 68, "character_facial_features"
    )
    changed = changed or edited
    edited, character.prompt_tokens = _input_multiline_labeled(
        "Prompt tokens",
        character.prompt_tokens,
        width,
        74,
        "character_prompt_tokens",
    )
    changed = changed or edited
    face_lora = character.face_lora or ""
    edited, face_lora = _input_labeled("Face LoRA", face_lora, width, "character_face_lora")
    if edited:
        character.face_lora = face_lora or None
        changed = True

    _draw_character_portrait_section(state, character, width)

    if changed:
        state.bible_status = "edited"
    if imgui.button("Save Bible", ImVec2(120, 30)):
        state.save_bible()


def _location_panel(state: AppState, width: float) -> None:
    bible = state.project.bible
    ids = sorted(bible.locations)
    state.selected_location_id = _select_entity(state.selected_location_id, ids)

    imgui.text("Locations")
    imgui.same_line()
    if imgui.button("+ Location"):
        state.add_location()
        ids = sorted(bible.locations)
    imgui.text_disabled(f"{len(ids)} entries")
    imgui.spacing()

    if not ids:
        imgui.text_wrapped("No locations yet. The text pipeline will populate this section; you can also add one manually.")
        return

    list_height = min(124.0, max(56.0, len(ids) * 28.0 + 8.0))
    imgui.begin_child("LocationList", ImVec2(width, list_height), True)
    for location_id in ids:
        location = bible.locations[location_id]
        label = location.display_name or location.id
        if imgui.selectable(label, location_id == state.selected_location_id)[0]:
            state.selected_location_id = location_id
    imgui.end_child()

    location = bible.locations[state.selected_location_id]
    changed = False
    edited, location.display_name = _input_labeled("Name", location.display_name, width, "location_name")
    changed = changed or edited
    edited, location.type = _input_labeled("Type", location.type, width, "location_type")
    changed = changed or edited
    edited, location.physical = _input_multiline_labeled(
        "Physical description",
        location.physical,
        width,
        112,
        "location_physical",
    )
    changed = changed or edited
    edited, location.prompt_tokens = _input_multiline_labeled(
        "Prompt tokens",
        location.prompt_tokens,
        width,
        74,
        "location_prompt_tokens",
    )
    changed = changed or edited

    if changed:
        state.bible_status = "edited"
    if imgui.button("Save Bible", ImVec2(120, 30)):
        state.save_bible()


def _snapshot_panel(state: AppState, width: float) -> None:
    imgui.text("Chapter Snapshot")
    imgui.text_disabled("Read-only Bible state captured for this chapter")
    imgui.spacing()
    snapshot_text, error = state.snapshot_view_text()
    if error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), f"Snapshot load failed: {error[:120]}")
        return
    height = max(260.0, imgui.get_content_region_avail().y - 8.0)
    _wrapped_panel("##snapshot_viewer", snapshot_text, ImVec2(width, height), muted=False)


def _display_path(path_value: str | None) -> str:
    if not path_value:
        return "not set"
    path = Path(path_value).expanduser()
    home = Path.home()
    try:
        return "~/" + path.relative_to(home).as_posix()
    except ValueError:
        return str(path)


def _model_name(path_value: str | None) -> str:
    if not path_value:
        return "not set"
    path = Path(path_value).expanduser()
    return path.name or str(path)


def _models_used_text() -> str:
    try:
        from models.config import find_generation_pipeline_preset, global_config_path, load_global_config
        from pipeline.model_lifecycle import lifecycle_state, runtime_config

        config = runtime_config()
        saved_config = load_global_config()
        pipeline = find_generation_pipeline_preset(config.llm, config.image_backend)
        lines = [
            f"Config: {_display_path(str(global_config_path()))}",
            f"Lifecycle: {lifecycle_state()}",
            f"Pipeline: {pipeline.label if pipeline else 'custom / unsupported'}",
            f"LLM backend: {config.llm.backend}",
            f"LLM model: {_model_name(config.llm.model_path)}",
            f"LLM path: {_display_path(config.llm.model_path)}",
            f"Image backend: {config.image_backend.type}",
            f"Image model: {_model_name(config.image_backend.model_path)}",
            f"Image path: {_display_path(config.image_backend.model_path)}",
        ]
        if config.image_backend.transformer_path:
            lines.extend(
                [
                    f"Transformer: {_model_name(config.image_backend.transformer_path)}",
                    f"Transformer path: {_display_path(config.image_backend.transformer_path)}",
                ]
            )
        if saved_config.to_dict() != config.to_dict():
            lines.append("Pending model settings: saved; restart required")
        lines.append("Execution: resident GPU pipeline; CPU/offload fallback disabled")
        return "\n".join(lines)
    except Exception as exc:
        return f"Could not read model config: {exc}"


def _path_exists(path_value: str | None) -> bool:
    return bool(path_value) and Path(path_value).expanduser().exists()


def _path_state_color(path_value: str | None) -> tuple[float, float, float, float]:
    if _path_exists(path_value):
        return (0.45, 0.76, 0.65, 1.0)
    return (0.85, 0.45, 0.30, 1.0)


def _model_settings_panel(state: AppState, width: float) -> None:
    state.load_model_settings()
    from models.config import GENERATION_PIPELINE_PRESETS, generation_pipeline_configs, global_config_path

    imgui.text_disabled("Generation pipeline")
    imgui.text_disabled(f"Config: {_display_path(str(global_config_path()))}")
    imgui.text_wrapped(
        "Each supported pipeline pairs a capable generative LLM with an image model and keeps both resident."
    )
    imgui.spacing()
    for preset in GENERATION_PIPELINE_PRESETS:
        llm, image = generation_pipeline_configs(preset)
        required_paths = list(
            dict.fromkeys(path for path in (llm.model_path, image.model_path, image.transformer_path) if path)
        )
        missing_paths = [path for path in required_paths if not _path_exists(path)]
        selected = state.model_pipeline_key == preset.key
        prefix = "> " if selected else "  "
        if imgui.button(f"{prefix}{preset.label}##pipeline_{preset.key}", ImVec2(max(180.0, width - 90.0), 28.0)):
            state.select_generation_pipeline_preset(preset.key)
        imgui.same_line()
        if missing_paths:
            imgui.text_colored(_path_state_color(missing_paths[0]), "missing")
            if imgui.is_item_hovered():
                imgui.set_tooltip("Missing: " + ", ".join(_display_path(path) for path in missing_paths))
        else:
            imgui.text_colored((0.45, 0.76, 0.65, 1.0), "installed")
        imgui.text_wrapped(preset.description)
        imgui.text_disabled(f"Text: {_model_name(llm.model_path)} ({llm.n_ctx // 1024}K context)")
        imgui.text_disabled(f"Image: {_model_name(image.model_path)}")
        imgui.text_disabled(f"Hardware: {preset.hardware}")
        imgui.text_disabled("Includes: " + ", ".join(preset.capabilities))
        imgui.spacing()

    imgui.spacing()
    imgui.text_disabled("Apply saves the complete pipeline for the next launch; active model memory is not changed.")
    if imgui.button("Apply Pipeline##model_apply", ImVec2(128.0, 30.0)):
        state.apply_model_settings()
    imgui.same_line()
    if imgui.button("Reload##model_reload", ImVec2(82.0, 30.0)):
        state.load_model_settings(force=True)
        state.model_status = "Reloaded saved pipeline settings."
        state.model_error = ""
    if state.model_error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), state.model_error[:160])
    elif state.model_status:
        imgui.text_colored((0.45, 0.76, 0.65, 1.0), state.model_status[:160])

    imgui.spacing()
    imgui.text_disabled("Pipeline health test")
    imgui.text_wrapped(
        "Tests the already-resident pipeline with a structured reading task and a 512 x 512 image. "
        "It does not load, unload, or replace models."
    )
    imgui.begin_disabled(state.pipeline_test_task_id is not None)
    if imgui.button("Test Active Pipeline##pipeline_test", ImVec2(164.0, 30.0)):
        state.request_pipeline_health_test()
    imgui.end_disabled()
    if state.pipeline_test_progress is not None:
        fraction = max(0.0, min(state.pipeline_test_progress, 1.0))
        imgui.progress_bar(fraction, ImVec2(width, 18.0), f"{int(fraction * 100):d}%")
    if state.pipeline_test_error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), state.pipeline_test_error[:200])
    elif state.pipeline_test_status:
        imgui.text_colored((0.45, 0.76, 0.65, 1.0), state.pipeline_test_status[:200])
    if state.pipeline_test_result is not None:
        imgui.text_disabled(f"Diagnostic image: {_display_path(str(state.pipeline_test_result.image_path))}")


def _project_generation_settings_panel(state: AppState, width: float) -> None:
    imgui.text_disabled("Project generation")
    imgui.text_disabled("Shared scene defaults; steps and sampler also apply to 128 x 128 portraits.")

    imgui.text("Denoise steps")
    imgui.same_line()
    imgui.set_next_item_width(120.0)
    changed_steps, steps = imgui.input_int(
        "##project_generation_steps",
        state.project.image_gen.steps,
        1,
        5,
    )
    if changed_steps:
        state.set_generation_steps(steps)
    if imgui.is_item_hovered():
        imgui.set_tooltip(
            f"Denoise steps for scenes and portraits ({GENERATION_STEP_MIN}-{GENERATION_STEP_MAX}). "
            "More steps are slower; some distilled backends may cap this further."
        )

    imgui.text("Resolution")
    imgui.same_line()
    imgui.set_next_item_width(160.0)
    current_resolution = state.project.image_gen.resolution
    resolution_label = f"{current_resolution[0]} x {current_resolution[1]}"
    if imgui.begin_combo("##project_generation_resolution", resolution_label):
        for preset_width, preset_height in GENERATION_RESOLUTION_PRESETS:
            preset = (preset_width, preset_height)
            selected = preset == current_resolution
            clicked, _ = imgui.selectable(f"{preset_width} x {preset_height}", selected)
            if clicked:
                state.set_generation_resolution(preset_width, preset_height)
            if selected:
                imgui.set_item_default_focus()
        imgui.end_combo()
    if imgui.is_item_hovered():
        imgui.set_tooltip(
            "Scene images use matching 3:4 or 4:3 dimensions with a comparable pixel budget. "
            "Character portrait references remain fixed at 128 x 128."
        )

    imgui.text("Sampler")
    imgui.same_line()
    imgui.set_next_item_width(160.0)
    current_sampler = state.project.image_gen.sampler
    sampler_labels = dict(GENERATION_SAMPLER_OPTIONS)
    if imgui.begin_combo("##project_generation_sampler", sampler_labels.get(current_sampler, "RES multistep")):
        for sampler_id, sampler_label in GENERATION_SAMPLER_OPTIONS:
            selected = sampler_id == current_sampler
            clicked, _ = imgui.selectable(sampler_label, selected)
            if clicked:
                state.set_generation_sampler(sampler_id)
            if selected:
                imgui.set_item_default_focus()
        imgui.end_combo()
    if imgui.is_item_hovered():
        imgui.set_tooltip(
            "RES multistep reuses the previous denoiser prediction for a second-order update without an extra "
            "model evaluation. Euler is retained for direct comparison."
        )

def _settings_panel(state: AppState) -> None:
    imgui.text("Settings")
    imgui.separator()
    imgui.text(f"Mode: {state.project.mode}")
    imgui.text(f"Backend: {state._load_backend_label()}")
    imgui.spacing()
    imgui.text_disabled("Appearance")
    imgui.text("Text size")
    imgui.same_line()
    text_scale_percent = int(round(state.ui_text_scale * 100.0))
    imgui.set_next_item_width(max(120.0, imgui.get_content_region_avail().x - 68.0))
    changed, text_scale_percent = imgui.slider_int(
        "##ui_text_scale",
        text_scale_percent,
        85,
        140,
        "%d%%",
    )
    if changed:
        state.set_ui_text_scale(text_scale_percent / 100.0, persist=False)
    if imgui.is_item_deactivated_after_edit():
        state.set_ui_text_scale(state.ui_text_scale, persist=True)
    imgui.same_line()
    if imgui.button("Reset##ui_text_scale_reset", ImVec2(58.0, 0.0)):
        state.set_ui_text_scale(1.0, persist=True)
    imgui.text_disabled("Applies immediately throughout the app and is saved for future projects.")
    if state.ui_settings_error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), state.ui_settings_error[:160])
    imgui.spacing()
    width = max(220.0, imgui.get_content_region_avail().x - 8.0)
    _project_generation_settings_panel(state, width)
    imgui.spacing()
    imgui.text_disabled("Active pipeline")
    _wrapped_panel("##models_used", _models_used_text(), ImVec2(width, 152), muted=False)
    imgui.spacing()
    _model_settings_panel(state, width)
    imgui.spacing()
    current = state.current_vignette()
    changed, locked = imgui.checkbox(f"Lock current {_vignette_label(state).lower()}", current.locked)
    if changed:
        state.set_current_locked(locked)
    _lora_library_panel(state)


def _assistant_panel(state: AppState) -> None:
    imgui.text("Assistant")
    imgui.separator()
    active, queued = state._queue_counts()
    if active is not None or queued:
        imgui.text_disabled("Generation is active; advice may lag behind the queue.")
    suggestion = state.assistant_static_suggestion()
    imgui.text_wrapped(suggestion)
    imgui.spacing()
    imgui.text_disabled("Current context")
    height = max(220.0, imgui.get_content_region_avail().y - 12.0)
    width = max(220.0, imgui.get_content_region_avail().x - 8.0)
    _wrapped_panel("##assistant_context", state.assistant_context_text(), ImVec2(width, height), muted=False)


def _browse_lora_file(state: AppState) -> None:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Add LoRA",
            filetypes=[("Safetensors LoRA", "*.safetensors"), ("All files", "*.*")],
        )
    except Exception as exc:
        state.lora_error = f"File picker unavailable: {exc}"
        state.lora_status = ""
        return
    finally:
        if root is not None:
            root.destroy()

    if selected:
        state.lora_source_path = selected
        if not state.lora_display_name.strip():
            state.lora_display_name = Path(selected).stem.replace("_", " ").strip().title()
        state.lora_error = ""


def _browse_lora_folder(state: AppState) -> None:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Add PEFT LoRA Folder")
    except Exception as exc:
        state.lora_error = f"Folder picker unavailable: {exc}"
        state.lora_status = ""
        return
    finally:
        if root is not None:
            root.destroy()

    if selected:
        state.lora_source_path = selected
        if not state.lora_display_name.strip():
            state.lora_display_name = Path(selected).name.replace("_", " ").strip().title()
        state.lora_error = ""


def _lora_scope_button(state: AppState, scope: str, width: float) -> None:
    selected = state.lora_scope == scope
    label = f"{scope.title()}{' *' if selected else ''}##lora_scope_{scope}"
    if imgui.button(label, ImVec2(width, 26)):
        state.lora_scope = scope


def _lora_add_form(state: AppState, width: float) -> None:
    imgui.text_disabled("Add LoRA")
    imgui.text_disabled(f"Library: {_display_path(str(state.lora_library_path()))}")

    imgui.text_disabled("Weight file or PEFT folder")
    browse_width = 66.0
    folder_width = 66.0
    imgui.set_next_item_width(max(120.0, width - browse_width - folder_width - 16.0))
    _, state.lora_source_path = imgui.input_text("##lora_source_path", state.lora_source_path)
    imgui.same_line()
    if imgui.button("File##lora_browse_file", ImVec2(browse_width, 0)):
        _browse_lora_file(state)
    imgui.same_line()
    if imgui.button("Folder##lora_browse_folder", ImVec2(folder_width, 0)):
        _browse_lora_folder(state)

    edited, state.lora_display_name = _input_labeled("Name", state.lora_display_name, width, "lora_display_name")
    if edited and not state.lora_display_name.strip():
        state.lora_status = ""

    imgui.text_disabled("Scope")
    spacing = imgui.get_style().item_spacing.x
    button_width = max(60.0, (width - spacing * 2.0) / 3.0)
    _lora_scope_button(state, "style", button_width)
    imgui.same_line()
    _lora_scope_button(state, "subject", button_width)
    imgui.same_line()
    _lora_scope_button(state, "character", button_width)

    edited, state.lora_trigger_word = _input_labeled("Trigger word", state.lora_trigger_word, width, "lora_trigger_word")
    if edited:
        state.lora_status = ""
    imgui.text_disabled("Strength")
    imgui.same_line()
    imgui.set_next_item_width(max(100.0, width - 70.0))
    edited, state.lora_strength = imgui.slider_float(
        "##lora_new_strength",
        state.lora_strength,
        0.0,
        2.0,
        "%.2f",
    )
    if imgui.is_item_hovered():
        imgui.set_tooltip("0 disables the LoRA effect, 1 uses its trained strength, and values above 1 emphasize it.")
    if edited:
        state.lora_status = ""
    if state.lora_scope == "character":
        edited, state.lora_character_bible_id = _input_labeled(
            "Character Bible ID",
            state.lora_character_bible_id,
            width,
            "lora_character_bible_id",
        )
        if edited:
            state.lora_status = ""
    edited, state.lora_description = _input_multiline_labeled(
        "Description",
        state.lora_description,
        width,
        70,
        "lora_description",
    )
    if edited:
        state.lora_status = ""

    if imgui.button("Add LoRA##lora_add", ImVec2(104, 30)):
        state.register_lora_from_form()

    if state.lora_error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), state.lora_error[:120])
    elif state.lora_status:
        imgui.text_colored((0.45, 0.76, 0.65, 1.0), state.lora_status[:120])


def _lora_library_panel(state: AppState) -> None:
    imgui.spacing()
    imgui.separator()
    imgui.text("LoRAs")
    _hint_marker("lora_registry")
    try:
        from bible.lora_registry import load_registry

        registry = load_registry(state.project.folder)
    except Exception as exc:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), f"Registry error: {str(exc)[:90]}")
        return

    width = max(220.0, imgui.get_content_region_avail().x - 8.0)
    _lora_add_form(state, width)
    imgui.spacing()
    imgui.separator()
    imgui.text_disabled(f"{len(registry)} entries")
    if registry:
        imgui.same_line()
        if imgui.button("Check All##lora_check_all", ImVec2(92, 0)):
            state.check_lora_compatibility()
    if not registry:
        imgui.text_disabled("No LoRAs registered.")
        return

    grouped: dict[str, list[object]] = {}
    for entry in registry.values():
        grouped.setdefault(entry.scope or "uncategorized", []).append(entry)

    height = min(250.0, max(96.0, len(registry) * 72.0 + len(grouped) * 26.0))
    imgui.begin_child("LoraRegistryList", ImVec2(width, height), True)
    for scope in sorted(grouped):
        imgui.text(scope.title())
        for entry in sorted(grouped[scope], key=lambda item: item.display_name.lower()):
            enabled = entry.id in state.project.loras_enabled
            changed, next_enabled = imgui.checkbox(f"##lora_enabled_{entry.id}", enabled)
            if changed:
                state.set_lora_enabled(entry.id, next_enabled)
            imgui.same_line()
            imgui.text(entry.display_name or entry.id)
            imgui.same_line()
            if imgui.button(f"Test##lora_test_{entry.id}", ImVec2(48, 0)):
                state.check_lora_compatibility(entry.id)
            imgui.text_disabled("Strength")
            imgui.same_line()
            imgui.set_next_item_width(128.0)
            changed_strength, next_strength = imgui.slider_float(
                f"##lora_strength_{entry.id}",
                entry.recommended_weight,
                0.0,
                2.0,
                "%.2f",
            )
            if imgui.is_item_hovered():
                imgui.set_tooltip("Saved for this LoRA and passed directly to the image backend.")
            if changed_strength:
                state.set_lora_strength(entry.id, next_strength)
            detail = "   ".join(part for part in [entry.trigger_word, entry.sha256[:12]] if part)
            if detail:
                imgui.text_disabled(detail)
            result = state.lora_test_results.get(entry.id)
            if result:
                color = (0.45, 0.76, 0.65, 1.0) if result.startswith("OK:") else (0.85, 0.24, 0.18, 1.0)
                imgui.text_colored(color, result[:150])
            if entry.description:
                imgui.text_wrapped(entry.description)
    imgui.end_child()


def _manuscript_panel(state: AppState) -> None:
    imgui.text("Manuscript")
    imgui.separator()
    word_count = len(state.manuscript_draft.split())
    imgui.text_disabled(f"{word_count} words")
    if state.manuscript_status:
        imgui.text_disabled(state.manuscript_status)
    height = max(260.0, imgui.get_content_region_avail().y - 92.0)
    width = max(220.0, imgui.get_content_region_avail().x - 8.0)
    with push_manuscript_font(state.project):
        changed, state.manuscript_draft = imgui.input_text_multiline(
            "##manuscript_draft",
            state.manuscript_draft,
            ImVec2(width, height),
        )
    if changed:
        state.manuscript_status = "edited"
    if imgui.button("Save Text", ImVec2(104, 30)):
        state.apply_manuscript_draft()
    _hint_marker("manuscript_save")
    imgui.same_line()
    if imgui.button("Reset", ImVec2(76, 30)):
        state.manuscript_draft = state.project.input_text
        state.manuscript_status = "reset"
    imgui.same_line()
    if imgui.button("Cover", ImVec2(76, 30)):
        state.show_cover_page = True


def _side_panel(state: AppState, height: float) -> None:
    if state.active_panel is None:
        return
    imgui.same_line()
    imgui.begin_child("SidePanel", ImVec2(340, height), True)
    if state.active_panel == "chapters":
        _chapter_tree_panel(state)
    elif state.active_panel == "assistant":
        _assistant_panel(state)
    elif state.active_panel == "manuscript":
        _manuscript_panel(state)
    else:
        _settings_panel(state)
    imgui.end_child()


def _right_bible_panel(state: AppState, height: float) -> None:
    if state.right_tool is None:
        return
    imgui.same_line()
    imgui.begin_child("RightBiblePanel", ImVec2(340, height), True)
    imgui.text("Bible")
    imgui.same_line()
    analyzing = state.bible_analysis_task_id is not None
    imgui.begin_disabled(analyzing)
    if imgui.button("Analyzing..." if analyzing else "Analyze", ImVec2(92 if analyzing else 78, 26)):
        state.analyze_bible_from_ui()
    imgui.end_disabled()
    _hint_marker("bible_analyze")
    if state.bible_status and not analyzing:
        imgui.text_disabled(state.bible_status)
    imgui.separator()
    width = max(220.0, imgui.get_content_region_avail().x - 8.0)
    if analyzing:
        _bible_analysis_progress_panel(state, width)
        imgui.spacing()
    if state.right_tool == "snapshot":
        _snapshot_panel(state, width)
    elif state.right_tool == "characters":
        _character_panel(state, width)
    elif state.right_tool == "locations":
        _location_panel(state, width)
    else:
        _world_setting_panel(state, width)
    imgui.end_child()


def _right_toolbar(state: AppState, height: float) -> None:
    imgui.same_line()
    imgui.begin_child("RightToolbar", ImVec2(TOOLBAR_WIDTH, height), True)
    for tool, icon_name, tooltip in RIGHT_TOOLBAR_ITEMS:
        _right_tool_button(state, tool, icon_name, tooltip)
        imgui.spacing()
    imgui.end_child()


def _push_workflow_recommended_style(recommended: bool) -> int:
    if not recommended:
        return 0
    imgui.push_style_color(imgui.Col_.button.value, (0.15, 0.36, 0.33, 1.0))
    imgui.push_style_color(imgui.Col_.button_hovered.value, (0.20, 0.45, 0.41, 1.0))
    imgui.push_style_color(imgui.Col_.button_active.value, (0.10, 0.30, 0.28, 1.0))
    imgui.push_style_color(imgui.Col_.text.value, (0.93, 0.99, 0.96, 1.0))
    return 4


def _pop_workflow_recommended_style(count: int) -> None:
    for _ in range(count):
        imgui.pop_style_color()


def _workflow_button(
    label: str,
    button_id: str,
    size: ImVec2,
    recommended: bool,
    tooltip: str,
) -> bool:
    pushed = _push_workflow_recommended_style(recommended)
    clicked = imgui.button(f"{label}##{button_id}", size)
    _pop_workflow_recommended_style(pushed)
    if imgui.is_item_hovered():
        guidance = "\nRecommended next step." if recommended else ""
        imgui.set_tooltip(tooltip + guidance)
    return clicked


def _workflow_bar(state: AppState, width: float) -> None:
    imgui.begin_child("WorkflowBar", ImVec2(width, 42.0), True)
    button_w = 104.0
    recommended_step = state.recommended_workflow_step()
    if _workflow_button(
        "Load Text",
        "workflow_load_text",
        ImVec2(button_w, 28),
        recommended_step == "load_text",
        "Reload input.txt and open the manuscript pane.",
    ):
        state.load_input_text_step()
    imgui.same_line()
    analyzing = state.bible_analysis_task_id is not None
    imgui.begin_disabled(analyzing)
    analyze_clicked = _workflow_button(
        "Analyzing..." if analyzing else "Analyze",
        "workflow_analyze",
        ImVec2(button_w, 28),
        recommended_step == "analyze",
        "Read the manuscript and populate setting, characters, and locations.",
    )
    imgui.end_disabled()
    if analyze_clicked:
        state.analyze_bible_from_ui()
    imgui.same_line()
    if _workflow_button(
        "Segment",
        "workflow_segment",
        ImVec2(button_w, 28),
        recommended_step == "segment",
        "Clear the current chapter's scenes and rebuild stable vignettes.",
    ):
        state.request_resegment_current_chapter()
    imgui.same_line()
    if _workflow_button(
        "Parse",
        "workflow_parse",
        ImVec2(button_w, 28),
        recommended_step == "parse",
        "Write scene blurbs and prompts for the current chapter.",
    ):
        state.request_parse_current_chapter()
    imgui.same_line()
    if _workflow_button(
        "Image Gen",
        "workflow_image_gen",
        ImVec2(button_w, 28),
        recommended_step == "image_gen",
        "Generate missing images from existing scene prompts.",
    ):
        state.generate_current_chapter_images()
    imgui.end_child()


def _text_pane(state: AppState, size: ImVec2) -> None:
    imgui.begin_child("TextPane", size, True)
    imgui.text(state.project.name)
    vignette_label = _vignette_label(state).lower()
    vignette_words = _vignette_word_count(state.current_vignette().source_text)
    word_label = "word" if vignette_words == 1 else "words"
    if state.project.vignettes:
        imgui.text_disabled(
            f"{state.project.chapter_title} - {vignette_label} {state.selected_passage + 1} of "
            f"{state.project.vignette_count} - {vignette_words} {word_label}"
        )
    elif state._chapter_segmentation_is_running():
        imgui.text_disabled(f"{state.project.chapter_title} - choosing new scene boundaries")
    else:
        imgui.text_disabled(f"{state.project.chapter_title} - no scenes")
    if state.project.chapter_count > 1:
        prev_label = "Sc-" if _is_storyboard_mode(state) else "Ch-"
        next_label = "Sc+" if _is_storyboard_mode(state) else "Ch+"
        if imgui.button(f"{prev_label}##text_prev_chapter", ImVec2(42, 28)):
            state.select_previous_chapter()
        imgui.same_line()
        if imgui.button(f"{next_label}##text_next_chapter", ImVec2(42, 28)):
            state.select_next_chapter()
        imgui.same_line()
    if imgui.button("Bible##text_chapter_bible", ImVec2(62, 28)):
        state.open_chapter_snapshot(state.project.chapter_num)
    imgui.same_line()
    if imgui.button("Overview##text_toggle_overview", ImVec2(86, 28)):
        state.show_overview = not state.show_overview
    imgui.same_line()
    if imgui.button("Regen All##text_regen_all", ImVec2(92, 28)):
        state.regenerate_all_previews()
    imgui.same_line()
    if not _is_storyboard_mode(state):
        imgui.set_next_item_width(84)
        changed_target, next_target = imgui.input_int(
            "##target_vignettes_per_chapter",
            state.target_vignettes_per_chapter,
            1,
            5,
        )
        if changed_target:
            state.set_target_vignettes_per_chapter(next_target)
        if imgui.is_item_hovered():
            imgui.set_tooltip(
                "Preferred vignette count for the chapter splitter. Segment aims near this number while preserving "
                "coherent visual scenes."
            )
        imgui.same_line()
        imgui.text_disabled("scenes/ch")
        imgui.same_line()
    if imgui.button("Segment##text_resegment_chapter", ImVec2(82, 28)):
        state.request_resegment_current_chapter()
    if imgui.is_item_hovered():
        imgui.set_tooltip("Clear this chapter's scenes and rebuild stable vignettes with the local text model.")

    imgui.separator()
    nav_h = 36.0
    if not state.project.vignettes:
        body_height = max(220.0, imgui.get_content_region_avail().y - nav_h - 8.0)
        imgui.begin_child("EmptyChapterFlow", ImVec2(size.x - 24, body_height), False)
        if state._chapter_segmentation_is_running():
            imgui.text_disabled("Existing scenes cleared. Segmenting chapter with the local text model...")
        else:
            imgui.text_disabled("No scenes are saved. Click Segment to try again.")
        imgui.end_child()
    elif state.show_overview:
        body_height = max(220.0, imgui.get_content_region_avail().y - nav_h - 8.0)
        _overview_grid(state, ImVec2(size.x - 24, body_height))
    else:
        flow_height = max(220.0, imgui.get_content_region_avail().y - nav_h - 8.0)
        _chapter_flow(state, ImVec2(size.x - 24, flow_height))

    imgui.separator()
    if state.project.vignettes:
        _chapter_navigation_strip(state, max(260.0, size.x - 24.0))
    imgui.end_child()


def _version_nav(state: AppState, width: float) -> None:
    current = state.current_vignette()
    versions = current.versions
    if not versions:
        label = "Draft"
        label_w = imgui.calc_text_size(label).x
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (width - label_w) * 0.5))
        imgui.text_disabled(label)
        return

    draft_active = state.viewing_version is None and current.current_version not in versions
    if draft_active:
        label = f"Draft   {len(versions)} saved"
    else:
        active_version = state.viewing_version or current.current_version or versions[-1]
        if active_version not in versions:
            active_version = versions[-1]
        position = versions.index(active_version) + 1
        label = f"v{active_version}   {position}/{len(versions)}"
        if active_version != current.current_version:
            label += " history"
    spacing = imgui.get_style().item_spacing.x
    controls_w = 22 + spacing + 22 + spacing + imgui.calc_text_size(label).x
    if not state.is_browsing_history():
        controls_w += spacing + INLINE_ICON_BUTTON_SIZE.x
    if state.is_browsing_history():
        controls_w += spacing + 42 + spacing + INLINE_ICON_BUTTON_SIZE.x
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (width - controls_w) * 0.5))

    if imgui.button("<##version_prev", ImVec2(22, 22)):
        state.step_viewing_version(-1)
    imgui.same_line()
    if imgui.button(">##version_next", ImVec2(22, 22)):
        state.step_viewing_version(1)
    if not state.is_browsing_history():
        imgui.same_line()
        if _inline_icon_button(state, "trash", "version_clear_current", f"Clear current {_vignette_label(state).lower()}"):
            state.clear_current_vignette()
    imgui.same_line()
    imgui.text_disabled(label)

    if state.is_browsing_history():
        imgui.same_line()
        if imgui.button("Use##version_make_current", ImVec2(42, 22)):
            state.make_viewing_version_current()
        imgui.same_line()
        if _inline_icon_button(state, "trash", "version_delete", "Delete viewed version"):
            state.delete_viewing_version()


def _generation_progress(state: AppState) -> None:
    if state.bible_analysis_task_id is not None:
        _bible_analysis_progress_panel(
            state,
            max(120.0, imgui.get_content_region_avail().x),
        )
        return
    active, queued = state._queue_counts()
    segmenting = bool(state.segment_task_chapters)
    if active is None and queued == 0 and not segmenting:
        return
    if segmenting:
        label = state.manuscript_status or "Segmenting chapter with LLM"
    else:
        label = "Preparing previews" if active is None else state._progress_text(active)
    if queued:
        label += f" - {queued} queued"

    if segmenting:
        _draw_startup_spinner(7.0)
        imgui.same_line()
        imgui.text_disabled(label)
        return

    imgui.text_disabled(label)
    width = max(120.0, imgui.get_content_region_avail().x)
    origin = imgui.get_cursor_screen_pos()
    draw_list = imgui.get_window_draw_list()
    draw_list.add_rect_filled(
        origin,
        ImVec2(origin.x + width, origin.y + 5.0),
        imgui.IM_COL32(48, 52, 54, 255),
        2.5,
    )
    progress_fraction = state._progress_fraction(active) if active is not None else None
    if progress_fraction is not None:
        draw_list.add_rect_filled(
            origin,
            ImVec2(origin.x + max(4.0, width * progress_fraction), origin.y + 5.0),
            imgui.IM_COL32(124, 198, 174, 255),
            2.5,
        )
    else:
        phase = float(imgui.get_time() % 1.0)
        segment_w = max(48.0, width * 0.24)
        start_x = origin.x + (width - segment_w) * phase
        draw_list.add_rect_filled(
            ImVec2(start_x, origin.y),
            ImVec2(start_x + segment_w, origin.y + 5.0),
            imgui.IM_COL32(124, 198, 174, 255),
            2.5,
        )
    imgui.dummy(ImVec2(width, 10.0))


def _bible_analysis_progress_panel(state: AppState, width: float) -> None:
    progress = state.bible_analysis_progress
    label = progress.label if progress is not None else "Preparing manuscript analysis"
    _draw_startup_spinner(7.0)
    imgui.same_line()
    imgui.text_wrapped(label)
    if progress is not None and progress.detail.strip():
        imgui.text_wrapped(progress.detail.strip())
    fraction = progress.fraction if progress is not None else None
    if fraction is None:
        fraction = 0.0
    overlay = f"{round(fraction * 100):d}%"
    imgui.progress_bar(fraction, ImVec2(max(120.0, width), 18.0), overlay)


def _image_prompt_label(vignette: VignetteView, has_image: bool) -> str:
    if vignette.prompt_manual:
        return "Positive prompt"
    if has_image or vignette.status in {"preview", "rendered"}:
        return "Positive prompt"
    return "Draft positive prompt"


def _scene_blurb_display_text(state: AppState, current: VignetteView) -> str:
    from pipeline.preview_pipeline import is_output_template_placeholder

    blurb = PENDING_SCENE_BLURB if is_output_template_placeholder(state.blurb) else state.blurb
    if blurb != PENDING_SCENE_BLURB:
        return blurb
    progress = state.generation_progress_by_key.get(state._generation_key(state.selected_passage))
    if progress is None:
        return blurb
    if progress.phase in {"llm_blurb", "llm_render"}:
        return "Writing scene blurb..."
    if progress.phase in {"prompt_context", "llm_load", "llm_batch", "llm_plan", "llm_plan_done"}:
        return "Preparing scene blurb..."
    if progress.phase == "llm_blurb_done" and progress.detail.strip():
        return progress.detail.strip()
    return blurb


def _error_content(state: AppState, width: float) -> None:
    if not state.generation_error:
        return
    from pipeline.error_context import build_error_context
    from pipeline.error_explainer import explain_error

    context = build_error_context(state.generation_error, state.project.bible, state.current_vignette())
    explanation = explain_error(None, context)
    imgui.text_colored((0.85, 0.24, 0.18, 1.0), "Generation needs attention")
    imgui.text_wrapped(explanation.message)
    imgui.push_style_color(imgui.Col_.text.value, (0.72, 0.72, 0.72, 1.0))
    imgui.text_wrapped(explanation.suggested_action)
    imgui.pop_style_color()
    label = "Hide details" if state.show_error_technical else "Show details"
    if imgui.button(f"{label}##error_details", ImVec2(112, 24)):
        state.show_error_technical = not state.show_error_technical
    if state.show_error_technical:
        imgui.spacing()
        imgui.push_style_color(imgui.Col_.text.value, (0.72, 0.72, 0.72, 1.0))
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + max(1.0, width - 20.0))
        imgui.text_unformatted(state.generation_error[:600])
        imgui.pop_text_wrap_pos()
        imgui.pop_style_color()


def _state_zone(label: str, value: str, muted: bool = False) -> None:
    imgui.text_disabled(label)
    imgui.same_line(0.0, 4.0)
    if muted:
        imgui.text_disabled(value)
    else:
        imgui.text(value)


def _status_separator() -> None:
    imgui.same_line()
    imgui.text_disabled("|")
    imgui.same_line()


def _status_value(value: str, max_chars: int = 72) -> str:
    compact = " ".join(value.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _current_state_pane(state: AppState, current: VignetteView, width: float, height: float) -> None:
    imgui.begin_child("CurrentStatePane", ImVec2(width, height), True)
    has_scenes = bool(state.project.vignettes)
    vignette_state = (
        current.status
        if has_scenes
        else ("segmenting" if state._chapter_segmentation_is_running() else "empty")
    )
    if current.locked:
        vignette_state += " locked"
    elif current.dirty:
        vignette_state += " stale"
    if state.is_browsing_history():
        vignette_state = "history"

    queue_text = state._queue_status_text()
    if not has_scenes:
        image_text = "cleared"
    elif not state._best_image_path(current):
        image_text = "not generated"
    elif current.current_version in current.versions:
        image_text = "saved"
    else:
        image_text = "draft"
    if current.locked:
        image_text += ", locked"
    backend_text = state.backend_label
    if state.use_llm:
        backend_text += " + LLM"
    last_text = state.status or "idle"
    alert_text = "needs attention" if state.generation_error else "ready"

    _state_zone("Project", state.project.name)
    _status_separator()
    _state_zone(_chapter_label(state), f"{state.project.chapter_index + 1}/{state.project.chapter_count}")
    _status_separator()
    vignette_position = f"{state.selected_passage + 1}/{state.project.vignette_count}" if has_scenes else "0/0"
    _state_zone(_vignette_label(state), vignette_position)
    _status_separator()
    _state_zone("Status", vignette_state)
    _status_separator()
    _state_zone("Image", image_text)
    _status_separator()
    _state_zone("Queue", queue_text, muted=queue_text == "ready")
    _status_separator()
    _state_zone("Last", _status_value(last_text), muted=last_text in {"idle", "ready"})
    _status_separator()
    _state_zone("Backend", backend_text, muted=True)

    alert_width = imgui.calc_text_size(alert_text).x + 20.0
    right_x = max(imgui.get_cursor_pos_x() + 12.0, width - alert_width)
    imgui.same_line(right_x)
    if state.generation_error:
        imgui.text_colored((0.85, 0.24, 0.18, 1.0), alert_text)
        if imgui.is_item_hovered():
            imgui.set_tooltip(state.generation_error[:500])
    else:
        imgui.text_disabled(alert_text)
    imgui.end_child()


def _sanity_modal(state: AppState) -> None:
    if state.show_sanity_modal:
        imgui.open_popup("Pre-generation Check")
    if imgui.begin_popup_modal("Pre-generation Check", None, imgui.WindowFlags_.always_auto_resize.value)[0]:
        imgui.text("Checking before generating")
        imgui.separator()
        for flag in state.sanity_flags:
            message = str(getattr(flag, "message", "Generation may need review."))
            question = str(getattr(flag, "question", "Continue?"))
            imgui.text_wrapped(message)
            imgui.text_disabled(question)
            imgui.spacing()
        if imgui.button("Continue", ImVec2(110, 32)):
            state.continue_after_sanity()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Review", ImVec2(96, 32)):
            state.cancel_sanity_review()
            imgui.close_current_popup()
        imgui.end_popup()


def _resegment_confirmation_modal(state: AppState) -> None:
    if state.show_resegment_confirmation:
        imgui.open_popup("Clear and Resegment Chapter")
    if imgui.begin_popup_modal(
        "Clear and Resegment Chapter",
        None,
        imgui.WindowFlags_.always_auto_resize.value,
    )[0]:
        imgui.text("This chapter already contains scene work.")
        imgui.separator()
        imgui.text_wrapped(
            "Segment will permanently clear the existing scenes and their prompts, generated images, and saved "
            "versions before choosing new boundaries."
        )
        for reason in state.resegment_confirmation_reasons:
            imgui.bullet_text(reason)
        imgui.spacing()
        if imgui.button("Clear & Segment", ImVec2(132, 32)):
            state.confirm_resegment_current_chapter()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Cancel", ImVec2(96, 32)):
            state.cancel_resegment_confirmation()
            imgui.close_current_popup()
        imgui.end_popup()


def _reparse_confirmation_modal(state: AppState) -> None:
    if state.show_reparse_confirmation:
        imgui.open_popup("Reparse Chapter")
    if imgui.begin_popup_modal("Reparse Chapter", None, imgui.WindowFlags_.always_auto_resize.value)[0]:
        imgui.text("This chapter is already fully parsed.")
        imgui.separator()
        imgui.text_wrapped(
            "Parse again from the source and Bible, replacing its LLM-authored scene blurbs, prompts, and motion "
            "directions? Existing generated text will not be reused as input. By default, manual prompts and prompts "
            "in locked scenes are preserved."
        )
        _, state.reparse_clear_protected_prompts = imgui.checkbox(
            "Also replace manual prompts and prompts in locked scenes",
            state.reparse_clear_protected_prompts,
        )
        if state.reparse_clear_protected_prompts:
            imgui.text_disabled("Locked scenes remain locked; only their generated text is replaced.")
        imgui.spacing()
        if imgui.button("Reparse", ImVec2(110, 32)):
            state.confirm_reparse_current_chapter()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Cancel", ImVec2(96, 32)):
            state.cancel_reparse_confirmation()
            imgui.close_current_popup()
        imgui.end_popup()


def _cover_page_modal(state: AppState) -> None:
    if state.show_cover_page:
        imgui.open_popup("Project Cover")
    if imgui.begin_popup_modal("Project Cover", None, imgui.WindowFlags_.always_auto_resize.value)[0]:
        from ui.cover_page import cover_page_summary

        summary = cover_page_summary(state.project)
        imgui.text(summary.title)
        imgui.text_disabled(summary.chapter_title)
        imgui.separator()
        imgui.text(f"Words: {summary.word_count}")
        imgui.text(f"{_vignette_label_plural(state).title()}: {summary.passage_count}")
        imgui.text(f"Characters: {summary.character_count}")
        imgui.text(f"Locations: {summary.location_count}")
        imgui.spacing()
        world_card = state.project.bible.world_setting.prose_card
        if world_card:
            imgui.text_wrapped(world_card)
        else:
            imgui.text_disabled("No world setting has been generated yet.")
        imgui.spacing()
        if imgui.button("Analyze Bible", ImVec2(128, 32)):
            state.analyze_from_cover_page()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Start", ImVec2(84, 32)):
            state.close_cover_page()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Edit Text", ImVec2(96, 32)):
            state.edit_from_cover_page()
            imgui.close_current_popup()
        imgui.end_popup()


def _image_pane(state: AppState, size: ImVec2) -> None:
    current = state.current_vignette()
    browsing_history = state.is_browsing_history()
    imgui.begin_child("ImagePane", size, True)

    inner_w = max(260.0, size.x - 24.0)
    main_h = max(260.0, imgui.get_content_region_avail().y - 4.0)

    _centered_text("Generated Image", inner_w)
    _version_nav(state, inner_w)
    _generation_progress(state)

    if not state.project.vignettes:
        imgui.spacing()
        empty_label = (
            "Waiting for new scene boundaries..."
            if state._chapter_segmentation_is_running()
            else "No scenes are available."
        )
        _centered_text(empty_label, inner_w)
        imgui.end_child()
        return

    blurb_h = 84.0 if main_h >= 560.0 else 70.0
    action_h = 42.0 if not browsing_history else 24.0
    positive_prompt_editor_min_h = 140.0
    reserved_below_image = blurb_h + action_h + 58.0
    remaining_for_image = imgui.get_content_region_avail().y - reserved_below_image
    preview_h = max(190.0, min(inner_w, remaining_for_image))
    _refresh_generated_texture(state, current, browsing_history)
    _refresh_animation_texture(state, current, browsing_history)
    pending_label = _pending_image_overlay_label(state, current, browsing_history)

    display_image = state.animation_texture if state.animation_texture is not None else state.texture
    _draw_centered_generated_image(state, display_image, inner_w, preview_h, pending_label)

    imgui.spacing()
    imgui.text("Scene blurb")
    _hint_marker("scene_blurb")
    imgui.same_line()
    if browsing_history:
        imgui.text_disabled("read-only")
    elif state.blurb_editing:
        if imgui.button("Done"):
            state.accept_blurb_edit()
        imgui.same_line()
        if imgui.button("Cancel"):
            state.cancel_blurb_edit()
    else:
        if imgui.button("Edit"):
            state.begin_blurb_edit()
        imgui.same_line()
        if _inline_icon_button(
            state,
            "settings",
            "scene_blurb_options",
            "Scene details",
            selected=state.show_generation_options,
        ):
            state.show_generation_options = not state.show_generation_options
        if state.blurb_pending:
            imgui.same_line()
            imgui.text_disabled("edited")
    if browsing_history:
        history_blurb = state.viewing_version_blurb or current.blurb
        _wrapped_panel(
            "##blurb_history",
            history_blurb,
            ImVec2(inner_w, blurb_h),
            muted=True,
            auto_height=True,
        )
    elif state.blurb_editing:
        changed_blurb, state.blurb_draft = imgui.input_text_multiline(
            "##blurb_edit",
            state.blurb_draft,
            ImVec2(inner_w, _multiline_editor_height(state.blurb_draft, blurb_h)),
        )
        if changed_blurb:
            state.status = "editing"
    else:
        _wrapped_panel(
            "##blurb_display",
            _scene_blurb_display_text(state, current),
            ImVec2(inner_w, blurb_h),
            muted=False,
            auto_height=True,
        )

    if browsing_history:
        imgui.text_disabled("Make current before editing or regenerating.")
    else:
        spacing = imgui.get_style().item_spacing.x
        button_w = max(76.0, (inner_w - spacing * 2.0) / 3.0)
        controls_w = button_w * 3.0 + spacing * 2.0
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (inner_w - controls_w) * 0.5))
        if imgui.button("Regen##image_pane_regen", ImVec2(button_w, 34)):
            state.regenerate_current()
        if imgui.is_item_hovered():
            imgui.set_tooltip(
                "Changed prompt: re-encode it with the same seed. Unchanged prompt: reuse it and reroll the seed."
            )
        imgui.same_line()
        animate_label = "Animating..." if state.animation_task_id is not None else "Animate"
        imgui.begin_disabled(state._best_image_path(current) is None)
        if imgui.button(f"{animate_label}##image_pane_animate", ImVec2(button_w, 34)):
            state.toggle_animation_options()
        imgui.end_disabled()
        if imgui.is_item_hovered():
            imgui.set_tooltip(
                "Create a subtle 12 FPS mood loop from cumulative phase-guided FLUX.2 keyframes, then apply "
                "CPU optical-flow interpolation."
            )
        imgui.same_line()
        if imgui.button("Save##image_pane_save_version", ImVec2(button_w, 34)):
            state.save_current_preview_version()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Keep this image as a numbered version.")

    if state.show_animation_options and not browsing_history:
        imgui.spacing()
        _begin_auto_height_child("AnimationOptions", inner_w)
        if imgui.button("Collapse##animation_options_close", ImVec2(78.0, 24.0)):
            state.close_animation_options()
        imgui.same_line()
        imgui.text("Animate this scene")
        imgui.same_line()
        imgui.text_disabled(f"{ANIMATION_FPS} FPS, 5 seconds maximum")
        imgui.text_disabled("About 2-3 mood keyframes/second, then CPU optical flow")
        imgui.separator()
        imgui.text("Animation prompt")
        changed_animation_prompt, animation_motion_prompt = imgui.input_text_multiline(
            "##animation_motion_prompt",
            state.animation_motion_prompt,
            ImVec2(
                inner_w - 16.0,
                _multiline_editor_height(state.animation_motion_prompt, 58.0),
            ),
        )
        if changed_animation_prompt:
            state.animation_motion_prompt = animation_motion_prompt
            current.animation_prompt = animation_motion_prompt
        imgui.text("Duration")
        imgui.same_line()
        imgui.set_next_item_width(72.0)
        changed_duration, duration = imgui.input_int(
            "##animation_duration_seconds",
            state.animation_duration_seconds,
        )
        if changed_duration:
            state.animation_duration_seconds = clamp_animation_duration(duration)
        imgui.same_line()
        imgui.text_disabled("seconds")
        imgui.begin_disabled(state.animation_task_id is not None)
        if imgui.button("Generate animation##animation_generate", ImVec2(148.0, 28.0)):
            state.generate_current_animation()
        imgui.same_line()
        if imgui.button("Clear##animation_clear", ImVec2(66.0, 28.0)):
            state.clear_current_animation()
        imgui.end_disabled()
        if state.animation_progress is not None and state.animation_progress.fraction is not None:
            imgui.same_line()
            imgui.text_disabled(f"{round(state.animation_progress.fraction * 100):d}%")
        if state.animation_error:
            imgui.text_colored((0.88, 0.30, 0.24, 1.0), state.animation_error)
        elif state.animation_status:
            imgui.text_disabled(state.animation_status)
            if state.animation_last_motion_plan and imgui.is_item_hovered():
                guide = "\n\n".join(
                    f"{index}. {phase}" for index, phase in enumerate(state.animation_last_motion_plan, start=1)
                )
                imgui.set_tooltip(f"Last keyframe guide:\n\n{guide}")
        elif current.animation_path is not None:
            imgui.text_disabled(f"Loop saved at {current.animation_path.name}")
        imgui.end_child()

    if state.show_generation_options:
        imgui.spacing()
        _begin_auto_height_child("GenerationOptions", inner_w)
        imgui.text("Scene details")
        imgui.separator()
        imgui.text("Seed")
        imgui.same_line()
        imgui.set_next_item_width(120)
        changed_seed, state.seed = imgui.input_int("##seed", state.seed)
        if changed_seed and state.seed < 1:
            state.seed = 1

        _, state.use_llm = imgui.checkbox("LLM prompt pass", state.use_llm)
        _hint_marker("llm_prompt_pass")
        imgui.same_line()
        changed_lock, locked = imgui.checkbox("Lock", current.locked)
        _hint_marker("lock_vignette")
        if changed_lock:
            state.set_current_locked(locked)

        _draw_scene_portrait_references(state, current, inner_w - 16.0)

        imgui.text_disabled(_image_prompt_label(current, state._best_image_path(current) is not None))
        imgui.same_line()
        if browsing_history:
            imgui.text_disabled("read-only")
        elif state.prompt_editing:
            if imgui.button("Done##prompt_edit_done"):
                state.accept_prompt_edit()
            imgui.same_line()
            if imgui.button("Cancel##prompt_edit_cancel"):
                state.cancel_prompt_edit()
        else:
            if imgui.button("Edit##prompt_edit_begin"):
                state.begin_prompt_edit()
            if state.prompt_pending:
                imgui.same_line()
                imgui.text_disabled("edited")

        if current.prompt_token_count is not None:
            token_count = current.prompt_token_count
            token_limit = current.prompt_token_limit
            if token_count >= token_limit:
                warning = (
                    f"Warning: FLUX used the first {token_limit} of {token_count} tokens."
                    if current.prompt_truncated
                    else f"Warning: FLUX prompt is exactly {token_count}/{token_limit} tokens."
                )
                imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + inner_w - 24.0)
                imgui.text_colored((0.88, 0.30, 0.24, 1.0), warning)
                imgui.pop_text_wrap_pos()
            else:
                imgui.text_disabled(f"Last FLUX input: {token_count}/{token_limit} tokens")

        display_prompt = state.viewing_version_prompt if browsing_history and state.viewing_version_prompt else state.prompt
        if browsing_history:
            _wrapped_panel(
                "##prompt_display",
                display_prompt,
                ImVec2(inner_w - 16, positive_prompt_editor_min_h),
                muted=True,
                auto_height=True,
            )
        elif state.prompt_editing:
            changed_prompt, state.prompt_draft = imgui.input_text_multiline(
                "##prompt_edit",
                state.prompt_draft,
                ImVec2(
                    inner_w - 16,
                    _multiline_editor_height(state.prompt_draft, positive_prompt_editor_min_h),
                ),
            )
            if changed_prompt:
                state.status = "editing prompt"
        else:
            _wrapped_panel(
                "##prompt_display",
                display_prompt,
                ImVec2(inner_w - 16, positive_prompt_editor_min_h),
                muted=False,
                auto_height=True,
            )
        imgui.end_child()

    imgui.end_child()


@dataclass
class NapkinArtRuntime:
    state: AppState | None = None
    launcher: LauncherState = field(default_factory=LauncherState)
    startup_model_status: str = ""
    startup_model_error: str = ""
    startup_model_progress: ImageProgress | None = None
    startup_progress_updated_at: float = 0.0
    startup_display_fraction: float = 0.0
    startup_project_folder: Path | None = None
    startup_models_started: bool = False
    startup_models_complete: bool = False
    startup_project_handled: bool = False
    startup_model_thread: threading.Thread | None = field(default=None, repr=False)
    startup_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _set_startup_model_progress(self, progress: ImageProgress) -> None:
        with self.startup_lock:
            self.startup_model_progress = progress
            self.startup_progress_updated_at = time.monotonic()

    @staticmethod
    def _startup_stage_key(progress: ImageProgress | None) -> str:
        if progress is None:
            return "preparing"
        if progress.detail in STARTUP_STAGE_WINDOWS:
            return progress.detail
        label = progress.label.casefold()
        if "connecting shared text" in label:
            return "connecting_text"
        if "loading combined qwen" in label:
            return "combined_start"
        if "ready" in label:
            return "ready"
        return "preparing"

    def model_startup_fraction(self, now: float | None = None) -> float:
        """Estimate monotonic startup progress from weighted model-load stages."""
        with self.startup_lock:
            progress = self.startup_model_progress
            updated_at = self.startup_progress_updated_at
            complete = self.startup_models_complete
        if complete:
            candidate = 1.0
        else:
            lower, upper, estimated_seconds = STARTUP_STAGE_WINDOWS[self._startup_stage_key(progress)]
            elapsed = max(0.0, (time.monotonic() if now is None else now) - updated_at)
            within_stage = min(0.90, (elapsed / max(0.1, estimated_seconds)) * 0.80)
            candidate = max(0.0, min(0.995, lower + (upper - lower) * within_stage))
        with self.startup_lock:
            self.startup_display_fraction = max(self.startup_display_fraction, candidate)
            if not self.startup_models_complete:
                self.startup_display_fraction = min(self.startup_display_fraction, 0.995)
            return self.startup_display_fraction

    def preload_configured_models(self, progress_callback=None) -> bool:
        """Load the paired Qwen/FLUX pipeline before project work begins."""
        try:
            from pipeline.model_lifecycle import start_configured_models

            if progress_callback is None:
                loaded = start_configured_models()
            else:
                loaded = start_configured_models(progress_callback=progress_callback)
        except Exception as exc:
            self.startup_model_status = ""
            self.startup_model_error = f"Could not preload the shared Qwen/FLUX pipeline: {exc}"
            self.launcher.error = self.startup_model_error
            return False
        if loaded:
            self.startup_model_status = "Shared Qwen and FLUX pipeline loaded and resident."
            self.startup_model_error = ""
            self.launcher.status = self.startup_model_status
            self.launcher.error = ""
        return loaded

    def start_model_preload(self) -> None:
        """Start model residency after the native window has rendered its first frame."""
        with self.startup_lock:
            if self.startup_models_started:
                return
            self.startup_models_started = True
            self.startup_model_progress = ImageProgress(
                "startup",
                "Preparing combined model",
                detail="The window will remain responsive while model weights are loaded.",
            )
            self.startup_progress_updated_at = time.monotonic()
            self.startup_display_fraction = 0.0

        def run_preload() -> None:
            try:
                self.preload_configured_models(progress_callback=self._set_startup_model_progress)
            finally:
                with self.startup_lock:
                    self.startup_models_complete = True

        thread = threading.Thread(target=run_preload, name="napkin-model-startup", daemon=True)
        with self.startup_lock:
            self.startup_model_thread = thread
        thread.start()

    def model_startup_snapshot(self) -> tuple[bool, bool, ImageProgress | None]:
        with self.startup_lock:
            return self.startup_models_started, self.startup_models_complete, self.startup_model_progress

    def finish_model_startup(self) -> None:
        """Open a command-line project on the UI thread once startup loading finishes."""
        with self.startup_lock:
            if not self.startup_models_complete or self.startup_project_handled:
                return
            self.startup_project_handled = True
            project_folder = self.startup_project_folder
        if project_folder is not None:
            self.choose_folder(project_folder)

    def shutdown(self) -> None:
        with self.startup_lock:
            startup_thread = self.startup_model_thread
        if startup_thread is not None and startup_thread.is_alive():
            startup_thread.join()
        if self.state is not None:
            self.state.close_project(wait_for_inference=True)
            self.state = None
        from pipeline.model_lifecycle import shutdown_models

        shutdown_models()

    def open_project(self, project_folder: Path) -> None:
        project_folder = Path(project_folder)
        if self.state is not None:
            self.state.close_project(wait_for_inference=True)
            self.state = None
        project_view = load_project_view(project_folder, defer_missing_segmentation=True)
        self.state = AppState(project=project_view)
        if self.startup_model_error:
            self.state.model_error = self.startup_model_error
            self.state.set_generation_error(self.startup_model_error)
            self.state.status = "shared model preload failed"
        elif self.startup_model_status:
            self.state.model_status = self.startup_model_status
        add_recent_project(project_folder)
        self.launcher.refresh()
        self.launcher.pending_folder = None
        self.launcher.creating_project = False
        self.launcher.status = f"Opened {self.state.project.name}"
        self.launcher.error = ""

    def choose_folder(self, folder: Path) -> None:
        folder = Path(folder)
        self.launcher.error = ""
        if is_napkin_art_project(folder):
            self.open_project(folder)
            return
        self.launcher.creating_project = False
        self.launcher.pending_folder = folder
        self.launcher.status = ""

    def init_project(self, folder: Path, mode: str, visual_style: str = "") -> None:
        init_project_folder(
            folder,
            mode=mode,
            starter_text=starter_project_text(mode),
            visual_style=visual_style,
        )
        self.open_project(folder)

    def open_sample_project(self) -> None:
        self.open_project(copy_sample_project(DEFAULT_PROJECT))

    def open_storyboard_sample_project(self) -> None:
        self.open_project(
            copy_sample_project(DEFAULT_STORYBOARD_PROJECT, destination_name="Storyboard Sample Project")
        )


def build_project_gui(state: AppState) -> None:
    io = imgui.get_io()
    viewport = io.display_size
    imgui.set_next_window_pos(ImVec2(0, 0))
    imgui.set_next_window_size(viewport)
    flags = (
        imgui.WindowFlags_.no_decoration.value
        | imgui.WindowFlags_.no_move.value
        | imgui.WindowFlags_.no_resize.value
        | imgui.WindowFlags_.no_saved_settings.value
    )
    imgui.begin("NapkinArtMain", True, flags)
    _handle_shortcuts(state)
    state.drain_generation_results()

    content = imgui.get_content_region_avail()
    bottom_h = 34.0
    _workflow_bar(state, content.x)
    remaining_after_workflow = imgui.get_content_region_avail()
    top_h = max(360.0, remaining_after_workflow.y - bottom_h - 8.0)

    imgui.begin_child("AppTopRegion", ImVec2(remaining_after_workflow.x, top_h), False)
    top_content = imgui.get_content_region_avail()
    _icon_bar(state, top_content.y)
    _side_panel(state, top_content.y)
    imgui.same_line()

    remaining = imgui.get_content_region_avail()
    spacing = imgui.get_style().item_spacing.x
    bible_panel_w = 340.0 if state.right_tool is not None else 0.0
    toolbar_w = TOOLBAR_WIDTH
    right_spacing_count = 2.0 if state.right_tool is not None else 1.0
    main_w = max(0.0, remaining.x - bible_panel_w - toolbar_w - spacing * right_spacing_count)
    show_image_pane = state.right_tool is None or main_w >= 650.0
    if state.right_tool is not None and show_image_pane:
        right_min = 292.0
        preferred_left = max(500.0, main_w * 0.64)
        left_w = min(preferred_left, max(420.0, main_w - right_min - spacing))
        right_w = max(260.0, main_w - left_w - spacing)
    elif state.right_tool is not None:
        left_w = max(320.0, main_w)
        right_w = 0.0
    else:
        main_w = max(620.0, main_w)
        left_w = min(max(420.0, main_w * 0.54), max(300.0, main_w - 360.0))
        right_w = max(340.0, main_w - left_w - spacing)
    _text_pane(state, ImVec2(left_w, remaining.y))
    if show_image_pane:
        imgui.same_line()
        _image_pane(state, ImVec2(right_w, remaining.y))
    _right_bible_panel(state, remaining.y)
    _right_toolbar(state, remaining.y)
    imgui.end_child()

    _current_state_pane(state, state.current_vignette(), content.x, bottom_h)
    _resegment_confirmation_modal(state)
    _reparse_confirmation_modal(state)
    _sanity_modal(state)
    _cover_page_modal(state)

    imgui.end()


def _handle_launcher_event(runtime: NapkinArtRuntime, event: LauncherEvent | None) -> None:
    if event is None:
        return
    try:
        if event.action == "refresh":
            runtime.launcher.refresh()
        elif event.action == "choose" and event.path is not None:
            runtime.choose_folder(event.path)
        elif event.action == "open" and event.path is not None:
            runtime.open_project(event.path)
        elif event.action == "init" and event.path is not None:
            runtime.init_project(event.path, event.mode or "illustrate", event.style)
        elif event.action == "new" and event.path is not None:
            runtime.init_project(event.path, event.mode or "illustrate", event.style)
        elif event.action == "sample":
            runtime.open_sample_project()
        elif event.action == "storyboard_sample":
            runtime.open_storyboard_sample_project()
    except Exception as exc:
        runtime.launcher.error = str(exc)
        runtime.launcher.status = ""


def build_gui(runtime: NapkinArtRuntime) -> None:
    ensure_native_app_icon(APP_NAME)
    if runtime.state is not None:
        imgui.get_io().font_global_scale = runtime.state.ui_text_scale
    runtime.start_model_preload()
    started, complete, _ = runtime.model_startup_snapshot()
    if started and not complete:
        build_model_startup_gui(runtime)
        return
    runtime.finish_model_startup()
    if runtime.state is not None:
        build_project_gui(runtime.state)
        return

    io = imgui.get_io()
    viewport = io.display_size
    imgui.set_next_window_pos(ImVec2(0, 0))
    imgui.set_next_window_size(viewport)
    flags = (
        imgui.WindowFlags_.no_decoration.value
        | imgui.WindowFlags_.no_move.value
        | imgui.WindowFlags_.no_resize.value
        | imgui.WindowFlags_.no_saved_settings.value
    )
    imgui.begin("NapkinArtLauncher", True, flags)
    content = imgui.get_content_region_avail()
    event = draw_project_launcher(runtime.launcher, content.x, content.y)
    _handle_launcher_event(runtime, event)
    imgui.end()


def build_model_startup_gui(runtime: NapkinArtRuntime) -> None:
    """Render a responsive, interaction-blocking screen during the one-time model load."""
    io = imgui.get_io()
    viewport = io.display_size
    imgui.set_next_window_pos(ImVec2(0, 0))
    imgui.set_next_window_size(viewport)
    flags = (
        imgui.WindowFlags_.no_decoration.value
        | imgui.WindowFlags_.no_move.value
        | imgui.WindowFlags_.no_resize.value
        | imgui.WindowFlags_.no_saved_settings.value
    )
    imgui.begin("NapkinArtModelStartup", True, flags)
    _, _, progress = runtime.model_startup_snapshot()
    label = progress.label if progress is not None else "Preparing combined model"
    detail = progress.detail if progress is not None else ""

    available = imgui.get_content_region_avail()
    card_width = min(620.0, max(320.0, available.x - 80.0))
    imgui.dummy(ImVec2(1.0, max(80.0, available.y * 0.32)))
    title = "Loading Napkin Art models"
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (available.x - imgui.calc_text_size(title).x) * 0.5))
    imgui.text(title)
    imgui.spacing()
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (available.x - imgui.calc_text_size(label).x) * 0.5))
    imgui.text_disabled(label)
    imgui.spacing()
    spinner_radius = 13.0
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (available.x - spinner_radius * 2.0) * 0.5))
    _draw_startup_spinner(spinner_radius)
    imgui.spacing()
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (available.x - card_width) * 0.5))
    fraction = runtime.model_startup_fraction()
    imgui.progress_bar(fraction, ImVec2(card_width, 18.0), f"{int(fraction * 100):d}%")
    if detail:
        imgui.spacing()
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (available.x - card_width) * 0.5))
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + card_width)
        imgui.text_disabled(detail)
        imgui.pop_text_wrap_pos()
    imgui.end()


def _draw_startup_spinner(radius: float) -> None:
    """Draw a rotating arc so activity remains obvious during long weighted stages."""
    origin = imgui.get_cursor_screen_pos()
    center = ImVec2(origin.x + radius, origin.y + radius)
    angle = time.monotonic() * 5.0
    draw_list = imgui.get_window_draw_list()
    draw_list.path_arc_to(center, radius - 2.0, angle, angle + math.pi * 1.55, 28)
    draw_list.path_stroke(imgui.get_color_u32(ImVec4(0.45, 0.76, 0.65, 1.0)), thickness=3.0)
    imgui.dummy(ImVec2(radius * 2.0, radius * 2.0))


def run(project_folder: Path | None = None) -> None:
    runtime = NapkinArtRuntime(startup_project_folder=Path(project_folder) if project_folder is not None else None)
    try:
        runner_params = hello_imgui.RunnerParams()
        runner_params.callbacks.show_gui = lambda: build_gui(runtime)
        runner_params.callbacks.load_additional_fonts = load_napkin_art_fonts
        runner_params.callbacks.post_init = lambda: ensure_native_app_icon(APP_NAME)
        runner_params.app_window_params.window_title = APP_NAME
        runner_params.app_window_params.window_geometry.size = [1280, 760]
        runner_params.app_window_params.restore_previous_geometry = False
        runner_params.fps_idling.fps_idle = 12
        runner_params.imgui_window_params.show_status_bar = False
        runner_params.imgui_window_params.show_status_fps = False
        hello_imgui.run(runner_params)
    finally:
        runtime.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the Napkin Art ImGui prototype.")
    parser.add_argument("--project", type=Path, default=None)
    args = parser.parse_args()
    run(args.project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

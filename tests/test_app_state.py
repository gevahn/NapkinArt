from __future__ import annotations

import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from imgui_bundle import imgui

from bible.bible import Bible, Character, Location, WorldSetting, load_bible
from bible.lora_registry import LoraEntry, compute_sha256, load_registry, save_registry
from bible.project import ImageGenSettings, get_chapter_path, init_project_folder, load_project, save_project
from bible.vignette import Vignette, VignetteStatus, list_versions, load_version, load_vignettes, save_vignettes
from models.config import (
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
    load_global_config,
)
from ui.app_state import (
    DEFAULT_PROJECT,
    NapkinArtProjectView,
    PENDING_SCENE_BLURB,
    VignetteView,
    detect_chapter_entries,
    load_project_view,
    passage_prompt,
    preview_spec,
    save_vignette_blurb,
    save_project_illustration_directions,
    save_vignette_lock,
    save_vignette_negative_prompt,
    save_vignette_prompt,
    split_passages,
)
from pipeline.preview_pipeline import (
    PreviewText,
    fallback_scene_blurb,
    is_usable_image_prompt,
    is_usable_scene_blurb,
    normalize_image_prompt,
    normalize_scene_blurb,
)
from pipeline.image_backend import ImageProgress
from pipeline.bible_synthesis import BibleSynthesisResult
from pipeline.vignette_segmentation import VignetteSegmentationResult
from pipeline.versions import save_version
from pipeline.worker import WorkerResult, WorkerTask
from ui.app import (
    AppState,
    ChapterTextPrepJob,
    ChapterTextPrepResult,
    PreviewGenerationJob,
    PreviewGenerationResult,
    NapkinArtRuntime,
    PipelineHealthTestResult,
    TextPrepFollowup,
    _begin_auto_height_child,
    _image_prompt_label,
    _pending_image_overlay_label,
    _scene_blurb_display_text,
    _refresh_generated_texture,
    _vignette_word_count,
)
from ui.texture import Texture


ROOT = Path(__file__).resolve().parents[1]
TEST_PROJECT = ROOT / "tests" / "fixtures" / "test_project"
STORYBOARD_PROJECT = ROOT / "samples" / "night_of_living_dead_storyboard"


class AppStateTests(unittest.TestCase):
    def test_workflow_recommendation_advances_through_project_steps(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            vignette = VignetteView(
                1,
                "One visible scene.",
                PENDING_SCENE_BLURB,
                passage_prompt("One visible scene."),
                "pending",
                False,
                False,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Workflow Guidance",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=[vignette.source_text],
                vignettes=[vignette],
                vignette_count=1,
                bible=Bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            self.assertEqual(state.recommended_workflow_step(), "load_text")

            state.project.input_text = vignette.source_text
            self.assertEqual(state.recommended_workflow_step(), "analyze")

            state.project.bible.world_setting.art_style = "watercolor book illustration"
            state.project.bible.world_setting.palette = "muted ochre and blue"
            self.assertEqual(state.recommended_workflow_step(), "analyze")

            state.project.bible = self._minimal_bible()
            self.assertEqual(state.recommended_workflow_step(), "segment")

            save_vignettes(
                [Vignette(id="ch01_v001", chapter=1, index=1, source_text=vignette.source_text)],
                get_chapter_path(folder, 1),
            )
            self.assertEqual(state.recommended_workflow_step(), "parse")

            vignette.blurb = "A lone figure crosses a plainly visible room."
            vignette.image_prompt = "A lone figure crosses a stone room in a full composition."
            vignette.animation_prompt = "Hold the camera steady while the figure takes one measured step."
            vignette.prompt_manual = True
            self.assertEqual(state.recommended_workflow_step(), "image_gen")

            preview = folder / "preview.png"
            Image.new("RGB", (16, 16), (40, 50, 60)).save(preview)
            vignette.preview_path = preview
            self.assertIsNone(state.recommended_workflow_step())

            state.bible_analysis_task_id = "reanalyze"
            self.assertEqual(state.recommended_workflow_step(), "analyze")
            state.bible_analysis_task_id = None

            state.segment_task_chapters["segment-task"] = 1
            self.assertEqual(state.recommended_workflow_step(), "segment")
            state.segment_task_chapters.clear()

            state.text_prep_queued.add((1, 0))
            self.assertEqual(state.recommended_workflow_step(), "parse")
            state.text_prep_queued.clear()

            state.generation_queued.add((1, 0))
            self.assertEqual(state.recommended_workflow_step(), "image_gen")

    def test_ui_text_scale_is_clamped_and_persisted_globally(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                project = NapkinArtProjectView(
                    folder=Path(temp_dir),
                    name="Appearance Settings",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="One.",
                    passages=["One."],
                    vignettes=[VignetteView(1, "One.", "One.", "one prompt", "preview", False, False)],
                    vignette_count=1,
                )
                state = AppState(project=project, auto_queue_missing=False)

                self.assertTrue(state.set_ui_text_scale(1.25))
                self.assertEqual(state.ui_text_scale, 1.25)
                self.assertEqual(load_global_config().ui.text_scale, 1.25)

                self.assertTrue(state.set_ui_text_scale(4.0))
                self.assertEqual(state.ui_text_scale, 1.4)
                self.assertEqual(load_global_config().ui.text_scale, 1.4)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_runtime_model_preload_runs_after_window_on_background_thread(self) -> None:
        runtime = NapkinArtRuntime()
        entered = threading.Event()
        release = threading.Event()

        def preload(progress_callback=None) -> bool:
            entered.set()
            if progress_callback is not None:
                progress_callback(ImageProgress("load", "Loading transformer", detail="transformer_load"))
            release.wait(timeout=2.0)
            return True

        with patch.object(runtime, "preload_configured_models", side_effect=preload):
            runtime.start_model_preload()
            self.assertTrue(entered.wait(timeout=1.0))
            started, complete, progress = runtime.model_startup_snapshot()
            self.assertTrue(started)
            self.assertFalse(complete)
            self.assertEqual(progress.label, "Loading transformer")
            release.set()
            runtime.startup_model_thread.join(timeout=1.0)

        self.assertTrue(runtime.model_startup_snapshot()[1])

    def test_runtime_opens_initial_project_only_after_model_startup_finishes(self) -> None:
        project_folder = Path("pending-project")
        runtime = NapkinArtRuntime(startup_project_folder=project_folder)
        runtime.startup_models_started = True
        runtime.startup_models_complete = True

        with patch.object(runtime, "choose_folder") as choose:
            runtime.finish_model_startup()
            runtime.finish_model_startup()

        choose.assert_called_once_with(project_folder)

    def test_startup_percentage_is_weighted_by_model_stage(self) -> None:
        runtime = NapkinArtRuntime(startup_models_started=True)
        runtime.startup_model_progress = ImageProgress(
            "load",
            "Loading shared Qwen encoder",
            detail="shared_qwen_load",
        )
        runtime.startup_progress_updated_at = 100.0
        qwen_fraction = runtime.model_startup_fraction(now=109.0)

        runtime.startup_model_progress = ImageProgress(
            "load",
            "Loading FLUX transformer",
            detail="transformer_load_single_file",
        )
        runtime.startup_progress_updated_at = 110.0
        transformer_fraction = runtime.model_startup_fraction(now=120.0)

        self.assertGreater(qwen_fraction, 0.06)
        self.assertLess(qwen_fraction, 0.24)
        self.assertGreaterEqual(transformer_fraction, 0.24)
        self.assertLess(transformer_fraction, 0.82)
        self.assertGreater(transformer_fraction, qwen_fraction)

        runtime.startup_models_complete = True
        self.assertEqual(runtime.model_startup_fraction(now=121.0), 1.0)

    def test_startup_percentage_never_moves_backwards_when_stage_events_regress(self) -> None:
        runtime = NapkinArtRuntime(startup_models_started=True)
        runtime.startup_model_progress = ImageProgress(
            "load",
            "Loading shared Qwen encoder",
            detail="shared_qwen_load",
        )
        runtime.startup_progress_updated_at = 100.0
        qwen_fraction = runtime.model_startup_fraction(now=118.0)

        runtime.startup_model_progress = ImageProgress(
            "load",
            "Unmapped compatibility step",
            detail="unknown_stage",
        )
        runtime.startup_progress_updated_at = 119.0
        later_fraction = runtime.model_startup_fraction(now=120.0)

        self.assertGreater(qwen_fraction, 0.06)
        self.assertEqual(later_fraction, qwen_fraction)

    def test_startup_maps_prequantized_flux_load_after_qwen(self) -> None:
        runtime = NapkinArtRuntime(startup_models_started=True)
        runtime.startup_model_progress = ImageProgress(
            "load",
            "Loading shared Qwen encoder",
            detail="shared_qwen_load",
        )
        runtime.startup_progress_updated_at = 100.0
        qwen_fraction = runtime.model_startup_fraction(now=118.0)

        runtime.startup_model_progress = ImageProgress(
            "load",
            "Streaming FP8 FLUX transformer",
            detail="transformer_load_prequantized_fp8",
        )
        runtime.startup_progress_updated_at = 119.0
        transformer_fraction = runtime.model_startup_fraction(now=129.0)

        self.assertGreater(transformer_fraction, qwen_fraction)
        self.assertGreaterEqual(transformer_fraction, 0.24)
        self.assertLess(transformer_fraction, 0.82)

    def test_completed_substage_does_not_jump_startup_to_one_hundred_percent(self) -> None:
        runtime = NapkinArtRuntime(startup_models_started=True)
        runtime.startup_model_progress = ImageProgress(
            "load",
            "Loading VAE",
            current=1,
            total=1,
            detail="vae_load",
        )
        runtime.startup_progress_updated_at = 100.0

        fraction = runtime.model_startup_fraction(now=104.0)

        self.assertGreaterEqual(fraction, 0.82)
        self.assertLess(fraction, 0.91)

        runtime.startup_model_progress = ImageProgress(
            "startup",
            "Combined model ready",
            current=1,
            total=1,
        )
        runtime.startup_progress_updated_at = 105.0
        self.assertEqual(runtime.model_startup_fraction(now=105.0), 0.995)

        runtime.startup_models_complete = True
        self.assertEqual(runtime.model_startup_fraction(now=106.0), 1.0)

    def test_runtime_eagerly_preloads_configured_shared_pipeline(self) -> None:
        runtime = NapkinArtRuntime()
        with patch(
            "pipeline.model_lifecycle.start_configured_models",
            return_value=True,
        ) as preload:
            self.assertTrue(runtime.preload_configured_models())

        preload.assert_called_once_with()
        self.assertIn("loaded and resident", runtime.startup_model_status)
        self.assertEqual(runtime.startup_model_error, "")

    def test_runtime_reports_shared_pipeline_preload_failure(self) -> None:
        runtime = NapkinArtRuntime()
        with patch(
            "pipeline.model_lifecycle.start_configured_models",
            side_effect=RuntimeError("out of memory"),
        ):
            self.assertFalse(runtime.preload_configured_models())

        self.assertIn("out of memory", runtime.startup_model_error)
        self.assertEqual(runtime.launcher.error, runtime.startup_model_error)

    def test_project_shutdown_can_preserve_resident_models(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Resident Models",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", "One.", "one prompt", "preview", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        with (
            patch("pipeline.generation.reset_backend_cache") as reset_backend,
            patch("pipeline.llm.reset_text_llm_cache") as reset_text,
            patch("pipeline.flux2_qwen_runtime.reset_shared_flux2_qwen_runtime") as reset_shared,
        ):
            state.close_project()

        reset_backend.assert_not_called()
        reset_text.assert_not_called()
        reset_shared.assert_not_called()

    def test_auto_height_child_disables_nested_scrolling(self) -> None:
        with patch("ui.app.imgui.begin_child", return_value=True) as begin_child:
            self.assertTrue(_begin_auto_height_child("GenerationOptions", 320.0))

        _, size, child_flags, window_flags = begin_child.call_args.args
        self.assertEqual((size.x, size.y), (320.0, 0.0))
        self.assertTrue(child_flags & imgui.ChildFlags_.auto_resize_y.value)
        self.assertTrue(child_flags & imgui.ChildFlags_.borders.value)
        self.assertTrue(window_flags & imgui.WindowFlags_.no_scrollbar.value)
        self.assertTrue(window_flags & imgui.WindowFlags_.no_scroll_with_mouse.value)

    def test_animation_options_can_toggle_and_close(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Animation Panel State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", "One.", "one prompt", "preview", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)

        state.toggle_animation_options()
        self.assertTrue(state.show_animation_options)
        state.toggle_animation_options()
        self.assertFalse(state.show_animation_options)
        state.toggle_animation_options()
        state.close_animation_options()
        self.assertFalse(state.show_animation_options)

    def _run_next_worker_task(self, state: AppState) -> object:
        worker = state.generation_worker
        self.assertIsNotNone(worker)
        queued = worker._tasks.get_nowait()
        error = None
        try:
            payload = state._run_generation_task(queued.task)
        except Exception as exc:
            payload = None
            error = str(exc)
        finally:
            worker._tasks.task_done()

        if queued.task.kind == "chapter_segmentation":
            state._handle_chapter_segmentation_worker_result(queued.task.task_id, payload, error)
        elif queued.task.kind == "chapter_text_prep":
            state._handle_chapter_text_prep_worker_result(queued.task.task_id, payload, error)
        elif queued.task.kind == "bible_analysis":
            state._handle_bible_analysis_worker_result(queued.task.task_id, payload, error)
        return payload

    def _minimal_bible(self) -> Bible:
        return Bible(
            world_setting=WorldSetting(
                prose_card="A neutral visual setting from the LLM.",
                period="unspecified period",
                geography="unspecified place",
            ),
            characters={
                "stranger": Character(
                    id="stranger",
                    display_name="Stranger",
                    blurb="A figure identified by the LLM.",
                )
            },
            locations={
                "room": Location(
                    id="room",
                    display_name="Room",
                    type="interior",
                )
            },
        )

    def _incomplete_bible_for_sanity(self) -> Bible:
        return Bible(
            locations={
                "room": Location(
                    id="room",
                    display_name="Room",
                    type="interior",
                )
            }
        )

    def test_project_view_loads_frankenstein(self) -> None:
        view = load_project_view(DEFAULT_PROJECT)

        self.assertEqual(view.name, "Frankenstein Full Text")
        self.assertEqual(view.mode, "illustrate")
        self.assertEqual(view.chapter_title, "Chapter 1")
        self.assertEqual(view.chapter_count, 24)
        self.assertGreater(len(view.passages), 7)
        self.assertLess(len(view.passages), 80)
        self.assertEqual(len(view.vignettes), len(view.passages))
        self.assertEqual(view.vignette_count, len(view.passages))
        self.assertIn(view.vignettes[0].status, {"pending", "queued", "preview", "failed"})
        self.assertIn("Genevese", view.vignettes[0].source_text)
        self.assertNotEqual(view.vignettes[0].blurb, view.vignettes[0].source_text)

    def test_project_view_loads_requested_frankenstein_chapter(self) -> None:
        view = load_project_view(DEFAULT_PROJECT, chapter_num=2)

        self.assertEqual(view.chapter_title, "Chapter 2")
        self.assertEqual(view.chapter_num, 2)
        self.assertEqual(view.chapter_folder, "ch02")
        self.assertEqual(view.chapter_index, 1)
        self.assertEqual(view.chapter_count, 24)
        self.assertGreater(view.vignette_count, 12)
        self.assertLess(view.vignette_count, 90)
        self.assertIn("We were brought up together", view.vignettes[0].source_text)

    def test_project_view_loads_storyboard_sample_as_scenes_and_panels(self) -> None:
        view = load_project_view(STORYBOARD_PROJECT)

        self.assertEqual(view.name, "Night of the Living Dead Storyboard Sample")
        self.assertEqual(view.mode, "storyboard")
        self.assertEqual(view.chapter_count, 4)
        self.assertEqual(view.chapter_title, "EXT. CEMETERY ROAD - DAY")
        self.assertEqual(view.vignette_count, 2)
        self.assertIn("[WIDE - rural road", view.vignettes[0].source_text)
        self.assertIn("black-and-white 1960s", view.vignettes[0].image_prompt)
        self.assertIn("cemetery gate", view.vignettes[0].image_prompt)
        self.assertNotIn("Frankenstein", view.vignettes[0].image_prompt)

        farmhouse = load_project_view(STORYBOARD_PROJECT, chapter_num=4)
        self.assertEqual(farmhouse.chapter_title, "INT. FARMHOUSE - NIGHT")
        self.assertEqual(farmhouse.vignette_count, 3)
        self.assertIn("Ben arrives", farmhouse.vignettes[1].source_text)

    def test_project_view_loads_last_frankenstein_chapter_without_gutenberg_footer(self) -> None:
        view = load_project_view(DEFAULT_PROJECT, chapter_num=24)

        self.assertEqual(view.chapter_title, "Chapter 24")
        self.assertEqual(view.chapter_num, 24)
        self.assertEqual(view.chapter_folder, "ch24")
        self.assertEqual(view.chapter_index, 23)
        self.assertEqual(view.chapter_count, 24)
        joined_passages = "\n".join(view.passages)
        self.assertIn("He sprang from the cabin window", joined_passages)
        self.assertNotIn("Project Gutenberg", joined_passages)

    def test_auto_chapter_detection_skips_contents_and_extends_stale_map(self) -> None:
        text = "\n\n".join(
            [
                "*** START OF THE PROJECT GUTENBERG EBOOK 84 ***",
                "CONTENTS",
                "Chapter 1\nChapter 2\nChapter 3",
                "Chapter 1",
                "First chapter opens with enough words to count as prose.",
                "Chapter 2",
                "Second chapter opens with enough words to count as prose.",
                "Chapter 3",
                "Third chapter opens with enough words to count as prose.",
                "End of the Project Gutenberg EBook of Fixture, by Someone",
                "*** END OF THE PROJECT GUTENBERG EBOOK 84 ***",
            ]
        )

        entries = detect_chapter_entries(text)

        self.assertEqual([entry["chapter"] for entry in entries], [1, 2, 3])

        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.extend(
                [
                    {"chapter": 1, "title": "Chapter 1", "folder": "ch01", "source": "fixture"},
                    {"chapter": 2, "title": "Chapter 2", "folder": "ch02", "source": "fixture"},
                ]
            )
            save_project(project, folder)
            (folder / "input.txt").write_text(text, encoding="utf-8")

            view = load_project_view(folder, chapter_num=3)

        self.assertEqual(view.chapter_count, 3)
        self.assertEqual(view.chapter_title, "Chapter 3")
        self.assertEqual(view.chapter_folder, "ch03")
        self.assertIn("Third chapter opens", view.passages[0])
        self.assertNotIn("Project Gutenberg", "\n".join(view.passages))

    def test_markerless_manuscript_is_balanced_into_roughly_eight_thousand_word_chapters(self) -> None:
        paragraphs = [
            " ".join(f"paragraph{paragraph}_word{word}" for word in range(1000))
            for paragraph in range(20)
        ]
        text = "\n\n".join(paragraphs)

        entries = detect_chapter_entries(text)
        word_counts = [
            len(text[int(entry["_start"]) : int(entry["_end"])].split())
            for entry in entries
        ]

        self.assertEqual(len(entries), 3)
        self.assertEqual(word_counts, [7000, 6000, 7000])
        self.assertTrue(all(entry["source"] == "auto-length" for entry in entries))
        self.assertEqual(entries[0]["_start"], 0)
        self.assertEqual(entries[-1]["_end"], len(text))
        self.assertTrue(
            all(left["_end"] == right["_start"] for left, right in zip(entries, entries[1:]))
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            init_project_folder(folder, mode="illustrate")
            (folder / "input.txt").write_text(text, encoding="utf-8")
            view = load_project_view(folder, defer_missing_segmentation=True)

        self.assertEqual(view.chapter_count, 3)
        self.assertEqual([chapter.title for chapter in view.chapters], ["Chapter 1", "Chapter 2", "Chapter 3"])

    def test_short_markerless_manuscript_remains_one_chapter(self) -> None:
        text = "A markerless short story remains intact."

        entries = detect_chapter_entries(text)

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["source"], "auto-length")
        self.assertEqual(text[int(entries[0]["_start"]) : int(entries[0]["_end"])], text)

    def test_markerless_chapter_sizing_uses_token_offsets_instead_of_word_count(self) -> None:
        paragraphs = [
            " ".join(f"compound{paragraph}_{word}" for word in range(1000))
            for paragraph in range(6)
        ]
        text = "\n\n".join(paragraphs)

        def two_tokens_per_word(value: str) -> list[tuple[int, int]]:
            offsets: list[tuple[int, int]] = []
            for match in re.finditer(r"\b[\w'-]+\b", value):
                midpoint = match.start() + max(1, (match.end() - match.start()) // 2)
                offsets.extend([(match.start(), midpoint), (midpoint, match.end())])
            return offsets

        entries = detect_chapter_entries(
            text,
            token_offsets=two_tokens_per_word,
            target_tokens=8000,
        )
        chapter_token_counts = [
            len(two_tokens_per_word(text[int(entry["_start"]) : int(entry["_end"])]))
            for entry in entries
        ]

        self.assertEqual(len(entries), 2)
        self.assertEqual(chapter_token_counts, [6000, 6000])
        self.assertTrue(all(entry["source"] == "auto-token" for entry in entries))

    def test_project_open_uses_the_resident_tokenizer_for_markerless_chapters(self) -> None:
        paragraphs = [
            " ".join(f"compound{paragraph}_{word}" for word in range(1000))
            for paragraph in range(6)
        ]
        text = "\n\n".join(paragraphs)

        def two_tokens_per_word(value: str) -> list[tuple[int, int]]:
            offsets: list[tuple[int, int]] = []
            for match in re.finditer(r"\b[\w'-]+\b", value):
                midpoint = match.start() + max(1, (match.end() - match.start()) // 2)
                offsets.extend([(match.start(), midpoint), (midpoint, match.end())])
            return offsets

        resident_llm = type("ResidentLlm", (), {"token_offsets": staticmethod(two_tokens_per_word)})()
        config = GlobalConfig()
        config.llm.n_ctx = 16384
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            init_project_folder(folder, mode="illustrate")
            (folder / "input.txt").write_text(text, encoding="utf-8")
            with (
                patch("pipeline.llm.text_llm_cache_is_loaded", return_value=True),
                patch("pipeline.llm.cached_text_llm", return_value=resident_llm),
                patch("pipeline.model_lifecycle.runtime_config", return_value=config),
            ):
                view = load_project_view(folder, defer_missing_segmentation=True)

        self.assertEqual(view.chapter_count, 2)
        self.assertTrue(all(chapter.source == "auto-token" for chapter in view.chapters))

    def test_ui_fixture_loads_status_lock_and_versions(self) -> None:
        view = load_project_view(TEST_PROJECT)

        self.assertEqual(view.name, "UI Fixture Project")
        self.assertEqual(view.chapter_title, "Fixture Chapter")
        self.assertEqual(view.vignette_count, 3)
        self.assertEqual(view.vignettes[0].versions, [1, 2])
        self.assertEqual(view.vignettes[0].current_version, 2)
        self.assertTrue(view.vignettes[0].preview_path.is_file())
        self.assertTrue(view.vignettes[1].dirty)
        self.assertEqual(view.vignettes[1].status, "pending")
        self.assertTrue(view.vignettes[2].locked)
        self.assertEqual(view.vignettes[2].versions, [1])
        self.assertEqual(view.bible.world_setting.prose_card, "A compact fixture world for UI testing.")

    def test_project_view_prefers_saved_vignette_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.name = "UI Project"
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nFallback paragraph.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="Saved source text.",
                        blurb="Saved blurb.",
                        image_prompt="Saved image prompt.",
                        status=VignetteStatus.PREVIEW,
                        dirty=True,
                        locked=True,
                        preview_path="chapters/ch01/images/v001_preview.png",
                        current_version=1,
                        next_version=2,
                        seed=99,
                    )
                ],
                chapter_path,
            )

            view = load_project_view(folder)

        self.assertEqual(view.vignette_count, 1)
        self.assertEqual(view.vignettes[0].source_text, "Saved source text.")
        self.assertEqual(view.vignettes[0].blurb, "Saved blurb.")
        self.assertEqual(view.vignettes[0].image_prompt, "Saved image prompt.")
        self.assertEqual(view.vignettes[0].status, "preview")
        self.assertTrue(view.vignettes[0].dirty)
        self.assertTrue(view.vignettes[0].locked)
        self.assertEqual(view.vignettes[0].preview_path, folder / "chapters" / "ch01" / "images" / "v001_preview.png")
        self.assertEqual(view.vignettes[0].current_version, 1)
        self.assertEqual(view.vignettes[0].next_version, 2)
        self.assertEqual(view.vignettes[0].seed, 99)

    def test_project_view_does_not_append_paragraph_split_vignettes_after_saved_subset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.name = "Partial Saves"
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOne.\n\nTwo.\n\nThree.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="Saved one.",
                        image_prompt="saved prompt",
                        status=VignetteStatus.PREVIEW,
                    )
                ],
                chapter_path,
            )

            view = load_project_view(folder)

        self.assertEqual(view.vignette_count, 1)
        self.assertEqual([vignette.index for vignette in view.vignettes], [1])
        self.assertEqual(view.vignettes[0].source_text, "Saved one.")

    def test_project_view_treats_saved_segmentation_as_authoritative(self) -> None:
        manuscript = "Chapter 1\n\n" + " ".join(f"Sentence {index} shows an action." for index in range(1, 80))
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.name = "Stable Segmentation"
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text(manuscript, encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [
                    Vignette(id="v001", chapter=1, index=1, source_text="Saved scene one."),
                    Vignette(id="v002", chapter=1, index=2, source_text="Saved scene two."),
                ],
                chapter_path,
            )

            fallback_count = len(split_passages(manuscript))
            view = load_project_view(folder)

        self.assertGreater(fallback_count, 2)
        self.assertEqual(view.vignette_count, 2)
        self.assertEqual(view.passages, ["Saved scene one.", "Saved scene two."])

    def test_project_view_hard_wrapped_short_story_does_not_create_line_vignettes(self) -> None:
        lines = [
            "The old house stood",
            "at the edge of the marsh,",
            "and the candle in its highest window",
            "burned through the rain.",
            "The boy saw it",
            "and stopped in the road.",
            "Far behind him,",
            "the town bell rang.",
        ]
        text = "Chapter 1\n\n" + "\n\n".join(lines)
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.name = "Hard Wrapped"
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text(text, encoding="utf-8")

            view = load_project_view(folder)

        self.assertLess(view.vignette_count, len(lines))
        self.assertIn("The old house stood at the edge of the marsh", view.vignettes[0].source_text)

    def test_project_view_segments_and_saves_missing_vignettes_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOne sentence. Another visual beat.", encoding="utf-8")

            with patch(
                "ui.app_state.segment_passages",
                return_value=VignetteSegmentationResult(["One sentence.", "Another visual beat."], source="llm"),
            ) as segment:
                view = load_project_view(folder, segment_missing=True)

            saved = load_vignettes(get_chapter_path(folder, 1))
            segment.assert_called_once_with(
                "Chapter 1\n\nOne sentence. Another visual beat.",
                use_llm=True,
                target_count=10,
                illustration_directions="",
            )
            self.assertEqual(view.passages, ["One sentence.", "Another visual beat."])
            self.assertEqual([vignette.source_text for vignette in saved], ["One sentence.", "Another visual beat."])
            self.assertEqual(saved[0].status, VignetteStatus.PENDING)

            with patch("ui.app_state.segment_passages") as second_segment:
                reopened = load_project_view(folder, segment_missing=True)

            second_segment.assert_not_called()
            self.assertEqual(reopened.passages, ["One sentence.", "Another visual beat."])

    def test_app_state_queues_initial_segmentation_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOne sentence. Another visual beat.", encoding="utf-8")
            view = load_project_view(folder, defer_missing_segmentation=True)

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None), patch(
                "ui.app.segment_chapter_passages",
                return_value=VignetteSegmentationResult(["One sentence.", "Another visual beat."], source="llm"),
            ) as segment:
                state = AppState(project=view, auto_queue_missing=True)
                segment.assert_not_called()
                self.assertIsNotNone(state.segment_task_id)
                self.assertEqual(state.status, "segmenting chapter")

                self._run_next_worker_task(state)

            saved = load_vignettes(get_chapter_path(folder, 1))
            segment.assert_called_once_with(
                "Chapter 1\n\nOne sentence. Another visual beat.",
                "Chapter 1",
                is_storyboard=False,
                use_llm=True,
                target_count=state.target_vignettes_per_chapter,
                illustration_directions="",
            )
            self.assertEqual([vignette.source_text for vignette in saved], ["One sentence.", "Another visual beat."])
            self.assertEqual(state.manuscript_status, "2 LLM vignettes")

    def test_app_state_queues_all_missing_chapters_for_initial_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.extend(
                [
                    {"chapter": 1, "title": "Chapter 1", "folder": "ch01"},
                    {"chapter": 2, "title": "Chapter 2", "folder": "ch02"},
                ]
            )
            save_project(project, folder)
            (folder / "input.txt").write_text(
                "Chapter 1\n\nFirst chapter visual beat.\n\nChapter 2\n\nSecond chapter visual beat.",
                encoding="utf-8",
            )
            view = load_project_view(folder, defer_missing_segmentation=True)

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state = AppState(project=view, auto_queue_missing=True)

        self.assertEqual(len(state.segment_task_chapters), 2)
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 2)
        self.assertEqual(state.manuscript_status, "segmenting 2 chapters with LLM")

    def test_save_vignette_lock_updates_saved_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Scene text.")],
                chapter_path,
            )

            self.assertTrue(save_vignette_lock(folder, 1, True))
            locked_view = load_project_view(folder)
            self.assertTrue(locked_view.vignettes[0].locked)

            self.assertTrue(save_vignette_lock(folder, 1, False))
            unlocked_view = load_project_view(folder)
            self.assertFalse(unlocked_view.vignettes[0].locked)

    def test_save_vignette_blurb_updates_saved_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Scene text.", blurb="Original.")],
                chapter_path,
            )

            self.assertTrue(save_vignette_blurb(folder, 1, "Revised blurb."))
            view = load_project_view(folder)

        self.assertEqual(view.vignettes[0].blurb, "Revised blurb.")

    def test_save_project_illustration_directions_updates_project_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Scene text.")],
                chapter_path,
            )

            self.assertTrue(save_project_illustration_directions(folder, "Focus on mood and setting."))
            view = load_project_view(folder)
            saved_project = load_project(folder)

        self.assertEqual(view.illustration_directions, "Focus on mood and setting.")
        self.assertEqual(view.chapters[0].illustration_directions, "Focus on mood and setting.")
        self.assertEqual(saved_project.illustration_directions, "Focus on mood and setting.")
        self.assertNotIn("illustration_directions", saved_project.chapter_map[0])

    def test_project_illustration_directions_mark_generated_scenes_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOne.\n\nTwo.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [
                    Vignette(id="v001", chapter=1, index=1, source_text="One.", image_prompt="one prompt"),
                    Vignette(id="v002", chapter=1, index=2, source_text="Two.", image_prompt="two prompt"),
                ],
                chapter_path,
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            state.set_project_illustration_directions("Focus on the escalating action.")
            saved_project = load_project(folder)
            saved_vignettes = load_vignettes(chapter_path)

        self.assertEqual(state.project.illustration_directions, "Focus on the escalating action.")
        self.assertTrue(all(vignette.dirty for vignette in state.project.vignettes))
        self.assertTrue(all(vignette.dirty for vignette in saved_vignettes))
        self.assertEqual(saved_project.illustration_directions, "Focus on the escalating action.")
        self.assertNotIn("illustration_directions", saved_project.chapter_map[0])

    def test_changed_project_illustration_directions_require_text_prep_for_generated_prompts(self) -> None:
        vignette = VignetteView(
            1,
            "A woman crosses a narrow candlelit room.",
            "A woman crosses a narrow candlelit room.",
            "A woman crosses the room in a painterly illustration composition.",
            "preview",
            False,
            False,
            animation_prompt="The candle flame leans slightly screen-right.",
        )
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Directions",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text=vignette.source_text,
            passages=[vignette.source_text],
            vignettes=[vignette],
            vignette_count=1,
            illustration_directions="Focus on her hurried action.",
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertTrue(state._vignette_needs_text_prep(vignette))
        vignette.last_applied_illustration_directions = project.illustration_directions
        self.assertFalse(state._vignette_needs_text_prep(vignette))
        vignette.last_applied_illustration_directions = ""
        vignette.prompt_manual = True
        self.assertFalse(state._vignette_needs_text_prep(vignette))

    def test_save_vignette_prompt_updates_saved_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Scene text.", image_prompt="original prompt")],
                chapter_path,
            )

            self.assertTrue(save_vignette_prompt(folder, 1, "revised prompt, period interior"))
            view = load_project_view(folder)

        self.assertEqual(view.vignettes[0].image_prompt, "revised prompt, period interior")
        self.assertTrue(view.vignettes[0].prompt_manual)
        self.assertTrue(view.vignettes[0].dirty)

    def test_save_vignette_negative_prompt_updates_saved_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project, folder)
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Scene text.", negative_prompt="old neg")],
                chapter_path,
            )

            self.assertTrue(save_vignette_negative_prompt(folder, 1, "modern clothing, standing"))
            view = load_project_view(folder)

        self.assertEqual(view.vignettes[0].negative_prompt, "modern clothing, standing")
        self.assertTrue(view.vignettes[0].prompt_manual)
        self.assertTrue(view.vignettes[0].dirty)

    def test_app_state_switches_chapters_and_saves_active_chapter_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.extend(
                [
                    {"chapter": 1, "title": "Chapter 1", "folder": "ch01"},
                    {"chapter": 2, "title": "Chapter 2", "folder": "ch02"},
                ]
            )
            save_project(project, folder)
            (folder / "input.txt").write_text(
                "Chapter 1\n\nFirst chapter scene.\n\nChapter 2\n\nSecond chapter scene.",
                encoding="utf-8",
            )
            save_vignettes(
                [Vignette(id="ch01_v001", chapter=1, index=1, source_text="First chapter scene.")],
                get_chapter_path(folder, 1),
            )
            save_vignettes(
                [Vignette(id="ch02_v001", chapter=2, index=1, source_text="Second chapter scene.")],
                get_chapter_path(folder, 2),
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            state.switch_chapter(2, 0)
            state.set_current_locked(True)

            ch01 = load_vignettes(get_chapter_path(folder, 1))[0]
            ch02 = load_vignettes(get_chapter_path(folder, 2))[0]

        self.assertEqual(state.project.chapter_title, "Chapter 2")
        self.assertEqual(state.current_vignette().source_text, "Second chapter scene.")
        self.assertFalse(ch01.locked)
        self.assertTrue(ch02.locked)

    def test_switch_chapter_prepares_text_before_queueing_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project = init_project_folder(folder, mode="illustrate")
            project.chapter_map.extend(
                [
                    {"chapter": 1, "title": "Chapter 1", "folder": "ch01"},
                    {"chapter": 2, "title": "Chapter 2", "folder": "ch02"},
                ]
            )
            save_project(project, folder)
            (folder / "input.txt").write_text(
                "Chapter 1\n\nFirst chapter scene.\n\nChapter 2\n\nSecond scene.\n\nThird scene.",
                encoding="utf-8",
            )
            save_vignettes(
                [Vignette(id="ch01_v001", chapter=1, index=1, source_text="First chapter scene.")],
                get_chapter_path(folder, 1),
            )
            save_vignettes(
                [
                    Vignette(id="ch02_v001", chapter=2, index=1, source_text="Second scene."),
                    Vignette(id="ch02_v002", chapter=2, index=2, source_text="Third scene."),
                ],
                get_chapter_path(folder, 2),
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.project.bible = self._minimal_bible()
            state.auto_queue_missing = True

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.switch_chapter(2, 0)

        self.assertEqual(state.project.chapter_num, 2)
        self.assertEqual(state.generation_jobs, [])
        self.assertEqual(state.generation_queued, set())
        self.assertEqual(state.text_prep_queued, {(2, 0), (2, 1)})
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 2)
        self.assertEqual([vignette.status for vignette in state.project.vignettes], ["queued", "queued"])

    def test_chapter_text_prep_result_queues_image_jobs_after_text_is_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            save_vignettes(
                [
                    Vignette(id="ch01_v001", chapter=1, index=1, source_text="One."),
                    Vignette(id="ch01_v002", chapter=1, index=2, source_text="Two."),
                ],
                chapter_path,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Text Prep State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two."],
                vignettes=[
                    VignetteView(1, "One.", PENDING_SCENE_BLURB, "one fallback", "queued", False, False),
                    VignetteView(2, "Two.", PENDING_SCENE_BLURB, "two fallback", "queued", False, False),
                ],
                vignette_count=2,
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.text_prep_task_keys["task-1"] = [(1, 0), (1, 1)]
            state.text_prep_queued.update({(1, 0), (1, 1)})
            payload = ChapterTextPrepResult(
                chapter_num=1,
                chapter_folder="ch01",
                chapter_title="Chapter 1",
                followup=TextPrepFollowup.QUEUE_IMAGES,
                results=[
                    PreviewGenerationResult(
                        index=0,
                        vignette_index=1,
                        chapter_num=1,
                        chapter_folder="ch01",
                        chapter_title="Chapter 1",
                        source_text="One.",
                        prompt="one prepared prompt, period room, painterly light",
                        negative_prompt="standing, modern clothing",
                        blurb="One prepared blurb.",
                        animation_prompt="Keep the camera fixed; shift curtain light slowly toward screen-right.",
                        seed=1847,
                        aspect_ratio="portrait",
                    ),
                    PreviewGenerationResult(
                        index=1,
                        vignette_index=2,
                        chapter_num=1,
                        chapter_folder="ch01",
                        chapter_title="Chapter 1",
                        source_text="Two.",
                        prompt="two prepared prompt, period street, painterly light",
                        negative_prompt="empty street",
                        blurb="Two prepared blurb.",
                        seed=1848,
                        aspect_ratio="landscape",
                    ),
                ],
            )

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state._handle_chapter_text_prep_worker_result("task-1", payload, None)
            saved = load_vignettes(chapter_path)

        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual([job.index for job in state.generation_jobs], [0, 1])
        self.assertTrue(all(not job.use_llm for job in state.generation_jobs))
        self.assertTrue(all(job.preserve_prompt for job in state.generation_jobs))
        self.assertTrue(all(not job.prompt_manual for job in state.generation_jobs))
        self.assertEqual([job.aspect_ratio for job in state.generation_jobs], ["portrait", "landscape"])
        self.assertEqual(
            state.generation_jobs[0].animation_prompt,
            "Keep the camera fixed; shift curtain light slowly toward screen-right.",
        )
        self.assertEqual(project.vignettes[0].blurb, "One prepared blurb.")
        self.assertEqual(project.vignettes[0].image_prompt, "one prepared prompt, period room, painterly light")
        self.assertEqual(project.vignettes[0].negative_prompt, "")
        self.assertEqual(
            project.vignettes[0].animation_prompt,
            "Keep the camera fixed; shift curtain light slowly toward screen-right.",
        )
        self.assertEqual(state.animation_motion_prompt, project.vignettes[0].animation_prompt)
        self.assertTrue(project.vignettes[0].dirty)
        self.assertEqual(saved[0].image_prompt, "one prepared prompt, period room, painterly light")
        self.assertEqual(saved[0].negative_prompt, "")
        self.assertEqual(saved[0].animation_prompt, project.vignettes[0].animation_prompt)
        self.assertEqual(saved[0].aspect_ratio, "portrait")
        self.assertTrue(saved[0].dirty)

    def test_chapter_text_prep_followup_queues_dirty_existing_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            preview_path = folder / "preview.png"
            Image.new("RGB", (512, 512), (24, 80, 144)).save(preview_path)
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        source_text="One.",
                        blurb="Old blurb.",
                        image_prompt="old prompt",
                        preview_path=str(preview_path),
                    )
                ],
                chapter_path,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Dirty Existing Preview",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                image_gen=ImageGenSettings(resolution=(512, 512)),
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "Old blurb.",
                        "old prompt",
                        "queued",
                        False,
                        False,
                        preview_path=preview_path,
                    )
                ],
                vignette_count=1,
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.text_prep_task_keys["task-1"] = [(1, 0)]
            state.text_prep_queued.add((1, 0))
            payload = ChapterTextPrepResult(
                chapter_num=1,
                chapter_folder="ch01",
                chapter_title="Chapter 1",
                followup=TextPrepFollowup.QUEUE_IMAGES,
                results=[
                    PreviewGenerationResult(
                        index=0,
                        vignette_index=1,
                        chapter_num=1,
                        chapter_folder="ch01",
                        chapter_title="Chapter 1",
                        source_text="One.",
                        prompt="new prepared prompt, period room, painterly light",
                        negative_prompt="modern clothing",
                        blurb="New prepared blurb.",
                        seed=1847,
                    )
                ],
            )

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state._handle_chapter_text_prep_worker_result("task-1", payload, None)

        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual([job.index for job in state.generation_jobs], [0])
        self.assertEqual(state.generation_jobs[0].prompt_manual, False)
        self.assertEqual(state.generation_jobs[0].preserve_prompt, True)
        self.assertTrue(project.vignettes[0].dirty)
        self.assertEqual(project.vignettes[0].status, "queued")

    def test_chapter_text_prep_parse_only_does_not_queue_image_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            save_vignettes([Vignette(id="ch01_v001", chapter=1, index=1, source_text="One.")], chapter_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Parse Only",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "one fallback", "queued", False, False)],
                vignette_count=1,
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.text_prep_task_keys["task-1"] = [(1, 0)]
            state.text_prep_queued.add((1, 0))
            payload = ChapterTextPrepResult(
                chapter_num=1,
                chapter_folder="ch01",
                chapter_title="Chapter 1",
                results=[
                    PreviewGenerationResult(
                        index=0,
                        vignette_index=1,
                        chapter_num=1,
                        chapter_folder="ch01",
                        chapter_title="Chapter 1",
                        source_text="One.",
                        prompt="one prepared prompt",
                        negative_prompt="standing",
                        blurb="One prepared blurb.",
                    )
                ],
                followup=TextPrepFollowup.NONE,
            )

            state._handle_chapter_text_prep_worker_result("task-1", payload, None)

        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual(state.generation_jobs, [])
        self.assertEqual(state.generation_queued, set())
        self.assertEqual(state.status, "parsed 1 scene")
        self.assertEqual(project.vignettes[0].image_prompt, "one prepared prompt")

    def test_chapter_text_prep_batches_scene_prompt_generation(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Text Prep Batch",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.\n\nTwo.",
            passages=["One.", "Two."],
            vignettes=[
                VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False),
                VignetteView(2, "Two.", PENDING_SCENE_BLURB, "", "pending", False, False),
            ],
            vignette_count=2,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        job = ChapterTextPrepJob(
            chapter_num=1,
            chapter_folder="ch01",
            chapter_title="Chapter 1",
            followup=TextPrepFollowup.NONE,
            jobs=[
                PreviewGenerationJob(
                    index=0,
                    vignette_index=1,
                    chapter_num=1,
                    chapter_folder="ch01",
                    chapter_title="Chapter 1",
                    project_folder=project.folder,
                    passage="One.",
                    fallback_prompt="one prompt",
                    seed=1,
                    bible=self._minimal_bible(),
                ),
                PreviewGenerationJob(
                    index=1,
                    vignette_index=2,
                    chapter_num=1,
                    chapter_folder="ch01",
                    chapter_title="Chapter 1",
                    project_folder=project.folder,
                    passage="Two.",
                    fallback_prompt="two prompt",
                    seed=2,
                    bible=self._minimal_bible(),
                ),
            ],
        )

        def batch_side_effect(requests, **_kwargs):
            self.assertEqual([request.index for request in requests], [0, 1])
            return {
                0: PreviewText(
                    "one prepared prompt",
                    "One prepared blurb.",
                    "standing",
                    [],
                    animation_prompt="A faint breath and a slow light shift.",
                ),
                1: PreviewText(
                    "two prepared prompt",
                    "Two prepared blurb.",
                    "walking",
                    [],
                    animation_prompt="A restrained step toward screen-right.",
                ),
            }

        with (
            patch(
                "models.config.load_global_config",
                return_value=GlobalConfig(image_backend=ImageBackendConfig(type="sd_local")),
            ),
            patch("pipeline.preview_pipeline.prepare_preview_text_batch", side_effect=batch_side_effect) as batch,
            patch("pipeline.preview_pipeline.prepare_preview_text") as single,
        ):
            result = state._run_chapter_text_prep_job(job)

        batch.assert_called_once()
        single.assert_not_called()
        self.assertEqual([item.prompt for item in result.results], ["one prepared prompt", "two prepared prompt"])
        self.assertEqual([item.blurb for item in result.results], ["One prepared blurb.", "Two prepared blurb."])
        self.assertEqual(
            [item.animation_prompt for item in result.results],
            ["A faint breath and a slow light shift.", "A restrained step toward screen-right."],
        )

    def test_chapter_text_prep_releases_image_model_even_if_models_might_fit(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Text Prep Cache",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        job = ChapterTextPrepJob(
            chapter_num=1,
            chapter_folder="ch01",
            chapter_title="Chapter 1",
            followup=TextPrepFollowup.NONE,
            jobs=[
                PreviewGenerationJob(
                    index=0,
                    vignette_index=1,
                    chapter_num=1,
                    chapter_folder="ch01",
                    chapter_title="Chapter 1",
                    project_folder=project.folder,
                    passage="One.",
                    fallback_prompt="one prompt",
                    seed=1,
                    bible=self._minimal_bible(),
                )
            ],
        )
        config = GlobalConfig(
            llm=LlmConfig(backend="llama_cpp", model_path="gpu-llm.gguf", n_gpu_layers=-1),
            image_backend=ImageBackendConfig(type="flux2_klein_4b_int8_local"),
        )

        with (
            patch("models.config.load_global_config", return_value=config),
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
            patch("pipeline.generation.reset_backend_cache") as reset_backend,
            patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
            patch(
                "pipeline.preview_pipeline.prepare_preview_text_batch",
                return_value={0: PreviewText("one prepared prompt", "One prepared blurb.", "standing", [])},
            ),
        ):
            result = state._run_chapter_text_prep_job(job)

        self.assertEqual(result.followup, TextPrepFollowup.NONE)
        self.assertEqual(result.results[0].prompt, "one prepared prompt")
        reset_backend.assert_called_once()
        reset_llm.assert_not_called()

    def test_manual_prompt_text_prep_keeps_loaded_image_model(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Manual Prompt Cache",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", "One blurb.", "manual prompt", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        job = ChapterTextPrepJob(
            chapter_num=1,
            chapter_folder="ch01",
            chapter_title="Chapter 1",
            followup=TextPrepFollowup.NONE,
            jobs=[
                PreviewGenerationJob(
                    index=0,
                    vignette_index=1,
                    passage="One.",
                    fallback_prompt="manual prompt",
                    scene_blurb="One blurb.",
                    use_llm=True,
                    preserve_prompt=True,
                    prompt_manual=True,
                )
            ],
        )

        with (
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
            patch("pipeline.generation.reset_backend_cache") as reset_backend,
            patch(
                "pipeline.preview_pipeline.prepare_preview_text_batch",
                return_value={0: PreviewText("manual prompt", "One blurb.", "", [])},
            ),
        ):
            result = state._run_chapter_text_prep_job(job)

        self.assertEqual(result.results[0].prompt, "manual prompt")
        reset_backend.assert_not_called()

        task = WorkerTask(kind="chapter_text_prep", payload={"job": job})
        with (
            patch.object(state, "_release_image_model_for_text_task") as release_image,
            patch.object(state, "_run_chapter_text_prep_task", return_value=result),
        ):
            state._run_generation_task(task)
        release_image.assert_not_called()

    def test_worker_switches_model_residency_at_task_boundaries(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Residency Boundary",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", "One.", "one prompt", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        text_task = WorkerTask(kind="bible_analysis", payload={"text": "One.", "use_llm": True})
        preview_job = PreviewGenerationJob(index=0, passage="One.", fallback_prompt="one prompt", seed=1)
        image_task = WorkerTask(kind="preview", payload={"job": preview_job})

        with (
            patch.object(state, "_release_image_model_for_text_task") as release_image,
            patch.object(state, "_run_bible_analysis_task", return_value=object()),
        ):
            state._run_generation_task(text_task)
        release_image.assert_called_once()

        with (
            patch.object(state, "_release_text_model_for_image_task") as release_text,
            patch.object(state, "_run_generation_job", return_value=object()),
        ):
            state._run_generation_task(image_task)
        release_text.assert_called_once()

    def test_chapter_text_prep_releases_unsafe_flux_before_and_after_prompt_llm(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Text Prep Cache",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        job = ChapterTextPrepJob(
            chapter_num=1,
            chapter_folder="ch01",
            chapter_title="Chapter 1",
            followup=TextPrepFollowup.QUEUE_IMAGES,
            jobs=[
                PreviewGenerationJob(
                    index=0,
                    vignette_index=1,
                    chapter_num=1,
                    chapter_folder="ch01",
                    chapter_title="Chapter 1",
                    project_folder=project.folder,
                    passage="One.",
                    fallback_prompt="one prompt",
                    seed=1,
                    bible=self._minimal_bible(),
                )
            ],
        )
        config = GlobalConfig(
            llm=LlmConfig(backend="transformers", model_path="gpu-llm", n_gpu_layers=0),
            image_backend=ImageBackendConfig(type="flux2_klein_layerwise_fp8_local"),
        )

        with (
            patch("models.config.load_global_config", return_value=config),
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
            patch("pipeline.generation.reset_backend_cache") as reset_backend,
            patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
            patch(
                "pipeline.preview_pipeline.prepare_preview_text_batch",
                return_value={0: PreviewText("one prepared prompt", "One prepared blurb.", "standing", [])},
            ),
        ):
            result = state._run_chapter_text_prep_job(job)

        self.assertEqual(result.followup, TextPrepFollowup.QUEUE_IMAGES)
        reset_backend.assert_called_once()
        reset_llm.assert_called_once()

    def test_chapter_text_prep_keeps_shared_pipeline_and_text_wrapper_warm(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Shared Text Prep Cache",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        job = ChapterTextPrepJob(
            chapter_num=1,
            chapter_folder="ch01",
            chapter_title="Chapter 1",
            followup=TextPrepFollowup.QUEUE_IMAGES,
            jobs=[
                PreviewGenerationJob(
                    index=0,
                    vignette_index=1,
                    passage="One.",
                    fallback_prompt="one prompt",
                    seed=1,
                    bible=self._minimal_bible(),
                )
            ],
        )
        config = GlobalConfig(
            llm=LlmConfig(
                backend="flux2_qwen_shared",
                model_path="shared-components",
                n_ctx=8192,
                n_gpu_layers=-1,
            ),
            image_backend=ImageBackendConfig(
                type="flux2_klein_base_shared_qwen_local",
                model_path="base-model",
                transformer_path="shared-components",
            ),
        )

        with (
            patch("models.config.load_global_config", return_value=config),
            patch("pipeline.model_lifecycle.shared_pipeline_is_managed", return_value=True),
            patch.object(state, "_release_image_model_for_text_task") as release_image,
            patch("pipeline.preview_pipeline.reset_preview_llm_cache") as reset_llm,
            patch(
                "pipeline.preview_pipeline.prepare_preview_text_batch",
                return_value={0: PreviewText("one prepared prompt", "One prepared blurb.", "standing", [])},
            ),
        ):
            result = state._run_chapter_text_prep_job(job)

        self.assertEqual(result.followup, TextPrepFollowup.QUEUE_IMAGES)
        release_image.assert_called_once()
        reset_llm.assert_not_called()

    def test_workflow_parse_requires_explicit_bible_analysis(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Parse Needs Bible",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertFalse(state.parse_current_chapter(start_worker=False))

        self.assertEqual(state.status, "run Analyze first")
        self.assertEqual(state.bible_status, "analysis needed")
        self.assertIsNone(state.generation_worker)
        self.assertEqual(state.text_prep_queued, set())

    def test_model_residency_reports_text_and_image_cache_state(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Residency State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", "One.", "one prompt", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)

        with (
            patch("pipeline.llm.text_llm_cache_is_loaded", return_value=True),
            patch("pipeline.generation.backend_cache_is_loaded", return_value=False),
        ):
            self.assertEqual(state.model_residency(), (True, False))

        with (
            patch("pipeline.llm.text_llm_cache_is_loaded", return_value=False),
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
        ):
            self.assertEqual(state.model_residency(), (False, True))

    def test_workflow_parse_with_llm_disabled_does_not_queue_images(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Parse LLM Disabled",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One.",
            passages=["One."],
            vignettes=[VignetteView(1, "One.", PENDING_SCENE_BLURB, "", "pending", False, False)],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        state.use_llm = False

        self.assertFalse(state.parse_current_chapter(start_worker=False))

        self.assertEqual(state.status, "LLM disabled; no scene text parsed")
        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual(state.generation_jobs, [])
        self.assertEqual(state.generation_queued, set())

    def test_parse_requests_confirmation_when_chapter_is_fully_parsed(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Already Parsed",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One complete scene.",
            passages=["One complete scene."],
            vignettes=[
                VignetteView(
                    1,
                    "One complete scene.",
                    "A complete visible scene.",
                    "a complete scene prompt",
                    "preview",
                    False,
                    False,
                    negative_prompt="text, watermark",
                    animation_prompt="Locked camera with a faint breath and a slow local light shift.",
                )
            ],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertFalse(state.request_parse_current_chapter(start_worker=False))

        self.assertTrue(state.show_reparse_confirmation)
        self.assertEqual(state.status, "confirm reparse")
        self.assertIsNone(state.generation_worker)

    def test_confirmed_reparse_queues_all_unlocked_scenes(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Confirmed Reparse",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="One. Two.",
            passages=["One.", "Two."],
            vignettes=[
                VignetteView(
                    1,
                    "One.",
                    "First complete scene.",
                    "first complete prompt",
                    "preview",
                    False,
                    False,
                    negative_prompt="text",
                ),
                VignetteView(
                    2,
                    "Two.",
                    "Second complete scene.",
                    "second complete prompt",
                    "preview",
                    False,
                    True,
                    negative_prompt="watermark",
                ),
            ],
            vignette_count=2,
            bible=self._minimal_bible(),
            illustration_directions="Focus on the chapter's escalating action.",
        )
        state = AppState(project=project, auto_queue_missing=False)
        state.show_reparse_confirmation = True

        self.assertTrue(state.confirm_reparse_current_chapter(start_worker=False))

        self.assertFalse(state.show_reparse_confirmation)
        self.assertEqual(state.text_prep_queued, {(1, 0)})
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 2)
        with state.generation_worker._tasks.mutex:
            text_tasks = [
                queued.task
                for queued in state.generation_worker._tasks.queue
                if queued.task.kind == "chapter_text_prep"
            ]
        self.assertEqual(len(text_tasks), 1)
        reparse_job = text_tasks[0].payload["job"].jobs[0]
        self.assertEqual(reparse_job.scene_blurb, "")
        self.assertEqual(reparse_job.animation_prompt, "")
        self.assertEqual(
            reparse_job.illustration_directions,
            "Focus on the chapter's escalating action.",
        )
        self.assertEqual(reparse_job.fallback_prompt, passage_prompt("One."))
        self.assertTrue(reparse_job.refresh_text)
        self.assertTrue(reparse_job.use_llm)
        self.assertFalse(reparse_job.preserve_prompt)
        self.assertEqual(project.vignettes[0].blurb, PENDING_SCENE_BLURB)
        self.assertTrue(project.vignettes[0].dirty)
        self.assertEqual(project.vignettes[1].blurb, "Second complete scene.")
        self.assertEqual(state.blurb, PENDING_SCENE_BLURB)

    def test_confirmed_reparse_persists_pending_blurbs_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("One. Two.", encoding="utf-8")
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        source_text="One.",
                        blurb="Old generated blurb.",
                        image_prompt="old generated prompt",
                        animation_prompt="Old generated motion.",
                    ),
                    Vignette(
                        id="ch01_v002",
                        chapter=1,
                        index=2,
                        source_text="Two.",
                        blurb="Locked blurb.",
                        image_prompt="locked prompt",
                        animation_prompt="Locked motion.",
                        locked=True,
                    ),
                ],
                get_chapter_path(folder, 1),
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.project.bible = self._minimal_bible()
            state.show_reparse_confirmation = True

            self.assertTrue(state.confirm_reparse_current_chapter(start_worker=False))
            saved = load_vignettes(get_chapter_path(folder, 1))

        self.assertEqual(state.project.vignettes[0].blurb, PENDING_SCENE_BLURB)
        self.assertEqual(saved[0].blurb, PENDING_SCENE_BLURB)
        self.assertTrue(saved[0].dirty)
        self.assertEqual(state.project.vignettes[1].blurb, "Locked blurb.")
        self.assertEqual(saved[1].blurb, "Locked blurb.")

    def test_reparse_can_replace_manual_prompts_and_prompts_in_locked_scenes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("One. Two.", encoding="utf-8")
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        source_text="One.",
                        blurb="Locked blurb.",
                        image_prompt="locked manual prompt",
                        animation_prompt="Locked motion.",
                        locked=True,
                        prompt_manual=True,
                    ),
                    Vignette(
                        id="ch01_v002",
                        chapter=1,
                        index=2,
                        source_text="Two.",
                        blurb="Manual blurb.",
                        image_prompt="unlocked manual prompt",
                        animation_prompt="Manual motion.",
                        prompt_manual=True,
                    ),
                ],
                get_chapter_path(folder, 1),
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.project.bible = Bible(
                world_setting=WorldSetting(prose_card="A complete continuity setting.")
            )
            state.show_reparse_confirmation = True
            state.reparse_clear_protected_prompts = True

            self.assertTrue(state.confirm_reparse_current_chapter(start_worker=False))
            saved = load_vignettes(get_chapter_path(folder, 1))
            with state.generation_worker._tasks.mutex:
                text_tasks = [
                    queued.task
                    for queued in state.generation_worker._tasks.queue
                    if queued.task.kind == "chapter_text_prep"
                ]

        self.assertFalse(state.reparse_clear_protected_prompts)
        self.assertEqual(state.text_prep_queued, {(1, 0), (1, 1)})
        self.assertEqual(len(text_tasks), 1)
        jobs = text_tasks[0].payload["job"].jobs
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(not job.preserve_prompt for job in jobs))
        self.assertTrue(all(not job.prompt_manual for job in jobs))
        self.assertEqual([job.fallback_prompt for job in jobs], [passage_prompt("One."), passage_prompt("Two.")])
        self.assertTrue(all(vignette.blurb == PENDING_SCENE_BLURB for vignette in state.project.vignettes))
        self.assertTrue(all(not vignette.prompt_manual for vignette in state.project.vignettes))
        self.assertEqual(state.project.vignettes[0].image_prompt, passage_prompt("One."))
        self.assertTrue(state.project.vignettes[0].locked)
        self.assertEqual(state.prompt, passage_prompt("One."))
        self.assertTrue(saved[0].locked)
        self.assertFalse(saved[0].prompt_manual)
        self.assertEqual(saved[0].image_prompt, passage_prompt("One."))
        self.assertEqual(saved[0].blurb, PENDING_SCENE_BLURB)

    def test_vignette_word_count_handles_contractions_and_hyphens(self) -> None:
        self.assertEqual(_vignette_word_count("She can't leave the rain-soaked room."), 6)

    def test_workflow_parse_repairs_generic_fallback_prompts(self) -> None:
        generic_prompt = passage_prompt("A passage without known anchors.")
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Parse Generic Prompt",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="The old sailor seized the rope as the ship strained at the quay.",
            passages=["The old sailor seized the rope as the ship strained at the quay."],
            vignettes=[
                VignetteView(
                    1,
                    "The old sailor seized the rope as the ship strained at the quay.",
                    "An elderly sailor grips a wet rope on a crowded harbor quay.",
                    generic_prompt,
                    "pending",
                    False,
                    False,
                    negative_prompt="modern marina, empty dock",
                )
            ],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertEqual(state._chapter_missing_text_prep_indexes(1), [0])

    def test_flux_scene_without_negative_prompt_is_text_complete(self) -> None:
        vignette = VignetteView(
            1,
            "She listens beside the door.",
            "A woman listens beside a candlelit door.",
            "A woman listens beside a candlelit door in a close three-quarter view.",
            "pending",
            False,
            False,
            negative_prompt="",
            animation_prompt="Keep her still while the candle flame shifts faintly toward screen-right.",
        )
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="FLUX Text Complete",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text=vignette.source_text,
            passages=[vignette.source_text],
            vignettes=[vignette],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertFalse(state._vignette_needs_text_prep(vignette))
        self.assertEqual(
            state._enqueue_chapter_text_prep(
                1,
                start_worker=False,
                followup=TextPrepFollowup.QUEUE_IMAGES,
            ),
            1,
        )
        queued = None
        while state.generation_worker.pending_count():
            candidate = state.generation_worker._tasks.get_nowait().task
            state.generation_worker._tasks.task_done()
            if candidate.kind == "chapter_text_prep":
                queued = candidate
                break
        self.assertIsNotNone(queued)
        text_job = queued.payload["job"]
        self.assertIsInstance(text_job, ChapterTextPrepJob)
        self.assertFalse(text_job.jobs[0].use_llm)
        self.assertTrue(text_job.jobs[0].preserve_prompt)

    def test_workflow_parse_repairs_copied_llm_schema_placeholders(self) -> None:
        placeholder = "One or two natural prose sentences describing the visible illustrated moment."
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Parse Placeholder",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A woman stands beside a door.",
            passages=["A woman stands beside a door."],
            vignettes=[
                VignetteView(
                    1,
                    "A woman stands beside a door.",
                    placeholder,
                    "Cohesive prose describing subject, exact pose and limb placement, composition and art style",
                    "pending",
                    False,
                    False,
                    negative_prompt="wrong pose",
                )
            ],
            vignette_count=1,
            bible=self._minimal_bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertEqual(state._chapter_missing_text_prep_indexes(1), [0])

    def test_workflow_image_gen_queues_existing_prompts_without_llm_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Image Step",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two."],
                vignettes=[
                    VignetteView(1, "One.", "One blurb.", "one prompt", "pending", False, False),
                    VignetteView(2, "Two.", "Two blurb.", "two prompt", "pending", False, False),
                ],
                vignette_count=2,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            self.assertTrue(state.generate_current_chapter_images(start_worker=False))

        self.assertEqual(len(state.generation_jobs), 2)
        self.assertTrue(all(not job.use_llm for job in state.generation_jobs))
        self.assertTrue(all(job.preserve_prompt for job in state.generation_jobs))
        self.assertEqual(state.status, "queued 2 scenes for image generation")

    def test_workflow_image_gen_refuses_oversegmented_chapter(self) -> None:
        vignettes = [
            VignetteView(index + 1, f"Scene {index + 1}.", "Blurb.", "prompt", "pending", False, False)
            for index in range(30)
        ]
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Oversegmented",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="Long chapter.",
            passages=[v.source_text for v in vignettes],
            vignettes=vignettes,
            vignette_count=len(vignettes),
            bible=self._minimal_bible(),
            mode_options={"illustrate": {"target_vignettes_per_chapter": 10}},
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertFalse(state.generate_current_chapter_images(start_worker=False))

        self.assertEqual(state.status, "chapter needs segment")
        self.assertIn("30 saved scenes", state.manuscript_status)
        self.assertEqual(state.generation_jobs, [])
        self.assertEqual(state.generation_queued, set())

    def test_app_state_can_add_bible_character_and_location(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nScene text.", encoding="utf-8")

            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.add_character()
            state.project.bible.characters[state.selected_character_id].display_name = "Elena"
            state.add_location()
            state.project.bible.locations[state.selected_location_id].display_name = "Geneva"
            state.save_bible()

            bible = load_bible(folder)

        self.assertIn("new_character", bible.characters)
        self.assertEqual(bible.characters["new_character"].display_name, "Elena")
        self.assertIn("new_location", bible.locations)
        self.assertEqual(bible.locations["new_location"].display_name, "Geneva")

    def test_app_state_registers_lora_into_global_library_and_enables_it(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "ui_project"
            home = root / "home"
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(home)
            try:
                project_data = init_project_folder(folder, mode="illustrate")
                project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
                save_project(project_data, folder)
                (folder / "input.txt").write_text("Chapter 1\n\nScene text.", encoding="utf-8")
                source = root / "elena.safetensors"
                source.write_bytes(b"fake lora bytes")

                state = AppState(project=load_project_view(folder), auto_queue_missing=False)
                state.lora_source_path = str(source)
                state.lora_display_name = "Elena Character"
                state.lora_scope = "character"
                state.lora_trigger_word = "elena_person"
                state.lora_description = "Recurring character face."
                state.lora_character_bible_id = "elena"
                state.lora_strength = 1.15

                self.assertTrue(state.register_lora_from_form())
                registry = load_registry(folder)
                copied = home / "lora_library" / "elena.safetensors"
                saved_project = load_project(folder)

                self.assertTrue(state.set_lora_strength("elena_character", 0.55))
                updated_registry = load_registry(folder)
                state.set_lora_enabled("elena_character", False)
                disabled_project = load_project(folder)

                self.assertTrue(copied.is_file())
                self.assertIn("elena_character", registry)
                self.assertEqual(registry["elena_character"].sha256, compute_sha256(copied))
                self.assertEqual(registry["elena_character"].trigger_word, "elena_person")
                self.assertEqual(registry["elena_character"].character_bible_id, "elena")
                self.assertEqual(registry["elena_character"].recommended_weight, 1.15)
                self.assertEqual(updated_registry["elena_character"].recommended_weight, 0.55)
                self.assertIn("elena_character", saved_project.loras_enabled)
                self.assertIn("elena_character", state.lora_status)
                self.assertEqual(state.lora_source_path, "")
                self.assertEqual(state.lora_strength, 0.8)
                self.assertNotIn("elena_character", disabled_project.loras_enabled)
                self.assertNotIn("elena_character", state.project.loras_enabled)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_changing_lora_strength_persists_stale_state_for_unlocked_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            project_data.loras_enabled = ["watercolor"]
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOne scene.\n\nTwo scenes.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="One scene.",
                        status=VignetteStatus.PREVIEW,
                    ),
                    Vignette(
                        id="v002",
                        chapter=1,
                        index=2,
                        source_text="Two scenes.",
                        status=VignetteStatus.PREVIEW,
                        locked=True,
                    ),
                ],
                chapter_path,
            )
            save_registry(
                {
                    "watercolor": LoraEntry(
                        id="watercolor",
                        display_name="Watercolor",
                        sha256="abc",
                        scope="style",
                    )
                },
                folder,
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            self.assertTrue(state.set_lora_strength("watercolor", 1.25))
            saved = load_vignettes(chapter_path)

        self.assertTrue(state.project.vignettes[0].dirty)
        self.assertFalse(state.project.vignettes[1].dirty)
        self.assertTrue(saved[0].dirty)
        self.assertFalse(saved[1].dirty)
        self.assertIn("1 scene marked stale", state.lora_status)

    def test_app_state_applies_and_saves_bible_analysis_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(
                folder,
                mode="illustrate",
                visual_style="traditional watercolor and ink book illustration",
            )
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text(
                "Chapter 1\n\nCaroline Beaufort went from Lucerne to Geneva.",
                encoding="utf-8",
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            bible = Bible(
                world_setting=WorldSetting(
                    prose_card="A grounded card from the local LLM.",
                    period="period stated by the model",
                    geography="Lucerne and Geneva",
                    art_style="model-inferred style that should not replace the user's choice",
                ),
                characters={
                    "caroline_beaufort": Character(
                        id="caroline_beaufort",
                        display_name="Caroline Beaufort",
                        blurb="A character card from the model.",
                    )
                },
                locations={
                    "lucerne": Location(
                        id="lucerne",
                        display_name="Lucerne",
                        type="town",
                    )
                },
            )
            result = BibleSynthesisResult(
                bible=bible,
                source="llm",
            )

            state._apply_bible_analysis_result(result)
            saved = load_bible(folder)

        self.assertEqual(state.bible_status, "LLM populated")
        self.assertIn("caroline_beaufort", saved.characters)
        self.assertIn("lucerne", saved.locations)
        self.assertEqual(state.selected_character_id, "caroline_beaufort")
        self.assertEqual(saved.world_setting.art_style, "traditional watercolor and ink book illustration")

    def test_app_state_rejects_failed_bible_analysis_without_saving_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nA scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            result = BibleSynthesisResult(bible=Bible(), source="failed", note="model unavailable")

            self.assertFalse(state._apply_bible_analysis_result(result))
            saved = load_bible(folder)

        self.assertEqual(state.bible_status, "analysis failed")
        self.assertEqual(saved.characters, {})
        self.assertEqual(saved.locations, {})
        self.assertIn("model unavailable", state.generation_error or "")

    def test_app_state_load_queues_bible_analysis_before_scene_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Fresh Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="A stranger entered a room.",
                passages=["A stranger entered a room."],
                vignettes=[
                    VignetteView(
                        index=1,
                        source_text="A stranger entered a room.",
                        blurb="",
                        image_prompt="",
                        status="pending",
                        dirty=False,
                        locked=False,
                    )
                ],
                vignette_count=1,
                bible=Bible(),
            )
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="A stranger entered a room.")],
                get_chapter_path(Path(temp_dir), 1),
            )

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state = AppState(project=project, auto_queue_missing=True)

        self.assertEqual(state.bible_status, "Manuscript analysis queued")
        self.assertEqual(state.bible_analysis_progress.fraction, 0.0)
        self.assertEqual(state.bible_analysis_progress.detail, "Waiting for the text model")
        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual(state.generation_queued, set())
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 1)

    def test_visible_analyze_action_opens_bible_and_uses_shared_analysis_path(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Analyze action",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A stranger entered a room.",
            passages=["A stranger entered a room."],
            vignettes=[],
            vignette_count=0,
            bible=Bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        state.right_tool = None

        with patch.object(state, "analyze_bible") as analyze:
            state.analyze_bible_from_ui(start_worker=False)

        self.assertEqual(state.right_tool, "world")
        analyze.assert_called_once_with(force=True, start_worker=False)

    def test_bible_analysis_progress_updates_visible_state_and_never_moves_backward(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Analysis progress",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A stranger entered a room.",
            passages=[],
            vignettes=[],
            vignette_count=0,
            bible=Bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        state.bible_analysis_task_id = "analysis-task"
        state.bible_analysis_progress = ImageProgress(
            "bible_map",
            "Reading manuscript excerpts",
            current=45,
            total=100,
            detail="300/1000 tokens - 20.0 tok/s - ETA up to 35s",
        )
        state.bible_analysis_progress_updates.put(
            (
                "analysis-task",
                ImageProgress(
                    "bible_reduce",
                    "Building the continuity Bible",
                    current=40,
                    total=100,
                    detail="100/500 tokens - 20.0 tok/s - ETA up to 20s",
                ),
            )
        )

        state._drain_bible_analysis_progress_updates()

        self.assertEqual(state.bible_analysis_progress.label, "Building the continuity Bible")
        self.assertEqual(state.bible_analysis_progress.current, 45)
        self.assertIn("ETA up to 20s", state.bible_analysis_progress.detail)
        self.assertEqual(state.bible_status, "Building the continuity Bible")

    def test_analyze_does_not_queue_duplicate_while_analysis_is_active(self) -> None:
        project = NapkinArtProjectView(
            folder=Path(tempfile.gettempdir()),
            name="Analyze deduplication",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A stranger entered a room.",
            passages=["A stranger entered a room."],
            vignettes=[],
            vignette_count=0,
            bible=Bible(),
        )
        state = AppState(project=project, auto_queue_missing=False)
        state.bible_analysis_task_id = "existing-task"

        state.analyze_bible(force=True, start_worker=False)

        self.assertEqual(state.bible_analysis_task_id, "existing-task")
        self.assertIsNone(state.generation_worker)

    def test_bible_analysis_completion_resumes_text_prep_for_all_chapters(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.extend(
                [
                    {"chapter": 1, "title": "Chapter 1", "folder": "ch01"},
                    {"chapter": 2, "title": "Chapter 2", "folder": "ch02"},
                ]
            )
            save_project(project_data, folder)
            (folder / "input.txt").write_text(
                "Chapter 1\n\nFirst scene.\n\nChapter 2\n\nSecond scene.",
                encoding="utf-8",
            )
            save_vignettes(
                [Vignette(id="ch01_v001", chapter=1, index=1, source_text="First scene.")],
                get_chapter_path(folder, 1),
            )
            save_vignettes(
                [Vignette(id="ch02_v001", chapter=2, index=1, source_text="Second scene.")],
                get_chapter_path(folder, 2),
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.auto_queue_missing = True
            state.bible_analysis_task_id = "bible-task"
            result = BibleSynthesisResult(bible=self._minimal_bible(), source="llm")

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state._handle_bible_analysis_worker_result("bible-task", result, None)

        self.assertEqual(state.text_prep_queued, {(1, 0), (2, 0)})
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 3)

    def test_oversegmented_chapter_does_not_auto_queue_generation_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            vignettes = [
                VignetteView(
                    index=index,
                    source_text=f"Scene {index}.",
                    blurb="",
                    image_prompt="",
                    status="pending",
                    dirty=False,
                    locked=False,
                )
                for index in range(1, 26)
            ]
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Oversegmented",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text=" ".join(vignette.source_text for vignette in vignettes),
                passages=[vignette.source_text for vignette in vignettes],
                vignettes=vignettes,
                vignette_count=len(vignettes),
                bible=self._minimal_bible(),
                mode_options={"illustrate": {"target_vignettes_per_chapter": 10}},
            )

            state = AppState(project=project, auto_queue_missing=True)

        self.assertIsNone(state.generation_worker)
        self.assertEqual(state.text_prep_queued, set())
        self.assertEqual(state.generation_queued, set())
        self.assertEqual(state.status, "chapter needs segment")
        self.assertIn("25 saved scenes", state.manuscript_status)

    def test_selecting_vignette_without_image_clears_previous_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            preview_path.write_bytes(b"not loaded in this test")
            project = NapkinArtProjectView(
                folder=folder,
                name="Preview State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First.", "Second."],
                vignettes=[
                    VignetteView(
                        index=1,
                        source_text="First.",
                        blurb="First.",
                        image_prompt="first prompt",
                        status="preview",
                        dirty=False,
                        locked=False,
                        preview_path=preview_path,
                    ),
                    VignetteView(
                        index=2,
                        source_text="Second.",
                        blurb="Second.",
                        image_prompt="second prompt",
                        status="pending",
                        dirty=False,
                        locked=False,
                    ),
                ],
                vignette_count=2,
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.texture = object()  # type: ignore[assignment]

            state.select_passage(1)

        self.assertIsNone(state.generated_image_path)
        self.assertIsNone(state.texture)
        self.assertFalse(state.preview_ready)
        self.assertEqual(state.prompt, "second prompt")

    def test_missing_previews_enqueue_in_background_with_current_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (640, 768), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Queue State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two.", "Three.", "Four."],
                image_gen=ImageGenSettings(
                    steps=21,
                    resolution=(640, 768),
                    sampler="flow_match_euler",
                ),
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                    VignetteView(2, "Two.", "Two.", "two prompt", "pending", False, False),
                    VignetteView(3, "Three.", "Three.", "three prompt", "pending", False, True),
                    VignetteView(4, "Four.", "Four.", "four prompt", "pending", False, False),
                ],
                vignette_count=4,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.select_passage(1)

            state.enqueue_missing_previews(prioritize_current=True, start_worker=False)

        self.assertEqual([job.index for job in state.generation_jobs], [1, 3])
        self.assertEqual([(job.width, job.height, job.steps) for job in state.generation_jobs], [(640, 768, 21), (640, 768, 21)])
        self.assertEqual([job.sampler for job in state.generation_jobs], ["flow_match_euler", "flow_match_euler"])
        self.assertIsNotNone(state.generation_worker)
        self.assertFalse(state.generation_worker.is_running())
        self.assertEqual(state.generation_worker.pending_count(), 3)
        self.assertEqual(project.vignettes[1].status, "queued")
        self.assertEqual(project.vignettes[2].status, "pending")
        self.assertEqual(project.vignettes[3].status, "queued")

    def test_selecting_missing_vignette_prepares_text_for_followups_before_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (640, 768), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Selection Queue State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two.", "Three.", "Four."],
                image_gen=ImageGenSettings(steps=21, resolution=(640, 768)),
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                    VignetteView(2, "Two.", PENDING_SCENE_BLURB, "two prompt", "pending", False, False),
                    VignetteView(3, "Three.", PENDING_SCENE_BLURB, "three prompt", "pending", False, True),
                    VignetteView(4, "Four.", PENDING_SCENE_BLURB, "four prompt", "pending", False, False),
                ],
                vignette_count=4,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.auto_queue_missing = True

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.select_passage(1)
            prep_task_keys = next(iter(state.text_prep_task_keys.values()))
            state.generation_progress_updates.put(
                ((1, 1), ImageProgress("llm_blurb_done", "Scene blurb ready", 2, 4, "Two prepared blurb."))
            )
            state._drain_generation_progress_updates()
            active, queued = state._queue_counts()

        self.assertEqual(state.generation_jobs, [])
        self.assertEqual(state.generation_queued, set())
        self.assertEqual(state.text_prep_queued, {(1, 1), (1, 3)})
        self.assertEqual(prep_task_keys, [(1, 1), (1, 3)])
        self.assertIsNone(active)
        self.assertEqual(queued, 2)
        self.assertEqual(project.vignettes[1].status, "queued")
        self.assertEqual(project.vignettes[2].status, "pending")
        self.assertEqual(project.vignettes[3].status, "queued")
        self.assertEqual(project.vignettes[1].blurb, "Two prepared blurb.")
        self.assertEqual(state.blurb, "Two prepared blurb.")

    def test_low_resolution_preview_is_queued_for_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (384, 384), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Stale Preview State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                image_gen=ImageGenSettings(resolution=(768, 768)),
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.enqueue_missing_previews(prioritize_current=True, start_worker=False)

        self.assertEqual(state.generated_image_path, preview_path)
        self.assertEqual([job.index for job in state.generation_jobs], [0])
        self.assertEqual((state.generation_jobs[0].width, state.generation_jobs[0].height), (768, 768))

    def test_dirty_preview_is_queued_for_refresh_even_at_target_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (512, 512), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Dirty Preview State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                image_gen=ImageGenSettings(resolution=(512, 512)),
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", True, False, preview_path=preview_path),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.enqueue_missing_previews(prioritize_current=True, start_worker=False)

        self.assertEqual([job.index for job in state.generation_jobs], [0])
        self.assertEqual(project.vignettes[0].status, "preview")

    def test_force_generation_replaces_existing_pending_task(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Queue Replace State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "pending", False, False),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state._enqueue_generation(0, start_worker=False)
            key = (1, 0)
            first_task_id = state.generation_task_ids[key]
            first_output_path = state.generation_jobs[0].output_path
            state._enqueue_generation(0, force=True, start_worker=False)
            second_output_path = state.generation_jobs[0].output_path

        self.assertNotEqual(state.generation_task_ids[key], first_task_id)
        self.assertNotEqual(second_output_path, first_output_path)
        self.assertEqual([job.index for job in state.generation_jobs], [0])
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 2)
        self.assertNotIn(first_task_id, state.generation_index_by_task)

    def test_force_generation_preserves_other_pending_queue_items(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Queue Preserve State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two.", "Three."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "pending", False, False),
                    VignetteView(2, "Two.", "Two.", "two prompt", "pending", False, False),
                    VignetteView(3, "Three.", "Three.", "three prompt", "pending", False, False),
                ],
                vignette_count=3,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.enqueue_missing_previews(prioritize_current=True, start_worker=False)
            old_current_task_id = state.generation_task_ids[(1, 0)]
            state._enqueue_generation(0, force=True, front=True, allow_locked=True, start_worker=False)

        self.assertEqual([job.index for job in state.generation_jobs], [0, 1, 2])
        self.assertEqual(state.generation_queued, {(1, 0), (1, 1), (1, 2)})
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 4)
        self.assertNotIn(old_current_task_id, state.generation_index_by_task)
        self.assertEqual(len({job.output_path for job in state.generation_jobs}), 3)

    def test_reroll_reuses_current_prompt_without_llm(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Reroll State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "pending", False, False),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.reroll()

        self.assertEqual(state.seed, 1848)
        self.assertEqual(len(state.generation_jobs), 1)
        self.assertFalse(state.generation_jobs[0].use_llm)
        self.assertTrue(state.generation_jobs[0].preserve_prompt)
        self.assertEqual(state.generation_jobs[0].fallback_prompt, "one prompt")

    def test_regen_with_changed_prompt_reencodes_without_changing_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Changed Prompt State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "One.",
                        "edited prompt",
                        "preview",
                        True,
                        False,
                        last_generated_prompt="old prompt",
                    )
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.regenerate_current()

        self.assertEqual(state.seed, 1847)
        self.assertEqual(len(state.generation_jobs), 1)
        self.assertFalse(state.generation_jobs[0].use_llm)
        self.assertTrue(state.generation_jobs[0].preserve_prompt)
        self.assertEqual(state.generation_jobs[0].fallback_prompt, "edited prompt")

    def test_regen_with_unchanged_prompt_rerolls_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Unchanged Prompt State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "One.",
                        "same prompt",
                        "preview",
                        False,
                        False,
                        last_generated_prompt="same prompt",
                    )
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.regenerate_current()

        self.assertEqual(state.seed, 1848)
        self.assertFalse(state.generation_jobs[0].use_llm)
        self.assertTrue(state.generation_jobs[0].preserve_prompt)

    def test_prompt_edit_marks_only_that_vignette_as_manual(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="One.", image_prompt="one prompt")],
                chapter_path,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Prompt Edit State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.begin_prompt_edit()
            state.prompt_draft = " revised prompt,\nperiod clothing, candlelit room "
            state.accept_prompt_edit()
            saved = load_vignettes(chapter_path)[0]

        self.assertEqual(state.prompt, "revised prompt, period clothing, candlelit room")
        self.assertEqual(project.vignettes[0].image_prompt, "revised prompt, period clothing, candlelit room")
        self.assertTrue(project.vignettes[0].prompt_manual)
        self.assertTrue(project.vignettes[0].dirty)
        self.assertTrue(state.use_llm)
        self.assertFalse(state.prompt_pending)
        self.assertEqual(saved.image_prompt, "revised prompt, period clothing, candlelit room")
        self.assertTrue(saved.prompt_manual)
        self.assertTrue(saved.dirty)

    def test_inflight_text_prep_does_not_replace_a_manual_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="One.",
                        blurb="Old blurb.",
                        image_prompt="manual prompt",
                        prompt_manual=True,
                    )
                ],
                chapter_path,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Manual Prompt Wins",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "Old blurb.",
                        "manual prompt",
                        "preview",
                        False,
                        False,
                        prompt_manual=True,
                    )
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            applied = state._apply_text_prep_result(
                PreviewGenerationResult(
                    index=0,
                    vignette_index=1,
                    chapter_num=1,
                    source_text="One.",
                    prompt="late LLM prompt",
                    blurb="New blurb.",
                    prompt_manual=False,
                    applied_illustration_directions="Focus on action.",
                )
            )
            saved = load_vignettes(chapter_path)[0]

        self.assertTrue(applied)
        self.assertEqual(project.vignettes[0].image_prompt, "manual prompt")
        self.assertTrue(project.vignettes[0].prompt_manual)
        self.assertEqual(project.vignettes[0].blurb, "New blurb.")
        self.assertEqual(saved.image_prompt, "manual prompt")
        self.assertTrue(saved.prompt_manual)
        self.assertEqual(saved.last_applied_illustration_directions, "")

    def test_text_prep_records_the_applied_illustration_directions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            direction = "Focus on mood and the oppressive narrow room."
            save_vignettes(
                [
                    Vignette(
                        id="v001",
                        chapter=1,
                        index=1,
                        source_text="One.",
                        blurb="Old blurb.",
                        image_prompt="old generated prompt",
                    )
                ],
                chapter_path,
            )
            view = VignetteView(
                1,
                "One.",
                "Old blurb.",
                "old generated prompt",
                "preview",
                True,
                False,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Applied Directions",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[view],
                vignette_count=1,
                bible=self._minimal_bible(),
                illustration_directions=direction,
            )
            state = AppState(project=project, auto_queue_missing=False)

            applied = state._apply_text_prep_result(
                PreviewGenerationResult(
                    index=0,
                    vignette_index=1,
                    chapter_num=1,
                    source_text="One.",
                    prompt="new generated prompt",
                    blurb="New blurb.",
                    animation_prompt="A faint light shift.",
                    applied_illustration_directions=direction,
                )
            )
            saved = load_vignettes(chapter_path)[0]

        self.assertTrue(applied)
        self.assertEqual(view.last_applied_illustration_directions, direction)
        self.assertEqual(saved.last_applied_illustration_directions, direction)
        self.assertFalse(state._vignette_needs_text_prep(view))

    def test_negative_prompt_edit_marks_vignette_dirty_and_disables_llm_prompt_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="One.", negative_prompt="old neg")],
                chapter_path,
            )
            project = NapkinArtProjectView(
                folder=folder,
                name="Negative Prompt Edit State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "One.",
                        "one prompt",
                        "preview",
                        False,
                        False,
                        negative_prompt="old neg",
                    ),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.begin_negative_prompt_edit()
            state.negative_prompt_draft = " standing,\nmodern clothing "
            state.accept_negative_prompt_edit()
            saved = load_vignettes(chapter_path)[0]

        self.assertEqual(state.negative_prompt, "standing, modern clothing")
        self.assertEqual(project.vignettes[0].negative_prompt, "standing, modern clothing")
        self.assertTrue(project.vignettes[0].prompt_manual)
        self.assertTrue(project.vignettes[0].dirty)
        self.assertFalse(state.use_llm)
        self.assertFalse(state.negative_prompt_pending)
        self.assertEqual(saved.negative_prompt, "standing, modern clothing")
        self.assertTrue(saved.prompt_manual)
        self.assertTrue(saved.dirty)

    def test_reroll_keeps_current_texture_until_new_preview_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Reroll Texture State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(
                        1,
                        "One.",
                        "One.",
                        "one prompt",
                        "preview",
                        False,
                        False,
                        preview_path=preview_path,
                    ),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True
            texture = Texture(7, 32, 32, preview_path, preview_path.stat().st_mtime_ns)
            state.texture = texture

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.reroll()

        self.assertIs(state.texture, texture)
        self.assertEqual(state.generated_image_path, preview_path)
        self.assertTrue(state.preview_ready)
        self.assertEqual(len(state.generation_jobs), 1)

    def test_texture_refresh_swaps_only_after_new_texture_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Texture Swap State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.texture = Texture(7, 32, 32, preview_path, 0)
            next_texture = Texture(8, 32, 32, preview_path, preview_path.stat().st_mtime_ns)

            with patch("ui.app.load_texture", return_value=next_texture), patch("ui.app.release_texture") as release:
                _refresh_generated_texture(state, state.current_vignette(), browsing_history=False)

        self.assertIs(state.texture, next_texture)
        release.assert_called_once()

    def test_texture_refresh_keeps_old_texture_when_reload_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Texture Failure State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            old_texture = Texture(7, 32, 32, preview_path, 0)
            state.texture = old_texture

            with patch("ui.app.load_texture", side_effect=RuntimeError("GL busy")), patch(
                "ui.app.release_texture"
            ) as release:
                _refresh_generated_texture(state, state.current_vignette(), browsing_history=False)

        self.assertIs(state.texture, old_texture)
        self.assertIsNone(state.generation_error)
        self.assertEqual(state.status, "texture load delayed")
        release.assert_not_called()

    def test_pending_overlay_label_marks_stale_current_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Pending Overlay State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False, preview_path=preview_path),
                ],
                vignette_count=1,
                bible=self._incomplete_bible_for_sanity(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True

            state.reroll()

        self.assertEqual(_pending_image_overlay_label(state, state.current_vignette(), browsing_history=False), "Queued for update")

    def test_texture_refresh_does_not_clear_dirty_overlay_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Dirty Overlay State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", True, False, preview_path=preview_path),
                ],
                vignette_count=1,
            )
            state = AppState(project=project, auto_queue_missing=False)
            next_texture = Texture(8, 32, 32, preview_path, preview_path.stat().st_mtime_ns)

            with patch("ui.app.load_texture", return_value=next_texture):
                _refresh_generated_texture(state, state.current_vignette(), browsing_history=False)

        self.assertTrue(state.current_vignette().dirty)
        self.assertEqual(_pending_image_overlay_label(state, state.current_vignette(), browsing_history=False), "Edited - needs regen")

    def test_regenerate_all_queues_unlocked_vignettes_with_current_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Regen All State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two.", "Three.", "Four."],
                image_gen=ImageGenSettings(steps=19, resolution=(768, 768)),
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "preview", False, False),
                    VignetteView(2, "Two.", "Two.", "two prompt", "preview", False, False),
                    VignetteView(3, "Three.", "Three.", "three prompt", "preview", False, True),
                    VignetteView(4, "Four.", "Four.", "four prompt", "preview", False, False),
                ],
                vignette_count=4,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True
            state.select_passage(1)

            state.regenerate_all_previews(start_worker=False)

        self.assertEqual([job.index for job in state.generation_jobs], [1, 0, 3])
        self.assertTrue(all(job.force for job in state.generation_jobs))
        self.assertEqual([(job.width, job.height, job.steps) for job in state.generation_jobs], [(768, 768, 19)] * 3)
        self.assertIsNotNone(state.generation_worker)
        self.assertFalse(state.generation_worker.is_running())
        self.assertEqual(state.generation_worker.pending_count(), 4)
        self.assertIn("skipped 1 locked", state.status)

    def test_regenerate_all_pauses_for_sanity_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Regen Sanity State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="A short scene.",
                passages=["A short scene."],
                vignettes=[
                    VignetteView(1, "A short scene.", "A short scene.", "short scene", "pending", False, False),
                ],
                vignette_count=1,
                bible=self._incomplete_bible_for_sanity(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.regenerate_all_previews(start_worker=False)

        self.assertTrue(state.show_sanity_modal)
        self.assertFalse(state.pending_sanity_generation)
        self.assertTrue(state.pending_sanity_regen_all)
        self.assertIsNone(state.generation_worker)

    def test_generate_preview_queues_only_selected_vignette(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Single Regen State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["One.", "Two.", "Three."],
                vignettes=[
                    VignetteView(1, "One.", "One.", "one prompt", "pending", False, False),
                    VignetteView(2, "Two.", "Two.", "two prompt", "pending", False, False),
                    VignetteView(3, "Three.", "Three.", "three prompt", "pending", False, False),
                ],
                vignette_count=3,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.sanity_acknowledged = True
            state.select_passage(1)

            with patch("pipeline.worker.BackgroundWorker.start", lambda _worker: None):
                state.generate_preview()

        self.assertEqual([job.index for job in state.generation_jobs], [1])
        self.assertEqual(state.generation_queued, {(1, 1)})
        self.assertEqual(state.text_prep_queued, set())
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 2)
        self.assertEqual(project.vignettes[1].status, "queued")
        self.assertEqual(project.vignettes[0].status, "pending")
        self.assertEqual(project.vignettes[2].status, "pending")

    def test_background_result_updates_selected_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "preview.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Result State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First.", "Second."],
                vignettes=[
                    VignetteView(1, "First.", "First.", "first prompt", "pending", False, False),
                    VignetteView(2, "Second.", "Second.", "second prompt", "pending", False, False),
                ],
                vignette_count=2,
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.select_passage(1)
            state.generation_results.put(
                PreviewGenerationResult(
                    index=1,
                    image_path=preview_path,
                    prompt="generated prompt",
                    negative_prompt="standing, modern clothing",
                    blurb="A quiet painted view of the second scene.",
                    seed=2024,
                    backend_metadata={
                        "prompt_token_count": 530,
                        "prompt_token_limit": 512,
                        "prompt_truncated": True,
                    },
                )
            )

            state.drain_generation_results()
            saved_vignette = load_vignettes(folder / "chapters" / "ch01")[0]

        canonical = folder / "chapters" / "ch01" / "images" / "v002_preview.png"
        self.assertEqual(project.vignettes[1].status, "preview")
        self.assertEqual(project.vignettes[1].image_prompt, "generated prompt")
        self.assertEqual(project.vignettes[1].negative_prompt, "")
        self.assertEqual(project.vignettes[1].prompt_token_count, 530)
        self.assertEqual(project.vignettes[1].prompt_token_limit, 512)
        self.assertTrue(project.vignettes[1].prompt_truncated)
        self.assertEqual(project.vignettes[1].blurb, "A quiet painted view of the second scene.")
        self.assertEqual(project.vignettes[1].preview_path, canonical)
        self.assertEqual(project.vignettes[1].current_version, 0)
        self.assertEqual(project.vignettes[1].versions, [])
        self.assertEqual(project.vignettes[1].seed, 2024)
        self.assertEqual(state.prompt, "generated prompt")
        self.assertEqual(state.blurb, "A quiet painted view of the second scene.")
        self.assertEqual(state.generated_image_path, canonical)
        self.assertTrue(state.preview_ready)
        self.assertIsNone(load_version(folder / "chapters" / "ch01", 2, 1))
        self.assertEqual(saved_vignette.negative_prompt, "")

    def test_save_current_preview_version_promotes_draft_to_numbered_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            preview_path = folder / "draft.png"
            Image.new("RGB", (32, 32), (24, 80, 144)).save(preview_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Save Draft State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First."],
                vignettes=[
                    VignetteView(
                        1,
                        "First.",
                        "Draft blurb.",
                        "draft prompt",
                        "preview",
                        False,
                        False,
                        preview_path=preview_path,
                        seed=99,
                    ),
                ],
                vignette_count=1,
                bible=self._minimal_bible(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            self.assertTrue(state.save_current_preview_version())
            saved_version = load_version(folder / "chapters" / "ch01", 1, 1)
            saved_vignette = load_vignettes(folder / "chapters" / "ch01")[0]

        canonical = folder / "chapters" / "ch01" / "images" / "v001_preview.png"
        self.assertIsNotNone(saved_version)
        self.assertEqual(project.vignettes[0].current_version, 1)
        self.assertEqual(project.vignettes[0].versions, [1])
        self.assertEqual(project.vignettes[0].preview_path, canonical)
        self.assertEqual(saved_vignette.current_version, 1)
        self.assertEqual(saved_vignette.next_version, 2)
        self.assertEqual(saved_version.image_prompt, "draft prompt")
        self.assertEqual(state.status, "saved v1")

    def test_finished_generation_drains_and_clears_final_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Progress State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First."],
                vignettes=[VignetteView(1, "First.", "First.", "first prompt", "generating", False, False)],
                vignette_count=1,
            )
            state = AppState(project=project, auto_queue_missing=False)
            key = (1, 0)
            task_id = "task-1"
            state.active_generation_key = key
            state.generation_queued.add(key)
            state.generation_task_ids[key] = task_id
            state.generation_key_by_task[task_id] = key
            state.generation_index_by_task[task_id] = 0
            state.generation_progress_updates.put((key, ImageProgress("denoise", "Denoising image", 1, 2)))
            state.generation_progress_updates.put((key, ImageProgress("done", "Preview ready", 2, 2)))

            state._mark_generation_finished(task_id, key)

        self.assertNotIn(key, state.generation_queued)
        self.assertNotIn(key, state.generation_progress_by_key)
        self.assertTrue(state.generation_progress_updates.empty())

    def test_progress_for_completed_key_is_discarded(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", "First.", "first prompt", "preview", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        state.generation_progress_updates.put((key, ImageProgress("done", "Preview ready", 1, 1)))

        state._drain_generation_progress_updates()

        self.assertNotIn(key, state.generation_progress_by_key)

    def test_llm_progress_updates_status_text(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", "First.", "first prompt", "queued", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        state.generation_queued.add(key)
        state.active_generation_key = key
        state.generation_progress_updates.put((key, ImageProgress("llm_blurb", "Writing scene blurb", 2, 4)))

        state._drain_generation_progress_updates()

        self.assertEqual(state.status, "vignette 1: Writing scene blurb 2/4")

    def test_token_progress_updates_status_as_percentage(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", "First.", "first prompt", "queued", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        state.generation_queued.add(key)
        state.active_generation_key = key
        state.generation_progress_updates.put(
            (key, ImageProgress("llm_render", "Writing scenes - 304/608 tokens", 52, 100))
        )

        state._drain_generation_progress_updates()

        self.assertEqual(state.status, "vignette 1: Writing scenes - 304/608 tokens 52%")

    def test_task_scoped_progress_updates_status_text(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", "First.", "first prompt", "queued", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        task_id = "task-current"
        state.generation_queued.add(key)
        state.generation_task_ids[key] = task_id
        state.generation_key_by_task[task_id] = key
        state.active_generation_key = key
        state.generation_progress_updates.put(
            (state.generation_epoch, task_id, key, ImageProgress("denoise", "Denoising image", 1, 4))
        )

        state._drain_generation_progress_updates()

        self.assertEqual(state.status, "vignette 1: Denoising image 1/4")
        self.assertIn(key, state.generation_progress_by_key)

    def test_stale_task_progress_is_ignored_after_force_requeue(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", "Current blurb.", "first prompt", "queued", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        current_task_id = "task-current"
        stale_task_id = "task-stale"
        state.generation_queued.add(key)
        state.generation_task_ids[key] = current_task_id
        state.generation_key_by_task[current_task_id] = key
        state.active_generation_key = key
        state.generation_progress_updates.put(
            (
                state.generation_epoch,
                stale_task_id,
                key,
                ImageProgress("llm_blurb_done", "Scene blurb ready", 2, 4, "Stale blurb."),
            )
        )

        state._drain_generation_progress_updates()

        self.assertEqual(project.vignettes[0].blurb, "Current blurb.")
        self.assertNotIn(key, state.generation_progress_by_key)

    def test_stale_worker_result_removes_orphan_preview_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            image_path = folder / "chapters" / "ch01" / "images" / "ui_preview_e0000_q000001_v001.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (24, 80, 144)).save(image_path)
            project = NapkinArtProjectView(
                folder=folder,
                name="Stale Result State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First."],
                vignettes=[VignetteView(1, "First.", "Current blurb.", "first prompt", "queued", False, False)],
                vignette_count=1,
            )
            state = AppState(project=project, auto_queue_missing=False)
            worker = state._ensure_generation_worker()
            worker._results.put(
                WorkerResult(
                    task_id="stale-task",
                    kind="preview",
                    payload=PreviewGenerationResult(
                        index=0,
                        vignette_index=1,
                        chapter_num=1,
                        chapter_folder="ch01",
                        chapter_title="Chapter 1",
                        source_text="First.",
                        image_path=image_path,
                        prompt="stale prompt",
                    ),
                )
            )

            state.drain_generation_results()

        self.assertFalse(image_path.exists())

    def test_llm_blurb_done_progress_updates_scene_blurb(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[
                VignetteView(1, "First.", PENDING_SCENE_BLURB, "first prompt", "queued", False, False)
            ],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        state.generation_queued.add(key)
        state.active_generation_key = key
        state.generation_progress_updates.put(
            (key, ImageProgress("llm_blurb_done", "Scene blurb ready", 2, 4, "A generated scene blurb."))
        )

        state._drain_generation_progress_updates()

        self.assertEqual(project.vignettes[0].blurb, "A generated scene blurb.")
        self.assertEqual(state.blurb, "A generated scene blurb.")
        self.assertEqual(state.blurb_draft, "A generated scene blurb.")
        self.assertEqual(state.status, "vignette 1: Scene blurb ready 2/4")

    def test_pending_blurb_display_reflects_active_llm_phase(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Progress State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[
                VignetteView(1, "First.", PENDING_SCENE_BLURB, "first prompt", "queued", False, False)
            ],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        key = (1, 0)
        state.generation_progress_by_key[key] = ImageProgress("llm_blurb", "Writing scene blurb", 2, 4)

        self.assertEqual(_scene_blurb_display_text(state, project.vignettes[0]), "Writing scene blurb...")

    def test_schema_placeholder_blurb_displays_as_pending(self) -> None:
        placeholder = "One or two natural prose sentences describing the visible illustrated moment."
        project = NapkinArtProjectView(
            folder=Path("project"),
            name="Placeholder State",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="",
            passages=["First."],
            vignettes=[VignetteView(1, "First.", placeholder, "first prompt", "preview", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)

        self.assertEqual(_scene_blurb_display_text(state, project.vignettes[0]), PENDING_SCENE_BLURB)

    def test_clear_current_vignette_removes_versions_and_can_queue_regen(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            chapter_path = folder / "chapters" / "ch01"
            saved = Vignette(
                id="v001",
                chapter=1,
                index=1,
                source_text="First.",
                blurb="First blurb.",
                image_prompt="first prompt",
                seed=77,
            )
            save_version(saved, Image.new("RGB", (32, 32), (120, 40, 60)), chapter_path, is_preview=True)
            save_vignettes([saved], chapter_path)
            preview_path = folder / "chapters" / "ch01" / "images" / "v001_preview.png"
            project = NapkinArtProjectView(
                folder=folder,
                name="Clear State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="",
                passages=["First."],
                vignettes=[
                    VignetteView(
                        index=1,
                        source_text="First.",
                        blurb="First blurb.",
                        image_prompt="first prompt",
                        status="preview",
                        dirty=False,
                        locked=False,
                        preview_path=preview_path,
                        current_version=1,
                        next_version=2,
                        seed=77,
                        versions=[1],
                    )
                ],
                vignette_count=1,
                bible=self._incomplete_bible_for_sanity(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.clear_current_vignette(regenerate=True, start_worker=False)

            saved_after = load_vignettes(chapter_path)[0]

        self.assertEqual(saved_after.status, VignetteStatus.PENDING)
        self.assertIsNone(saved_after.preview_path)
        self.assertEqual(saved_after.current_version, 0)
        self.assertEqual(saved_after.next_version, 1)
        self.assertEqual(list_versions(chapter_path, 1), [])
        self.assertFalse(preview_path.exists())
        self.assertEqual(project.vignettes[0].status, "queued")
        self.assertEqual(project.vignettes[0].versions, [])
        self.assertFalse(state.preview_ready)
        self.assertEqual([job.index for job in state.generation_jobs], [0])
        self.assertIsNotNone(state.generation_worker)
        self.assertEqual(state.generation_worker.pending_count(), 1)

    def test_generate_preview_pauses_for_sanity_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            project = NapkinArtProjectView(
                folder=folder,
                name="Sanity State",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="A short scene.",
                passages=["A short scene."],
                vignettes=[
                    VignetteView(
                        index=1,
                        source_text="A short scene.",
                        blurb="A short scene.",
                        image_prompt="short scene, painterly illustration, soft light",
                        status="pending",
                        dirty=False,
                        locked=False,
                    )
                ],
                vignette_count=1,
                bible=self._incomplete_bible_for_sanity(),
            )
            state = AppState(project=project, auto_queue_missing=False)

            state.generate_preview()

        self.assertTrue(state.show_sanity_modal)
        self.assertTrue(state.pending_sanity_generation)
        self.assertEqual({flag.code for flag in state.sanity_flags}, {"missing_world_setting", "no_named_characters"})
        self.assertIsNone(state.generation_worker)

    def test_apply_manuscript_draft_saves_and_resets_vignettes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.manuscript_draft = "Chapter 1\n\nFirst new scene.\n\nSecond new scene."

            with patch(
                "ui.app.segment_chapter_passages",
                return_value=VignetteSegmentationResult(
                    ["First new scene.", "Second new scene."],
                    source="llm",
                ),
            ) as segment:
                self.assertTrue(state.apply_manuscript_draft(start_worker=False))
                segment.assert_not_called()
                self._run_next_worker_task(state)
            saved_vignettes = load_vignettes(get_chapter_path(folder, 1))

            segment.assert_called_once_with(
                state.manuscript_draft,
                "Chapter 1",
                is_storyboard=False,
                use_llm=True,
                target_count=state.target_vignettes_per_chapter,
                illustration_directions="",
            )
            self.assertEqual((folder / "input.txt").read_text(encoding="utf-8").strip(), state.manuscript_draft)
            self.assertEqual(state.project.passages, ["First new scene.", "Second new scene."])
            self.assertEqual(state.project.vignette_count, 2)
            self.assertEqual([vignette.source_text for vignette in saved_vignettes], ["First new scene.", "Second new scene."])
            self.assertEqual(saved_vignettes[0].status, VignetteStatus.PENDING)
            self.assertEqual(state.manuscript_status, "2 LLM vignettes")
            self.assertFalse(state.preview_ready)
            self.assertTrue(state.show_cover_page)

    def test_resegment_current_chapter_saves_pending_vignettes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            with patch(
                "ui.app.segment_chapter_passages",
                return_value=VignetteSegmentationResult(["First stable scene.", "Second stable scene."], source="llm"),
            ) as segment:
                self.assertTrue(state.resegment_current_chapter(force=True, start_worker=False))
                segment.assert_not_called()
                self.assertEqual(state.project.passages, [])
                self.assertEqual(state.project.vignettes, [])
                self.assertEqual(state.project.vignette_count, 0)
                self.assertFalse((get_chapter_path(folder, 1) / "vignettes.json").exists())
                self.assertEqual(state.current_vignette().status, "segmenting")
                self._run_next_worker_task(state)

            saved_vignettes = load_vignettes(get_chapter_path(folder, 1))
            segment.assert_called_once_with(
                "Chapter 1\n\nOld scene.",
                "Chapter 1",
                is_storyboard=False,
                use_llm=True,
                target_count=state.target_vignettes_per_chapter,
                illustration_directions="",
            )
            self.assertEqual(state.project.passages, ["First stable scene.", "Second stable scene."])
            self.assertEqual([vignette.source_text for vignette in saved_vignettes], state.project.passages)
            self.assertEqual(saved_vignettes[0].status, VignetteStatus.PENDING)
            self.assertEqual(state.manuscript_status, "2 LLM vignettes")
            self.assertEqual(state.status, "chapter segmented")

    def test_scene_target_setting_persists_to_project_options(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            state.set_target_vignettes_per_chapter(14)
            saved = load_project(folder)

        self.assertEqual(state.target_vignettes_per_chapter, 14)
        self.assertEqual(saved.mode_options["illustrate"]["target_vignettes_per_chapter"], 14)
        self.assertEqual(state.manuscript_status, "scene target saved")

    def test_generation_options_persist_to_project(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nA scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            state.set_generation_steps(18)
            state.set_generation_resolution(768, 768)
            state.set_generation_sampler("flow_match_euler")
            saved = load_project(folder)

        self.assertEqual(state.project.image_gen.steps, 18)
        self.assertEqual(state.project.image_gen.resolution, (768, 768))
        self.assertEqual(saved.image_gen.steps, 18)
        self.assertEqual(saved.image_gen.resolution, (768, 768))
        self.assertEqual(state.project.image_gen.sampler, "flow_match_euler")
        self.assertEqual(saved.image_gen.sampler, "flow_match_euler")

    def test_generation_step_control_clamps_to_supported_range(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            save_project(project_data, folder)
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            state.set_generation_steps(500)
            saved = load_project(folder)

        self.assertEqual(state.project.image_gen.steps, 50)
        self.assertEqual(saved.image_gen.steps, 50)

    def test_largest_generation_preset_stays_below_two_megapixels(self) -> None:
        from pipeline.preview_pipeline import scene_resolution_for_aspect
        from ui.app import GENERATION_RESOLUTION_PRESETS

        largest = GENERATION_RESOLUTION_PRESETS[-1]
        portrait = scene_resolution_for_aspect(*largest, "portrait")
        landscape = scene_resolution_for_aspect(*largest, "landscape")

        self.assertEqual(largest, (1280, 1280))
        self.assertEqual(portrait, (1200, 1600))
        self.assertEqual(landscape, (1600, 1200))
        self.assertLessEqual(portrait[0] * portrait[1], 2_000_000)
        self.assertLessEqual(landscape[0] * landscape[1], 2_000_000)

    def test_segment_click_confirms_then_clears_scenes_queue_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            saved = Vignette(id="v001", chapter=1, index=1, source_text="Old scene.", image_prompt="old prompt")
            save_vignettes([saved], chapter_path)
            save_version(saved, Image.new("RGB", (32, 32), (120, 40, 60)), chapter_path, is_preview=True)
            save_vignettes([saved], chapter_path)
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.sanity_acknowledged = True
            state._enqueue_generation(0, force=True, start_worker=False)

            with patch(
                "ui.app.segment_chapter_passages",
                return_value=VignetteSegmentationResult(["Fresh scene."], source="llm"),
            ) as segment:
                self.assertFalse(state.request_resegment_current_chapter(start_worker=False))
                segment.assert_not_called()
                self.assertTrue(state.show_resegment_confirmation)
                self.assertIn("saved scene prompts or summaries", state.resegment_confirmation_reasons)
                self.assertIn("generated images or saved versions", state.resegment_confirmation_reasons)
                self.assertTrue((chapter_path / "vignettes.json").exists())
                self.assertTrue((chapter_path / "images").exists())
                self.assertTrue(state.generation_queued)

                self.assertTrue(state.confirm_resegment_current_chapter(start_worker=False))
                segment.assert_not_called()
                self.assertFalse(state.show_resegment_confirmation)
                self.assertFalse((chapter_path / "vignettes.json").exists())
                self.assertFalse((chapter_path / "images").exists())
                self.assertEqual(state.project.passages, [])
                self.assertEqual(state.project.vignettes, [])
                self.assertEqual(state.project.vignette_count, 0)
                self.assertEqual(state.prompt, "")
                self.assertEqual(state.negative_prompt, "")
                self.assertEqual(state.blurb, PENDING_SCENE_BLURB)
                self.assertFalse(state.generation_queued)
                self.assertEqual(state.generation_jobs, [])
                self.assertEqual(state.generation_worker.pending_count(), 1)
                self._run_next_worker_task(state)

            saved_after = load_vignettes(chapter_path)
            self.assertEqual([vignette.source_text for vignette in saved_after], ["Fresh scene."])
            self.assertEqual(saved_after[0].status, VignetteStatus.PENDING)
            self.assertFalse((chapter_path / "images").exists())
            self.assertFalse(state.generation_queued)
            self.assertEqual(state.generation_jobs, [])
            self.assertEqual(state.generation_worker.pending_count(), 0)
            self.assertEqual(state.project.vignette_count, 1)
            self.assertEqual(state.manuscript_status, "1 LLM vignettes")

    def test_segment_prompt_only_confirmation_can_be_canceled(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Old scene.", image_prompt="saved prompt")],
                chapter_path,
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)

            self.assertFalse(state.request_resegment_current_chapter(start_worker=False))
            self.assertTrue(state.show_resegment_confirmation)
            self.assertEqual(state.resegment_confirmation_reasons, ["saved scene prompts or summaries"])

            state.cancel_resegment_confirmation()

            self.assertFalse(state.show_resegment_confirmation)
            self.assertTrue((chapter_path / "vignettes.json").exists())
            self.assertEqual(state.project.vignette_count, 1)
            self.assertEqual(state.status, "segment canceled")

    def test_segment_without_prompt_or_image_skips_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nUnprepared scene.", encoding="utf-8")
            chapter_path = get_chapter_path(folder, 1)
            save_vignettes(
                [Vignette(id="v001", chapter=1, index=1, source_text="Unprepared scene.", image_prompt="")],
                chapter_path,
            )
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            vignette = state.project.vignettes[0]
            vignette.image_prompt = ""
            vignette.blurb = PENDING_SCENE_BLURB

            self.assertTrue(state.request_resegment_current_chapter(start_worker=False))

            self.assertFalse(state.show_resegment_confirmation)
            self.assertFalse((chapter_path / "vignettes.json").exists())
            self.assertEqual(state.project.vignettes, [])
            self.assertEqual(state.generation_worker.pending_count(), 1)

    def test_resegment_does_not_start_text_prep_or_image_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir) / "ui_project"
            project_data = init_project_folder(folder, mode="illustrate")
            project_data.chapter_map.append({"chapter": 1, "title": "Chapter 1", "folder": "ch01"})
            save_project(project_data, folder)
            (folder / "input.txt").write_text("Chapter 1\n\nOld scene.", encoding="utf-8")
            state = AppState(project=load_project_view(folder), auto_queue_missing=False)
            state.auto_queue_missing = True

            with patch(
                "ui.app.segment_chapter_passages",
                return_value=VignetteSegmentationResult(["Fresh scene."], source="llm"),
            ), patch.object(state, "_enqueue_chapter_text_prep") as enqueue:
                self.assertTrue(state.resegment_current_chapter(force=True, start_worker=False))
                self._run_next_worker_task(state)

            enqueue.assert_not_called()
            self.assertEqual(state.text_prep_queued, set())
            self.assertEqual(state.generation_queued, set())

    def test_apply_model_settings_treats_safetensors_image_path_as_fp8_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                checkpoint = Path(temp_dir) / "snofs_v14_distilled_fp8.safetensors"
                checkpoint.write_bytes(b"fake checkpoint")
                project = NapkinArtProjectView(
                    folder=Path(temp_dir),
                    name="Model Settings",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="A scene.",
                    passages=["A scene."],
                    vignettes=[
                        VignetteView(
                            index=1,
                            source_text="A scene.",
                            blurb="A scene.",
                            image_prompt="scene",
                            status="pending",
                            dirty=False,
                            locked=False,
                        )
                    ],
                    vignette_count=1,
                )
                state = AppState(project=project, auto_queue_missing=False)
                state.model_llm_backend = "llama_cpp"
                state.model_llm_path = "~/.napkin-art/models/llm/qwen2.5-0.5b-instruct-q2_k.gguf"
                state.model_llm_n_ctx = 2048
                state.model_llm_n_gpu_layers = 0
                state.model_image_backend = "flux2_klein_layerwise_fp8_local"
                state.model_image_path = str(checkpoint)
                state.model_transformer_path = ""

                with (
                    patch("pipeline.generation.reset_backend_cache") as reset_image,
                    patch("pipeline.llm.reset_text_llm_cache") as reset_text,
                    patch("pipeline.flux2_qwen_runtime.reset_shared_flux2_qwen_runtime") as reset_shared,
                    patch("pipeline.generation.preload_shared_flux2_qwen_pipeline") as preload,
                ):
                    self.assertTrue(state.apply_model_settings())
                saved = load_global_config()

                self.assertEqual(saved.image_backend.type, "flux2_klein_fp8_local")
                self.assertEqual(saved.image_backend.model_path, str(checkpoint))
                self.assertIn("Restart Napkin Art", state.model_status)
                reset_image.assert_not_called()
                reset_text.assert_not_called()
                reset_shared.assert_not_called()
                preload.assert_not_called()
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_apply_model_settings_keeps_sdxl_safetensors_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                checkpoint = Path(temp_dir) / "Illustrious-XL-v2.0.safetensors"
                checkpoint.write_bytes(b"fake checkpoint")
                project = NapkinArtProjectView(
                    folder=Path(temp_dir),
                    name="Model Settings",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="A scene.",
                    passages=["A scene."],
                    vignettes=[
                        VignetteView(
                            index=1,
                            source_text="A scene.",
                            blurb="A scene.",
                            image_prompt="scene",
                            status="pending",
                            dirty=False,
                            locked=False,
                        )
                    ],
                    vignette_count=1,
                )
                state = AppState(project=project, auto_queue_missing=False)
                state.model_llm_backend = "llama_cpp"
                state.model_llm_path = "~/.napkin-art/models/llm/qwen2.5-0.5b-instruct-q2_k.gguf"
                state.model_llm_n_ctx = 2048
                state.model_llm_n_gpu_layers = 0
                state.model_image_backend = "sdxl_local"
                state.model_image_path = str(checkpoint)
                state.model_transformer_path = ""

                self.assertTrue(state.apply_model_settings())
                saved = load_global_config()

                self.assertEqual(saved.image_backend.type, "sdxl_local")
                self.assertEqual(saved.image_backend.model_path, str(checkpoint))
                self.assertIn("Restart Napkin Art", state.model_status)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_image_quality_shortcut_applies_expected_model_preset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "home")
            try:
                project = NapkinArtProjectView(
                    folder=Path(temp_dir),
                    name="Model Settings",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="A scene.",
                    passages=["A scene."],
                    vignettes=[
                        VignetteView(
                            index=1,
                            source_text="A scene.",
                            blurb="A scene.",
                            image_prompt="scene",
                            status="pending",
                            dirty=False,
                            locked=False,
                        )
                    ],
                    vignette_count=1,
                )
                state = AppState(project=project, auto_queue_missing=False)
                state.model_llm_backend = "llama_cpp"
                state.model_llm_path = "~/.napkin-art/models/llm/qwen2.5-3b-instruct-q4_k_m.gguf"
                state.model_llm_n_ctx = 4096
                state.model_llm_n_gpu_layers = 0

                state.select_image_quality_preset("low")
                self.assertEqual(state.model_image_quality_key, "low")
                self.assertEqual(state.model_image_key, "flux2-klein-4b-int8")
                self.assertEqual(state.model_image_backend, SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND)
                self.assertEqual(state.model_llm_key, "flux2-qwen3-4b-shared-int8")
                self.assertEqual(state.model_llm_backend, SHARED_FLUX2_QWEN_LLM_BACKEND)
                self.assertEqual(state.model_llm_n_ctx, 4096)
                self.assertTrue(state.apply_model_settings())
                saved = load_global_config()

                self.assertEqual(saved.image_backend.type, SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND)
                self.assertEqual(saved.image_backend.model_path, "~/.napkin-art/models/flux2-klein-4b-int8")
                self.assertEqual(saved.image_backend.transformer_path, "~/.napkin-art/models/flux2-klein-4b-components")
                self.assertEqual(saved.llm.model_path, "~/.napkin-art/models/flux2-klein-4b-int8")
                self.assertEqual(saved.pipeline_key, "flux2-klein-4b-qwen3-4b-int8")
                self.assertEqual(state.backend_label, "Low - FLUX.2 4B + Qwen3 4B")

                state.select_image_quality_preset("high")
                self.assertEqual(state.model_image_quality_key, "high")
                self.assertEqual(state.model_image_key, "flux2-klein-base-9b-shared-qwen")
                self.assertEqual(state.model_image_backend, SHARED_FLUX2_QWEN_IMAGE_BACKEND)
                self.assertEqual(state.model_llm_key, "flux2-qwen3-8b-shared")
                self.assertEqual(state.model_llm_backend, SHARED_FLUX2_QWEN_LLM_BACKEND)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_pipeline_selection_updates_text_and_image_as_one_unit(self) -> None:
        project = NapkinArtProjectView(
            folder=Path.cwd(),
            name="Pipeline Settings",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A scene.",
            passages=["A scene."],
            vignettes=[VignetteView(1, "A scene.", "A scene.", "scene", "pending", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)

        state.select_generation_pipeline_preset("flux2-klein-base-9b-qwen3-8b-fp8")

        self.assertEqual(state.model_pipeline_key, "flux2-klein-base-9b-qwen3-8b-fp8")
        self.assertEqual(state.model_llm_key, "flux2-qwen3-8b-shared")
        self.assertEqual(state.model_llm_n_ctx, 16384)
        self.assertEqual(state.model_image_key, "flux2-klein-base-9b-shared-qwen")
        self.assertEqual(state.model_image_quality_key, "high")

    def test_pipeline_health_task_checks_text_and_generates_real_image(self) -> None:
        project = NapkinArtProjectView(
            folder=Path.cwd(),
            name="Pipeline Test",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="A scene.",
            passages=["A scene."],
            vignettes=[VignetteView(1, "A scene.", "A scene.", "scene", "pending", False, False)],
            vignette_count=1,
        )
        state = AppState(project=project, auto_queue_missing=False)
        config = GlobalConfig()
        fake_stats = type("Stats", (), {"tokens_per_second": 91.5})()
        fake_llm = type(
            "FakeLlm",
            (),
            {
                "last_completion_stats": fake_stats,
                "complete": lambda self, *args, **kwargs: (
                    '{"subject":"red fox","object":"brass key","setting":"snowy stone bridge"}'
                ),
            },
        )()

        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = temp_dir
            try:
                def generate_test_image(**kwargs: object) -> Path:
                    output_path = Path(kwargs["output_path"])
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (512, 512), (80, 120, 180)).save(output_path)
                    callback = kwargs.get("progress_callback")
                    if callable(callback):
                        callback(ImageProgress("done", "Preview saved", 1, 1))
                    return output_path

                task = WorkerTask(
                    kind="pipeline_health_test",
                    payload={"pipeline_key": "flux2-klein-base-9b-qwen3-8b-fp8"},
                )
                with (
                    patch("pipeline.model_lifecycle.runtime_config", return_value=config),
                    patch("pipeline.llm.cached_text_llm", return_value=fake_llm),
                    patch("pipeline.generation.generate_preview_to_file", side_effect=generate_test_image) as generate,
                ):
                    result = state._run_pipeline_health_test_task(task)

                self.assertIsInstance(result, PipelineHealthTestResult)
                self.assertEqual(result.text_tokens_per_second, 91.5)
                self.assertEqual(result.image_stats["size"], (512, 512))
                self.assertTrue(result.image_path.is_file())
                self.assertEqual(generate.call_args.kwargs["steps"], 8)
                self.assertEqual(generate.call_args.kwargs["width"], 512)
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_pipeline_health_request_queues_only_the_active_resident_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = temp_dir
            try:
                project = NapkinArtProjectView(
                    folder=Path(temp_dir),
                    name="Pipeline Test",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="A scene.",
                    passages=["A scene."],
                    vignettes=[VignetteView(1, "A scene.", "A scene.", "scene", "pending", False, False)],
                    vignette_count=1,
                )
                state = AppState(project=project, auto_queue_missing=False)
                worker = state._ensure_generation_worker()
                config = GlobalConfig()
                with (
                    patch("pipeline.model_lifecycle.runtime_config", return_value=config),
                    patch("pipeline.model_lifecycle.lifecycle_state", return_value="resident"),
                    patch.object(worker, "start") as start,
                ):
                    self.assertTrue(state.request_pipeline_health_test())

                self.assertEqual(worker.pending_count(), 1)
                self.assertIsNotNone(state.pipeline_test_task_id)
                start.assert_called_once_with()
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

    def test_passage_prompt_and_preview_are_deterministic(self) -> None:
        passages = split_passages("Chapter 1\n\nA passage about Geneva.")
        prompt = passage_prompt(passages[0])
        first = preview_spec(prompt, 1847)
        second = preview_spec(prompt, 1847)
        other = preview_spec(prompt, 1848)

        self.assertIn("Geneva", prompt)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertNotIn("Chapter 1", passage_prompt("A passage without known anchors."))
        self.assertNotIn("Frankenstein", prompt)
        self.assertNotIn("early nineteenth-century", passage_prompt("A passage without known anchors."))

    def test_passage_prompt_fallback_is_scene_direction_not_keyword_tags(self) -> None:
        prompt = passage_prompt(
            "My father had filled several public situations with honour and reputation. "
            "He was respected by all who knew him for his integrity and indefatigable "
            "attention to public business."
        )

        self.assertIn("reviewing public papers", prompt)
        self.assertIn("visible body language", prompt)
        self.assertIn("grounded in the source text", prompt)
        self.assertNotIn("early 19th century", prompt)
        self.assertNotIn("Genevese", prompt)

    def test_pending_unmanual_prompt_is_labeled_as_draft(self) -> None:
        pending = VignetteView(1, "First.", "First.", "first prompt", "pending", False, False)
        preview = VignetteView(1, "First.", "First.", "first prompt", "preview", False, False)
        manual = VignetteView(1, "First.", "First.", "first prompt", "pending", False, False, prompt_manual=True)

        self.assertEqual(_image_prompt_label(pending, has_image=False), "Draft positive prompt")
        self.assertEqual(_image_prompt_label(preview, has_image=False), "Positive prompt")
        self.assertEqual(_image_prompt_label(manual, has_image=False), "Positive prompt")

    def test_normalize_image_prompt_trims_quotes_and_length(self) -> None:
        prompt = normalize_image_prompt('"one, two, two, three, four"', max_phrases=3)
        self.assertEqual(prompt, "one, two, three")

    def test_scene_blurb_helpers_keep_blurb_distinct_from_source_text(self) -> None:
        source = "I am by birth a Genevese, and my family is one of the most distinguished of that republic."
        prompt = passage_prompt(source)
        blurb = fallback_scene_blurb(source, prompt)

        self.assertNotEqual(blurb, source)
        self.assertIn("image centers on", blurb.lower())
        self.assertFalse(is_usable_scene_blurb(blurb, source))
        self.assertTrue(
            is_usable_scene_blurb(
                "A Genevese narrator stands with his distinguished family inside their period home.",
                source,
            )
        )
        self.assertFalse(is_usable_scene_blurb(source, source))
        self.assertEqual(normalize_scene_blurb("Blurb: a moonlit study"), "a moonlit study.")

    def test_rejects_echoed_prose_as_image_prompt(self) -> None:
        source = "I am by birth a Genevese, and my family is one of the most distinguished of that republic."
        self.assertFalse(is_usable_image_prompt(source, source))
        self.assertTrue(
            is_usable_image_prompt(
                "Geneva family interior, early 19th century clothing, painterly illustration, muted colors",
                source,
            )
        )


if __name__ == "__main__":
    unittest.main()

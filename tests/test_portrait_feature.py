from __future__ import annotations

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from bible.bible import Bible, Character, WorldSetting, load_bible
from bible.project import ImageGenSettings
from bible.vignette import Vignette, load_vignettes, save_vignettes
from models.config import GlobalConfig, ImageBackendConfig
from pipeline.backends.flux_local import FluxLocalBackend
from pipeline.generation import _generate_preview_to_file_inprocess, effective_prompt_for_backend
from pipeline.image_backend import ImageRequest
from pipeline.portrait import (
    PORTRAIT_COUNT,
    PORTRAIT_SIZE,
    PortraitGenerationJob,
    PortraitBatchGenerationJob,
    approve_portrait,
    generate_portrait_batch,
    generate_portrait_candidates,
    resolve_character_portraits,
)
from pipeline.preview_pipeline import run_preview_pipeline
from ui.app import AppState, _scene_portrait_references
from ui.app_state import ChapterView, NapkinArtProjectView, VignetteView


class _RecordingBackend:
    def __init__(self) -> None:
        self.requests: list[ImageRequest] = []
        self.last_metadata: dict[str, object] = {}

    def generate(self, request: ImageRequest) -> Image.Image:
        self.requests.append(request)
        assert request.output_path is not None
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (request.width, request.height), (30, 40, 50)).save(request.output_path)
        return Image.open(request.output_path).copy()


class _ReferencePipe:
    text_encoder = object()

    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def __call__(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return type("FluxResult", (), {"images": [Image.new("RGB", (8, 8), (30, 40, 50))]})()


class PortraitFeatureTests(unittest.TestCase):
    def test_face_portrait_prompt_does_not_receive_full_body_anatomy_instruction(self) -> None:
        prompt = "Square character identity reference portrait, very tight face crop."

        effective = effective_prompt_for_backend(prompt, "flux2_klein_local")

        self.assertEqual(effective, prompt)
        self.assertNotIn("complete bodies", effective)

    def test_portrait_batch_generates_four_small_face_options(self) -> None:
        calls: list[dict[str, object]] = []

        def fake_generate(**kwargs: object) -> Path:
            calls.append(kwargs)
            path = Path(kwargs["output_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (PORTRAIT_SIZE, PORTRAIT_SIZE), (20, 30, 40)).save(path)
            return path

        with tempfile.TemporaryDirectory() as temp_dir:
            job = PortraitGenerationJob(
                project_folder=Path(temp_dir),
                character_id="elena",
                display_name="Elena",
                blurb="A sharp-eyed investigator with a black bob.",
                prompt_tokens="winged eyeliner, cheek scar",
                style_context="hand-painted gouache, muted ochre and slate-blue palette",
                seed=17,
            )
            with patch("pipeline.portrait.generate_preview_to_file", side_effect=fake_generate):
                result = generate_portrait_candidates(job)

        self.assertEqual(len(result.candidate_paths), PORTRAIT_COUNT)
        self.assertEqual(len(calls), PORTRAIT_COUNT)
        self.assertTrue(all(call["width"] == PORTRAIT_SIZE for call in calls))
        self.assertTrue(all(call["height"] == PORTRAIT_SIZE for call in calls))
        self.assertTrue(all(call["steps"] == 25 for call in calls))
        self.assertTrue(all(call["sampler"] == "res_multistep" for call in calls))
        self.assertIn("winged eyeliner", result.prompt)
        self.assertIn("hand-painted gouache", result.prompt)
        self.assertIn("muted ochre and slate-blue palette", result.prompt)
        self.assertEqual([call["seed"] for call in calls], [17, 9990, 19963, 29936])

    def test_portrait_job_uses_project_generation_quality(self) -> None:
        calls: list[dict[str, object]] = []

        def fake_generate(**kwargs: object) -> Path:
            calls.append(kwargs)
            path = Path(kwargs["output_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (20, 30, 40)).save(path)
            return path

        with tempfile.TemporaryDirectory() as temp_dir:
            job = PortraitGenerationJob(
                project_folder=Path(temp_dir),
                character_id="elena",
                display_name="Elena",
                count=1,
                steps=18,
                sampler="flow_match_euler",
            )
            with patch("pipeline.portrait.generate_preview_to_file", side_effect=fake_generate):
                generate_portrait_candidates(job)

        self.assertEqual(calls[0]["steps"], 18)
        self.assertEqual((calls[0]["width"], calls[0]["height"]), (128, 128))
        self.assertEqual(calls[0]["sampler"], "flow_match_euler")

    def test_automatic_batch_generates_and_promotes_one_portrait_per_character(self) -> None:
        def fake_generate(**kwargs: object) -> Path:
            path = Path(kwargs["output_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (PORTRAIT_SIZE, PORTRAIT_SIZE), (20, 30, 40)).save(path)
            return path

        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            batch = PortraitBatchGenerationJob(
                jobs=[
                    PortraitGenerationJob(project, "elena", "Elena", prompt_tokens="black bob", count=1),
                    PortraitGenerationJob(project, "victor", "Victor", prompt_tokens="gray eyes", count=1),
                ]
            )
            with patch("pipeline.portrait.generate_preview_to_file", side_effect=fake_generate):
                result = generate_portrait_batch(batch)

            self.assertEqual(result.errors, [])
            self.assertEqual(len(result.results), 2)
            self.assertTrue((project / "characters" / "elena_portrait.png").is_file())
            self.assertTrue((project / "characters" / "victor_portrait.png").is_file())
            self.assertTrue(all(len(item.candidate_paths) == 1 for item in result.results))
            unresolved_bible = Bible(characters={"elena": Character(id="elena", display_name="Elena")})
            references = resolve_character_portraits(unresolved_bible, "Elena enters.", ["elena"], project)
            self.assertEqual(references, [("Elena", project / "characters" / "elena_portrait.png")])

    def test_scene_queue_puts_missing_portrait_batch_before_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            view = VignetteView(
                1,
                "Elena enters the archive.",
                "Elena enters.",
                "Elena enters an archive in a medium shot.",
                "pending",
                True,
                False,
                entities_present=["elena"],
            )
            chapter = ChapterView(1, "Chapter 1", "ch01", [view.source_text], [view])
            character = Character(
                id="elena",
                display_name="Elena",
                approximate_age="early 30s",
                race_or_ethnicity="Latina",
                skin_tone="warm olive skin",
                hair="dark brown shoulder-length wavy hair",
                eye_color="hazel",
                facial_features="heart-shaped face, straight brows, beauty mark under right eye",
            )
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Automatic Portrait Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text=view.source_text,
                passages=[view.source_text],
                vignettes=[view],
                vignette_count=1,
                bible=Bible(characters={"elena": character}),
                chapters=[chapter],
            )
            state = AppState(project=project, auto_queue_missing=False)
            state._enqueue_generation(0, start_worker=False, use_llm=False)
            self.assertIsNotNone(state.generation_worker)
            first = state.generation_worker._tasks.get_nowait()
            second = state.generation_worker._tasks.get_nowait()
            state.generation_worker._tasks.task_done()
            state.generation_worker._tasks.task_done()

        self.assertEqual(first.task.kind, "portrait_batch_generation")
        self.assertEqual(second.task.kind, "preview")
        portrait_job = first.task.payload["job"].jobs[0]
        self.assertEqual(portrait_job.count, 1)
        self.assertIn("dark brown shoulder-length wavy hair", portrait_job.prompt_tokens)
        self.assertIn("hazel eyes", portrait_job.prompt_tokens)

    def test_in_app_portrait_job_uses_project_scene_style_and_palette(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Styled Portrait Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="Elena waits.",
                passages=["Elena waits."],
                vignettes=[VignetteView(1, "Elena waits.", "Elena waits.", "prompt", "pending", False, False)],
                vignette_count=1,
                image_gen=ImageGenSettings(
                    steps=18,
                    sampler="flow_match_euler",
                ),
                bible=Bible(
                    world_setting=WorldSetting(
                        art_style="hand-painted gouache book illustration",
                        visual_tone="quiet chiaroscuro",
                        palette="muted ochre and slate blue",
                    ),
                    characters={"elena": Character(id="elena", display_name="Elena")},
                ),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.selected_character_id = "elena"

            self.assertTrue(state.generate_character_portraits(start_worker=False))
            self.assertIsNotNone(state.generation_worker)
            queued = state.generation_worker._tasks.get_nowait()
            portrait_job = queued.task.payload["job"]
            state.generation_worker._tasks.task_done()

        self.assertIn("hand-painted gouache book illustration", portrait_job.style_context)
        self.assertIn("quiet chiaroscuro", portrait_job.style_context)
        self.assertIn("muted ochre and slate blue", portrait_job.style_context)
        self.assertEqual(portrait_job.steps, 18)
        self.assertEqual(portrait_job.sampler, "flow_match_euler")

    def test_each_portrait_button_click_uses_a_fresh_random_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = NapkinArtProjectView(
                folder=Path(temp_dir),
                name="Portrait Seed Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="Elena waits.",
                passages=["Elena waits."],
                vignettes=[VignetteView(1, "Elena waits.", "Elena waits.", "prompt", "pending", False, False)],
                vignette_count=1,
                bible=Bible(characters={"elena": Character(id="elena", display_name="Elena")}),
            )
            state = AppState(project=project, auto_queue_missing=False)
            state.selected_character_id = "elena"

            with patch("pipeline.portrait.random_portrait_seed", side_effect=[101, 202]):
                self.assertTrue(state.generate_character_portraits(start_worker=False))
                first_task = state.generation_worker._tasks.get_nowait()
                state.generation_worker._tasks.task_done()
                state.portrait_task_id = None
                self.assertTrue(state.generate_character_portraits(start_worker=False))
                second_task = state.generation_worker._tasks.get_nowait()
                state.generation_worker._tasks.task_done()

        first_job = first_task.task.payload["job"]
        second_job = second_task.task.payload["job"]
        self.assertEqual(first_job.seed, 101)
        self.assertEqual(second_job.seed, 202)

    def test_approved_portrait_persists_and_resolves_only_when_character_appears(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            candidate = project / "candidate.png"
            Image.new("RGB", (128, 128), (100, 80, 60)).save(candidate)
            elena = Character(id="elena", display_name="Elena", prompt_tokens="black bob")
            victor = Character(id="victor", display_name="Victor")
            selected = approve_portrait(project, elena, candidate)
            bible = Bible(characters={"elena": elena, "victor": victor})

            by_entity = resolve_character_portraits(bible, "She enters the room.", ["elena"], project)
            absent = resolve_character_portraits(bible, "Victor waits alone.", ["victor"], project)
            by_name = resolve_character_portraits(bible, "Elena enters the room.", [], project)

            self.assertTrue(selected.is_file())
            self.assertEqual(elena.portrait_path, "characters/elena_portrait.png")
            self.assertEqual(by_entity, [("Elena", selected)])
            self.assertEqual(by_name, [("Elena", selected)])
            self.assertEqual(absent, [])

    def test_expanded_scene_settings_show_the_portraits_generation_will_receive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_folder = Path(temp_dir)
            portrait = project_folder / "characters" / "elena_portrait.png"
            portrait.parent.mkdir(parents=True)
            Image.new("RGB", (128, 128), (100, 80, 60)).save(portrait)
            view = VignetteView(
                1,
                "Elena enters the archive.",
                "Elena enters.",
                "Elena enters an archive in a medium shot.",
                "pending",
                False,
                False,
                entities_present=["elena"],
            )
            project = NapkinArtProjectView(
                folder=project_folder,
                name="Portrait Scene Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text=view.source_text,
                passages=[view.source_text],
                vignettes=[view],
                vignette_count=1,
                bible=Bible(
                    characters={
                        "elena": Character(id="elena", display_name="Elena"),
                        "victor": Character(id="victor", display_name="Victor"),
                    }
                ),
            )
            state = AppState(project=project, auto_queue_missing=False)

            references = _scene_portrait_references(state, view)

        self.assertEqual(references, [("Elena", portrait)])

    def test_preview_pipeline_forwards_character_portrait_as_identity_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            portrait = project / "characters" / "elena_portrait.png"
            portrait.parent.mkdir(parents=True)
            Image.new("RGB", (128, 128), (90, 70, 50)).save(portrait)
            bible = Bible(
                characters={
                    "elena": Character(
                        id="elena",
                        display_name="Elena",
                        prompt_tokens="black bob, cheek scar",
                        portrait_path="characters/elena_portrait.png",
                    )
                }
            )
            output = project / "preview.png"
            with patch("pipeline.preview_pipeline.generate_preview_to_file") as generate:
                run_preview_pipeline(
                    passage="Elena leans over the desk and lifts a brass key.",
                    fallback_prompt=(
                        "Elena leans over a walnut desk in a medium close shot, her left hand braced on the wood "
                        "and her right hand lifting a brass key, black bob and cheek scar visible in warm lamplight."
                    ),
                    seed=1,
                    output_path=output,
                    use_llm=False,
                    bible=bible,
                    entity_ids=["elena"],
                    project_folder=project,
                    preserve_prompt=True,
                )

        kwargs = generate.call_args.kwargs
        self.assertEqual(kwargs["reference_image_paths"], [portrait])
        self.assertEqual(kwargs["reference_image_labels"], ["Elena"])

    def test_required_portrait_preflight_blocks_unanchored_scene_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            bible = Bible(characters={"elena": Character(id="elena", display_name="Elena")})
            with patch("pipeline.preview_pipeline.generate_preview_to_file") as generate:
                with self.assertRaisesRegex(RuntimeError, "portrait preflight did not finish"):
                    run_preview_pipeline(
                        passage="Elena enters the archive.",
                        fallback_prompt="Elena enters a shadowed archive in a medium shot.",
                        seed=1,
                        output_path=project / "preview.png",
                        use_llm=False,
                        bible=bible,
                        entity_ids=["elena"],
                        project_folder=project,
                        preserve_prompt=True,
                        require_character_portraits=True,
                    )
            generate.assert_not_called()

    def test_generation_request_labels_identity_references_for_flux2(self) -> None:
        backend = _RecordingBackend()
        config = GlobalConfig(image_backend=ImageBackendConfig(type="flux2_klein_local", model_path="unused"))
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            reference = root / "elena.png"
            output = root / "scene.png"
            Image.new("RGB", (128, 128), (90, 70, 50)).save(reference)
            with (
                patch("pipeline.generation._image_backend", return_value=backend),
                patch("pipeline.generation.image_generation_lock", return_value=nullcontext()),
            ):
                _generate_preview_to_file_inprocess(
                    "Elena turns toward the window.",
                    3,
                    output,
                    reference_image_paths=[reference],
                    reference_image_labels=["Elena"],
                    config=config,
                )

        request = backend.requests[0]
        self.assertEqual(request.reference_image_paths, [reference])
        self.assertIn("Use reference image 1 for Elena as facial identity only", request.prompt)
        self.assertNotIn("depicts Elena", request.prompt)

    def test_generation_rejects_silent_identity_fallback_on_non_flux2_backend(self) -> None:
        config = GlobalConfig(image_backend=ImageBackendConfig(type="sd_local", model_path="unused"))
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            reference = root / "elena.png"
            Image.new("RGB", (128, 128), (90, 70, 50)).save(reference)

            with self.assertRaisesRegex(RuntimeError, "requires a FLUX.2 Klein"):
                _generate_preview_to_file_inprocess(
                    "Elena turns toward the window.",
                    3,
                    root / "scene.png",
                    reference_image_paths=[reference],
                    reference_image_labels=["Elena"],
                    config=config,
                )

    def test_flux2_backend_passes_loaded_reference_images_to_pipeline(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="unused"))
        pipe = _ReferencePipe()
        backend.pipe = pipe
        backend.model_family = "flux2_klein"
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "face.png"
            Image.new("RGB", (128, 128), (90, 70, 50)).save(reference)
            image = backend.generate(
                ImageRequest(
                    prompt="Elena in a room",
                    width=8,
                    height=8,
                    steps=1,
                    seed=1,
                    reference_image_paths=[reference],
                    reference_image_labels=["Elena"],
                )
            )

        self.assertEqual(image.size, (8, 8))
        self.assertIn("image", pipe.kwargs)
        references = pipe.kwargs["image"]
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0].size, (128, 128))
        self.assertEqual(backend.last_metadata["identity_reference_count"], 1)

    def test_approving_in_app_persists_portrait_and_marks_unlocked_character_scenes_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_folder = Path(temp_dir)
            chapter_path = project_folder / "chapters" / "ch01"
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        source_text="Elena enters the archive.",
                        entities_present=["elena"],
                    )
                ],
                chapter_path,
            )
            view = VignetteView(
                index=1,
                source_text="Elena enters the archive.",
                blurb="Elena enters.",
                image_prompt="Elena enters an archive in a medium shot.",
                status="preview",
                dirty=False,
                locked=False,
                entities_present=["elena"],
            )
            chapter = ChapterView(1, "Chapter 1", "ch01", [view.source_text], [view])
            project = NapkinArtProjectView(
                folder=project_folder,
                name="Portrait Project",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text=view.source_text,
                passages=[view.source_text],
                vignettes=[view],
                vignette_count=1,
                bible=Bible(characters={"elena": Character(id="elena", display_name="Elena")}),
                chapters=[chapter],
            )
            candidate = project_folder / "candidate.png"
            Image.new("RGB", (128, 128), (100, 80, 60)).save(candidate)
            state = AppState(project=project, auto_queue_missing=False)
            state.portrait_character_id = "elena"
            state.portrait_candidate_paths = [candidate]
            state.portrait_selected_index = 0

            self.assertTrue(state.approve_character_portrait())
            saved_bible = load_bible(project_folder)
            saved_vignette = load_vignettes(chapter_path)[0]

        self.assertEqual(saved_bible.characters["elena"].portrait_path, "characters/elena_portrait.png")
        self.assertTrue(saved_vignette.dirty)
        self.assertTrue(view.dirty)


if __name__ == "__main__":
    unittest.main()

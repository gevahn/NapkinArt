from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from bible.bible import Bible, Character
from bible.project import ImageGenSettings
from bible.vignette import Vignette, load_vignettes, save_vignettes
from models.config import GlobalConfig, ImageBackendConfig
from pipeline.animation import (
    ANIMATION_FPS,
    MAX_ANIMATION_SECONDS,
    MAX_GENERATED_KEYFRAMES,
    AnimationJob,
    _motion_plan_for_job,
    _optical_flow_pair,
    animation_frame_size,
    animation_generated_keyframe_count,
    animation_keyframe_prompt,
    generate_animation,
)
from pipeline.image_backend import ImageProgress
from pipeline.versions import replace_current_image
from ui.app import AppState
from ui.app_state import NapkinArtProjectView, VignetteView
from ui.texture import advance_animated_texture, load_animated_texture, release_texture


class AnimationPipelineTests(unittest.TestCase):
    def test_generate_animation_caps_duration_fps_and_keyframe_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.png"
            portrait = root / "portrait.png"
            output = root / "v001.apng"
            Image.new("RGB", (640, 384), (18, 42, 80)).save(source)
            Image.new("RGB", (128, 128), (120, 80, 60)).save(portrait)
            calls: list[tuple[int, int, int, Path]] = []
            prompts: list[str] = []
            reference_counts: list[int] = []
            reference_labels: list[list[str]] = []
            progress: list[ImageProgress] = []

            def fake_frame_generator(
                prompt: str,
                seed: int,
                output_path: Path,
                width: int,
                height: int,
                steps: int,
                reference_paths: list[Path],
                labels: list[str],
                progress_callback,
            ) -> Path:
                calls.append((seed, width, height, reference_paths[0]))
                prompts.append(prompt)
                reference_counts.append(len(reference_paths))
                reference_labels.append(labels)
                self.assertIn("nearby mood-animation keyframe", prompt)
                self.assertLessEqual(len(reference_paths), 2)
                self.assertEqual(reference_paths[1], portrait)
                Image.new("RGB", (width, height), ((seed + len(calls) * 17) % 255, 90, 120)).save(output_path)
                if progress_callback is not None:
                    progress_callback(ImageProgress("denoise", "Denoising image", steps, steps))
                return output_path

            result = generate_animation(
                AnimationJob(
                    chapter_num=1,
                    chapter_folder="ch01",
                    vignette_index=1,
                    source_image_path=source,
                    output_path=output,
                    scene_prompt="A figure at a rainy window",
                    motion_prompt="Rain moves down the glass",
                    identity_reference_paths=(portrait,),
                    identity_reference_labels=("Elena identity reference portrait",),
                    seed=41,
                    duration_seconds=99,
                    fps=99,
                    steps=4,
                ),
                frame_generator=fake_frame_generator,
                progress_callback=progress.append,
            )

            self.assertEqual(result.duration_seconds, MAX_ANIMATION_SECONDS)
            self.assertEqual(result.fps, ANIMATION_FPS)
            self.assertEqual(result.frame_count, MAX_ANIMATION_SECONDS * ANIMATION_FPS)
            self.assertEqual(result.generated_keyframes, MAX_GENERATED_KEYFRAMES)
            self.assertEqual(result.visual_keyframes, MAX_GENERATED_KEYFRAMES * 2 - 2)
            self.assertEqual(len(calls), MAX_GENERATED_KEYFRAMES)
            self.assertTrue(all(seed == 41 for seed, *_ in calls))
            self.assertIn("about 14%", prompts[0])
            self.assertIn("about 100%", prompts[-1])
            self.assertTrue(all(count == 2 for count in reference_counts))
            self.assertTrue(
                all(
                    labels
                    == [
                        "the original animation scene and composition anchor",
                        "Elena identity reference portrait",
                    ]
                    for labels in reference_labels
                )
            )
            self.assertTrue(output.is_file())
            self.assertTrue(progress)
            with Image.open(output) as animation:
                self.assertTrue(animation.is_animated)
                encoded_duration_ms = 0
                for frame_index in range(animation.n_frames):
                    animation.seek(frame_index)
                    encoded_duration_ms += int(animation.info.get("duration", 0))
                self.assertAlmostEqual(encoded_duration_ms, 5000, delta=100)
                self.assertEqual(animation.size, (512, 304))
                self.assertEqual(animation.info.get("loop"), 0)
                animation.seek(0)
                self.assertNotEqual(animation.convert("RGB").getpixel((0, 0)), (18, 42, 80))

    def test_animation_frame_size_preserves_shape_with_model_friendly_multiples(self) -> None:
        self.assertEqual(animation_frame_size((1024, 768)), (512, 384))
        self.assertEqual(animation_frame_size((320, 200)), (320, 192))

    def test_longer_animation_adds_keyframes_more_slowly_than_frames(self) -> None:
        self.assertEqual(animation_generated_keyframe_count(2), 4)
        self.assertEqual(animation_generated_keyframe_count(4), 6)
        self.assertEqual(animation_generated_keyframe_count(5), 7)

    def test_animation_prompt_requests_small_reference_anchored_change(self) -> None:
        prompt = animation_keyframe_prompt(
            "A candlelit study",
            "The flame flickers",
            1,
            3,
            phase_instruction="The flame leans five degrees toward screen-left.",
            locked_elements=("camera", "books and furniture"),
        )
        self.assertIn("original identity, composition", prompt)
        self.assertIn("leans five degrees", prompt)
        self.assertIn("books and furniture", prompt)
        self.assertNotIn("The flame flickers", prompt)
        self.assertIn("do not render a later or peak state early", prompt)
        self.assertIn("half-cycle phase 1 of 3", prompt)
        self.assertIn("playback will reverse", prompt)

    def test_animation_planning_uses_saved_prompt_without_loading_text_llm(self) -> None:
        job = AnimationJob(
            chapter_num=1,
            chapter_folder="ch01",
            vignette_index=1,
            source_image_path=Path("source.png"),
            output_path=Path("animation.apng"),
            scene_prompt="A runner on a trail",
            motion_prompt="A small chest rise with the hands and head fixed.",
        )
        with patch("models.config.load_global_config", side_effect=AssertionError("text model should stay unused")):
            plan, note = _motion_plan_for_job(job, 3, None)

        self.assertEqual(plan.source, "generic")
        self.assertEqual(len(plan.phases), 3)
        self.assertIn("small chest rise", plan.summary)
        self.assertEqual(note, "")

    def test_optical_flow_moves_translated_mood_detail_between_keyframes(self) -> None:
        left = Image.new("RGBA", (96, 64), "black")
        right = Image.new("RGBA", (96, 64), "black")
        for x in range(20, 40):
            for y in range(22, 42):
                left.putpixel((x, y), (255, 255, 255, 255))
                right.putpixel((x + 16, y), (255, 255, 255, 255))

        middle = _optical_flow_pair(left, right, 0.5).convert("L")
        weighted_x = 0.0
        weight = 0.0
        for x in range(middle.width):
            for y in range(middle.height):
                value = middle.getpixel((x, y))
                weighted_x += x * value
                weight += value
        centroid_x = weighted_x / weight
        self.assertGreater(centroid_x, 31.0)
        self.assertLess(centroid_x, 45.0)

    def test_replace_current_image_removes_stale_animation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            chapter = project / "chapters" / "ch01"
            animation = chapter / "images" / "v001.apng"
            animation.parent.mkdir(parents=True)
            animation.write_bytes(b"old animation")
            vignette = Vignette(
                id="ch01_v001",
                chapter=1,
                index=1,
                animation_path=animation.relative_to(project).as_posix(),
            )

            replace_current_image(vignette, Image.new("RGB", (64, 64), "navy"), chapter)

            self.assertIsNone(vignette.animation_path)
            self.assertFalse(animation.exists())

    def test_animated_texture_reuses_one_gl_texture_while_frames_advance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "two_frames.apng"
            frames = [Image.new("RGBA", (16, 16), "navy"), Image.new("RGBA", (16, 16), "gold")]
            frames[0].save(
                path,
                format="PNG",
                save_all=True,
                append_images=frames[1:],
                duration=100,
                loop=0,
            )
            with (
                patch("ui.texture._create_gl_texture", return_value=17),
                patch("ui.texture.GL.glBindTexture"),
                patch("ui.texture.GL.glPixelStorei"),
                patch("ui.texture.GL.glTexSubImage2D") as update,
                patch("ui.texture.GL.glDeleteTextures") as delete,
            ):
                texture = load_animated_texture(path)
                advance_animated_texture(texture, now=texture.started_at + 0.15)
                self.assertEqual(texture.texture_id, 17)
                self.assertEqual(texture.current_frame, 1)
                update.assert_called_once()
                release_texture(texture)
                delete.assert_called_once_with([17])


class AnimationAppStateTests(unittest.TestCase):
    def test_generate_current_animation_queues_capped_flux2_job(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_folder = Path(temp_dir)
            chapter_path = project_folder / "chapters" / "ch01"
            preview_path = chapter_path / "images" / "v001_preview.png"
            portrait_path = project_folder / "characters" / "elena_portrait.png"
            preview_path.parent.mkdir(parents=True)
            portrait_path.parent.mkdir(parents=True)
            Image.new("RGB", (512, 512), "teal").save(preview_path)
            Image.new("RGB", (128, 128), "tan").save(portrait_path)
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        source_text="Rain gathers on the window.",
                        image_prompt="A rainy window",
                        preview_path=preview_path.relative_to(project_folder).as_posix(),
                        entities_present=["elena"],
                    )
                ],
                chapter_path,
            )
            view = VignetteView(
                1,
                "Rain gathers on the window.",
                "Rain at a window.",
                "A rainy window",
                "preview",
                False,
                False,
                preview_path=preview_path,
                entities_present=["elena"],
                animation_prompt="Rain creeps down the glass while Elena takes one faint breath.",
            )
            project = NapkinArtProjectView(
                folder=project_folder,
                name="Animation Test",
                mode="illustrate",
                chapter_title="Chapter 1",
                input_text="Rain gathers on the window.",
                passages=[view.source_text],
                vignettes=[view],
                vignette_count=1,
                bible=Bible(
                    characters={
                        "elena": Character(
                            id="elena",
                            display_name="Elena",
                            portrait_path="characters/elena_portrait.png",
                        )
                    }
                ),
                image_gen=ImageGenSettings(steps=25, resolution=(512, 512)),
            )
            state = AppState(project=project)
            state.animation_duration_seconds = 20
            config = GlobalConfig(
                image_backend=ImageBackendConfig(type="flux2_klein_4b_int8_local", model_path="unused")
            )

            with patch("models.config.load_global_config", return_value=config):
                self.assertTrue(state.generate_current_animation(start_worker=False))

            self.assertIsNotNone(state.generation_worker)
            tasks = state.generation_worker.cancel_pending(kind="animation_generation")
            self.assertEqual(len(tasks), 1)
            job = tasks[0].payload["job"]
            self.assertIsInstance(job, AnimationJob)
            self.assertEqual(job.duration_seconds, MAX_ANIMATION_SECONDS)
            self.assertEqual(job.fps, ANIMATION_FPS)
            self.assertEqual(
                job.motion_prompt,
                "Rain creeps down the glass while Elena takes one faint breath.",
            )
            self.assertEqual(load_vignettes(chapter_path)[0].animation_prompt, job.motion_prompt)
            self.assertEqual(job.identity_reference_paths, (portrait_path,))
            self.assertEqual(job.identity_reference_labels, ("Elena identity reference portrait",))
            self.assertEqual(
                MAX_GENERATED_KEYFRAMES,
                MAX_ANIMATION_SECONDS + 2,
            )
            state.animation_task_id = None
            state.shutdown()

    def test_animation_result_is_saved_on_vignette(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_folder = Path(temp_dir)
            chapter_path = project_folder / "chapters" / "ch01"
            preview_path = chapter_path / "images" / "v001_preview.png"
            animation_path = chapter_path / "images" / "v001.apng"
            preview_path.parent.mkdir(parents=True)
            Image.new("RGB", (64, 64), "teal").save(preview_path)
            Image.new("RGB", (64, 64), "teal").save(animation_path, format="PNG")
            save_vignettes(
                [
                    Vignette(
                        id="ch01_v001",
                        chapter=1,
                        index=1,
                        preview_path=preview_path.relative_to(project_folder).as_posix(),
                        animation_prompt="Saved restrained motion.",
                    )
                ],
                chapter_path,
            )
            view = VignetteView(
                1,
                "Scene.",
                "Scene.",
                "prompt",
                "preview",
                False,
                False,
                preview_path=preview_path,
                animation_prompt="Saved restrained motion.",
            )
            state = AppState(
                project=NapkinArtProjectView(
                    folder=project_folder,
                    name="Animation Test",
                    mode="illustrate",
                    chapter_title="Chapter 1",
                    input_text="Scene.",
                    passages=["Scene."],
                    vignettes=[view],
                    vignette_count=1,
                )
            )
            state.animation_task_id = "task-1"
            from pipeline.animation import AnimationResult

            state._handle_animation_worker_result(
                "task-1",
                AnimationResult(
                    1,
                    "ch01",
                    1,
                    animation_path,
                    3,
                    ANIMATION_FPS,
                    36,
                    3,
                    guidance_source="llm",
                    motion_plan=("early inhale", "peak inhale"),
                    animation_prompt="Subtle guided breathing with fixed hands.",
                ),
                None,
            )

            saved = load_vignettes(chapter_path)[0]
            self.assertEqual(saved.animation_path, "chapters/ch01/images/v001.apng")
            self.assertEqual(state.current_vignette().animation_path, animation_path)
            self.assertIn("animation saved", state.animation_status)
            self.assertEqual(state.animation_motion_prompt, "Saved restrained motion.")
            self.assertEqual(state.animation_last_motion_plan, ("early inhale", "peak inhale"))


if __name__ == "__main__":
    unittest.main()

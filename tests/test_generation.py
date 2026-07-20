from __future__ import annotations

from contextlib import contextmanager
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bible.project import GENERIC_NEGATIVE_PROMPT
from models.config import (
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
)
from pipeline import generation


class _FakeBackend:
    instances: list["_FakeBackend"] = []

    def __init__(self, config: ImageBackendConfig) -> None:
        self.config = config
        self.generate_count = 0
        self.requests: list[object] = []
        self.pipe: object | None = None
        self.unloaded = False
        self.instances.append(self)

    def unload(self) -> None:
        self.unloaded = True

    def load(self) -> None:
        self.pipe = object()

    def generate(self, request: object) -> object:
        self.generate_count += 1
        self.pipe = object()
        self.requests.append(request)
        self.last_metadata = {"backend": self.config.type, "placement": "fake_device"}
        output_path = getattr(request, "output_path", None)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"fake image")
        return object()


class _FailingBackend(_FakeBackend):
    def generate(self, request: object) -> object:
        output_path = getattr(request, "output_path", None)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"partial image")
        raise RuntimeError("generation failed")


def _config(model_path: str, backend_type: str = "sd_local", transformer_path: str | None = None) -> GlobalConfig:
    return GlobalConfig(
        image_backend=ImageBackendConfig(
            type=backend_type,
            model_path=model_path,
            transformer_path=transformer_path,
        )
    )


@contextmanager
def _recording_lock(events: list[str]) -> object:
    events.append("enter")
    try:
        yield
    finally:
        events.append("exit")


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_flux_execution = os.environ.get("NAPKIN_ART_FLUX_EXECUTION")
        self._old_napkin_art_home = os.environ.get("NAPKIN_ART_HOME")
        self._temp_napkin_art_home = tempfile.TemporaryDirectory()
        os.environ["NAPKIN_ART_HOME"] = self._temp_napkin_art_home.name
        os.environ["NAPKIN_ART_FLUX_EXECUTION"] = "inprocess"
        generation.reset_backend_cache()
        _FakeBackend.instances.clear()

    def tearDown(self) -> None:
        generation.reset_backend_cache()
        if self._old_napkin_art_home is None:
            os.environ.pop("NAPKIN_ART_HOME", None)
        else:
            os.environ["NAPKIN_ART_HOME"] = self._old_napkin_art_home
        self._temp_napkin_art_home.cleanup()
        if self._old_flux_execution is None:
            os.environ.pop("NAPKIN_ART_FLUX_EXECUTION", None)
        else:
            os.environ["NAPKIN_ART_FLUX_EXECUTION"] = self._old_flux_execution

    def test_generate_preview_reuses_cached_sd_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                generation.generate_preview_to_file("prompt", 2, output)

        self.assertEqual(len(_FakeBackend.instances), 1)
        self.assertEqual(_FakeBackend.instances[0].generate_count, 2)
        self.assertEqual(generation.get_last_backend_metadata()["placement"], "fake_device")
        self.assertTrue(generation.backend_cache_is_loaded())
        self.assertEqual(getattr(_FakeBackend.instances[0].requests[0], "steps"), 16)
        self.assertEqual(getattr(_FakeBackend.instances[0].requests[0], "cfg_scale"), 1.0)

    def test_generate_preview_releases_loaded_text_model_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
                patch("pipeline.llm.text_llm_cache_is_loaded", return_value=True),
                patch("pipeline.llm.reset_text_llm_cache") as reset_text,
            ):
                generation.generate_preview_to_file("prompt", 1, output)

                reset_text.assert_called_once()

    def test_generate_preview_keeps_paired_shared_qwen_resident(self) -> None:
        config = GlobalConfig(
            llm=LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
                n_ctx=8192,
            ),
            image_backend=ImageBackendConfig(
                type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                model_path="base-model",
                transformer_path="shared-components",
            ),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=config),
                patch("pipeline.llm.text_llm_cache_is_loaded", return_value=True),
                patch("pipeline.llm.reset_text_llm_cache") as reset_text,
            ):
                generation.generate_preview_to_file(
                    "prompt",
                    1,
                    output,
                    steps=8,
                    sampler="flow_match_euler",
                )

        reset_text.assert_not_called()
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, SHARED_FLUX2_QWEN_IMAGE_BACKEND)
        self.assertEqual(getattr(request, "steps"), 8)
        self.assertEqual(getattr(request, "cfg_scale"), 5.0)
        self.assertEqual(getattr(request, "sampler"), "flow_match_euler")
        self.assertEqual(_FakeBackend.instances[0].generate_count, 1)

    def test_generate_preview_keeps_low_int8_qwen_pair_resident(self) -> None:
        config = GlobalConfig(
            llm=LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="low-model",
                n_ctx=4096,
            ),
            image_backend=ImageBackendConfig(
                type=SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
                model_path="low-model",
                transformer_path="low-components",
            ),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=config),
                patch("pipeline.llm.text_llm_cache_is_loaded", return_value=True),
                patch("pipeline.llm.reset_text_llm_cache") as reset_text,
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=4)

        reset_text.assert_not_called()
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND)
        self.assertEqual(getattr(request, "cfg_scale"), 0.0)

    def test_preload_shared_pipeline_warms_image_and_text_consumers(self) -> None:
        config = GlobalConfig(
            llm=LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
                n_ctx=8192,
            ),
            image_backend=ImageBackendConfig(
                type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                model_path="base-model",
                transformer_path="shared-components",
            ),
        )
        with (
            patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
            patch("pipeline.llm.cached_text_llm") as cached_text,
        ):
            progress = []
            self.assertTrue(generation.preload_shared_flux2_qwen_pipeline(config, progress_callback=progress.append))

        self.assertEqual(len(_FakeBackend.instances), 1)
        self.assertIsNotNone(_FakeBackend.instances[0].pipe)
        self.assertTrue(generation.backend_cache_is_loaded(config.image_backend))
        cached_text.assert_called_once_with(config.llm)
        cached_text.return_value.load.assert_called_once_with()
        self.assertEqual(progress[0].label, "Loading combined Qwen and FLUX pipeline")
        self.assertEqual(progress[-1].label, "Combined model ready")

    def test_preload_is_noop_for_non_shared_configuration(self) -> None:
        config = _config("model-a")
        with patch("pipeline.generation._make_backend") as make_backend:
            self.assertFalse(generation.preload_shared_flux2_qwen_pipeline(config))
        make_backend.assert_not_called()

    def test_backend_cache_loaded_can_be_checked_against_active_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            active = _config("model-a")
            other = _config("model-b")
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=active),
            ):
                generation.generate_preview_to_file("prompt", 1, output)

        self.assertTrue(generation.backend_cache_is_loaded(active.image_backend))
        self.assertFalse(generation.backend_cache_is_loaded(other.image_backend))

    def test_generate_preview_passes_lora_stack_to_backend_request(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            loras = [
                {
                    "id": "period_style",
                    "path": str(Path(temp_dir) / "period_style.safetensors"),
                    "sha256": "abc",
                    "weight": 0.7,
                }
            ]
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                generation.generate_preview_to_file("prompt", 1, output, loras_active=loras)

        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(getattr(request, "loras_active"), loras)

    def test_generate_preview_uses_generic_negative_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                generation.generate_preview_to_file("prompt", 1, output)

        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(getattr(request, "negative_prompt"), GENERIC_NEGATIVE_PROMPT)
        self.assertIn("bad anatomy", getattr(request, "negative_prompt"))
        self.assertIn("watermark", getattr(request, "negative_prompt"))
        self.assertIn("printed words", getattr(request, "negative_prompt"))
        self.assertNotIn("anime", getattr(request, "negative_prompt"))
        self.assertIn("hands attached to wrong arms", getattr(request, "negative_prompt"))
        self.assertIn("fused bodies", getattr(request, "negative_prompt"))
        self.assertIn("intersecting limbs", getattr(request, "negative_prompt"))
        self.assertIn("incorrect person count", getattr(request, "negative_prompt"))

    def test_generate_preview_appends_scene_negative_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                generation.generate_preview_to_file(
                    "woman sitting by the fire",
                    1,
                    output,
                    negative_prompt="standing, walking, watermark",
                )

        request = _FakeBackend.instances[0].requests[0]
        negative = getattr(request, "negative_prompt")
        self.assertIn("bad anatomy", negative)
        self.assertIn("standing", negative)
        self.assertIn("walking", negative)
        self.assertEqual(negative.count("watermark"), 1)

    def test_generate_preview_runs_inside_image_generation_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            events: list[str] = []
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
                patch("pipeline.generation.image_generation_lock", return_value=_recording_lock(events)),
            ):
                generation.generate_preview_to_file("prompt", 1, output)

        self.assertEqual(events, ["enter", "exit"])
        self.assertEqual(_FakeBackend.instances[0].generate_count, 1)

    def test_generate_preview_reports_waiting_for_image_slot(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            progress: list[tuple[str, str]] = []
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                generation.generate_preview_to_file(
                    "prompt",
                    1,
                    output,
                    progress_callback=lambda update: progress.append((update.phase, update.label)),
                )

        self.assertIn(("lock", "Waiting for image slot"), progress)
        self.assertIn(("prepare", "Preparing image backend"), progress)

    def test_generate_preview_does_not_replace_existing_output_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            output.write_bytes(b"old image")
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FailingBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("model-a")),
            ):
                with self.assertRaises(RuntimeError):
                    generation.generate_preview_to_file("prompt", 1, output)
            temp_outputs = list(Path(temp_dir).glob("*.tmp-*.png"))
            output_bytes = output.read_bytes()

        self.assertEqual(output_bytes, b"old image")
        self.assertEqual(temp_outputs, [])

    def test_generate_preview_reloads_backend_when_config_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", side_effect=[_config("model-a"), _config("model-b")]),
            ):
                generation.generate_preview_to_file("prompt", 1, output)
                generation.generate_preview_to_file("prompt", 2, output)

        self.assertEqual(len(_FakeBackend.instances), 2)
        self.assertTrue(_FakeBackend.instances[0].unloaded)
        self.assertFalse(_FakeBackend.instances[1].unloaded)

    def test_generate_preview_reloads_flux_backend_when_transformer_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    side_effect=[
                        _config("flux-model", "flux_local", "transformer-a"),
                        _config("flux-model", "flux_local", "transformer-b"),
                    ],
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output)
                generation.generate_preview_to_file("prompt", 2, output)

        self.assertEqual(len(_FakeBackend.instances), 2)
        self.assertTrue(_FakeBackend.instances[0].unloaded)
        self.assertEqual(_FakeBackend.instances[1].config.transformer_path, "transformer-b")

    def test_generate_preview_uses_flux_backend_with_fast_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("flux-model", "flux_local")),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 0.0)

    def test_flux_human_scene_does_not_get_generic_anatomy_boilerplate(self) -> None:
        prompt = "A woman braces her left hand against a wall while her right arm hangs by her side."
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux-model", "flux2_klein_4b_int8_local"),
                ),
            ):
                generation.generate_preview_to_file(
                    prompt,
                    1,
                    output,
                )

        request = _FakeBackend.instances[0].requests[0]
        effective_prompt = getattr(request, "prompt")
        self.assertEqual(effective_prompt, prompt)
        self.assertNotIn("distinct complete bodies", effective_prompt)
        self.assertNotIn("correctly connected to its owner", effective_prompt)
        self.assertEqual(getattr(request, "negative_prompt"), "")

    def test_affirmative_anatomy_constraints_do_not_change_sdxl_or_landscape_prompts(self) -> None:
        human_prompt = "A woman stands beside a wall."
        landscape_prompt = "A moonlit harbor beneath a stormy sky."

        self.assertEqual(generation.effective_prompt_for_backend(human_prompt, "sdxl_local"), human_prompt)
        self.assertEqual(
            generation.effective_prompt_for_backend(landscape_prompt, "flux2_klein_4b_int8_local"),
            landscape_prompt,
        )

    def test_generate_preview_uses_sdxl_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.StableDiffusionLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("illustrious.safetensors", "sdxl_local")),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=25)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "sdxl_local")
        self.assertEqual(getattr(request, "steps"), 25)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_flux2_klein_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-model", "flux2_klein_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_base_cfg_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-base-model", "flux2_klein_base_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=8)
                self.assertTrue(output.exists())

        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_base_local")
        self.assertEqual(getattr(request, "steps"), 8)
        self.assertEqual(getattr(request, "cfg_scale"), 5.0)

    def test_generate_preview_uses_flux2_klein_fp8_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-fp8-model", "flux2_klein_fp8_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_fp8_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_flux2_klein_layerwise_fp8_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-model", "flux2_klein_layerwise_fp8_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_layerwise_fp8_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_flux2_klein_kv_fp8_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-kv-fp8-model", "flux2_klein_kv_fp8_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_kv_fp8_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_flux2_klein_qint8_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-qint8-model", "flux2_klein_qint8_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_qint8_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 1.0)

    def test_generate_preview_uses_flux2_klein_4b_int8_backend_with_distilled_cfg(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch(
                    "pipeline.generation.load_global_config",
                    return_value=_config("flux2-klein-4b-int8-model", "flux2_klein_4b_int8_local"),
                ),
            ):
                generation.generate_preview_to_file("prompt", 1, output, steps=16)
                self.assertTrue(output.exists())

        self.assertEqual(len(_FakeBackend.instances), 1)
        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(_FakeBackend.instances[0].config.type, "flux2_klein_4b_int8_local")
        self.assertEqual(getattr(request, "steps"), 16)
        self.assertEqual(getattr(request, "cfg_scale"), 0.0)

    def test_generate_preview_caps_flux_steps_at_safety_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            with (
                patch("pipeline.generation.FluxLocalBackend", _FakeBackend),
                patch("pipeline.generation.load_global_config", return_value=_config("flux-model", "flux_local")),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("NAPKIN_ART_MAX_FLUX_STEPS", None)
                generation.generate_preview_to_file("prompt", 1, output, steps=99)

        request = _FakeBackend.instances[0].requests[0]
        self.assertEqual(getattr(request, "steps"), 50)

    def test_generate_preview_reports_unsupported_backend_with_setup_hint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "preview.png"
            config = GlobalConfig(image_backend=ImageBackendConfig(type="api", model_path="missing"))
            with patch("pipeline.generation.load_global_config", return_value=config):
                with self.assertRaises(ValueError) as error:
                    generation.generate_preview_to_file("prompt", 1, output)

        self.assertIn("image_backend.type='sd_local'", str(error.exception))
        self.assertIn("sdxl_local", str(error.exception))
        self.assertIn("flux_local", str(error.exception))
        self.assertIn("flux2_klein_local", str(error.exception))
        self.assertIn("flux2_klein_layerwise_fp8_local", str(error.exception))
        self.assertIn("flux2_klein_fp8_local", str(error.exception))
        self.assertIn("flux2_klein_kv_fp8_local", str(error.exception))
        self.assertIn("flux2_klein_qint8_local", str(error.exception))
        self.assertIn("flux2_klein_4b_int8_local", str(error.exception))
        self.assertIn("scripts/download_models.py", str(error.exception))


if __name__ == "__main__":
    unittest.main()

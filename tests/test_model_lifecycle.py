from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from models.config import (
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
)
from pipeline import model_lifecycle


def _shared_config(path: str = "shared-components") -> GlobalConfig:
    return GlobalConfig(
        llm=LlmConfig(
            backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
            model_path=path,
            n_ctx=8192,
            n_gpu_layers=-1,
        ),
        image_backend=ImageBackendConfig(
            type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
            model_path="base-model",
            transformer_path=path,
        ),
    )


def _low_shared_config(path: str = "flux2-klein-4b-int8") -> GlobalConfig:
    return GlobalConfig(
        llm=LlmConfig(
            backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
            model_path=path,
            n_ctx=4096,
            n_gpu_layers=-1,
        ),
        image_backend=ImageBackendConfig(
            type=SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
            model_path=path,
            transformer_path="flux2-klein-4b-components",
        ),
    )


class _StartupBackend:
    instances: list["_StartupBackend"] = []

    def __init__(self, config: ImageBackendConfig) -> None:
        self.config = config
        self.pipe: object | None = None
        self.load_calls = 0
        self.instances.append(self)

    def load(self) -> None:
        self.load_calls += 1
        self.pipe = object()

    def unload(self) -> None:
        self.pipe = None


class ModelLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        model_lifecycle.shutdown_models()
        _StartupBackend.instances.clear()

    def tearDown(self) -> None:
        model_lifecycle.shutdown_models()

    def test_real_startup_path_constructs_both_caches_during_protected_loading(self) -> None:
        text_llm = MagicMock()
        with (
            patch("pipeline.generation.FluxLocalBackend", _StartupBackend),
            patch("pipeline.llm.cached_text_llm", return_value=text_llm) as cached_text,
        ):
            self.assertTrue(model_lifecycle.start_configured_models(_shared_config()))

        self.assertEqual(len(_StartupBackend.instances), 1)
        self.assertEqual(_StartupBackend.instances[0].load_calls, 1)
        cached_text.assert_called_once()
        text_llm.load.assert_called_once_with()
        self.assertTrue(model_lifecycle.shared_pipeline_is_resident())

    def test_startup_loads_shared_pipeline_once_and_freezes_config(self) -> None:
        config = _shared_config()
        with patch("pipeline.generation.preload_shared_flux2_qwen_pipeline", return_value=True) as preload:
            self.assertTrue(model_lifecycle.start_configured_models(config))
            self.assertTrue(model_lifecycle.start_configured_models(config))

        preload.assert_called_once_with(config)
        self.assertEqual(model_lifecycle.lifecycle_state(), "resident")
        self.assertTrue(model_lifecycle.shared_pipeline_is_resident())
        self.assertEqual(model_lifecycle.runtime_config().to_dict(), config.to_dict())

        changed = _shared_config("different-components")
        with self.assertRaisesRegex(RuntimeError, "Restart"):
            model_lifecycle.require_shared_pipeline_ready(changed.llm, changed.image_backend)

    def test_startup_manages_low_int8_pair_as_one_resident_pipeline(self) -> None:
        config = _low_shared_config()
        with patch("pipeline.generation.preload_shared_flux2_qwen_pipeline", return_value=True) as preload:
            self.assertTrue(model_lifecycle.start_configured_models(config))

        preload.assert_called_once_with(config)
        self.assertTrue(model_lifecycle.shared_pipeline_is_resident())
        self.assertTrue(model_lifecycle.shared_pipeline_cache_is_protected())

    def test_shared_cache_mutation_is_blocked_until_shutdown(self) -> None:
        from pipeline.flux2_qwen_runtime import reset_shared_flux2_qwen_runtime
        from pipeline.generation import reset_backend_cache
        from pipeline.llm import reset_text_llm_cache

        with patch("pipeline.generation.preload_shared_flux2_qwen_pipeline", return_value=True):
            model_lifecycle.start_configured_models(_shared_config())

        self.assertFalse(reset_backend_cache())
        self.assertFalse(reset_text_llm_cache())
        self.assertFalse(reset_shared_flux2_qwen_runtime())
        self.assertTrue(model_lifecycle.shared_pipeline_cache_is_protected())
        with self.assertRaisesRegex(RuntimeError, "application shutdown"):
            reset_backend_cache(force=True)

    def test_failed_startup_is_not_retried_by_inference(self) -> None:
        config = _shared_config()
        with patch(
            "pipeline.generation.preload_shared_flux2_qwen_pipeline",
            side_effect=RuntimeError("out of memory"),
        ) as preload:
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                model_lifecycle.start_configured_models(config)

        with self.assertRaisesRegex(RuntimeError, "will not be retried"):
            model_lifecycle.require_shared_pipeline_ready(config.llm, config.image_backend)
        preload.assert_called_once()

    def test_shutdown_is_the_single_forced_cache_release(self) -> None:
        with patch("pipeline.generation.preload_shared_flux2_qwen_pipeline", return_value=True):
            model_lifecycle.start_configured_models(_shared_config())

        with (
            patch("pipeline.generation.reset_backend_cache") as reset_image,
            patch("pipeline.llm.reset_text_llm_cache") as reset_text,
            patch("pipeline.flux2_qwen_runtime.reset_shared_flux2_qwen_runtime") as reset_shared,
        ):
            model_lifecycle.shutdown_models()

        reset_image.assert_called_once_with(force=True)
        reset_text.assert_called_once_with(force=True)
        reset_shared.assert_called_once_with(force=True)
        self.assertEqual(model_lifecycle.lifecycle_state(), "idle")


if __name__ == "__main__":
    unittest.main()

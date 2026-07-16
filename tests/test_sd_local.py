from __future__ import annotations

import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import Mock, patch

from models.config import ImageBackendConfig
from pipeline.backends.sd_local import StableDiffusionLocalBackend


class StableDiffusionLocalBackendTests(unittest.TestCase):
    def test_missing_model_path_error_includes_setup_hint(self) -> None:
        backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sd_local", model_path="missing-sd-model"))

        with self.assertRaises(FileNotFoundError) as error:
            backend.load()

        self.assertIn("scripts/download_models.py", str(error.exception))
        self.assertIn("image_backend.model_path", str(error.exception))

    def test_incomplete_model_folder_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "sd"
            model_path.mkdir()
            backend = StableDiffusionLocalBackend(
                ImageBackendConfig(type="sd_local", model_path=str(model_path))
            )

            with self.assertRaises(FileNotFoundError) as error:
                backend.load()

        self.assertIn("missing model_index.json", str(error.exception))
        self.assertIn("download_models.py", str(error.exception))

    def test_gpu_only_policy_rejects_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "sd"
            model_path.mkdir()
            (model_path / "model_index.json").write_text("{}", encoding="utf-8")
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sd_local", model_path=str(model_path)))

            with patch("torch.cuda.is_available", return_value=False):
                with self.assertRaises(RuntimeError) as error:
                    backend.load()

        self.assertIn("GPU-only image generation", str(error.exception))
        self.assertIn("will not fall back to CPU", str(error.exception))

    def test_sdxl_single_file_checkpoint_loads_with_sdxl_pipeline(self) -> None:
        class FakePipe:
            def __init__(self) -> None:
                self.device = ""

            def to(self, device: str) -> "FakePipe":
                self.device = device
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                self.disable_progress = disable

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "Illustrious-XL-v2.0.safetensors"
            checkpoint.write_bytes(b"fake checkpoint")
            config_dir = Path(temp_dir) / "sdxl-base-config"
            config_dir.mkdir()
            (config_dir / "model_index.json").write_text("{}", encoding="utf-8")
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sdxl_local", model_path=str(checkpoint)))
            fake_pipe = FakePipe()
            load_file = Mock(return_value=fake_pipe)
            pipeline_cls = type("FakeStableDiffusionXLPipeline", (), {"from_single_file": load_file})

            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("pipeline.backends.sd_local._diffusers_pipeline_class", return_value=pipeline_cls),
            ):
                backend.load()

        load_file.assert_called_once()
        self.assertEqual(load_file.call_args.args[0], str(checkpoint))
        self.assertEqual(load_file.call_args.kwargs["config"], str(config_dir))
        self.assertIs(backend.pipe, fake_pipe)
        self.assertEqual(fake_pipe.device, "cuda")

    def test_sdxl_single_file_checkpoint_requires_local_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "Illustrious-XL-v2.0.safetensors"
            checkpoint.write_bytes(b"fake checkpoint")
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sdxl_local", model_path=str(checkpoint)))
            old_home = os.environ.get("NAPKIN_ART_HOME")
            os.environ["NAPKIN_ART_HOME"] = str(Path(temp_dir) / "empty_home")

            try:
                with patch("torch.cuda.is_available", return_value=True):
                    with self.assertRaises(FileNotFoundError) as error:
                        backend.load()
            finally:
                if old_home is None:
                    os.environ.pop("NAPKIN_ART_HOME", None)
                else:
                    os.environ["NAPKIN_ART_HOME"] = old_home

        self.assertIn("SDXL single-file checkpoints require local Diffusers config files", str(error.exception))
        self.assertIn("--image-backend illustrious-xl-v2", str(error.exception))

    def test_sd_local_rejects_single_file_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model.safetensors"
            checkpoint.write_bytes(b"fake checkpoint")
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sd_local", model_path=str(checkpoint)))

            with self.assertRaises(FileNotFoundError) as error:
                backend.load()

        self.assertIn("not a supported Diffusers folder", str(error.exception))

    def test_sd_backend_passes_peft_lora_folder_to_diffusers(self) -> None:
        class FakePipe:
            def __init__(self) -> None:
                self.load_lora_calls: list[dict[str, object]] = []
                self.set_adapter_calls: list[dict[str, object]] = []

            def load_lora_weights(self, path: str, adapter_name: str | None = None) -> None:
                self.load_lora_calls.append({"path": path, "adapter_name": adapter_name})

            def set_adapters(self, adapter_names: list[str], adapter_weights: list[float] | None = None) -> None:
                self.set_adapter_calls.append({"adapter_names": adapter_names, "adapter_weights": adapter_weights})

            def unload_lora_weights(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "sd_peft"
            lora_path.mkdir()
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sdxl_local", model_path="sdxl-model"))
            fake_pipe = FakePipe()
            backend.pipe = fake_pipe

            metadata = backend._ensure_lora_adapters(
                [
                    {
                        "id": "sd_peft",
                        "display_name": "SD PEFT",
                        "path": str(lora_path),
                        "sha256": "abc",
                        "weight": 0.55,
                        "scope": "style",
                        "target_family": "sdxl",
                        "adapter_type": "lora",
                    }
                ]
            )

        self.assertEqual(fake_pipe.load_lora_calls[0]["path"], str(lora_path))
        self.assertEqual(fake_pipe.set_adapter_calls[0]["adapter_weights"], [0.55])
        self.assertEqual(metadata[0]["id"], "sd_peft")

    def test_sd_backend_casts_fp8_lora_weights_before_loading(self) -> None:
        import torch
        from safetensors.torch import save_file

        class FakePipe:
            def __init__(self) -> None:
                self.load_lora_calls: list[dict[str, object]] = []
                self.set_adapter_calls: list[dict[str, object]] = []

            def load_lora_weights(self, path: object, adapter_name: str | None = None) -> None:
                self.load_lora_calls.append({"path": path, "adapter_name": adapter_name})

            def set_adapters(self, adapter_names: list[str], adapter_weights: list[float] | None = None) -> None:
                self.set_adapter_calls.append({"adapter_names": adapter_names, "adapter_weights": adapter_weights})

            def unload_lora_weights(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "sd_fp8.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": torch.ones(
                        (1, 1), dtype=torch.float8_e4m3fn
                    ),
                    "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight": torch.ones(
                        (1, 1), dtype=torch.float8_e4m3fn
                    ),
                },
                str(lora_path),
            )
            backend = StableDiffusionLocalBackend(ImageBackendConfig(type="sdxl_local", model_path="sdxl-model"))
            fake_pipe = FakePipe()
            backend.pipe = fake_pipe

            metadata = backend._ensure_lora_adapters(
                [
                    {
                        "id": "sd_fp8",
                        "display_name": "SD FP8",
                        "path": str(lora_path),
                        "sha256": "abc",
                        "weight": 0.55,
                        "scope": "style",
                        "target_family": "sdxl",
                        "adapter_type": "lora",
                    }
                ]
            )

        loaded = fake_pipe.load_lora_calls[0]["path"]
        self.assertIsInstance(loaded, dict)
        assert isinstance(loaded, dict)
        self.assertEqual({tensor.dtype for tensor in loaded.values()}, {torch.float16})
        self.assertEqual(metadata[0]["load_info"]["cast_float8_tensors"], 2)


if __name__ == "__main__":
    unittest.main()

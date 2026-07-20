from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from models.config import SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND, SHARED_FLUX2_QWEN_IMAGE_BACKEND, ImageBackendConfig
from pipeline.image_backend import ImageRequest
from pipeline.backends.flux_local import FluxLocalBackend, qwen_flux_prompt_token_count


class _FakePipe:
    text_encoder = object()

    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None

    def __call__(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return type("FluxResult", (), {"images": [Image.new("RGB", (8, 8), (20, 30, 40))]})()


class _CallbackPipe(_FakePipe):
    def __call__(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        callback = kwargs.get("callback_on_step_end")
        steps = int(kwargs.get("num_inference_steps", 0))
        if callable(callback):
            for step_index in range(steps):
                callback(self, step_index, None, {})
        return type("FluxResult", (), {"images": [Image.new("RGB", (8, 8), (20, 30, 40))]})()


class _FakeLoraPipe(_FakePipe):
    def __init__(self) -> None:
        super().__init__()
        self.load_lora_calls: list[dict[str, object]] = []
        self.set_adapter_calls: list[dict[str, object]] = []
        self.unload_calls = 0

    def load_lora_weights(self, path: str, adapter_name: str | None = None) -> None:
        self.load_lora_calls.append({"path": path, "adapter_name": adapter_name})

    def set_adapters(self, adapter_names: list[str], adapter_weights: list[float] | None = None) -> None:
        self.set_adapter_calls.append({"adapter_names": adapter_names, "adapter_weights": adapter_weights})

    def unload_lora_weights(self) -> None:
        self.unload_calls += 1


class _FakeRawTransformer:
    instances: list["_FakeRawTransformer"] = []

    def __init__(self, config: dict[str, object]) -> None:
        self.config = config
        self.to_calls: list[dict[str, object]] = []
        self.loaded_keys: list[str] = []
        self.layerwise_casting: dict[str, object] | None = None
        self.instances.append(self)

    @classmethod
    def from_config(cls, config: dict[str, object]) -> "_FakeRawTransformer":
        return cls(config)

    def to(self, *args: object, **kwargs: object) -> "_FakeRawTransformer":
        self.to_calls.append({"args": args, "kwargs": kwargs})
        return self

    def load_state_dict(self, state_dict: dict[str, object], strict: bool = True) -> object:
        self.loaded_keys = sorted(state_dict)
        return object()

    def enable_layerwise_casting(self, **kwargs: object) -> None:
        self.layerwise_casting = kwargs


class _FakeQint8Pipe:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None

    def __call__(self, **kwargs: object) -> Image.Image:
        self.kwargs = kwargs
        return Image.new("RGB", (8, 8), (80, 30, 20))


class _CountingTokenizer:
    def __init__(self, count: int) -> None:
        self.count = count
        self.template_kwargs: dict[str, object] = {}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        self.template_kwargs = {"messages": messages, **kwargs}
        return f"user: {messages[0]['content']} assistant:"

    def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": list(range(self.count))}


class _FakeNoTextPipe(_FakePipe):
    text_encoder = None


class _FakePromptEncoderPipe(_FakePipe):
    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = object()
        self.tokenizer = object()
        self.encode_calls = 0

    def encode_prompt(self, **kwargs: object) -> tuple[object, None]:
        import torch

        self.encode_calls += 1
        return torch.ones((1, 2, 3), dtype=torch.bfloat16), None


class _FakeNoTextPromptEncoderPipe(_FakePromptEncoderPipe):
    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = None
        self.tokenizer = None


class _ReloadingBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        self.pipe = _FakeNoTextPromptEncoderPipe()
        self.model_family = "flux2_klein_layerwise_fp8"
        self.load_calls = 0
        self.unload_calls = 0
        self.prompt_encoder_load_calls = 0

    def _load_prompt_embed_cache(self, prompt: str, max_sequence_length: int, text_encoder_out_layers: tuple[int, ...]) -> object | None:
        return None

    def _save_prompt_embed_cache(
        self,
        prompt: str,
        prompt_embeds: object,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> None:
        pass

    def _load_layerwise_fp8_prompt_encoder(self, torch: object) -> bool:
        self.prompt_encoder_load_calls += 1
        assert self.pipe is not None
        self.pipe.text_encoder = object()
        self.pipe.tokenizer = object()
        return True

    def load(self) -> None:
        self.load_calls += 1
        if self.pipe is None:
            self.pipe = _FakeNoTextPromptEncoderPipe()
            self.model_family = "flux2_klein_layerwise_fp8"

    def unload(self) -> None:
        self.unload_calls += 1
        self.pipe = None


class _LoraSafeReloadBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        self.pipe = _FakeLoraPipe()
        self.model_family = "flux2_klein_layerwise_fp8"
        self.placement = "cuda_true_fp8_scaled_mm_flux2_klein"
        self.load_calls = 0
        self.load_skip_flags: list[bool] = []
        self.unload_calls = 0
        self.pipe_encode_calls = 0
        self.standalone_encode_calls = 0

    def load(self) -> None:
        self.load_calls += 1
        self.load_skip_flags.append(self._skip_text_encoder_load)
        if self.pipe is None:
            self.pipe = _FakeLoraPipe()
            self.model_family = "flux2_klein_layerwise_fp8"
        self._loaded_lora_safe_bf16_transformer = self._disable_true_fp8_for_lora_request
        self.placement = (
            "cuda_bf16_lora_safe_flux2_klein"
            if self._loaded_lora_safe_bf16_transformer
            else "cuda_true_fp8_scaled_mm_flux2_klein"
        )
        self.last_load_metadata = {"placement": self.placement}

    def unload(self) -> None:
        self.unload_calls += 1
        self.pipe = None
        self._loaded_lora_safe_bf16_transformer = False

    def _encode_and_cache_prompt_embeds(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> object | None:
        import torch

        self.pipe_encode_calls += 1
        return torch.ones((1, 2, 3), dtype=torch.bfloat16)

    def _encode_layerwise_prompt_embeds_standalone(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
        torch: object,
    ) -> object | None:
        self.standalone_encode_calls += 1
        return torch.ones((1, 2, 3), dtype=torch.bfloat16)


class _EncodingBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        self.pipe = _FakePromptEncoderPipe()
        self.model_family = "flux2_klein_layerwise_fp8"
        self.saved_prompt = ""

    def _load_prompt_embed_cache(self, prompt: str, max_sequence_length: int, text_encoder_out_layers: tuple[int, ...]) -> object | None:
        return None

    def _save_prompt_embed_cache(
        self,
        prompt: str,
        prompt_embeds: object,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> None:
        self.saved_prompt = prompt

    def load(self) -> None:
        if self.pipe is None:
            self.pipe = _FakePromptEncoderPipe()
            self.model_family = "flux2_klein_layerwise_fp8"


class _CacheHitFreshBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        self.pipe = None
        self.model_family = "flux2_klein_layerwise_fp8"
        self.load_skip_flags: list[bool] = []

    def _load_prompt_embed_cache(self, prompt: str, max_sequence_length: int, text_encoder_out_layers: tuple[int, ...]) -> object | None:
        import torch

        return torch.ones((1, 2, 3), dtype=torch.bfloat16)

    def load(self) -> None:
        self.load_skip_flags.append(self._skip_text_encoder_load)
        self.pipe = _FakeNoTextPromptEncoderPipe() if self._skip_text_encoder_load else _FakePromptEncoderPipe()
        self.model_family = "flux2_klein_layerwise_fp8"


class _BaseCacheHitBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(ImageBackendConfig(type="flux2_klein_base_local", model_path="flux2-base-model"))
        self.pipe = _FakeLoraPipe()
        self.model_family = "flux2_klein_base"
        self.device = "cpu"
        self.placement = "cuda_bf16_flux2_klein_base"

    def _load_prompt_embed_cache(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> object | None:
        import torch

        fill = 0.0 if not prompt else 1.0
        return torch.full((1, 2, 3), fill, dtype=torch.bfloat16)

    def load(self) -> None:
        pass


class _SharedBaseBackend(FluxLocalBackend):
    def __init__(self) -> None:
        super().__init__(
            ImageBackendConfig(
                type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                model_path="flux2-base-model",
                transformer_path="shared-components",
            )
        )
        self.pipe = _FakeLoraPipe()
        self.model_family = "flux2_klein_base_shared_qwen"
        self.device = "cpu"
        self.placement = "cuda_bf16_flux2_klein_base_shared_qwen"

    def load(self) -> None:
        pass


class _FakeModel:
    def __init__(self) -> None:
        self.to_device: str | None = None

    def to(self, device: str) -> "_FakeModel":
        self.to_device = device
        return self


class _FakeLoader:
    calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> _FakeModel:
        cls.calls.append({"path": path, **kwargs})
        return _FakeModel()


class _FlakyCudaLoader:
    calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> _FakeModel:
        cls.calls.append({"path": path, **kwargs})
        if "device_map" in kwargs:
            raise RuntimeError("device_map unsupported")
        return _FakeModel()


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


class _FakeTorch:
    cuda = _FakeCuda()


class FluxLocalBackendTests(unittest.TestCase):
    def test_qwen_prompt_count_includes_flux_chat_template(self) -> None:
        tokenizer = _CountingTokenizer(517)

        count = qwen_flux_prompt_token_count(tokenizer, "A woman braces one hand against a wall.")

        self.assertEqual(count, 517)
        self.assertTrue(tokenizer.template_kwargs["add_generation_prompt"])
        self.assertFalse(tokenizer.template_kwargs["enable_thinking"])

    def test_flux2_reports_prompt_truncation_in_progress_and_metadata(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux-model"))
        pipe = _FakePipe()
        pipe.tokenizer = _CountingTokenizer(519)  # type: ignore[attr-defined]
        backend.pipe = pipe
        backend.model_family = "flux2_klein"
        progress: list[tuple[str, str]] = []

        with patch.object(backend, "load", return_value=None):
            backend.generate(
                ImageRequest(
                    prompt="A detailed scene prompt.",
                    width=8,
                    height=8,
                    steps=1,
                    seed=1,
                    progress_callback=lambda update: progress.append((update.phase, update.detail)),
                )
            )

        self.assertIn(
            ("prompt_limit", "519 tokens after FLUX chat formatting; the ending will be truncated"),
            progress,
        )
        self.assertEqual(backend.last_metadata["prompt_token_count"], 519)
        self.assertEqual(backend.last_metadata["prompt_token_limit"], 512)
        self.assertTrue(backend.last_metadata["prompt_truncated"])

    def test_missing_model_path_error_includes_setup_hint(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path="missing-flux-model"))

        with self.assertRaises(FileNotFoundError) as error:
            backend.load()

        self.assertIn("scripts/download_models.py", str(error.exception))
        self.assertIn("--image-backend flux", str(error.exception))
        self.assertIn("image_backend.model_path", str(error.exception))

    def test_incomplete_model_folder_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux"
            model_path.mkdir()
            backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path=str(model_path)))

            with self.assertRaises(FileNotFoundError) as error:
                backend.load()

        self.assertIn("missing model_index.json", str(error.exception))
        self.assertIn("download_models.py", str(error.exception))
        self.assertIn("--image-backend flux", str(error.exception))

    def test_incomplete_flux2_fp8_folder_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux2-fp8"
            model_path.mkdir()
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_fp8_local", model_path=str(model_path))
            )

            with self.assertRaises(FileNotFoundError) as error:
                backend._resolve_flux2_klein_fp8_checkpoint(model_path)

        self.assertIn("FLUX.2 Klein FP8 checkpoint is missing", str(error.exception))
        self.assertIn("--image-backend flux2-klein-fp8", str(error.exception))

    def test_raw_fp8_transformer_only_checkpoint_is_detected_for_custom_load_path(self) -> None:
        import torch
        from safetensors.torch import save_file

        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("PyTorch build lacks float8_e4m3fn")

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "snofs_v14_distilled_fp8.safetensors"
            save_file(
                {
                    "txt_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "img_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "final_layer.linear.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "double_blocks.0.img_attn.qkv.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "single_blocks.0.linear1.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                },
                str(checkpoint),
                metadata={"format": "pt"},
            )
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_fp8_local", model_path=str(checkpoint))
            )

            resolved = backend._resolve_flux2_klein_fp8_checkpoint(checkpoint)
            checkpoint_format = backend._flux2_klein_fp8_checkpoint_format(checkpoint)

        self.assertEqual(resolved, checkpoint)
        self.assertEqual(checkpoint_format, "raw_transformer_fp8")

    def test_raw_fp8_transformer_loader_reuses_base_config_and_skips_unsafe_layerwise_cast(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "raw_fp8.safetensors"
            component_path = root / "flux2-klein-9b"
            transformer_config = component_path / "transformer" / "config.json"
            transformer_config.parent.mkdir(parents=True)
            transformer_config.write_text('{"num_layers": 8}', encoding="utf-8")
            save_file(
                {
                    "txt_in.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                    "img_in.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                },
                str(checkpoint),
                metadata={"format": "pt"},
            )
            backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_fp8_local", model_path=str(checkpoint)))
            backend.device = "cuda"
            stages: list[dict[str, object]] = []
            _FakeRawTransformer.instances.clear()

            transformer = backend._load_raw_flux2_klein_fp8_transformer(
                checkpoint,
                component_path,
                torch.bfloat16,
                torch,
                _FakeRawTransformer,
                stages,
            )

        fake = _FakeRawTransformer.instances[0]
        self.assertIs(transformer, fake)
        self.assertEqual(fake.config["num_layers"], 8)
        self.assertEqual(fake.loaded_keys, ["context_embedder.weight", "x_embedder.weight"])
        self.assertIsNone(fake.layerwise_casting)
        self.assertFalse(backend._true_fp8_linear_metadata["unsafe_diffusers_layerwise_fp8"])
        self.assertIn("torch.addmm", str(backend._true_fp8_linear_metadata["fallback_reason"]))
        self.assertEqual(fake.to_calls[-1]["args"], ("cuda",))

    def test_raw_fp8_transformer_key_conversion_maps_ai_toolkit_names_to_diffusers(self) -> None:
        import torch

        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_fp8_local", model_path="raw.safetensors"))
        qkv = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)

        converted = backend._convert_raw_flux2_klein_state_dict_to_diffusers(
            {
                "img_in.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "txt_in.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "time_in.in_layer.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "double_blocks.0.img_attn.qkv.weight": qkv,
                "double_blocks.0.txt_attn.proj.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "double_blocks.0.img_attn.norm.query_norm.scale": torch.ones((1,), dtype=torch.bfloat16),
                "double_blocks.0.txt_mlp.2.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "single_blocks.3.linear1.weight": torch.ones((1, 1), dtype=torch.bfloat16),
                "single_blocks.3.norm.key_norm.scale": torch.ones((1,), dtype=torch.bfloat16),
                "final_layer.linear.weight": torch.ones((1, 1), dtype=torch.bfloat16),
            }
        )

        self.assertIn("x_embedder.weight", converted)
        self.assertIn("context_embedder.weight", converted)
        self.assertIn("time_guidance_embed.timestep_embedder.linear_1.weight", converted)
        self.assertIn("transformer_blocks.0.attn.to_q.weight", converted)
        self.assertIn("transformer_blocks.0.attn.to_k.weight", converted)
        self.assertIn("transformer_blocks.0.attn.to_v.weight", converted)
        self.assertIn("transformer_blocks.0.attn.to_add_out.weight", converted)
        self.assertIn("transformer_blocks.0.attn.norm_q.weight", converted)
        self.assertIn("transformer_blocks.0.ff_context.linear_out.weight", converted)
        self.assertIn("single_transformer_blocks.3.attn.to_qkv_mlp_proj.weight", converted)
        self.assertIn("single_transformer_blocks.3.attn.norm_k.weight", converted)
        self.assertIn("proj_out.weight", converted)
        self.assertTrue(torch.equal(converted["transformer_blocks.0.attn.to_q.weight"], qkv[:2]))
        self.assertTrue(torch.equal(converted["transformer_blocks.0.attn.to_k.weight"], qkv[2:4]))
        self.assertTrue(torch.equal(converted["transformer_blocks.0.attn.to_v.weight"], qkv[4:]))

    def test_raw_fp8_checkpoint_load_assembles_klein_pipeline_from_base_components(self) -> None:
        import sys
        import types

        import torch
        from safetensors.torch import save_file

        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("PyTorch build lacks float8_e4m3fn")

        class FakeComponent:
            calls: list[dict[str, object]] = []

            def __init__(self, name: str) -> None:
                self.name = name
                self.to_device: str | None = None

            def to(self, device: str) -> "FakeComponent":
                self.to_device = device
                return self

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                cls.calls.append({"path": path, **kwargs})
                return cls(cls.__name__)

        class FakeScheduler(FakeComponent):
            pass

        class FakeTokenizer:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeTokenizer":
                cls.calls.append({"path": path, **kwargs})
                return cls()

        class FakeFlux2KleinPipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self.progress_disabled = False

            def set_progress_bar_config(self, **kwargs: object) -> None:
                self.progress_disabled = bool(kwargs.get("disable"))

        class FakeFlux2KleinKVPipeline(FakeFlux2KleinPipeline):
            pass

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeScheduler
        fake_diffusers.Flux2KleinKVPipeline = FakeFlux2KleinKVPipeline
        fake_diffusers.Flux2KleinPipeline = FakeFlux2KleinPipeline
        fake_diffusers.Flux2Transformer2DModel = object
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen2TokenizerFast = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeComponent

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "snofs_v14_distilled_fp8.safetensors"
            component_path = root / "flux2-klein-9b"
            (component_path / "scheduler").mkdir(parents=True)
            (component_path / "text_encoder").mkdir()
            (component_path / "tokenizer").mkdir()
            (component_path / "transformer").mkdir()
            (component_path / "vae").mkdir()
            (component_path / "model_index.json").write_text("{}", encoding="utf-8")
            (component_path / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "model.safetensors").write_bytes(b"placeholder")
            (component_path / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            (component_path / "transformer" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "vae" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            save_file(
                {
                    "txt_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "img_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "final_layer.linear.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "double_blocks.0.img_attn.qkv.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "single_blocks.0.linear1.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                },
                str(checkpoint),
                metadata={"format": "pt"},
            )
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type="flux2_klein_fp8_local",
                    model_path=str(checkpoint),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"
            raw_transformer = object()

            with (
                patch.dict(
                    os.environ,
                    {"NAPKIN_ART_ENABLE_RAW_FLUX2_FP8": "1", "NAPKIN_ART_FLUX2_QWEN_QUANT": "bf16"},
                    clear=False,
                ),
                patch.dict(sys.modules, {"diffusers": fake_diffusers, "transformers": fake_transformers}),
                patch.object(
                    backend,
                    "_load_raw_flux2_klein_fp8_transformer",
                    return_value=raw_transformer,
                ) as load_raw,
            ):
                backend._load_flux2_klein_fp8(checkpoint, torch.bfloat16, torch)

        self.assertEqual(backend.model_family, "flux2_klein_raw_fp8")
        self.assertEqual(backend.placement, "cuda_fp8_flux2_klein")
        self.assertIsInstance(backend.pipe, FakeFlux2KleinPipeline)
        self.assertNotIsInstance(backend.pipe, FakeFlux2KleinKVPipeline)
        self.assertIs(backend.pipe.kwargs["transformer"], raw_transformer)
        self.assertIsInstance(backend.pipe.kwargs["tokenizer"], FakeTokenizer)
        self.assertTrue(backend.pipe.progress_disabled)
        self.assertEqual(backend.last_load_metadata["checkpoint_format"], "raw_transformer_fp8")
        self.assertEqual(Path(str(backend.last_load_metadata["component_path"])), component_path)
        load_raw.assert_called_once()
        self.assertEqual(load_raw.call_args.args[0], checkpoint)
        self.assertEqual(load_raw.call_args.args[1], component_path)

    def test_raw_fp8_checkpoint_is_disabled_without_experiment_flag(self) -> None:
        import sys
        import types

        import torch
        from safetensors.torch import save_file

        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("PyTorch build lacks float8_e4m3fn")

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = object
        fake_diffusers.FlowMatchEulerDiscreteScheduler = object
        fake_diffusers.Flux2KleinKVPipeline = object
        fake_diffusers.Flux2KleinPipeline = object
        fake_diffusers.Flux2Transformer2DModel = object
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen2TokenizerFast = object
        fake_transformers.Qwen3ForCausalLM = object

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "raw_fp8.safetensors"
            component_path = root / "flux2-klein-9b"
            (component_path / "scheduler").mkdir(parents=True)
            (component_path / "text_encoder").mkdir()
            (component_path / "tokenizer").mkdir()
            (component_path / "transformer").mkdir()
            (component_path / "vae").mkdir()
            (component_path / "model_index.json").write_text("{}", encoding="utf-8")
            (component_path / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "model.safetensors").write_bytes(b"placeholder")
            (component_path / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            (component_path / "transformer" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "vae" / "config.json").write_text("{}", encoding="utf-8")
            (component_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            save_file(
                {
                    "txt_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "img_in.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "final_layer.linear.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "double_blocks.0.img_attn.qkv.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                    "single_blocks.0.linear1.weight": torch.ones((1, 1), dtype=torch.float8_e4m3fn),
                },
                str(checkpoint),
                metadata={"format": "pt"},
            )
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type="flux2_klein_fp8_local",
                    model_path=str(checkpoint),
                    transformer_path=str(component_path),
                )
            )

            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"diffusers": fake_diffusers, "transformers": fake_transformers}),
                self.assertRaises(RuntimeError) as error,
            ):
                os.environ.pop("NAPKIN_ART_ENABLE_RAW_FLUX2_FP8", None)
                backend._load_flux2_klein_fp8(checkpoint, torch.bfloat16, torch)

        self.assertIn("raw transformer-only FLUX.2 FP8 checkpoint", str(error.exception))
        self.assertIn("NAPKIN_ART_ENABLE_RAW_FLUX2_FP8", str(error.exception))

    def test_flux2_fp8_component_folder_validation_requires_base_components(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            component_path = Path(temp_dir) / "flux2-klein-9b"
            component_path.mkdir()
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_fp8_local", model_path=str(Path(temp_dir) / "fp8"))
            )

            with self.assertRaises(FileNotFoundError) as error:
                backend._validate_flux2_klein_component_path(component_path)

        self.assertIn("FLUX.2 Klein component folder is incomplete", str(error.exception))
        self.assertIn("model_index.json", str(error.exception))
        self.assertIn("text_encoder/model*.safetensors", str(error.exception))

    def test_gpu_only_policy_rejects_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux"
            model_path.mkdir()
            (model_path / "model_index.json").write_text("{}", encoding="utf-8")
            backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path=str(model_path)))

            with patch("torch.cuda.is_available", return_value=False):
                with self.assertRaises(RuntimeError) as error:
                    backend.load()

        self.assertIn("GPU-only image generation", str(error.exception))
        self.assertIn("will not fall back to CPU", str(error.exception))

    def test_windows_defaults_to_serial_checkpoint_loading(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with (
            patch("pipeline.backends.flux_local.os.name", "nt"),
            patch.dict(
                os.environ,
                {
                    "HF_ENABLE_PARALLEL_LOADING": "true",
                    "HF_PARALLEL_LOADING_WORKERS": "4",
                },
                clear=False,
            ),
        ):
            os.environ.pop("NAPKIN_ART_ENABLE_PARALLEL_LOADING", None)
            os.environ.pop("NAPKIN_ART_DISABLE_PARALLEL_LOADING", None)
            backend._enable_fast_loading_defaults()

            self.assertEqual(os.environ["HF_ENABLE_PARALLEL_LOADING"], "false")
            self.assertNotIn("HF_PARALLEL_LOADING_WORKERS", os.environ)

    def test_parallel_checkpoint_loading_can_be_opted_in(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with (
            patch("pipeline.backends.flux_local.os.name", "nt"),
            patch.dict(os.environ, {"NAPKIN_ART_ENABLE_PARALLEL_LOADING": "1"}, clear=False),
        ):
            os.environ.pop("HF_ENABLE_PARALLEL_LOADING", None)
            os.environ.pop("HF_PARALLEL_LOADING_WORKERS", None)
            backend._enable_fast_loading_defaults()

            self.assertEqual(os.environ["HF_ENABLE_PARALLEL_LOADING"], "true")
            self.assertEqual(os.environ["HF_PARALLEL_LOADING_WORKERS"], "4")

    def test_flux2_qint8_offload_is_disabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux2-qint8"
            model_path.mkdir()
            (model_path / "model_index.json").write_text(
                '{"_class_name": "Flux2KleinKVOffloadPipeline"}',
                encoding="utf-8",
            )
            backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_qint8_local", model_path=str(model_path)))

            with patch("torch.cuda.is_available", return_value=True):
                with self.assertRaises(RuntimeError) as error:
                    backend.load()

        self.assertIn("CPU<->GPU offload", str(error.exception))
        self.assertIn("disabled", str(error.exception))

    def test_incomplete_flux2_4b_int8_folder_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux2-4b-int8"
            model_path.mkdir()
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_4b_int8_local", model_path=str(model_path))
            )

            with self.assertRaises(FileNotFoundError) as error:
                backend._validate_flux2_klein_4b_int8_path(model_path)

        self.assertIn("FLUX.2 Klein 4B int8 folder is incomplete", str(error.exception))
        self.assertIn("quantized_flux2.py", str(error.exception))
        self.assertIn("--image-backend flux2-klein-4b-int8", str(error.exception))

    def test_flux2_4b_int8_loader_assembles_resident_quantized_pipeline(self) -> None:
        import sys
        import types

        import torch

        class EmptyWeights:
            def __enter__(self) -> None:
                return None

            def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
                return False

        class FakeComponent:
            calls: list[dict[str, object]] = []

            def __init__(self, name: str) -> None:
                self.name = name
                self.to_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                cls.calls.append({"path": path, **kwargs})
                return cls(cls.__name__)

            def to(self, *args: object, **kwargs: object) -> "FakeComponent":
                self.to_calls.append((args, kwargs))
                return self

        class FakeScheduler(FakeComponent):
            pass

        class FakeTextEncoder:
            def __init__(self, config: object) -> None:
                self.config = config
                self.eval_called = False
                self.to_kwargs: dict[str, object] = {}
                self.quantized = False

            def eval(self) -> None:
                self.eval_called = True

            def to(self, device: str, dtype: object | None = None) -> "FakeTextEncoder":
                self.to_kwargs = {"device": device, "dtype": dtype}
                return self

        class FakeAutoConfig:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> dict[str, object]:
                cls.calls.append({"path": path, **kwargs})
                return {"path": path}

        class FakeTokenizer:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeTokenizer":
                cls.calls.append({"path": path, **kwargs})
                return cls()

        class FakeFlux2KleinPipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self.progress_disabled = False

            def set_progress_bar_config(self, **kwargs: object) -> None:
                self.progress_disabled = bool(kwargs.get("disable"))

        def fake_requantize(model: object, state_dict: object, quantization_map: object) -> None:
            model.quantized = True

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeScheduler
        fake_diffusers.Flux2KleinPipeline = FakeFlux2KleinPipeline
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoConfig = FakeAutoConfig
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeTextEncoder
        fake_accelerate = types.ModuleType("accelerate")
        fake_accelerate.init_empty_weights = lambda: EmptyWeights()
        fake_optimum = types.ModuleType("optimum")
        fake_quanto = types.ModuleType("optimum.quanto")
        fake_quanto.requantize = fake_requantize
        fake_safetensors = types.ModuleType("safetensors")
        fake_safetensors_torch = types.ModuleType("safetensors.torch")
        fake_safetensors_torch.load_file = lambda path, device="cpu": {"weight": object()}

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "flux2-klein-4b-int8"
            component_path = root / "flux2-klein-4b-components"
            (model_path / "text_encoder").mkdir(parents=True)
            (model_path / "tokenizer").mkdir()
            (model_path / "vae").mkdir()
            (component_path / "scheduler").mkdir(parents=True)
            (model_path / "quantized_flux2.py").write_text(
                "\n".join(
                    [
                        "class QuantizedFlux2Transformer2DModel:",
                        "    def __init__(self):",
                        "        self._wrapped = 'wrapped-transformer'",
                        "        self.to_kwargs = {}",
                        "    @classmethod",
                        "    def from_pretrained(cls, path):",
                        "        return cls()",
                        "    def to(self, **kwargs):",
                        "        self.to_kwargs = kwargs",
                        "        return self",
                    ]
                ),
                encoding="utf-8",
            )
            for path in [
                model_path / "config.json",
                model_path / "quanto_qmap.json",
                model_path / "text_encoder" / "config.json",
                model_path / "text_encoder" / "quanto_qmap.json",
                model_path / "tokenizer" / "tokenizer.json",
                model_path / "vae" / "config.json",
                component_path / "model_index.json",
                component_path / "scheduler" / "scheduler_config.json",
            ]:
                path.write_text("{}", encoding="utf-8")
            (model_path / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            (model_path / "text_encoder" / "model.safetensors").write_bytes(b"placeholder")
            (model_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type="flux2_klein_4b_int8_local",
                    model_path=str(model_path),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"

            with patch.dict(
                sys.modules,
                {
                    "diffusers": fake_diffusers,
                    "transformers": fake_transformers,
                    "accelerate": fake_accelerate,
                    "optimum": fake_optimum,
                    "optimum.quanto": fake_quanto,
                    "safetensors": fake_safetensors,
                    "safetensors.torch": fake_safetensors_torch,
                },
            ):
                backend._load_flux2_klein_4b_int8(model_path, torch.bfloat16, torch)

        self.assertEqual(backend.model_family, "flux2_klein_4b_int8")
        self.assertEqual(backend.placement, "cuda_qint8_flux2_klein_4b")
        self.assertIsInstance(backend.pipe, FakeFlux2KleinPipeline)
        self.assertEqual(backend.pipe.kwargs["transformer"], "wrapped-transformer")
        self.assertIsInstance(backend.pipe.kwargs["text_encoder"], FakeTextEncoder)
        self.assertTrue(backend.pipe.kwargs["text_encoder"].quantized)
        self.assertIsInstance(backend.pipe.kwargs["scheduler"], FakeScheduler)
        self.assertTrue(backend.pipe.progress_disabled)
        self.assertTrue(backend.last_load_metadata["text_encoder_quantized"])
        self.assertTrue(backend.last_load_metadata["transformer_quantized"])
        self.assertEqual(Path(str(backend.last_load_metadata["component_path"])), component_path)
        self.assertIn(
            {
                "path": str(model_path / "vae"),
                "device_map": "cuda",
                "torch_dtype": torch.bfloat16,
                "local_files_only": True,
            },
            FakeComponent.calls,
        )
        self.assertIn(
            {"path": str(component_path), "subfolder": "scheduler", "local_files_only": True},
            FakeComponent.calls,
        )

    def test_flux2_4b_int8_shared_loader_reuses_resident_qwen(self) -> None:
        import sys
        import types

        import torch

        class FakeComponent:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                return cls()

            def to(self, *args: object, **kwargs: object) -> "FakeComponent":
                return self

        class FakePipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            def set_progress_bar_config(self, **kwargs: object) -> None:
                pass

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeComponent
        fake_diffusers.Flux2KleinPipeline = FakePipeline
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoConfig = object
        fake_transformers.AutoTokenizer = object
        fake_transformers.Qwen3ForCausalLM = object
        fake_accelerate = types.ModuleType("accelerate")
        fake_accelerate.init_empty_weights = object
        fake_optimum = types.ModuleType("optimum")
        fake_quanto = types.ModuleType("optimum.quanto")
        fake_quanto.requantize = object
        fake_safetensors = types.ModuleType("safetensors")
        fake_safetensors_torch = types.ModuleType("safetensors.torch")
        fake_safetensors_torch.load_file = object
        shared_model = object()
        shared_tokenizer = object()
        runtime = types.SimpleNamespace(
            model=shared_model,
            tokenizer=shared_tokenizer,
            quantization="int8",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "flux2-klein-4b-int8"
            component_path = root / "flux2-klein-4b-components"
            (model_path / "text_encoder").mkdir(parents=True)
            (model_path / "tokenizer").mkdir()
            (model_path / "vae").mkdir()
            (component_path / "scheduler").mkdir(parents=True)
            (model_path / "quantized_flux2.py").write_text(
                "\n".join(
                    [
                        "class QuantizedFlux2Transformer2DModel:",
                        "    def __init__(self): self._wrapped = 'wrapped-transformer'",
                        "    @classmethod",
                        "    def from_pretrained(cls, path): return cls()",
                        "    def to(self, **kwargs): return self",
                    ]
                ),
                encoding="utf-8",
            )
            for path in [
                model_path / "config.json",
                model_path / "quanto_qmap.json",
                model_path / "text_encoder" / "config.json",
                model_path / "text_encoder" / "quanto_qmap.json",
                model_path / "tokenizer" / "tokenizer.json",
                model_path / "vae" / "config.json",
                component_path / "model_index.json",
                component_path / "scheduler" / "scheduler_config.json",
            ]:
                path.write_text("{}", encoding="utf-8")
            (model_path / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            (model_path / "text_encoder" / "model.safetensors").write_bytes(b"placeholder")
            (model_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"placeholder")
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type=SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
                    model_path=str(model_path),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"

            with (
                patch.dict(
                    sys.modules,
                    {
                        "diffusers": fake_diffusers,
                        "transformers": fake_transformers,
                        "accelerate": fake_accelerate,
                        "optimum": fake_optimum,
                        "optimum.quanto": fake_quanto,
                        "safetensors": fake_safetensors,
                        "safetensors.torch": fake_safetensors_torch,
                    },
                ),
                patch(
                    "pipeline.flux2_qwen_runtime.shared_flux2_qwen_runtime",
                    return_value=runtime,
                ) as shared_runtime,
            ):
                backend._load_flux2_klein_4b_int8(model_path, torch.bfloat16, torch)

        shared_runtime.assert_called_once_with(model_path)
        self.assertEqual(backend.model_family, "flux2_klein_4b_int8_shared_qwen")
        self.assertIs(backend.pipe.kwargs["text_encoder"], shared_model)
        self.assertIs(backend.pipe.kwargs["tokenizer"], shared_tokenizer)
        self.assertTrue(backend.pipe.kwargs["is_distilled"])
        self.assertTrue(backend.last_load_metadata["shared_qwen_resident"])
        self.assertEqual(backend.last_load_metadata["text_encoder_quantization"], "int8")

    def test_flux2_base_loader_assembles_undistilled_pipeline_without_resident_qwen(self) -> None:
        import sys
        import types

        import torch

        class FakeComponent:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                cls.calls.append({"path": path, **kwargs})
                return cls()

            def to(self, *args: object, **kwargs: object) -> "FakeComponent":
                return self

        class FakeTransformer:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> "FakeTransformer":
                cls.calls.append({"path": path, **kwargs})
                return cls()

        class FakePipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self.progress_disabled = False

            def set_progress_bar_config(self, **kwargs: object) -> None:
                self.progress_disabled = bool(kwargs.get("disable"))

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeComponent
        fake_diffusers.Flux2KleinPipeline = FakePipeline
        fake_diffusers.Flux2Transformer2DModel = FakeTransformer

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "flux2-klein-base-9b"
            component_path = root / "flux2-klein-9b"
            checkpoint_path = model_path / "flux-2-klein-base-9b.safetensors"
            model_path.mkdir()
            checkpoint_path.write_bytes(b"base checkpoint")
            for folder in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
                (component_path / folder).mkdir(parents=True, exist_ok=True)
            for path in (
                component_path / "model_index.json",
                component_path / "scheduler" / "scheduler_config.json",
                component_path / "text_encoder" / "config.json",
                component_path / "tokenizer" / "tokenizer.json",
                component_path / "transformer" / "config.json",
                component_path / "vae" / "config.json",
            ):
                path.write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "model.safetensors").write_bytes(b"text")
            (component_path / "vae" / "model.safetensors").write_bytes(b"vae")
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type="flux2_klein_base_local",
                    model_path=str(model_path),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"

            with patch.dict(sys.modules, {"diffusers": fake_diffusers}):
                backend._load_flux2_klein_base(model_path, torch.bfloat16, torch)

        self.assertEqual(backend.model_family, "flux2_klein_base")
        self.assertEqual(backend.placement, "cuda_bf16_flux2_klein_base")
        self.assertIsInstance(backend.pipe, FakePipeline)
        self.assertFalse(backend.pipe.kwargs["is_distilled"])
        self.assertIsNone(backend.pipe.kwargs["text_encoder"])
        self.assertIsNone(backend.pipe.kwargs["tokenizer"])
        self.assertTrue(backend.pipe.progress_disabled)
        self.assertEqual(FakeTransformer.calls[0]["path"], str(checkpoint_path))
        self.assertEqual(FakeTransformer.calls[0]["device"], "cuda")

    def test_flux2_base_shared_loader_attaches_the_global_qwen_runtime(self) -> None:
        import sys
        import types

        import torch

        class FakeComponent:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                return cls()

            def to(self, *args: object, **kwargs: object) -> "FakeComponent":
                return self

        class FakeTransformer:
            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> "FakeTransformer":
                return cls()

        class FakePipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            def set_progress_bar_config(self, **kwargs: object) -> None:
                pass

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeComponent
        fake_diffusers.Flux2KleinPipeline = FakePipeline
        fake_diffusers.Flux2Transformer2DModel = FakeTransformer
        shared_model = object()
        shared_tokenizer = object()
        runtime = type(
            "Runtime",
            (),
            {"model": shared_model, "tokenizer": shared_tokenizer, "quantization": "int8"},
        )()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "flux2-klein-base-9b"
            component_path = root / "flux2-klein-9b"
            model_path.mkdir()
            (model_path / "flux-2-klein-base-9b.safetensors").write_bytes(b"base checkpoint")
            for folder in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
                (component_path / folder).mkdir(parents=True, exist_ok=True)
            for path in (
                component_path / "model_index.json",
                component_path / "scheduler" / "scheduler_config.json",
                component_path / "text_encoder" / "config.json",
                component_path / "tokenizer" / "tokenizer.json",
                component_path / "transformer" / "config.json",
                component_path / "vae" / "config.json",
            ):
                path.write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "model.safetensors").write_bytes(b"text")
            (component_path / "vae" / "model.safetensors").write_bytes(b"vae")
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                    model_path=str(model_path),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"

            with (
                patch.dict(sys.modules, {"diffusers": fake_diffusers}),
                patch("pipeline.flux2_qwen_runtime.shared_flux2_qwen_runtime", return_value=runtime),
            ):
                backend._load_flux2_klein_base(model_path, torch.bfloat16, torch)

        self.assertEqual(backend.model_family, "flux2_klein_base_shared_qwen")
        self.assertEqual(backend.placement, "cuda_bf16_flux2_klein_base_shared_qwen")
        self.assertIs(backend.pipe.kwargs["text_encoder"], shared_model)
        self.assertIs(backend.pipe.kwargs["tokenizer"], shared_tokenizer)
        self.assertFalse(backend.pipe.kwargs["is_distilled"])
        self.assertTrue(backend.last_load_metadata["shared_qwen_resident"])
        self.assertEqual(backend.last_load_metadata["text_encoder_quantization"], "int8")

    def test_flux2_base_fp8_uses_streaming_prequantized_loader(self) -> None:
        import sys
        import types

        import torch

        from pipeline.flux2_fp8_checkpoint import Flux2FP8LoadReport

        class FakeComponent:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> "FakeComponent":
                return cls()

            def to(self, *args: object, **kwargs: object) -> "FakeComponent":
                return self

        class FakeTransformer:
            single_file_calls = 0

            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> "FakeTransformer":
                cls.single_file_calls += 1
                raise AssertionError("FP8 Base must bypass Diffusers' scalar-scale converter")

        class FakePipeline:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            def set_progress_bar_config(self, **kwargs: object) -> None:
                pass

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = FakeComponent
        fake_diffusers.FlowMatchEulerDiscreteScheduler = FakeComponent
        fake_diffusers.Flux2KleinPipeline = FakePipeline
        fake_diffusers.Flux2Transformer2DModel = FakeTransformer
        shared_model = object()
        shared_tokenizer = object()
        runtime = type(
            "Runtime",
            (),
            {
                "model": shared_model,
                "tokenizer": shared_tokenizer,
                "quantization": "int8",
                "prequantized": True,
            },
        )()
        streamed_transformer = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "flux2-klein-base-9b-fp8"
            component_path = root / "flux2-klein-9b"
            model_path.mkdir()
            (model_path / "flux-2-klein-base-9b-fp8.safetensors").write_bytes(b"synthetic fp8")
            for folder in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
                (component_path / folder).mkdir(parents=True, exist_ok=True)
            for path in (
                component_path / "model_index.json",
                component_path / "scheduler" / "scheduler_config.json",
                component_path / "text_encoder" / "config.json",
                component_path / "tokenizer" / "tokenizer.json",
                component_path / "transformer" / "config.json",
                component_path / "vae" / "config.json",
            ):
                path.write_text("{}", encoding="utf-8")
            (component_path / "text_encoder" / "model.safetensors").write_bytes(b"text")
            (component_path / "vae" / "model.safetensors").write_bytes(b"vae")
            backend = FluxLocalBackend(
                ImageBackendConfig(
                    type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                    model_path=str(model_path),
                    transformer_path=str(component_path),
                )
            )
            backend.device = "cuda"

            with (
                patch.dict(sys.modules, {"diffusers": fake_diffusers}),
                patch("pipeline.flux2_qwen_runtime.shared_flux2_qwen_runtime", return_value=runtime),
                patch(
                    "pipeline.flux2_fp8_checkpoint.load_prequantized_flux2_fp8_transformer",
                    return_value=(streamed_transformer, Flux2FP8LoadReport(fp8_linears=108, regular_tensors=125)),
                ) as load_fp8,
            ):
                backend._load_flux2_klein_base(model_path, torch.bfloat16, torch)

        load_fp8.assert_called_once()
        self.assertEqual(FakeTransformer.single_file_calls, 0)
        self.assertIs(backend.pipe.kwargs["transformer"], streamed_transformer)
        self.assertEqual(backend.placement, "cuda_prequantized_fp8_flux2_klein_base_shared_qwen")
        self.assertTrue(backend.last_load_metadata["true_fp8_linear"]["prequantized"])

    def test_missing_configured_transformer_path_error_is_actionable(self) -> None:
        backend = FluxLocalBackend(
            ImageBackendConfig(
                type="flux_local",
                model_path="flux-model",
                transformer_path="missing-transformer",
            )
        )

        with self.assertRaises(FileNotFoundError) as error:
            backend._resolve_transformer_path(Path("flux-model"))

        self.assertIn("Flux quantized transformer not found", str(error.exception))
        self.assertIn("image_backend.transformer_path", str(error.exception))

    def test_ensure_quanto_config_adds_prequantized_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            transformer_path = Path(temp_dir) / "transformer"
            transformer_path.mkdir()
            (transformer_path / "quanto_qmap.json").write_text("{}", encoding="utf-8")
            config_path = transformer_path / "config.json"
            config_path.write_text(
                json.dumps({"_class_name": "FluxTransformer2DModel"}),
                encoding="utf-8",
            )

            backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path="flux-model"))
            backend._ensure_quanto_config(transformer_path)

            config = json.loads(config_path.read_text(encoding="utf-8"))

        self.assertEqual(config["quantization_config"]["quant_method"], "quanto")
        self.assertEqual(config["quantization_config"]["weights_dtype"], "int8")

    def test_direct_cuda_component_load_passes_device_map(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        backend.device = "cuda"
        _FakeLoader.calls = []

        model = backend._load_diffusers_model_direct_or_cpu(
            _FakeLoader,
            Path("component"),
            [],
            "component",
            _FakeTorch(),
            direct_to_cuda=True,
            local_files_only=True,
        )

        self.assertIsInstance(model, _FakeModel)
        self.assertIsNone(model.to_device)
        self.assertEqual(_FakeLoader.calls[0]["device_map"], "cuda")
        self.assertTrue(_FakeLoader.calls[0]["local_files_only"])

    def test_direct_cuda_component_load_falls_back_to_cpu_staging(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        backend.device = "cuda"
        _FlakyCudaLoader.calls = []
        stages: list[dict[str, object]] = []

        model = backend._load_diffusers_model_direct_or_cpu(
            _FlakyCudaLoader,
            Path("component"),
            stages,
            "component",
            _FakeTorch(),
            direct_to_cuda=True,
            local_files_only=True,
        )

        self.assertEqual(model.to_device, "cuda")
        self.assertEqual(len(_FlakyCudaLoader.calls), 2)
        self.assertIn("device_map", _FlakyCudaLoader.calls[0])
        self.assertNotIn("device_map", _FlakyCudaLoader.calls[1])
        self.assertEqual([stage["stage"] for stage in stages], ["component_load_cuda", "component_load_cpu", "component_to_cuda"])

    def test_transformers_direct_cuda_load_can_disable_cpu_staging_fallback(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_fp8_local", model_path="flux-model"))
        backend.device = "cuda"
        _FlakyCudaLoader.calls = []

        with self.assertRaises(RuntimeError) as error:
            backend._load_transformers_model_direct_or_cpu(
                _FlakyCudaLoader,
                Path("component"),
                [],
                "text_encoder",
                _FakeTorch(),
                direct_to_cuda=True,
                allow_cpu_fallback=False,
                local_files_only=True,
            )

        self.assertIn("CPU staging fallback is disabled", str(error.exception))
        self.assertEqual(len(_FlakyCudaLoader.calls), 1)
        self.assertIn("device_map", _FlakyCudaLoader.calls[0])

    def test_layerwise_transformer_direct_cuda_failure_does_not_cpu_stage(self) -> None:
        import sys
        import types

        import torch

        class FakeTransformer:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                cls.calls.append({"path": path, **kwargs})
                if "device_map" in kwargs:
                    raise RuntimeError("cuda load failed")
                raise AssertionError("CPU transformer staging should not be attempted")

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLFlux2 = object
        fake_diffusers.FlowMatchEulerDiscreteScheduler = object
        fake_diffusers.Flux2KleinPipeline = object
        fake_diffusers.Flux2Transformer2DModel = FakeTransformer
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen2TokenizerFast = object
        fake_transformers.Qwen3ForCausalLM = object

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "flux2-klein-9b"
            (model_path / "transformer").mkdir(parents=True)
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path=str(model_path))
            )
            backend.device = "cuda"

            with patch.dict(sys.modules, {"diffusers": fake_diffusers, "transformers": fake_transformers}):
                with self.assertRaisesRegex(RuntimeError, "will not retry this transformer"):
                    backend._load_flux2_klein_layerwise_fp8(model_path, torch.bfloat16, torch)

        self.assertEqual(len(FakeTransformer.calls), 1)
        self.assertIn("device_map", FakeTransformer.calls[0])

    def test_text_encoder_direct_cuda_load_is_disabled_by_default_on_windows(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_DISABLE_DIRECT_CUDA_TEXT_ENCODER", None)
            os.environ.pop("NAPKIN_ART_ENABLE_DIRECT_CUDA_TEXT_ENCODER", None)
            self.assertEqual(backend._prefer_direct_cuda_text_encoder_load(), os.name != "nt")

    def test_text_encoder_direct_cuda_load_can_be_enabled_for_profiling(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(os.environ, {"NAPKIN_ART_ENABLE_DIRECT_CUDA_TEXT_ENCODER": "1"}, clear=False):
            os.environ.pop("NAPKIN_ART_DISABLE_DIRECT_CUDA_TEXT_ENCODER", None)
            self.assertTrue(backend._prefer_direct_cuda_text_encoder_load())

    def test_text_encoder_direct_cuda_load_can_be_disabled(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(
            os.environ,
            {"NAPKIN_ART_DISABLE_DIRECT_CUDA_TEXT_ENCODER": "1", "NAPKIN_ART_ENABLE_DIRECT_CUDA_TEXT_ENCODER": "1"},
            clear=False,
        ):
            self.assertFalse(backend._prefer_direct_cuda_text_encoder_load())

    def test_flux2_qwen_quantization_defaults_to_int8(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_FLUX2_QWEN_QUANT", None)
            self.assertEqual(backend._flux2_qwen_quantization(), "int8")
            self.assertEqual(
                backend._flux2_qwen_quantization_metadata(),
                {"text_encoder_quantization": "int8", "text_encoder_quantized": True},
            )

        with patch.dict(os.environ, {"NAPKIN_ART_FLUX2_QWEN_QUANT": "bf16"}, clear=False):
            self.assertEqual(backend._flux2_qwen_quantization(), "")
            self.assertEqual(
                backend._flux2_qwen_quantization_metadata(),
                {"text_encoder_quantization": "bf16", "text_encoder_quantized": False},
            )

    def test_true_fp8_scaled_mm_is_default_for_flux2_fp8_presets(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR", None)
            os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
            enabled, reason = backend._true_fp8_linear_status()

        self.assertTrue(enabled)
        self.assertEqual(reason, "")

    def test_true_fp8_scaled_mm_remains_opt_in_for_non_fp8_presets(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_4b_int8_local", model_path="flux-model"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR", None)
            os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
            enabled, reason = backend._true_fp8_linear_status()

        self.assertFalse(enabled)
        self.assertIn("experimental", reason)

    def test_true_fp8_scaled_mm_can_be_enabled_for_profiling(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))

        with patch.dict(os.environ, {"NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR": "1"}, clear=False):
            os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
            enabled, reason = backend._true_fp8_linear_status()

        self.assertTrue(enabled)
        self.assertEqual(reason, "")

    def test_true_fp8_scaled_mm_can_be_forced_for_detected_fp8_base_checkpoint(self) -> None:
        backend = FluxLocalBackend(
            ImageBackendConfig(type=SHARED_FLUX2_QWEN_IMAGE_BACKEND, model_path="flux2-base-fp8")
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR", None)
            os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
            enabled, reason = backend._true_fp8_linear_status(force=True)

        self.assertTrue(enabled)
        self.assertEqual(reason, "")

    def test_true_fp8_scaled_mm_can_be_forced_off_for_bf16_lora_requests(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        backend._disable_true_fp8_for_lora_request = True

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR", None)
            os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
            enabled, reason = backend._true_fp8_linear_status()

        self.assertFalse(enabled)
        self.assertIn("NAPKIN_ART_FORCE_BF16_LORA", reason)

    def test_layerwise_fp8_lora_uses_fp8_by_default_and_bf16_only_when_forced(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        loras_active = [{"id": "style", "adapter_type": "lora"}]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAPKIN_ART_FORCE_BF16_LORA", None)
            self.assertFalse(backend._lora_safe_bf16_transformer_requested(loras_active))

        with patch.dict(os.environ, {"NAPKIN_ART_FORCE_BF16_LORA": "1"}, clear=False):
            self.assertTrue(backend._lora_safe_bf16_transformer_requested(loras_active))

    def test_unsafe_diffusers_layerwise_fp8_requires_escape_hatch(self) -> None:
        import torch

        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        backend.device = "cuda"
        fake = _FakeRawTransformer({"num_layers": 1})
        stages: list[dict[str, object]] = []

        with patch.dict(os.environ, {"NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR": "1"}, clear=False):
            os.environ.pop("NAPKIN_ART_ENABLE_UNSAFE_DIFFUSERS_LAYERWISE_FP8", None)
            metadata = backend._enable_flux2_fp8_storage(
                fake,
                torch,
                torch.bfloat16,
                stages,
                "transformer_enable_layerwise_fp8_cuda",
            )

        self.assertIsNone(fake.layerwise_casting)
        self.assertFalse(metadata["unsafe_diffusers_layerwise_fp8"])

        with patch.dict(
            os.environ,
            {
                "NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR": "1",
                "NAPKIN_ART_ENABLE_UNSAFE_DIFFUSERS_LAYERWISE_FP8": "1",
            },
            clear=False,
        ):
            metadata = backend._enable_flux2_fp8_storage(
                fake,
                torch,
                torch.bfloat16,
                stages,
                "transformer_enable_layerwise_fp8_cuda",
            )

        self.assertEqual(fake.layerwise_casting["storage_dtype"], torch.float8_e4m3fn)
        self.assertEqual(fake.layerwise_casting["compute_dtype"], torch.bfloat16)
        self.assertTrue(metadata["unsafe_diffusers_layerwise_fp8"])

    def test_lora_safe_bf16_transformer_skips_unsafe_layerwise_fp8(self) -> None:
        import torch

        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path="flux-model"))
        backend.device = "cuda"
        backend._disable_true_fp8_for_lora_request = True
        fake = _FakeRawTransformer({"num_layers": 1})

        with patch.dict(os.environ, {"NAPKIN_ART_ENABLE_UNSAFE_DIFFUSERS_LAYERWISE_FP8": "1"}, clear=False):
            metadata = backend._enable_flux2_fp8_storage(
                fake,
                torch,
                torch.bfloat16,
                [],
                "transformer_enable_layerwise_fp8_cuda",
            )

        self.assertIsNone(fake.layerwise_casting)
        self.assertTrue(metadata["bf16_transformer_for_lora"])
        self.assertFalse(metadata["unsafe_diffusers_layerwise_fp8"])
        self.assertEqual(backend._layerwise_flux2_placement(), "cuda_bf16_lora_safe_flux2_klein")

    def test_prompt_embed_cache_round_trips_tensor(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir) / "home"
            backend = FluxLocalBackend(
                ImageBackendConfig(type="flux2_klein_layerwise_fp8_local", model_path=str(Path(temp_dir) / "model"))
            )
            embeds = torch.ones((1, 2, 3), dtype=torch.bfloat16)
            with patch.dict(os.environ, {"NAPKIN_ART_HOME": str(home)}, clear=False):
                backend._save_prompt_embed_cache("a prompt", embeds, 512, (9, 18, 27))
                loaded = backend._load_prompt_embed_cache("a prompt", 512, (9, 18, 27))

        self.assertIsNotNone(loaded)
        self.assertTrue(torch.equal(loaded, embeds))
        self.assertIsNotNone(backend._prompt_embed_cache_path)

    def test_layerwise_fp8_loads_qwen_on_fresh_cache_hit_by_default(self) -> None:
        backend = _CacheHitFreshBackend()

        image = backend.generate(ImageRequest(prompt="cached prompt", width=8, height=8, steps=1, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.load_skip_flags, [False])
        self.assertIsInstance(backend.pipe, _FakePromptEncoderPipe)
        self.assertIsNotNone(backend.pipe.text_encoder)

    def test_layerwise_fp8_can_skip_qwen_on_fresh_cache_hit_with_escape_hatch(self) -> None:
        backend = _CacheHitFreshBackend()

        with patch.dict(os.environ, {"NAPKIN_ART_SKIP_QWEN_ON_CACHE_HIT": "1"}, clear=False):
            image = backend.generate(ImageRequest(prompt="cached prompt", width=8, height=8, steps=1, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.load_skip_flags, [True])
        self.assertIsInstance(backend.pipe, _FakeNoTextPromptEncoderPipe)
        self.assertIsNone(backend.pipe.text_encoder)

    def test_cache_only_pipeline_loads_and_keeps_prompt_encoder_when_prompt_embed_cache_misses(self) -> None:
        backend = _ReloadingBackend()
        fake_pipe = backend.pipe

        image = backend.generate(ImageRequest(prompt="new uncached prompt", width=8, height=8, steps=1, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.unload_calls, 0)
        self.assertEqual(backend.load_calls, 1)
        self.assertEqual(backend.prompt_encoder_load_calls, 1)
        self.assertIs(backend.pipe, fake_pipe)
        self.assertIsNotNone(fake_pipe.text_encoder)
        self.assertIsNotNone(fake_pipe.tokenizer)
        self.assertEqual(fake_pipe.encode_calls, 1)
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertIsNone(fake_pipe.kwargs["prompt"])
        self.assertIn("prompt_embeds", fake_pipe.kwargs)

    def test_layerwise_fp8_keeps_text_encoder_after_prompt_embedding_by_default(self) -> None:
        backend = _EncodingBackend()
        fake_pipe = backend.pipe

        image = backend.generate(ImageRequest(prompt="cache this prompt", width=8, height=8, steps=1, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.text_encoder)
        self.assertIsNotNone(fake_pipe.tokenizer)
        self.assertEqual(fake_pipe.encode_calls, 1)
        self.assertEqual(backend.saved_prompt, "cache this prompt")
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertIsNone(fake_pipe.kwargs["prompt"])
        self.assertIn("prompt_embeds", fake_pipe.kwargs)

    def test_layerwise_fp8_can_drop_text_encoder_with_escape_hatch(self) -> None:
        backend = _EncodingBackend()
        fake_pipe = backend.pipe

        with patch.dict(os.environ, {"NAPKIN_ART_DROP_QWEN_AFTER_PROMPT": "1"}, clear=False):
            image = backend.generate(ImageRequest(prompt="cache this prompt", width=8, height=8, steps=1, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertIsNone(fake_pipe.text_encoder)
        self.assertIsNone(fake_pipe.tokenizer)

    def test_quantized_transformer_uses_inprocess_generation_by_default(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path="flux-model"))
        fake_pipe = _FakePipe()
        backend.pipe = fake_pipe

        with (
            patch.object(backend, "_has_quantized_transformer", return_value=True),
            patch.dict("os.environ", {"NAPKIN_ART_FLUX_EXECUTION": "auto"}, clear=False),
        ):
            image = backend.generate(ImageRequest(prompt="prompt", width=8, height=8, steps=3, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 3)
        self.assertEqual(backend.last_metadata["execution"], "inprocess")
        self.assertEqual(backend.last_metadata["placement"], "cpu")

    def test_old_child_execution_env_vars_are_ignored(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux_local", model_path="flux-model"))
        fake_pipe = _FakePipe()
        backend.pipe = fake_pipe

        with patch.dict(
            "os.environ",
            {"NAPKIN_ART_FLUX_EXECUTION": "child", "NAPKIN_ART_FLUX_CHILD": "1"},
            clear=False,
        ):
            image = backend.generate(ImageRequest(prompt="prompt", width=8, height=8, steps=2, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.last_metadata["execution"], "inprocess")

    def test_flux2_klein_uses_inprocess_generation_without_flux1_transformer(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
        fake_pipe = _FakePipe()
        backend.pipe = fake_pipe
        backend.model_family = "flux2_klein"

        with patch.dict("os.environ", {"NAPKIN_ART_FLUX_EXECUTION": "auto"}, clear=False):
            image = backend.generate(
                ImageRequest(prompt="prompt", width=8, height=8, steps=16, cfg_scale=1.0, seed=1)
            )

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 16)
        self.assertEqual(fake_pipe.kwargs["guidance_scale"], 1.0)
        self.assertNotIn("max_sequence_length", fake_pipe.kwargs)
        self.assertEqual(backend.last_metadata["model_family"], "flux2_klein")

    def test_flux2_klein_base_uses_cfg_and_requested_step_count(self) -> None:
        backend = _BaseCacheHitBackend()
        fake_pipe = backend.pipe

        image = backend.generate(
            ImageRequest(prompt="prompt", width=832, height=1216, steps=8, cfg_scale=5.0, seed=1)
        )

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertIsNone(fake_pipe.kwargs["prompt"])
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 8)
        self.assertEqual(fake_pipe.kwargs["guidance_scale"], 5.0)
        self.assertIn("prompt_embeds", fake_pipe.kwargs)
        self.assertIn("negative_prompt_embeds", fake_pipe.kwargs)
        self.assertEqual(backend.last_metadata["actual_steps"], 8)
        self.assertFalse(backend.last_metadata["is_distilled"])
        self.assertEqual(backend.last_metadata["sigma_schedule"], "flux2_empirical")

    def test_shared_qwen_base_uses_resident_encoder_without_prompt_embed_swap(self) -> None:
        backend = _SharedBaseBackend()
        fake_pipe = backend.pipe

        with (
            patch("pipeline.model_lifecycle.shared_pipeline_is_managed", return_value=True),
            patch.object(backend, "load") as load,
        ):
            image = backend.generate(
                ImageRequest(prompt="prompt", width=832, height=1216, steps=8, cfg_scale=5.0, seed=1)
            )

        self.assertEqual(image.size, (8, 8))
        load.assert_not_called()
        self.assertEqual(fake_pipe.kwargs["prompt"], "prompt")
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 8)
        self.assertEqual(fake_pipe.kwargs["guidance_scale"], 5.0)
        self.assertNotIn("prompt_embeds", fake_pipe.kwargs)
        self.assertNotIn("negative_prompt_embeds", fake_pipe.kwargs)
        self.assertTrue(backend.last_metadata["shared_qwen_resident"])

    def test_flux_progress_distinguishes_submission_from_gpu_execution(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
        backend.pipe = _CallbackPipe()
        backend.model_family = "flux2_klein"
        events = []

        image = backend.generate(
            ImageRequest(
                prompt="prompt",
                width=8,
                height=8,
                steps=3,
                cfg_scale=1.0,
                seed=1,
                progress_callback=events.append,
            )
        )

        self.assertEqual(image.size, (8, 8))
        self.assertIn("Submitting denoise steps", [event.label for event in events])
        self.assertIn("GPU processing queued denoise", [event.label for event in events])
        self.assertIn("Checking image", [event.label for event in events])
        final_step = [event for event in events if event.current == 3 and event.total == 3][0]
        self.assertEqual(final_step.phase, "denoise_submit")
        self.assertEqual(final_step.label, "Submitting denoise steps")
        gpu_execution = [event for event in events if event.label == "GPU processing queued denoise"][0]
        self.assertIsNone(gpu_execution.fraction)
        self.assertIn("waiting for GPU completion", gpu_execution.detail)
        self.assertEqual(events[-1].label, "Preview ready")

    def test_flux2_klein_qint8_accepts_custom_pipeline_return_shape(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_qint8_local", model_path="flux2-klein-qint8-model"))
        fake_pipe = _FakeQint8Pipe()
        backend.pipe = fake_pipe
        backend.model_family = "flux2_klein_qint8"

        with patch.dict("os.environ", {"NAPKIN_ART_FLUX_EXECUTION": "auto"}, clear=False):
            image = backend.generate(
                ImageRequest(prompt="prompt", width=8, height=8, steps=16, cfg_scale=1.0, seed=1)
            )

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 16)
        self.assertEqual(fake_pipe.kwargs["max_sequence_length"], 512)
        self.assertEqual(backend.last_metadata["model_family"], "flux2_klein_qint8")

    def test_flux2_klein_4b_int8_caps_to_distilled_steps_and_disables_cfg(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_4b_int8_local", model_path="flux2-klein-4b-int8-model"))
        fake_pipe = _FakePipe()
        backend.pipe = fake_pipe
        backend.model_family = "flux2_klein_4b_int8"

        image = backend.generate(ImageRequest(prompt="prompt", width=8, height=8, steps=25, cfg_scale=3.5, seed=1))

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 4)
        self.assertEqual(fake_pipe.kwargs["guidance_scale"], 0.0)
        self.assertEqual(backend.last_metadata["actual_steps"], 4)
        self.assertEqual(backend.last_metadata["model_family"], "flux2_klein_4b_int8")

    def test_flux_backend_caps_steps_at_safety_limit(self) -> None:
        backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
        fake_pipe = _FakePipe()
        backend.pipe = fake_pipe
        backend.model_family = "flux2_klein"

        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("NAPKIN_ART_MAX_FLUX_STEPS", None)
            image = backend.generate(
                ImageRequest(prompt="prompt", width=8, height=8, steps=99, cfg_scale=1.0, seed=1)
            )

        self.assertEqual(image.size, (8, 8))
        self.assertIsNotNone(fake_pipe.kwargs)
        self.assertEqual(fake_pipe.kwargs["num_inference_steps"], 50)
        self.assertEqual(backend.last_metadata["actual_steps"], 50)

    def test_flux_backend_loads_lora_adapters_and_reuses_same_stack(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "style.safetensors"
            lora_path.write_bytes(b"fake adapter")
            backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
            fake_pipe = _FakeLoraPipe()
            backend.pipe = fake_pipe
            backend.model_family = "flux2_klein"
            request = ImageRequest(
                prompt="prompt",
                width=8,
                height=8,
                steps=2,
                cfg_scale=1.0,
                seed=1,
                loras_active=[
                    {
                        "id": "period_style",
                        "display_name": "Period Style",
                        "path": str(lora_path),
                        "sha256": "abc",
                        "weight": 0.7,
                        "scope": "style",
                        "target_family": "flux2_klein",
                        "adapter_type": "lora",
                    }
                ],
            )

            first = backend.generate(request)
            second = backend.generate(request)

        self.assertEqual(first.size, (8, 8))
        self.assertEqual(second.size, (8, 8))
        self.assertEqual(len(fake_pipe.load_lora_calls), 1)
        self.assertEqual(fake_pipe.set_adapter_calls[0]["adapter_weights"], [0.7])
        self.assertEqual(backend.last_metadata["loras_active"][0]["id"], "period_style")

    def test_layerwise_fp8_uses_fp8_lora_without_reload_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "style.safetensors"
            lora_path.write_bytes(b"fake adapter")
            backend = _LoraSafeReloadBackend()

            image = backend.generate(
                ImageRequest(
                    prompt="period scene",
                    width=8,
                    height=8,
                    steps=2,
                    cfg_scale=1.0,
                    seed=1,
                    loras_active=[
                        {
                            "id": "period_style",
                            "display_name": "Period Style",
                            "path": str(lora_path),
                            "sha256": "abc",
                            "weight": 0.7,
                            "scope": "style",
                            "target_family": "flux2_klein",
                            "adapter_type": "lora",
                        }
                    ],
                )
            )

        assert isinstance(backend.pipe, _FakeLoraPipe)
        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.unload_calls, 0)
        self.assertEqual(backend.load_calls, 1)
        self.assertEqual(backend.load_skip_flags, [False])
        self.assertEqual(backend.pipe_encode_calls, 1)
        self.assertEqual(backend.standalone_encode_calls, 0)
        self.assertFalse(backend._loaded_lora_safe_bf16_transformer)
        self.assertFalse(backend._disable_true_fp8_for_lora_request)
        self.assertEqual(backend.last_metadata["placement"], "cuda_true_fp8_scaled_mm_flux2_klein")
        self.assertEqual(len(backend.pipe.load_lora_calls), 1)

    def test_layerwise_fp8_can_force_bf16_reload_before_loading_lora(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "style.safetensors"
            lora_path.write_bytes(b"fake adapter")
            backend = _LoraSafeReloadBackend()

            with patch.dict(os.environ, {"NAPKIN_ART_FORCE_BF16_LORA": "1"}, clear=False):
                image = backend.generate(
                    ImageRequest(
                        prompt="period scene",
                        width=8,
                        height=8,
                        steps=2,
                        cfg_scale=1.0,
                        seed=1,
                        loras_active=[
                            {
                                "id": "period_style",
                                "display_name": "Period Style",
                                "path": str(lora_path),
                                "sha256": "abc",
                                "weight": 0.7,
                                "scope": "style",
                                "target_family": "flux2_klein",
                                "adapter_type": "lora",
                            }
                        ],
                    )
                )

        assert isinstance(backend.pipe, _FakeLoraPipe)
        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.unload_calls, 1)
        self.assertEqual(backend.load_calls, 1)
        self.assertEqual(backend.load_skip_flags, [False])
        self.assertEqual(backend.pipe_encode_calls, 1)
        self.assertEqual(backend.standalone_encode_calls, 0)
        self.assertTrue(backend._loaded_lora_safe_bf16_transformer)
        self.assertFalse(backend._disable_true_fp8_for_lora_request)
        self.assertEqual(backend.last_metadata["placement"], "cuda_bf16_lora_safe_flux2_klein")
        self.assertEqual(len(backend.pipe.load_lora_calls), 1)

    def test_loaded_lora_safe_bf16_reencodes_changed_prompt_without_unload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "style.safetensors"
            lora_path.write_bytes(b"fake adapter")
            backend = _LoraSafeReloadBackend()
            backend._loaded_lora_safe_bf16_transformer = True
            backend.placement = "cuda_bf16_lora_safe_flux2_klein"

            with patch.dict(os.environ, {"NAPKIN_ART_FORCE_BF16_LORA": "1"}, clear=False):
                image = backend.generate(
                    ImageRequest(
                        prompt="changed period scene",
                        width=8,
                        height=8,
                        steps=2,
                        cfg_scale=1.0,
                        seed=1,
                        loras_active=[
                            {
                                "id": "period_style",
                                "display_name": "Period Style",
                                "path": str(lora_path),
                                "sha256": "abc",
                                "weight": 0.7,
                                "scope": "style",
                                "target_family": "flux2_klein",
                                "adapter_type": "lora",
                            }
                        ],
                    )
                )

        assert isinstance(backend.pipe, _FakeLoraPipe)
        self.assertEqual(image.size, (8, 8))
        self.assertEqual(backend.unload_calls, 0)
        self.assertEqual(backend.load_calls, 1)
        self.assertEqual(backend.load_skip_flags, [False])
        self.assertEqual(backend.pipe_encode_calls, 1)
        self.assertEqual(backend.standalone_encode_calls, 0)
        self.assertTrue(backend._loaded_lora_safe_bf16_transformer)
        self.assertEqual(backend.last_metadata["placement"], "cuda_bf16_lora_safe_flux2_klein")
        self.assertEqual(len(backend.pipe.load_lora_calls), 1)

    def test_flux_backend_passes_peft_lora_folder_to_diffusers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "period_peft"
            lora_path.mkdir()
            backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
            fake_pipe = _FakeLoraPipe()
            backend.pipe = fake_pipe
            backend.model_family = "flux2_klein"

            image = backend.generate(
                ImageRequest(
                    prompt="prompt",
                    width=8,
                    height=8,
                    steps=2,
                    cfg_scale=1.0,
                    seed=1,
                    loras_active=[
                        {
                            "id": "period_peft",
                            "display_name": "Period PEFT",
                            "path": str(lora_path),
                            "sha256": "abc",
                            "weight": 0.8,
                            "scope": "style",
                            "target_family": "flux2_klein",
                            "adapter_type": "lora",
                        }
                    ],
                )
            )

        self.assertEqual(image.size, (8, 8))
        self.assertEqual(fake_pipe.load_lora_calls[0]["path"], str(lora_path))
        self.assertEqual(fake_pipe.set_adapter_calls[0]["adapter_weights"], [0.8])

    def test_flux_backend_casts_fp8_lora_weights_before_loading(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temp_dir:
            lora_path = Path(temp_dir) / "fp8_style.safetensors"
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight": torch.ones(
                        (1, 1), dtype=torch.float8_e4m3fn
                    ),
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight": torch.ones(
                        (1, 1), dtype=torch.float8_e4m3fn
                    ),
                },
                str(lora_path),
            )
            backend = FluxLocalBackend(ImageBackendConfig(type="flux2_klein_local", model_path="flux2-klein-model"))
            fake_pipe = _FakeLoraPipe()
            backend.pipe = fake_pipe
            backend.model_family = "flux2_klein"

            image = backend.generate(
                ImageRequest(
                    prompt="prompt",
                    width=8,
                    height=8,
                    steps=2,
                    cfg_scale=1.0,
                    seed=1,
                    loras_active=[
                        {
                            "id": "fp8_style",
                            "display_name": "FP8 Style",
                            "path": str(lora_path),
                            "sha256": "abc",
                            "weight": 0.8,
                            "scope": "style",
                            "target_family": "flux2_klein",
                            "adapter_type": "lora",
                        }
                    ],
                )
            )

        loaded = fake_pipe.load_lora_calls[0]["path"]
        self.assertEqual(image.size, (8, 8))
        self.assertIsInstance(loaded, dict)
        assert isinstance(loaded, dict)
        self.assertEqual({tensor.dtype for tensor in loaded.values()}, {torch.bfloat16})
        self.assertEqual(backend.last_metadata["loras_active"][0]["load_info"]["cast_float8_tensors"], 2)


if __name__ == "__main__":
    unittest.main()

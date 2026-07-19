from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.flux2_qwen_runtime import (
    _limit_inference_logits_to_last_token,
    _synchronize_decoder_layers_on_rocm,
    reset_shared_flux2_qwen_runtime,
    shared_flux2_qwen_is_loaded,
    shared_flux2_qwen_runtime,
)
from pipeline.quanto_runtime import is_persisted_quanto_checkpoint, quanto_weight_type


class SharedFlux2QwenRuntimeTests(unittest.TestCase):
    def tearDown(self) -> None:
        reset_shared_flux2_qwen_runtime()

    def test_rocm_queue_is_synchronized_once_per_decoder_pass(self) -> None:
        class FakeLayer:
            def __init__(self) -> None:
                self.hooks: list[object] = []

            def register_forward_hook(self, hook: object) -> object:
                self.hooks.append(hook)
                return object()

        layers = [FakeLayer(), FakeLayer(), FakeLayer()]
        model = types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))
        sync_calls: list[bool] = []
        fake_torch = types.SimpleNamespace(
            version=types.SimpleNamespace(hip="7.2"),
            cuda=types.SimpleNamespace(synchronize=lambda: sync_calls.append(True)),
        )

        with patch.dict("os.environ", {"NAPKIN_ART_QWEN_CUDAGRAPH": "0"}):
            self.assertEqual(_synchronize_decoder_layers_on_rocm(model, fake_torch), 1)
        self.assertEqual([len(layer.hooks) for layer in layers], [0, 0, 1])
        layers[-1].hooks[0](None, None, None)
        self.assertEqual(len(sync_calls), 1)
        self.assertEqual(_synchronize_decoder_layers_on_rocm(model, fake_torch), 0)

    def test_rocm_queue_sync_interval_batches_decoder_passes(self) -> None:
        class FakeLayer:
            def __init__(self) -> None:
                self.hooks: list[object] = []

            def register_forward_hook(self, hook: object) -> object:
                self.hooks.append(hook)
                return object()

        layers = [FakeLayer(), FakeLayer()]
        model = types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))
        sync_calls: list[bool] = []
        fake_torch = types.SimpleNamespace(
            version=types.SimpleNamespace(hip="7.2"),
            cuda=types.SimpleNamespace(synchronize=lambda: sync_calls.append(True)),
        )

        with patch.dict(
            "os.environ",
            {"NAPKIN_ART_QWEN_CUDAGRAPH": "0", "NAPKIN_ART_QWEN_SYNC_INTERVAL": "4"},
        ):
            self.assertEqual(_synchronize_decoder_layers_on_rocm(model, fake_torch), 1)
        hook = layers[-1].hooks[0]
        for _ in range(3):
            hook(None, None, None)
        self.assertEqual(sync_calls, [])
        hook(None, None, None)
        self.assertEqual(len(sync_calls), 1)

    def test_runtime_loads_component_qwen_once_and_reuses_identity(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.to_calls: list[str] = []
                self.eval_called = False

            def to(self, device: str) -> "FakeModel":
                self.to_calls.append(device)
                return self

            def eval(self) -> None:
                self.eval_called = True

        class FakeQwen:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> FakeModel:
                cls.calls.append({"path": path, **kwargs})
                return FakeModel()

        class FakeTokenizer:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                cls.calls.append({"path": path, **kwargs})
                return object()

        class FakeQuantoConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeQwen
        fake_transformers.QuantoConfig = FakeQuantoConfig

        with tempfile.TemporaryDirectory() as temp_dir:
            components = Path(temp_dir) / "components"
            (components / "text_encoder").mkdir(parents=True)
            (components / "tokenizer").mkdir()
            (components / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
            (components / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.is_available", return_value=False),
            ):
                first = shared_flux2_qwen_runtime(components)
                second = shared_flux2_qwen_runtime(components)

            self.assertIs(first, second)
            self.assertIs(first.model, second.model)
            self.assertTrue(shared_flux2_qwen_is_loaded(components))
            self.assertEqual(len(FakeQwen.calls), 1)
            self.assertEqual(FakeQwen.calls[0]["path"], str(components / "text_encoder"))
            self.assertEqual(FakeQwen.calls[0]["attn_implementation"], "sdpa")
            self.assertEqual(FakeTokenizer.calls[0]["path"], str(components / "tokenizer"))

    def test_inference_logits_wrapper_defaults_to_final_token_without_overriding_callers(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def forward(self, **kwargs: object) -> dict[str, object]:
                self.calls.append(dict(kwargs))
                return kwargs

        model = FakeModel()

        self.assertTrue(_limit_inference_logits_to_last_token(model))
        self.assertEqual(model.forward(output_hidden_states=True)["logits_to_keep"], 1)
        self.assertEqual(model.forward(logits_to_keep=3)["logits_to_keep"], 3)
        self.assertFalse(_limit_inference_logits_to_last_token(model))

    def test_dtype_patch_repairs_qwen3_sdpa_query_key_value_contract(self) -> None:
        script = textwrap.dedent(
            """
            import torch
            from transformers import Qwen3Config
            from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

            from pipeline.dtype_runtime import preserve_named_module_input_dtype
            from pipeline.flux2_qwen_runtime import _QWEN3_NORM_PATTERNS

            config = Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                layer_types=["full_attention"],
            )
            config._attn_implementation = "sdpa"
            attention = Qwen3Attention(config, layer_idx=0).to(dtype=torch.bfloat16)
            attention.q_norm.weight.data = attention.q_norm.weight.data.float()
            attention.k_norm.weight.data = attention.k_norm.weight.data.float()

            layer = torch.nn.Module()
            layer.self_attn = attention
            inner = torch.nn.Module()
            inner.layers = torch.nn.ModuleList([layer])
            model = torch.nn.Module()
            model.model = inner

            hidden_states = torch.randn((1, 5, 16), dtype=torch.bfloat16)
            cos = torch.ones((1, 5, 8), dtype=torch.bfloat16)
            sin = torch.zeros_like(cos)
            try:
                attention(hidden_states, (cos, sin), None)
            except RuntimeError as exc:
                assert "same dtype" in str(exc)
            else:
                raise AssertionError("Unpatched Qwen attention should reject mixed Q/K/V dtypes.")

            assert preserve_named_module_input_dtype(
                model,
                target_patterns=_QWEN3_NORM_PATTERNS,
            ) == 2
            output, _ = attention(hidden_states, (cos, sin), None)
            assert output.dtype == torch.bfloat16
            assert output.shape == hidden_states.shape
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_reset_releases_shared_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime = shared_flux2_qwen_runtime(Path(temp_dir), load=False)
            runtime.model = object()
            runtime.tokenizer = object()
            self.assertTrue(shared_flux2_qwen_is_loaded())

            reset_shared_flux2_qwen_runtime()

            self.assertFalse(shared_flux2_qwen_is_loaded())

    def test_runtime_prefers_installed_bf16_encoder_over_persisted_quanto(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.to_calls: list[str] = []

            def to(self, device: str) -> "FakeModel":
                self.to_calls.append(device)
                return self

            def eval(self) -> None:
                pass

        class FakeQwen:
            calls: list[dict[str, object]] = []

            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> FakeModel:
                cls.calls.append({"path": path, **kwargs})
                return FakeModel()

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeQwen

        with tempfile.TemporaryDirectory() as temp_dir:
            components = Path(temp_dir) / "components"
            persisted = components / "text_encoder"
            bf16 = components / "qwen_bf16" / "text_encoder"
            tokenizer = components / "tokenizer"
            persisted.mkdir(parents=True)
            bf16.mkdir(parents=True)
            tokenizer.mkdir()
            (persisted / "config.json").write_text("{}", encoding="utf-8")
            (persisted / "model.safetensors").write_bytes(b"quantized")
            (persisted / "quanto_qmap.json").write_text(
                '{"linear": {"weights": "qint8", "activations": "none"}}',
                encoding="utf-8",
            )
            (bf16 / "config.json").write_text("{}", encoding="utf-8")
            (bf16 / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            (bf16 / "model-00001-of-00001.safetensors").write_bytes(b"bf16")
            (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")

            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.is_available", return_value=False),
            ):
                runtime = shared_flux2_qwen_runtime(components)

            self.assertFalse(runtime.prequantized)
            self.assertEqual(runtime.quantization, "")
            self.assertEqual(runtime.text_encoder_path, bf16)
            self.assertEqual(FakeQwen.calls[0]["path"], str(bf16))
            self.assertNotIn("quantization_config", FakeQwen.calls[0])

    def test_runtime_prefers_native_fp8_encoder_over_bf16(self) -> None:
        class FakeModel:
            def eval(self) -> None:
                pass

        class FakeQwen:
            pass

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeQwen

        with tempfile.TemporaryDirectory() as temp_dir:
            components = Path(temp_dir) / "components"
            fp8 = components / "qwen_fp8_native" / "text_encoder"
            bf16 = components / "qwen_bf16" / "text_encoder"
            tokenizer = components / "tokenizer"
            fp8.mkdir(parents=True)
            bf16.mkdir(parents=True)
            tokenizer.mkdir()
            (fp8 / "config.json").write_text("{}", encoding="utf-8")
            (fp8 / "model.safetensors").write_bytes(b"fp8")
            (fp8 / "napkin_native_fp8.json").write_text(
                '{"format": "napkin-qwen3-scaled-mm-fp8-v1", "fp8_linears": 252}',
                encoding="utf-8",
            )
            (bf16 / "config.json").write_text("{}", encoding="utf-8")
            (bf16 / "model.safetensors").write_bytes(b"bf16")
            (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
            model = FakeModel()
            report = types.SimpleNamespace(fp8_linears=252)

            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.is_available", return_value=False),
                patch(
                    "pipeline.flux2_qwen_runtime.load_persisted_native_qwen_fp8_model",
                    return_value=(model, report),
                ) as load_native,
            ):
                runtime = shared_flux2_qwen_runtime(components)

            self.assertTrue(runtime.prequantized)
            self.assertTrue(runtime.native_fp8)
            self.assertEqual(runtime.quantization, "fp8")
            self.assertEqual(runtime.native_fp8_linears, 252)
            self.assertEqual(runtime.text_encoder_path, fp8)
            self.assertIs(runtime.model, model)
            load_native.assert_called_once()

    def test_runtime_loads_persisted_quanto_checkpoint_without_dynamic_quantization(self) -> None:
        class FakeModel:
            def eval(self) -> None:
                pass

        class FakeQwen:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                raise AssertionError("Persisted Quanto must not call from_pretrained on full-precision weights.")

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.Qwen3ForCausalLM = FakeQwen

        with tempfile.TemporaryDirectory() as temp_dir:
            components = Path(temp_dir) / "components"
            text_encoder = components / "text_encoder"
            text_encoder.mkdir(parents=True)
            (components / "tokenizer").mkdir()
            (components / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            (text_encoder / "config.json").write_text("{}", encoding="utf-8")
            (text_encoder / "model.safetensors").write_bytes(b"quantized")
            (text_encoder / "quanto_qmap.json").write_text(
                '{"model.layers.0.self_attn.q_proj": {"weights": "qint8", "activations": "none"}}',
                encoding="utf-8",
            )
            model = FakeModel()

            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.is_available", return_value=False),
                patch("pipeline.flux2_qwen_runtime.load_persisted_quanto_model", return_value=model) as load_quanto,
            ):
                runtime = shared_flux2_qwen_runtime(components)

            self.assertTrue(runtime.prequantized)
            self.assertEqual(runtime.quantization, "int8")
            self.assertIs(runtime.model, model)
            load_quanto.assert_called_once_with(FakeQwen, text_encoder, device="cpu")

    def test_persisted_quanto_detection_reports_weight_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir)
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (model_path / "model.safetensors").write_bytes(b"quantized")
            (model_path / "quanto_qmap.json").write_text(
                '{"linear": {"weights": "qint4", "activations": "none"}}',
                encoding="utf-8",
            )

            self.assertTrue(is_persisted_quanto_checkpoint(model_path))
            self.assertEqual(quanto_weight_type(model_path), "int4")


if __name__ == "__main__":
    unittest.main()

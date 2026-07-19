from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class QwenFP8CheckpointTests(unittest.TestCase):
    def _source_checkpoint(self, root: Path) -> Path:
        import torch
        from safetensors.torch import save_file

        source = root / "source"
        source.mkdir()
        (source / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        save_file(
            {
                "model.layers.0.self_attn.q_proj.weight": torch.linspace(
                    -1.0,
                    1.0,
                    256,
                    dtype=torch.bfloat16,
                ).reshape(16, 16),
                "model.embed_tokens.weight": torch.randn((32, 16), dtype=torch.bfloat16),
            },
            str(source / "model.safetensors"),
        )
        return source

    def test_converter_persists_fp8_linears_and_preserves_regular_tensors(self) -> None:
        import torch
        from safetensors import safe_open

        from pipeline.qwen_fp8_checkpoint import (
            NATIVE_QWEN_FP8_METADATA,
            convert_qwen_bf16_to_native_fp8,
            is_persisted_native_qwen_fp8_checkpoint,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = self._source_checkpoint(root)
            target = root / "target"

            report = convert_qwen_bf16_to_native_fp8(source, target)

            self.assertEqual(report.fp8_linears, 1)
            self.assertEqual(report.regular_tensors, 1)
            self.assertLess(report.output_bytes, report.source_bytes)
            self.assertTrue(is_persisted_native_qwen_fp8_checkpoint(target))
            marker = json.loads((target / NATIVE_QWEN_FP8_METADATA).read_text(encoding="utf-8"))
            self.assertEqual(marker["scale_granularity"], "per_tensor")
            with safe_open(str(target / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
                self.assertEqual(
                    checkpoint.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype,
                    torch.float8_e4m3fn,
                )
                self.assertEqual(
                    checkpoint.get_tensor("model.layers.0.self_attn.q_proj.weight_scale").shape,
                    torch.Size([]),
                )
                self.assertEqual(
                    checkpoint.get_tensor("model.embed_tokens.weight").dtype,
                    torch.bfloat16,
                )

    def test_loader_streams_converted_linears_without_bf16_weight_materialization(self) -> None:
        import torch

        from pipeline.qwen_fp8_checkpoint import (
            convert_qwen_bf16_to_native_fp8,
            load_persisted_native_qwen_fp8_model,
        )

        class FakeDecoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.self_attn.q_proj = torch.nn.Linear(16, 16, bias=False)
                self.layers = torch.nn.ModuleList([layer])
                self.embed_tokens = torch.nn.Embedding(32, 16)

        class FakeQwen(torch.nn.Module):
            def __init__(self, _config: object) -> None:
                super().__init__()
                self.model = FakeDecoder()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = self._source_checkpoint(root)
            target = root / "target"
            convert_qwen_bf16_to_native_fp8(source, target)

            with patch("pipeline.fp8_linear.supports_scaled_mm_fp8", return_value=(True, "")):
                model, report = load_persisted_native_qwen_fp8_model(
                    FakeQwen,
                    target,
                    device="cpu",
                    compute_dtype=torch.float32,
                    torch=torch,
                )

            self.assertEqual(report.fp8_linears, 1)
            projection = model.model.layers[0].self_attn.q_proj
            self.assertTrue(projection._is_napkin_art_fp8_linear)
            self.assertEqual(projection.fp8_weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(projection.fp8_weight.shape), (16, 16))


if __name__ == "__main__":
    unittest.main()

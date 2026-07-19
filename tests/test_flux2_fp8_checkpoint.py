from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class Flux2FP8CheckpointTests(unittest.TestCase):
    def test_qkv_mapping_splits_weights_but_not_scalar_scale_metadata(self) -> None:
        from pipeline.flux2_fp8_checkpoint import flux2_checkpoint_target_keys

        self.assertEqual(
            flux2_checkpoint_target_keys("double_blocks.2.img_attn.qkv.weight"),
            [
                "transformer_blocks.2.attn.to_q.weight",
                "transformer_blocks.2.attn.to_k.weight",
                "transformer_blocks.2.attn.to_v.weight",
            ],
        )
        self.assertEqual(
            flux2_checkpoint_target_keys("double_blocks.2.img_attn.qkv.weight_scale"),
            [],
        )
        self.assertEqual(
            flux2_checkpoint_target_keys("single_blocks.4.linear1.weight"),
            ["single_transformer_blocks.4.attn.to_qkv_mlp_proj.weight"],
        )

    def test_streaming_loader_preserves_prequantized_fp8_qkv_and_scalar_scales(self) -> None:
        import torch
        from safetensors.torch import save_file

        from pipeline.flux2_fp8_checkpoint import load_prequantized_flux2_fp8_transformer

        class Attention(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.to_q = torch.nn.Linear(2, 2, bias=False)
                self.to_k = torch.nn.Linear(2, 2, bias=False)
                self.to_v = torch.nn.Linear(2, 2, bias=False)

        class Block(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = Attention()

        class FakeTransformer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList([Block()])

            @classmethod
            def from_config(cls, config: dict[str, object]) -> "FakeTransformer":
                return cls()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "config.json"
            checkpoint_path = root / "model.safetensors"
            config_path.write_text(json.dumps({}), encoding="utf-8")
            fused = torch.arange(12, dtype=torch.float32).reshape(6, 2).to(torch.float8_e4m3fn)
            save_file(
                {
                    "double_blocks.0.img_attn.qkv.weight": fused,
                    "double_blocks.0.img_attn.qkv.weight_scale": torch.tensor(0.25),
                    "double_blocks.0.img_attn.qkv.input_scale": torch.tensor(0.5),
                },
                str(checkpoint_path),
            )

            with patch("pipeline.fp8_linear.supports_scaled_mm_fp8", return_value=(True, "")):
                model, report = load_prequantized_flux2_fp8_transformer(
                    FakeTransformer,
                    config_path=config_path,
                    checkpoint_path=checkpoint_path,
                    device="cpu",
                    compute_dtype=torch.bfloat16,
                    torch=torch,
                )

        self.assertEqual(report.fp8_linears, 3)
        self.assertEqual(report.regular_tensors, 0)
        for projection in (model.transformer_blocks[0].attn.to_q, model.transformer_blocks[0].attn.to_k, model.transformer_blocks[0].attn.to_v):
            self.assertTrue(projection._is_napkin_art_fp8_linear)
            self.assertEqual(projection.fp8_weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(projection.weight.numel(), 0)
            self.assertEqual(float(projection.weight_scale.item()), 0.25)
            self.assertEqual(float(projection.input_scale.item()), 0.5)


if __name__ == "__main__":
    unittest.main()

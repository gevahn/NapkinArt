from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from pipeline.lokr import apply_ai_toolkit_flux2_lokr, lokr_linear


class _FakeSingleAttn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_qkv_mlp_proj = torch.nn.Linear(8, 6, bias=False)
        torch.nn.init.zeros_(self.to_qkv_mlp_proj.weight)


class _FakeSingleBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _FakeSingleAttn()


class _FakeDoubleAttn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = torch.nn.Linear(4, 2, bias=False)
        self.to_k = torch.nn.Linear(4, 2, bias=False)
        self.to_v = torch.nn.Linear(4, 2, bias=False)
        for module in (self.to_q, self.to_k, self.to_v):
            torch.nn.init.zeros_(module.weight)


class _FakeDoubleBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _FakeDoubleAttn()


class _FakeFP8Linear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return input_tensor.new_zeros(*input_tensor.shape[:-1], self.out_features)


class _FakeFP8SingleAttn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_qkv_mlp_proj = _FakeFP8Linear(8, 6)


class _FakeFP8SingleBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _FakeFP8SingleAttn()


class _FakeFP8Flux2Transformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.single_transformer_blocks = torch.nn.ModuleList([_FakeFP8SingleBlock()])


class _FakeFlux2Transformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.single_transformer_blocks = torch.nn.ModuleList([_FakeSingleBlock()])
        self.transformer_blocks = torch.nn.ModuleList([_FakeDoubleBlock()])


class LokrTests(unittest.TestCase):
    def test_lokr_linear_matches_torch_kron(self) -> None:
        w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        w2 = torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]])
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        actual = lokr_linear(x, w1, w2)
        expected = x @ torch.kron(w1, w2).T

        self.assertTrue(torch.allclose(actual, expected))

    def test_apply_ai_toolkit_flux2_lokr_patches_single_block_linear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "style.safetensors"
            w1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            w2 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            save_file(
                {
                    "diffusion_model.single_blocks.0.linear1.lokr_w1": w1,
                    "diffusion_model.single_blocks.0.linear1.lokr_w2": w2,
                },
                str(path),
            )
            transformer = _FakeFlux2Transformer()
            x = torch.ones((1, 8), dtype=torch.float32)

            with patch.dict("os.environ", {"NAPKIN_ART_LOKR_SCALE_MULTIPLIER": "1.0"}, clear=False):
                metadata = apply_ai_toolkit_flux2_lokr(
                    transformer,
                    [{"id": "style", "display_name": "Style", "path": str(path), "weight": 0.5}],
                )
            actual = transformer.single_transformer_blocks[0].attn.to_qkv_mlp_proj(x)
            expected = 0.5 * lokr_linear(x, w1, w2)

        self.assertEqual(metadata[0]["applied_modules"], 1)
        self.assertTrue(torch.allclose(actual, expected))

    def test_apply_ai_toolkit_flux2_lokr_accepts_fp8_linear_placeholder_weight(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "style.safetensors"
            w1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            w2 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            save_file(
                {
                    "diffusion_model.single_blocks.0.linear1.lokr_w1": w1,
                    "diffusion_model.single_blocks.0.linear1.lokr_w2": w2,
                },
                str(path),
            )
            transformer = _FakeFP8Flux2Transformer()
            x = torch.ones((1, 8), dtype=torch.float32)

            with patch.dict("os.environ", {"NAPKIN_ART_LOKR_SCALE_MULTIPLIER": "1.0"}, clear=False):
                metadata = apply_ai_toolkit_flux2_lokr(
                    transformer,
                    [{"id": "style", "display_name": "Style", "path": str(path), "weight": 0.5}],
                )
            actual = transformer.single_transformer_blocks[0].attn.to_qkv_mlp_proj(x)
            expected = 0.5 * lokr_linear(x, w1, w2)

        self.assertEqual(metadata[0]["applied_modules"], 1)
        self.assertTrue(torch.allclose(actual, expected))

    def test_apply_ai_toolkit_flux2_lokr_splits_double_block_qkv_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "style.safetensors"
            w1 = torch.ones((1, 1), dtype=torch.float32)
            w2 = torch.arange(24, dtype=torch.float32).reshape(6, 4)
            save_file(
                {
                    "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1": w1,
                    "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w2": w2,
                },
                str(path),
            )
            transformer = _FakeFlux2Transformer()
            x = torch.ones((1, 4), dtype=torch.float32)

            with patch.dict("os.environ", {"NAPKIN_ART_LOKR_SCALE_MULTIPLIER": "1.0"}, clear=False):
                metadata = apply_ai_toolkit_flux2_lokr(
                    transformer,
                    [{"id": "style", "display_name": "Style", "path": str(path), "weight": 1.0}],
                )
            q = lokr_linear(x, w1, w2[0:2])
            k = lokr_linear(x, w1, w2[2:4])
            v = lokr_linear(x, w1, w2[4:6])

        self.assertEqual(metadata[0]["applied_modules"], 3)
        self.assertTrue(torch.allclose(transformer.transformer_blocks[0].attn.to_q(x), q))
        self.assertTrue(torch.allclose(transformer.transformer_blocks[0].attn.to_k(x), k))
        self.assertTrue(torch.allclose(transformer.transformer_blocks[0].attn.to_v(x), v))


if __name__ == "__main__":
    unittest.main()

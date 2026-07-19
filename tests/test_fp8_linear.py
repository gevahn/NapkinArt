from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch


class FP8LinearTests(unittest.TestCase):
    def test_amax_scale_handles_zero_and_nonfinite_values_without_scalar_readback(self) -> None:
        import torch

        from pipeline.fp8_linear import _amax_scale

        zero_scale = _amax_scale(torch.zeros(4), torch, torch.float8_e4m3fn)
        nonfinite_scale = _amax_scale(torch.tensor([float("nan")]), torch, torch.float8_e4m3fn)
        finite_scale = _amax_scale(torch.tensor([-2.0, 1.0]), torch, torch.float8_e4m3fn)

        expected_scale = 2.0 / torch.finfo(torch.float8_e4m3fn).max
        self.assertEqual(float(zero_scale), 1.0)
        self.assertEqual(float(nonfinite_scale), 1.0)
        self.assertAlmostEqual(float(finite_scale), expected_scale)

    def test_scaled_mm_capability_prefers_native_single_row_execution(self) -> None:
        import torch

        from pipeline.fp8_linear import _scaled_mm_minimum_rows, supports_scaled_mm_fp8

        if not torch.cuda.is_available():
            self.skipTest("CUDA/HIP is required for torch._scaled_mm")
        supported, reason = supports_scaled_mm_fp8(torch, "cuda")

        self.assertTrue(supported, reason)
        self.assertEqual(_scaled_mm_minimum_rows(torch, "cuda"), 1)

    def test_decode_scale_buffer_is_safe_across_inference_mode_boundaries(self) -> None:
        import torch

        from pipeline.fp8_linear import ScaledMMFP8Linear

        if not torch.cuda.is_available():
            self.skipTest("CUDA/HIP is required for torch._scaled_mm")
        linear = torch.nn.Linear(32, 48, bias=False, device="cuda", dtype=torch.bfloat16)
        with patch.dict("os.environ", {"NAPKIN_ART_FP8_DECODE_SCALE_CACHE": "1"}):
            fp8_linear = ScaledMMFP8Linear.make(torch)(
                linear.weight,
                linear.bias,
                compute_dtype=torch.bfloat16,
                storage_dtype=torch.float8_e4m3fn,
            )

        self.assertFalse(torch.is_inference(fp8_linear.decode_input_scale))
        with torch.inference_mode():
            fp8_linear(torch.randn((1, 4, 32), device="cuda", dtype=torch.bfloat16))
        fp8_linear(torch.randn((1, 4, 32), device="cuda", dtype=torch.bfloat16))
        fp8_linear(torch.randn((1, 1, 32), device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()

    def test_attention_norm_patch_preserves_projected_dtype_and_is_idempotent(self) -> None:
        import torch

        from pipeline.dtype_runtime import preserve_named_module_input_dtype

        class UpcastingNorm(torch.nn.Module):
            def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
                return input_tensor.float()

        attention = torch.nn.Module()
        attention.norm_q = UpcastingNorm()
        attention.norm_k = UpcastingNorm()
        attention.norm_added_q = UpcastingNorm()
        attention.norm_added_k = UpcastingNorm()
        block = torch.nn.Module()
        block.attn = attention
        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([block])
        model.unrelated_norm = UpcastingNorm()

        input_tensor = torch.ones((1, 2, 4), dtype=torch.bfloat16)
        self.assertEqual(model.transformer_blocks[0].attn.norm_q(input_tensor).dtype, torch.float32)

        patched = preserve_named_module_input_dtype(
            model,
            target_patterns=(
                r"^(?:transformer_blocks|single_transformer_blocks)\.\d+\.attn\.norm(?:_added)?_[qk]$",
            ),
        )

        self.assertEqual(patched, 4)
        self.assertEqual(model.transformer_blocks[0].attn.norm_q(input_tensor).dtype, torch.bfloat16)
        self.assertEqual(model.transformer_blocks[0].attn.norm_k(input_tensor).dtype, torch.bfloat16)
        self.assertEqual(model.transformer_blocks[0].attn.norm_added_q(input_tensor).dtype, torch.bfloat16)
        self.assertEqual(model.transformer_blocks[0].attn.norm_added_k(input_tensor).dtype, torch.bfloat16)
        self.assertEqual(model.unrelated_norm(input_tensor).dtype, torch.float32)
        self.assertEqual(
            preserve_named_module_input_dtype(
                model,
                target_patterns=(
                    r"^(?:transformer_blocks|single_transformer_blocks)\.\d+\.attn\.norm(?:_added)?_[qk]$",
                ),
            ),
            0,
        )

    def test_attention_norm_patch_repairs_flux2_attention_dtype_contract(self) -> None:
        script = textwrap.dedent(
            """
            import torch
            from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttention

            from pipeline.dtype_runtime import preserve_named_module_input_dtype

            class UpcastingNorm(torch.nn.Module):
                def forward(self, input_tensor):
                    return input_tensor.float()

            attention = Flux2ParallelSelfAttention(
                query_dim=16,
                heads=2,
                dim_head=8,
                mlp_ratio=2.0,
            ).to(dtype=torch.bfloat16)
            attention.norm_q = UpcastingNorm()
            attention.norm_k = UpcastingNorm()
            block = torch.nn.Module()
            block.attn = attention
            model = torch.nn.Module()
            model.single_transformer_blocks = torch.nn.ModuleList([block])
            hidden_states = torch.randn((1, 5, 16), dtype=torch.bfloat16)

            try:
                attention(hidden_states)
            except RuntimeError as exc:
                assert "same dtype" in str(exc)
            else:
                raise AssertionError("The unpatched attention call should reject mixed Q/K/V dtypes.")

            assert preserve_named_module_input_dtype(
                model,
                target_patterns=(
                    r"^(?:transformer_blocks|single_transformer_blocks)\\.\\d+\\.attn\\.norm(?:_added)?_[qk]$",
                ),
            ) == 2
            output = attention(hidden_states)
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

    def test_replace_reports_cpu_unsupported_without_mutating(self) -> None:
        import torch

        from pipeline.fp8_linear import replace_transformer_block_linears_with_fp8_scaled_mm

        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "attn": torch.nn.ModuleDict({"to_q": torch.nn.Linear(8, 8, bias=False)}),
                    }
                )
            ]
        )
        original = model.transformer_blocks[0]["attn"]["to_q"]

        report = replace_transformer_block_linears_with_fp8_scaled_mm(
            model,
            torch=torch,
            device="cpu",
            compute_dtype=torch.bfloat16,
        )

        self.assertEqual(report.replaced, 0)
        self.assertIn("CUDA", report.reason)
        self.assertIs(model.transformer_blocks[0]["attn"]["to_q"], original)

    @unittest.skipUnless(__import__("torch").cuda.is_available(), "CUDA/HIP is required for torch._scaled_mm")
    def test_scaled_mm_fp8_linear_matches_bf16_linear_shape_and_scale(self) -> None:
        import torch

        from pipeline.fp8_linear import ScaledMMFP8Linear

        torch.manual_seed(1)
        linear = torch.nn.Linear(32, 48, bias=True, device="cuda", dtype=torch.bfloat16)
        fp8_cls = ScaledMMFP8Linear.make(torch)
        fp8_linear = fp8_cls(
            linear.weight,
            linear.bias,
            compute_dtype=torch.bfloat16,
            storage_dtype=torch.float8_e4m3fn,
        )
        x = torch.randn((2, 7, 32), device="cuda", dtype=torch.bfloat16)

        expected = linear(x)
        actual = fp8_linear(x)
        torch.cuda.synchronize()

        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        relative_error = (actual.float() - expected.float()).abs().mean() / expected.float().abs().mean().clamp_min(1e-6)
        self.assertLess(float(relative_error.item()), 0.08)

    def test_scaled_mm_fp8_linear_is_peft_lora_compatible(self) -> None:
        script = textwrap.dedent(
            """
            import torch

            from peft import LoraConfig
            from peft.tuners.lora.layer import Linear, dispatch_default
            from pipeline.fp8_linear import ScaledMMFP8Linear

            linear = torch.nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
            fp8_cls = ScaledMMFP8Linear.make(torch)
            fp8_linear = fp8_cls(
                linear.weight,
                linear.bias,
                compute_dtype=torch.bfloat16,
                storage_dtype=torch.float8_e4m3fn,
            )
            config = LoraConfig(r=4, lora_alpha=4, target_modules=["linear"])

            wrapped = dispatch_default(
                fp8_linear,
                "default",
                config,
                r=config.r,
                lora_alpha=config.lora_alpha,
            )

            assert isinstance(fp8_linear, torch.nn.Linear)
            assert fp8_linear.weight.numel() == 0
            assert isinstance(wrapped, Linear)
            assert wrapped.get_base_layer() is fp8_linear
            assert wrapped.in_features == 16
            assert wrapped.out_features == 24
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    @unittest.skipUnless(__import__("torch").cuda.is_available(), "CUDA/HIP is required for torch._scaled_mm")
    def test_replace_only_targets_flux_transformer_block_linears(self) -> None:
        import torch

        from pipeline.fp8_linear import replace_transformer_block_linears_with_fp8_scaled_mm

        model = torch.nn.Module()
        model.x_embedder = torch.nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.bfloat16)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.bfloat16)
        block.ff = torch.nn.Module()
        block.ff.linear_in = torch.nn.Linear(8, 16, bias=False, device="cuda", dtype=torch.bfloat16)
        model.transformer_blocks = torch.nn.ModuleList([block])

        report = replace_transformer_block_linears_with_fp8_scaled_mm(
            model,
            torch=torch,
            device="cuda",
            compute_dtype=torch.bfloat16,
        )

        self.assertEqual(report.replaced, 2)
        self.assertEqual(report.skipped, 1)
        self.assertTrue(getattr(model.transformer_blocks[0].attn.to_q, "_is_napkin_art_fp8_linear", False))
        self.assertTrue(getattr(model.transformer_blocks[0].ff.linear_in, "_is_napkin_art_fp8_linear", False))
        self.assertIsInstance(model.x_embedder, torch.nn.Linear)


if __name__ == "__main__":
    unittest.main()

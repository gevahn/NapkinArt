from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest


class FP8LinearTests(unittest.TestCase):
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

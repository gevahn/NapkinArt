from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Iterable


@dataclass(frozen=True)
class FP8LinearPatchReport:
    replaced: int
    skipped: int
    reason: str = ""


_DEFAULT_TARGET_PATTERNS = (
    r"^transformer_blocks\.\d+\.attn\.",
    r"^transformer_blocks\.\d+\.ff(_context)?\.",
    r"^single_transformer_blocks\.\d+\.attn\.",
)
_SCALED_MM_MINIMUM_ROWS: dict[tuple[int, str], int] = {}


def _decode_scale_cache_enabled() -> bool:
    from pipeline.qwen_cudagraph import qwen_cudagraph_enabled

    enabled_values = {"1", "true", "yes", "on"}
    return (
        os.environ.get("NAPKIN_ART_FP8_DECODE_SCALE_CACHE", "").strip().lower() in enabled_values
        or qwen_cudagraph_enabled()
    )


def _decode_scale_margin() -> float:
    try:
        return max(1.0, float(os.environ.get("NAPKIN_ART_FP8_DECODE_SCALE_MARGIN", "1.10")))
    except ValueError:
        return 1.10


def _scaled_mm_minimum_rows(torch: object, device: str) -> int:
    return _SCALED_MM_MINIMUM_ROWS.get((id(torch), device), 16)

def _amax_scale(tensor: object, torch: object, fp8_dtype: object) -> object:
    max_value = torch.amax(tensor.detach().abs()).float()
    # Keep scale validation on-device. Calling bool() or .item() on this
    # scalar forces a GPU -> CPU synchronization; autoregressive Qwen decode
    # invokes this helper for every FP8 projection, turning one token into
    # hundreds of command-queue stalls.
    scale = torch.clamp(max_value / torch.finfo(fp8_dtype).max, min=1.0e-12)
    return torch.where(
        torch.isfinite(max_value) & (max_value > 0.0),
        scale,
        torch.ones_like(scale),
    )


class ScaledMMFP8Linear:
    """Factory namespace for an FP8-compute torch module.

    The concrete class is created with the caller's imported torch module so
    tests can import this file even when torch is unavailable.
    """

    @staticmethod
    def make(torch: object) -> type:
        class _ScaledMMFP8Linear(torch.nn.Linear):  # type: ignore[attr-defined]
            _is_napkin_art_fp8_linear = True

            def __init__(
                self,
                weight: object,
                bias: object | None,
                *,
                compute_dtype: object,
                storage_dtype: object,
                weight_scale: object | None = None,
                input_scale: object | None = None,
            ) -> None:
                if weight.ndim != 2:
                    raise ValueError(f"FP8 linear weight must be 2D, got shape {tuple(weight.shape)}.")
                in_features = int(weight.shape[1])
                out_features = int(weight.shape[0])
                # Initialize the Module directly instead of nn.Linear so a
                # prequantized checkpoint never allocates a full-size BF16
                # parameter before replacing it with its FP8 storage.
                torch.nn.Module.__init__(self)
                self.in_features = in_features
                self.out_features = out_features
                self.compute_dtype = compute_dtype
                self.storage_dtype = storage_dtype
                self.minimum_rows = _scaled_mm_minimum_rows(torch, weight.device.type)
                self.decode_scale_cache_enabled = _decode_scale_cache_enabled()
                self.decode_scale_margin = _decode_scale_margin()

                if weight.dtype == storage_dtype and weight_scale is not None:
                    weight_fp8 = weight.detach().contiguous()
                    resolved_weight_scale = weight_scale.detach().to(
                        device=weight.device,
                        dtype=torch.float32,
                    )
                else:
                    weight_float = weight.detach().to(dtype=compute_dtype)
                    resolved_weight_scale = _amax_scale(weight_float, torch, storage_dtype)
                    weight_fp8 = torch.clamp(
                        weight_float / resolved_weight_scale.to(dtype=weight_float.dtype),
                        min=-torch.finfo(storage_dtype).max,
                        max=torch.finfo(storage_dtype).max,
                    ).to(storage_dtype)

                self.weight = torch.nn.Parameter(
                    torch.empty(0, device=weight.device, dtype=compute_dtype),
                    requires_grad=False,
                )
                if bias is None:
                    self.register_parameter("bias", None)
                else:
                    self.bias = torch.nn.Parameter(
                        bias.detach().to(device=weight.device, dtype=compute_dtype),
                        requires_grad=False,
                    )

                self.register_buffer("fp8_weight", weight_fp8.contiguous())
                self.register_buffer("weight_scale", resolved_weight_scale.reshape(()).to(dtype=torch.float32))
                self.register_buffer(
                    "input_scale",
                    None
                    if input_scale is None
                    else input_scale.detach().reshape(()).to(device=weight.device, dtype=torch.float32),
                )
                self.register_buffer(
                    "decode_input_scale",
                    torch.ones((), device=weight.device, dtype=torch.float32),
                    persistent=False,
                )
                self.decode_input_scale_calibrated = False

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.in_features}, out_features={self.out_features}, "
                    f"bias={self.bias is not None}, storage_dtype={self.storage_dtype}, "
                    f"compute_dtype={self.compute_dtype}"
                )

            def forward(self, input_tensor: object) -> object:
                original_shape = tuple(input_tensor.shape)
                if not original_shape or original_shape[-1] != self.in_features:
                    raise ValueError(
                        f"FP8 linear expected last dimension {self.in_features}, got {original_shape[-1:] or 'scalar'}."
                    )
                input_2d = input_tensor.reshape(-1, self.in_features).to(dtype=self.compute_dtype)
                row_count = int(input_2d.shape[0])
                input_scale = self.input_scale
                if input_scale is None:
                    if (
                        row_count == 1
                        and self.decode_scale_cache_enabled
                        and self.decode_input_scale_calibrated
                    ):
                        input_scale = self.decode_input_scale
                    else:
                        input_scale = _amax_scale(input_2d, torch, self.storage_dtype)
                        if row_count > 1 and self.decode_scale_cache_enabled:
                            calibrated_scale = (input_scale.detach() * self.decode_scale_margin).reshape(())
                            self.decode_input_scale.copy_(calibrated_scale)
                            self.decode_input_scale_calibrated = True
                padded_row_count = (
                    (row_count + self.minimum_rows - 1) // self.minimum_rows
                ) * self.minimum_rows
                if padded_row_count != row_count:
                    input_2d = torch.nn.functional.pad(
                        input_2d,
                        (0, 0, 0, padded_row_count - row_count),
                    )
                input_fp8 = torch.clamp(
                    input_2d / input_scale.to(dtype=input_2d.dtype),
                    min=-torch.finfo(self.storage_dtype).max,
                    max=torch.finfo(self.storage_dtype).max,
                ).to(self.storage_dtype)
                output = torch._scaled_mm(
                    input_fp8.contiguous(),
                    self.fp8_weight.t(),
                    scale_a=input_scale.reshape(()).to(device=input_fp8.device, dtype=torch.float32),
                    scale_b=self.weight_scale.reshape(()).to(device=input_fp8.device, dtype=torch.float32),
                    bias=self.bias,
                    out_dtype=self.compute_dtype,
                )
                if padded_row_count != row_count:
                    output = output[:row_count]
                return output.reshape(*original_shape[:-1], self.out_features)

        return _ScaledMMFP8Linear


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, name) for pattern in patterns)


def _supports_scaled_mm_fp8(torch: object, device: str) -> tuple[bool, str]:
    if device != "cuda":
        return False, "FP8 scaled_mm is only enabled for CUDA/HIP devices."
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False, "PyTorch build does not expose torch._scaled_mm and torch.float8_e4m3fn."
    errors: list[str] = []
    for row_count in (1, 16):
        try:
            a = torch.randn((row_count, 16), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            b = torch.randn((16, 16), device=device, dtype=torch.bfloat16).t().to(torch.float8_e4m3fn)
            scale = torch.ones((), device=device, dtype=torch.float32)
            torch._scaled_mm(a, b, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            _SCALED_MM_MINIMUM_ROWS[(id(torch), device)] = row_count
            return True, ""
        except Exception as exc:
            errors.append(f"M={row_count}: {exc}")
    return False, "; ".join(errors)


def supports_scaled_mm_fp8(torch: object, device: str) -> tuple[bool, str]:
    """Return whether the current device can execute Napkin's FP8 linear kernel."""

    return _supports_scaled_mm_fp8(torch, device)


def replace_transformer_block_linears_with_fp8_scaled_mm(
    module: object,
    *,
    torch: object,
    device: str,
    compute_dtype: object,
    storage_dtype: object | None = None,
    target_patterns: Iterable[str] = _DEFAULT_TARGET_PATTERNS,
) -> FP8LinearPatchReport:
    supported, reason = _supports_scaled_mm_fp8(torch, device)
    if not supported:
        return FP8LinearPatchReport(replaced=0, skipped=0, reason=reason)
    if not hasattr(module, "named_modules"):
        return FP8LinearPatchReport(replaced=0, skipped=0, reason="Transformer does not expose named_modules().")

    storage_dtype = storage_dtype or torch.float8_e4m3fn
    fp8_linear_cls = ScaledMMFP8Linear.make(torch)
    linear_cls = torch.nn.Linear
    replaced = 0
    skipped = 0

    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if not isinstance(child, linear_cls):
                continue
            if not _matches_any(full_name, target_patterns):
                skipped += 1
                continue
            if child.weight.device.type != device:
                child = child.to(device=device)
            replacement = fp8_linear_cls(
                child.weight,
                child.bias,
                compute_dtype=compute_dtype,
                storage_dtype=storage_dtype,
            )
            setattr(parent, child_name, replacement)
            replaced += 1

    return FP8LinearPatchReport(replaced=replaced, skipped=skipped)

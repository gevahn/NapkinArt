from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from types import MethodType
from typing import Any


DEFAULT_LOKR_SCALE_MULTIPLIER = 0.125


@dataclass(frozen=True)
class LokrPatch:
    module_name: str
    w1: object
    w2: object
    weight: float
    adapter_id: str
    display_name: str
    row_start: int | None = None
    row_end: int | None = None
    w2_row_start: int | None = None
    w2_row_end: int | None = None


def lokr_linear(input_tensor: object, w1: object, w2: object, row_slice: tuple[int, int] | None = None) -> object:
    import torch

    if input_tensor.shape[-1] != w1.shape[1] * w2.shape[1]:
        raise ValueError(
            f"LoKR input mismatch: input has {input_tensor.shape[-1]} features, "
            f"but adapter expects {w1.shape[1] * w2.shape[1]}."
        )
    x = input_tensor.reshape(*input_tensor.shape[:-1], w1.shape[1], w2.shape[1])
    if os.environ.get("NAPKIN_ART_LOKR_LOW_MEMORY", "").strip().lower() in {"1", "true", "yes", "on"}:
        y = input_tensor.new_zeros(*input_tensor.shape[:-1], w1.shape[0], w2.shape[0])
        w2_t = w2.transpose(0, 1)
        for j in range(int(w1.shape[1])):
            projected = x[..., j, :].matmul(w2_t)
            coefficient_shape = (1,) * (projected.ndim - 1) + (int(w1.shape[0]), 1)
            y = y + projected.unsqueeze(-2) * w1[:, j].reshape(coefficient_shape)
    else:
        projected = x.matmul(w2.transpose(0, 1))
        y = torch.matmul(w1, projected)
    y = y.reshape(*input_tensor.shape[:-1], w1.shape[0] * w2.shape[0])
    if row_slice is not None:
        start, end = row_slice
        y = y[..., start:end]
    return y


def lokr_scale_multiplier() -> float:
    raw = os.environ.get("NAPKIN_ART_LOKR_SCALE_MULTIPLIER", "").strip()
    if not raw:
        return DEFAULT_LOKR_SCALE_MULTIPLIER
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_LOKR_SCALE_MULTIPLIER
    return max(0.0, value)


def _patch_linear_forward(module: object) -> None:
    if hasattr(module, "_napkin_art_lokr_original_forward"):
        return

    module._napkin_art_lokr_original_forward = module.forward
    module._napkin_art_lokr_adapters = []

    def forward_with_lokr(self: object, input_tensor: object) -> object:
        output = self._napkin_art_lokr_original_forward(input_tensor)
        adapters = getattr(self, "_napkin_art_lokr_adapters", [])
        if not adapters:
            return output
        for adapter in adapters:
            w1 = adapter["w1"]
            w2 = adapter["w2"]
            if w1.device != input_tensor.device or w1.dtype != input_tensor.dtype:
                w1 = w1.to(device=input_tensor.device, dtype=input_tensor.dtype)
                adapter["w1"] = w1
            if w2.device != input_tensor.device or w2.dtype != input_tensor.dtype:
                w2 = w2.to(device=input_tensor.device, dtype=input_tensor.dtype)
                adapter["w2"] = w2
            row_slice = adapter.get("row_slice")
            delta = lokr_linear(input_tensor, w1, w2, row_slice=row_slice)
            output = output + (float(adapter["weight"]) * delta).to(dtype=output.dtype)
        return output

    module.forward = MethodType(forward_with_lokr, module)


def clear_ai_toolkit_flux2_lokr(transformer: object | None) -> None:
    if transformer is None:
        return
    for module in transformer.modules():
        if hasattr(module, "_napkin_art_lokr_adapters"):
            module._napkin_art_lokr_adapters = []


def _double_block_targets(
    block_index: int,
    local_name: str,
    w2_rows: int,
) -> list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]]:
    prefix = f"transformer_blocks.{block_index}"
    if local_name == "img_attn.proj":
        return [(f"{prefix}.attn.to_out.0", None, None)]
    if local_name == "txt_attn.proj":
        return [(f"{prefix}.attn.to_add_out", None, None)]
    if local_name == "img_mlp.0":
        return [(f"{prefix}.ff.linear_in", None, None)]
    if local_name == "img_mlp.2":
        return [(f"{prefix}.ff.linear_out", None, None)]
    if local_name == "txt_mlp.0":
        return [(f"{prefix}.ff_context.linear_in", None, None)]
    if local_name == "txt_mlp.2":
        return [(f"{prefix}.ff_context.linear_out", None, None)]
    if local_name in {"img_attn.qkv", "txt_attn.qkv"}:
        attn_prefix = f"{prefix}.attn"
        names = (
            ("to_q", "to_k", "to_v")
            if local_name == "img_attn.qkv"
            else ("add_q_proj", "add_k_proj", "add_v_proj")
        )
        if w2_rows % 3 != 0:
            raise ValueError(f"LoKR qkv w2 rows must split evenly into q/k/v chunks, got {w2_rows}.")
        chunk = w2_rows // 3
        return [(f"{attn_prefix}.{name}", None, (index * chunk, (index + 1) * chunk)) for index, name in enumerate(names)]
    return []


def _single_block_targets(block_index: int, local_name: str) -> list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]]:
    prefix = f"single_transformer_blocks.{block_index}.attn"
    if local_name == "linear1":
        return [(f"{prefix}.to_qkv_mlp_proj", None, None)]
    if local_name == "linear2":
        return [(f"{prefix}.to_out", None, None)]
    return []


def _target_modules_for_ai_toolkit_key(
    key_base: str,
    w2_rows: int,
) -> list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]]:
    prefix = "diffusion_model."
    if not key_base.startswith(prefix):
        return []
    local = key_base[len(prefix) :]
    parts = local.split(".")
    if len(parts) < 3:
        return []
    if parts[0] == "double_blocks":
        return _double_block_targets(int(parts[1]), ".".join(parts[2:]), w2_rows)
    if parts[0] == "single_blocks":
        return _single_block_targets(int(parts[1]), ".".join(parts[2:]))
    return []


def _module_dict(transformer: object) -> dict[str, object]:
    return dict(transformer.named_modules())


def _linear_shape(module: object) -> tuple[int, int] | None:
    out_features = getattr(module, "out_features", None)
    in_features = getattr(module, "in_features", None)
    if out_features is not None and in_features is not None:
        try:
            return int(out_features), int(in_features)
        except (TypeError, ValueError):
            pass

    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is None or len(shape) != 2:
        return None
    return int(shape[0]), int(shape[1])


def _iter_lokr_groups(path: Path) -> list[tuple[str, object, object]]:
    from safetensors import safe_open

    groups: dict[str, dict[str, object]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.endswith(".lokr_w1"):
                groups.setdefault(key[: -len(".lokr_w1")], {})["w1"] = handle.get_tensor(key)
            elif key.endswith(".lokr_w2"):
                groups.setdefault(key[: -len(".lokr_w2")], {})["w2"] = handle.get_tensor(key)
    patches: list[tuple[str, object, object]] = []
    for key_base, tensors in groups.items():
        w1 = tensors.get("w1")
        w2 = tensors.get("w2")
        if w1 is not None and w2 is not None:
            patches.append((key_base, w1, w2))
    return patches


def apply_ai_toolkit_flux2_lokr(transformer: object, loras_active: list[dict[str, Any]]) -> list[dict[str, object]]:
    import torch

    clear_ai_toolkit_flux2_lokr(transformer)
    modules = _module_dict(transformer)
    metadata: list[dict[str, object]] = []
    missing: list[str] = []
    dtype = torch.bfloat16
    scale_multiplier = lokr_scale_multiplier()

    for item in loras_active:
        path = Path(str(item.get("path", "")).strip()).expanduser()
        adapter_id = str(item.get("id", ""))
        display_name = str(item.get("display_name", adapter_id))
        requested_weight = float(item.get("weight", 1.0))
        effective_weight = requested_weight * scale_multiplier
        applied = 0
        for key_base, w1_cpu, w2_cpu in _iter_lokr_groups(path):
            for module_name, row_slice, w2_row_slice in _target_modules_for_ai_toolkit_key(key_base, int(w2_cpu.shape[0])):
                module = modules.get(module_name)
                if module is None:
                    missing.append(module_name)
                    continue
                w2_patch = w2_cpu[slice(*w2_row_slice)] if w2_row_slice else w2_cpu
                expected_out = (row_slice[1] - row_slice[0]) if row_slice else w1_cpu.shape[0] * w2_patch.shape[0]
                expected_in = w1_cpu.shape[1] * w2_cpu.shape[1]
                module_shape = _linear_shape(module)
                if module_shape != (expected_out, expected_in):
                    raise ValueError(
                        f"LoKR shape mismatch for {module_name}: module shape is {module_shape}, "
                        f"adapter expects {(expected_out, expected_in)}."
                    )
                device = module.weight.device
                _patch_linear_forward(module)
                module._napkin_art_lokr_adapters.append(
                    {
                        "adapter_id": adapter_id,
                        "display_name": display_name,
                        "weight": effective_weight,
                        "w1": w1_cpu.to(device=device, dtype=dtype),
                        "w2": w2_patch.contiguous().to(device=device, dtype=dtype),
                        "row_slice": row_slice,
                    }
                )
                applied += 1
        metadata.append(
            {
                "id": adapter_id,
                "display_name": display_name,
                "path": str(path),
                "sha256": str(item.get("sha256", "")),
                "weight": requested_weight,
                "effective_weight": effective_weight,
                "scope": str(item.get("scope", "")),
                "target_family": str(item.get("target_family", "")),
                "adapter_type": "lokr",
                "applied_modules": applied,
            }
        )

    if missing:
        sample = ", ".join(sorted(set(missing))[:6])
        raise ValueError(f"LoKR target modules were not found on the Flux2 transformer: {sample}")
    return metadata

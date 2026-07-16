from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


SAFETENSORS_LORA_NAMES = (
    "adapter_model.safetensors",
    "pytorch_lora_weights.safetensors",
)
TORCH_LORA_NAMES = (
    "adapter_model.bin",
    "pytorch_lora_weights.bin",
)


def _safetensors_dtype_counts(path: Path) -> dict[str, int]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Safetensors file is too small: {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        file_size = path.stat().st_size
        if header_size <= 0 or header_size > file_size - 8 or header_size > 100 * 1024 * 1024:
            raise ValueError(f"Safetensors header size is invalid: {path}")
        header = json.loads(handle.read(header_size))
    counts: dict[str, int] = {}
    for key, value in header.items():
        if key == "__metadata__":
            continue
        dtype = str(value.get("dtype", ""))
        counts[dtype] = counts.get(dtype, 0) + 1
    return counts


def _dtype_is_float8_name(dtype: str) -> bool:
    normalized = dtype.lower().replace("_", "").replace("-", "")
    return normalized.startswith("f8") or "float8" in normalized


def _tensor_is_float8(tensor: object) -> bool:
    dtype = getattr(tensor, "dtype", None)
    return dtype is not None and "float8" in str(dtype).lower()


def _cast_float8_tensors(state_dict: dict[str, Any], cast_dtype: object) -> tuple[dict[str, Any], int]:
    converted: dict[str, Any] = {}
    cast_count = 0
    for key, value in state_dict.items():
        if _tensor_is_float8(value):
            converted[key] = value.to(dtype=cast_dtype)
            cast_count += 1
        else:
            converted[key] = value
    return converted, cast_count


def _first_existing(path: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


def _resolve_lora_weight_file(path: Path) -> Path | None:
    if path.is_file():
        return path
    if not path.is_dir():
        return None
    preferred = _first_existing(path, SAFETENSORS_LORA_NAMES)
    if preferred is not None:
        return preferred
    preferred = _first_existing(path, TORCH_LORA_NAMES)
    if preferred is not None:
        return preferred
    for candidate in path.glob("*.safetensors"):
        return candidate
    for candidate in path.glob("*.bin"):
        return candidate
    return None


def lora_payload_for_diffusers(path: Path, cast_dtype: object) -> tuple[str | dict[str, Any], dict[str, object]]:
    """Return a Diffusers LoRA payload, casting FP8 adapter tensors to a supported math dtype.

    Diffusers/PEFT can attach LoRAs from either a path or an in-memory state dict. Passing
    normal BF16/F16 LoRAs by path preserves the fast/default path. FP8 LoRA tensors currently
    trip runtime matmul/addmm kernels, so those are loaded on CPU, cast up, and passed as a dict.
    """

    path = Path(path).expanduser()
    weight_file = _resolve_lora_weight_file(path)
    if weight_file is None:
        return str(path), {"cast_float8_tensors": 0, "source_format": "path"}

    suffix = weight_file.suffix.lower()
    if suffix == ".safetensors":
        try:
            dtype_counts = _safetensors_dtype_counts(weight_file)
        except (OSError, ValueError, json.JSONDecodeError):
            return str(path), {"cast_float8_tensors": 0, "source_format": "safetensors"}
        has_float8 = any(_dtype_is_float8_name(dtype) for dtype in dtype_counts)
        if not has_float8:
            return str(path), {
                "cast_float8_tensors": 0,
                "source_format": "safetensors",
                "source_dtypes": dtype_counts,
            }

        from safetensors.torch import load_file

        state_dict = load_file(str(weight_file), device="cpu")
        cast_state_dict, cast_count = _cast_float8_tensors(state_dict, cast_dtype)
        return cast_state_dict, {
            "cast_float8_tensors": cast_count,
            "source_format": "safetensors",
            "source_dtypes": dtype_counts,
            "load_dtype": str(cast_dtype).replace("torch.", ""),
        }

    if suffix == ".bin":
        import torch

        try:
            state_dict = torch.load(str(weight_file), map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(str(weight_file), map_location="cpu")
        if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, dict):
            return str(path), {"cast_float8_tensors": 0, "source_format": "bin"}
        cast_state_dict, cast_count = _cast_float8_tensors(state_dict, cast_dtype)
        if cast_count:
            return cast_state_dict, {
                "cast_float8_tensors": cast_count,
                "source_format": "bin",
                "load_dtype": str(cast_dtype).replace("torch.", ""),
            }

    return str(path), {"cast_float8_tensors": 0, "source_format": suffix.lstrip(".") or "path"}

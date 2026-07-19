from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
import re
import shutil
from typing import Any


NATIVE_QWEN_FP8_METADATA = "napkin_native_fp8.json"
NATIVE_QWEN_FP8_FORMAT = "napkin-qwen3-scaled-mm-fp8-v1"
_QWEN3_LINEAR_WEIGHT = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)


@dataclass(frozen=True)
class QwenFP8ConversionReport:
    source_path: str
    target_path: str
    fp8_linears: int
    regular_tensors: int
    source_bytes: int
    output_bytes: int


@dataclass(frozen=True)
class QwenFP8LoadReport:
    fp8_linears: int
    regular_tensors: int


def _has_checkpoint_weights(path: Path) -> bool:
    return (path / "model.safetensors").is_file() or (
        (path / "model.safetensors.index.json").is_file()
        and any(path.glob("model-*-of-*.safetensors"))
    )


def is_persisted_native_qwen_fp8_checkpoint(path: Path | str) -> bool:
    model_path = Path(path).expanduser()
    marker_path = model_path / NATIVE_QWEN_FP8_METADATA
    if not ((model_path / "config.json").is_file() and marker_path.is_file() and _has_checkpoint_weights(model_path)):
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return marker.get("format") == NATIVE_QWEN_FP8_FORMAT and int(marker.get("fp8_linears", 0)) > 0


def _checkpoint_layout(path: Path) -> tuple[list[str], dict[str, str], dict[str, object]]:
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {str(key): str(value) for key, value in index.get("weight_map", {}).items()}
        shards = list(dict.fromkeys(weight_map.values()))
        if not shards:
            raise ValueError(f"Qwen checkpoint index has no weight map: {index_path}")
        return shards, weight_map, dict(index.get("metadata", {}))
    checkpoint_path = path / "model.safetensors"
    if checkpoint_path.is_file():
        return [checkpoint_path.name], {}, {}
    raise FileNotFoundError(f"Qwen checkpoint weights are missing from {path}.")


def _tensor_bytes(tensor: Any) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _quantize_weight_to_fp8(weight: Any, torch: Any) -> tuple[Any, Any]:
    fp8_dtype = torch.float8_e4m3fn
    weight_float = weight.detach().float()
    max_value = torch.amax(weight_float.abs())
    if not torch.isfinite(max_value) or float(max_value.item()) == 0.0:
        scale = torch.ones((), dtype=torch.float32)
    else:
        scale = torch.clamp(max_value / torch.finfo(fp8_dtype).max, min=1.0e-12).float()
    quantized = torch.clamp(
        weight_float / scale,
        min=-torch.finfo(fp8_dtype).max,
        max=torch.finfo(fp8_dtype).max,
    ).to(fp8_dtype)
    return quantized.contiguous(), scale.reshape(())


def convert_qwen_bf16_to_native_fp8(
    source_path: Path | str,
    target_path: Path | str,
    *,
    overwrite: bool = False,
) -> QwenFP8ConversionReport:
    """Persist Qwen3 transformer linears as FP8 without loading the model on GPU."""

    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("Qwen FP8 conversion requires PyTorch and safetensors.") from exc

    source = Path(source_path).expanduser().resolve()
    target = Path(target_path).expanduser().resolve()
    if not (source / "config.json").is_file() or not _has_checkpoint_weights(source):
        raise FileNotFoundError(f"BF16 Qwen checkpoint is incomplete: {source}")
    if target == source or source in target.parents:
        raise ValueError("The native FP8 target must not be inside the BF16 source checkpoint.")
    if target.exists() and not overwrite:
        if is_persisted_native_qwen_fp8_checkpoint(target):
            marker = json.loads((target / NATIVE_QWEN_FP8_METADATA).read_text(encoding="utf-8"))
            return QwenFP8ConversionReport(
                source_path=str(source),
                target_path=str(target),
                fp8_linears=int(marker["fp8_linears"]),
                regular_tensors=int(marker["regular_tensors"]),
                source_bytes=int(marker["source_bytes"]),
                output_bytes=int(marker["output_bytes"]),
            )
        raise FileExistsError(f"Native FP8 target already exists but is incomplete: {target}")

    temporary = target.parent / f".{target.name}.converting"
    if temporary.exists():
        if temporary.parent != target.parent or not temporary.name.endswith(".converting"):
            raise RuntimeError(f"Refusing to clean unexpected conversion path: {temporary}")
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    shards, source_weight_map, source_metadata = _checkpoint_layout(source)
    output_weight_map: dict[str, str] = {}
    fp8_linears = 0
    regular_tensors = 0
    source_bytes = 0
    output_bytes = 0
    try:
        for filename in shards:
            source_file = source / filename
            output_tensors: dict[str, Any] = {}
            with safe_open(str(source_file), framework="pt", device="cpu") as checkpoint:
                for key in checkpoint.keys():
                    tensor = checkpoint.get_tensor(key)
                    source_bytes += _tensor_bytes(tensor)
                    if _QWEN3_LINEAR_WEIGHT.fullmatch(key):
                        quantized, scale = _quantize_weight_to_fp8(tensor, torch)
                        output_tensors[key] = quantized
                        scale_key = f"{key.removesuffix('.weight')}.weight_scale"
                        output_tensors[scale_key] = scale
                        output_weight_map[key] = filename
                        output_weight_map[scale_key] = filename
                        output_bytes += _tensor_bytes(quantized) + _tensor_bytes(scale)
                        fp8_linears += 1
                    else:
                        output_tensors[key] = tensor
                        output_weight_map[key] = filename
                        output_bytes += _tensor_bytes(tensor)
                        regular_tensors += 1
            save_file(output_tensors, str(temporary / filename), metadata={"format": "pt"})
            del output_tensors
            gc.collect()

        if fp8_linears == 0:
            raise ValueError(f"No Qwen3 transformer linear weights were found in {source}.")
        if source_weight_map:
            index = {
                "metadata": {**source_metadata, "total_size": output_bytes},
                "weight_map": output_weight_map,
            }
            (temporary / "model.safetensors.index.json").write_text(
                json.dumps(index, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        for filename in ("config.json", "generation_config.json"):
            source_file = source / filename
            if source_file.is_file():
                shutil.copy2(source_file, temporary / filename)
        marker = {
            "format": NATIVE_QWEN_FP8_FORMAT,
            "storage_dtype": "float8_e4m3fn",
            "compute_dtype": "bfloat16",
            "scale_granularity": "per_tensor",
            "source_path": str(source),
            "fp8_linears": fp8_linears,
            "regular_tensors": regular_tensors,
            "source_bytes": source_bytes,
            "output_bytes": output_bytes,
        }
        (temporary / NATIVE_QWEN_FP8_METADATA).write_text(
            json.dumps(marker, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if target.exists():
            if not overwrite:
                raise FileExistsError(target)
            shutil.rmtree(target)
        temporary.rename(target)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    return QwenFP8ConversionReport(
        source_path=str(source),
        target_path=str(target),
        fp8_linears=fp8_linears,
        regular_tensors=regular_tensors,
        source_bytes=source_bytes,
        output_bytes=output_bytes,
    )


def _get_parent_module(model: Any, module_name: str) -> tuple[Any, str]:
    parent_name, _, child_name = module_name.rpartition(".")
    return (model.get_submodule(parent_name) if parent_name else model), child_name


def load_persisted_native_qwen_fp8_model(
    model_class: Any,
    path: Path | str,
    *,
    device: str,
    compute_dtype: Any,
    torch: Any,
) -> tuple[Any, QwenFP8LoadReport]:
    """Stream a converted Qwen checkpoint directly into native FP8 scaled-MM modules."""

    model_path = Path(path).expanduser()
    if not is_persisted_native_qwen_fp8_checkpoint(model_path):
        raise FileNotFoundError(f"Persisted native-FP8 Qwen checkpoint is incomplete: {model_path}")
    try:
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from safetensors import safe_open
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError("Native-FP8 Qwen loading requires Accelerate, Transformers, and safetensors.") from exc

    from pipeline.fp8_linear import ScaledMMFP8Linear, supports_scaled_mm_fp8

    supported, reason = supports_scaled_mm_fp8(torch, device)
    if not supported:
        raise RuntimeError(f"The installed PyTorch/ROCm build cannot execute native FP8 Qwen: {reason}")

    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    with init_empty_weights():
        model = model_class(config)
    expected_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    assigned: set[str] = set()
    fp8_linears = 0
    regular_tensors = 0
    fp8_linear_class = ScaledMMFP8Linear.make(torch)
    shards, _, _ = _checkpoint_layout(model_path)

    for filename in shards:
        with safe_open(str(model_path / filename), framework="pt", device="cpu") as checkpoint:
            source_keys = set(checkpoint.keys())
            handled: set[str] = set()
            fp8_weights = [
                key
                for key in source_keys
                if _QWEN3_LINEAR_WEIGHT.fullmatch(key)
                and str(checkpoint.get_slice(key).get_dtype()).startswith("F8_")
            ]
            for weight_key in sorted(fp8_weights):
                module_name = weight_key.removesuffix(".weight")
                scale_key = f"{module_name}.weight_scale"
                if scale_key not in source_keys:
                    raise ValueError(f"Native FP8 Qwen tensor is missing {scale_key}.")
                weight = checkpoint.get_tensor(weight_key)
                expected_shape = expected_shapes.get(weight_key)
                if expected_shape is None or tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"Native FP8 Qwen tensor {weight_key} has shape {tuple(weight.shape)}, "
                        f"expected {expected_shape}."
                    )
                bias_key = f"{module_name}.bias"
                bias = checkpoint.get_tensor(bias_key) if bias_key in source_keys else None
                parent, child_name = _get_parent_module(model, module_name)
                replacement = fp8_linear_class(
                    weight.to(device=device),
                    None if bias is None else bias.to(device=device),
                    compute_dtype=compute_dtype,
                    storage_dtype=torch.float8_e4m3fn,
                    weight_scale=checkpoint.get_tensor(scale_key).to(device=device),
                    input_scale=None,
                )
                setattr(parent, child_name, replacement)
                assigned.add(weight_key)
                handled.update({weight_key, scale_key})
                if bias is not None:
                    assigned.add(bias_key)
                    handled.add(bias_key)
                fp8_linears += 1

            for key in sorted(source_keys - handled):
                if key.endswith(".weight_scale"):
                    continue
                tensor = checkpoint.get_tensor(key)
                expected_shape = expected_shapes.get(key)
                if expected_shape is None or tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"Native FP8 Qwen tensor {key} has shape {tuple(tensor.shape)}, expected {expected_shape}."
                    )
                set_module_tensor_to_device(
                    model,
                    key,
                    device,
                    value=tensor,
                    dtype=compute_dtype if torch.is_floating_point(tensor) else None,
                )
                assigned.add(key)
                regular_tensors += 1

    missing = sorted(set(expected_shapes) - assigned)
    if missing:
        raise ValueError(
            f"Native FP8 Qwen checkpoint did not initialize {len(missing)} tensors: {', '.join(missing[:8])}"
        )
    if hasattr(model, "eval"):
        model.eval()
    return model, QwenFP8LoadReport(fp8_linears=fp8_linears, regular_tensors=regular_tensors)

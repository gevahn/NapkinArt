from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Flux2FP8LoadReport:
    fp8_linears: int
    regular_tensors: int
    dtype_preserving_attention_norms: int = 0


_DOUBLE_BLOCK_MAP = {
    "img_attn.norm.query_norm": "attn.norm_q",
    "img_attn.norm.key_norm": "attn.norm_k",
    "img_attn.proj": "attn.to_out.0",
    "img_mlp.0": "ff.linear_in",
    "img_mlp.2": "ff.linear_out",
    "txt_attn.norm.query_norm": "attn.norm_added_q",
    "txt_attn.norm.key_norm": "attn.norm_added_k",
    "txt_attn.proj": "attn.to_add_out",
    "txt_mlp.0": "ff_context.linear_in",
    "txt_mlp.2": "ff_context.linear_out",
}

_SINGLE_BLOCK_MAP = {
    "linear1": "attn.to_qkv_mlp_proj",
    "linear2": "attn.to_out",
    "norm.query_norm": "attn.norm_q",
    "norm.key_norm": "attn.norm_k",
}

_ROOT_MAP = {
    "img_in": "x_embedder",
    "txt_in": "context_embedder",
    "time_in.in_layer": "time_guidance_embed.timestep_embedder.linear_1",
    "time_in.out_layer": "time_guidance_embed.timestep_embedder.linear_2",
    "guidance_in.in_layer": "time_guidance_embed.guidance_embedder.linear_1",
    "guidance_in.out_layer": "time_guidance_embed.guidance_embedder.linear_2",
    "double_stream_modulation_img.lin": "double_stream_modulation_img.linear",
    "double_stream_modulation_txt.lin": "double_stream_modulation_txt.linear",
    "single_stream_modulation.lin": "single_stream_modulation.linear",
    "final_layer.adaLN_modulation.1": "norm_out.linear",
    "final_layer.linear": "proj_out",
}


def flux2_checkpoint_target_keys(key: str, *, include_quantization_scales: bool = False) -> list[str]:
    """Map an official BFL FLUX.2 tensor name to Diffusers tensor names.

    Scalar FP8 scales are metadata for the target Linear modules. They are
    excluded by default so callers never try to split a scalar QKV scale.
    """

    suffix = key.rsplit(".", 1)[-1]
    if suffix in {"input_scale", "weight_scale"} and not include_quantization_scales:
        return []

    if key.startswith("double_blocks."):
        parts = key.split(".")
        block = parts[1]
        within_block = ".".join(parts[2:-1])
        target_suffix = "weight" if suffix == "scale" else suffix
        if within_block.endswith(".qkv"):
            projections = (
                ("to_q", "to_k", "to_v")
                if within_block.startswith("img_")
                else ("add_q_proj", "add_k_proj", "add_v_proj")
            )
            return [
                f"transformer_blocks.{block}.attn.{projection}.{target_suffix}"
                for projection in projections
            ]
        target = _DOUBLE_BLOCK_MAP.get(within_block)
        if target is None:
            raise KeyError(f"Unsupported FLUX.2 double-block tensor: {key}")
        return [f"transformer_blocks.{block}.{target}.{target_suffix}"]

    if key.startswith("single_blocks."):
        parts = key.split(".")
        block = parts[1]
        within_block = ".".join(parts[2:-1])
        target_suffix = "weight" if suffix == "scale" else suffix
        target = _SINGLE_BLOCK_MAP.get(within_block)
        if target is None:
            raise KeyError(f"Unsupported FLUX.2 single-block tensor: {key}")
        return [f"single_transformer_blocks.{block}.{target}.{target_suffix}"]

    root, separator, suffix = key.rpartition(".")
    if not separator:
        raise KeyError(f"Unsupported FLUX.2 tensor: {key}")
    return [f"{_ROOT_MAP.get(root, root)}.{suffix}"]


def _split_tensor(tensor: Any, count: int) -> list[Any]:
    if count == 1:
        return [tensor]
    if tensor.ndim == 0:
        return [tensor] * count
    chunks = list(tensor.chunk(count, dim=0))
    if len(chunks) != count:
        raise ValueError(f"Could not split tensor with shape {tuple(tensor.shape)} into {count} parts.")
    return chunks


def _get_parent_module(model: Any, parameter_name: str) -> tuple[Any, str]:
    module_name, _, child_name = parameter_name.rpartition(".")
    if not module_name:
        return model, child_name
    return model.get_submodule(module_name), child_name


def _swap_final_adaln_scale_shift(key: str, tensor: Any, torch: Any) -> Any:
    if key != "final_layer.adaLN_modulation.1.weight":
        return tensor
    shift, scale = tensor.chunk(2, dim=0)
    return torch.cat([scale, shift], dim=0)


def load_prequantized_flux2_fp8_transformer(
    model_class: Any,
    *,
    config_path: Path | str,
    checkpoint_path: Path | str,
    device: str,
    compute_dtype: Any,
    torch: Any,
) -> tuple[Any, Flux2FP8LoadReport]:
    """Stream an official BFL FP8 checkpoint into a Diffusers FLUX.2 shell.

    Quantized Linear weights are moved to the target device as FP8 and paired
    with their published input/weight scales. Other parameters are streamed in
    their configured compute dtype. No full BF16 transformer is materialized.
    """

    try:
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "Prequantized FLUX.2 FP8 loading requires Accelerate and safetensors."
        ) from exc

    from pipeline.dtype_runtime import preserve_named_module_input_dtype
    from pipeline.fp8_linear import ScaledMMFP8Linear, supports_scaled_mm_fp8

    supported, reason = supports_scaled_mm_fp8(torch, device)
    if not supported:
        raise RuntimeError(f"The installed PyTorch/ROCm build cannot execute the FP8 checkpoint: {reason}")

    config_file = Path(config_path).expanduser()
    if config_file.is_dir():
        config_file = config_file / "config.json"
    checkpoint_file = Path(checkpoint_path).expanduser()
    config = json.loads(config_file.read_text(encoding="utf-8-sig"))

    with init_empty_weights():
        model = model_class.from_config(config)

    expected_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    assigned: set[str] = set()
    handled_source_keys: set[str] = set()
    fp8_linears = 0
    regular_tensors = 0
    fp8_linear_class = ScaledMMFP8Linear.make(torch)

    with safe_open(str(checkpoint_file), framework="pt", device="cpu") as checkpoint:
        source_keys = set(checkpoint.keys())
        fp8_weight_keys = [
            key
            for key in source_keys
            if key.endswith(".weight") and str(checkpoint.get_slice(key).get_dtype()).startswith("F8_")
        ]

        for source_weight_key in sorted(fp8_weight_keys):
            target_weight_keys = flux2_checkpoint_target_keys(source_weight_key)
            source_prefix = source_weight_key.removesuffix(".weight")
            weight_scale_key = f"{source_prefix}.weight_scale"
            input_scale_key = f"{source_prefix}.input_scale"
            if weight_scale_key not in source_keys:
                raise ValueError(f"FP8 checkpoint is missing {weight_scale_key}.")

            source_weight = checkpoint.get_tensor(source_weight_key)
            source_weight_scale = checkpoint.get_tensor(weight_scale_key)
            source_input_scale = (
                checkpoint.get_tensor(input_scale_key) if input_scale_key in source_keys else None
            )
            source_bias_key = f"{source_prefix}.bias"
            source_bias = checkpoint.get_tensor(source_bias_key) if source_bias_key in source_keys else None

            weights = _split_tensor(source_weight, len(target_weight_keys))
            weight_scales = _split_tensor(source_weight_scale, len(target_weight_keys))
            input_scales = (
                [None] * len(target_weight_keys)
                if source_input_scale is None
                else _split_tensor(source_input_scale, len(target_weight_keys))
            )
            biases = (
                [None] * len(target_weight_keys)
                if source_bias is None
                else _split_tensor(source_bias, len(target_weight_keys))
            )

            for target_weight_key, weight, weight_scale, input_scale, bias in zip(
                target_weight_keys,
                weights,
                weight_scales,
                input_scales,
                biases,
            ):
                expected_shape = expected_shapes.get(target_weight_key)
                if expected_shape is None or tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"FP8 tensor {source_weight_key} mapped to {target_weight_key} with shape "
                        f"{tuple(weight.shape)}, expected {expected_shape}."
                    )
                module_name = target_weight_key.removesuffix(".weight")
                parent, child_name = _get_parent_module(model, module_name)
                replacement = fp8_linear_class(
                    weight.to(device=device),
                    None if bias is None else bias.to(device=device),
                    compute_dtype=compute_dtype,
                    storage_dtype=torch.float8_e4m3fn,
                    weight_scale=weight_scale.to(device=device),
                    input_scale=None if input_scale is None else input_scale.to(device=device),
                )
                setattr(parent, child_name, replacement)
                assigned.add(target_weight_key)
                if bias is not None:
                    assigned.add(f"{module_name}.bias")
                fp8_linears += 1

            handled_source_keys.update({source_weight_key, weight_scale_key})
            if source_input_scale is not None:
                handled_source_keys.add(input_scale_key)
            if source_bias is not None:
                handled_source_keys.add(source_bias_key)

        for source_key in sorted(source_keys - handled_source_keys):
            if source_key.endswith((".input_scale", ".weight_scale")):
                continue
            target_keys = flux2_checkpoint_target_keys(source_key)
            tensor = _swap_final_adaln_scale_shift(source_key, checkpoint.get_tensor(source_key), torch)
            tensors = _split_tensor(tensor, len(target_keys))
            for target_key, target_tensor in zip(target_keys, tensors):
                expected_shape = expected_shapes.get(target_key)
                if expected_shape is None or tuple(target_tensor.shape) != expected_shape:
                    raise ValueError(
                        f"Tensor {source_key} mapped to {target_key} with shape {tuple(target_tensor.shape)}, "
                        f"expected {expected_shape}."
                    )
                set_module_tensor_to_device(
                    model,
                    target_key,
                    device,
                    value=target_tensor,
                    dtype=compute_dtype if torch.is_floating_point(target_tensor) else None,
                )
                assigned.add(target_key)
                regular_tensors += 1

    missing = sorted(set(expected_shapes) - assigned)
    if missing:
        preview = ", ".join(missing[:8])
        raise ValueError(
            f"FLUX.2 FP8 checkpoint did not initialize {len(missing)} transformer tensors: {preview}"
        )

    dtype_preserving_attention_norms = preserve_named_module_input_dtype(
        model,
        target_patterns=(
            r"^(?:transformer_blocks|single_transformer_blocks)\.\d+\.attn\.norm(?:_added)?_[qk]$",
        ),
    )
    if hasattr(model, "eval"):
        model.eval()
    return model, Flux2FP8LoadReport(
        fp8_linears=fp8_linears,
        regular_tensors=regular_tensors,
        dtype_preserving_attention_norms=dtype_preserving_attention_norms,
    )

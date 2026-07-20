from __future__ import annotations

import gc
from functools import wraps
import os
from pathlib import Path
import threading
from typing import Any

from pipeline.quanto_runtime import (
    is_persisted_quanto_checkpoint,
    load_persisted_quanto_model,
    quanto_weight_type,
)
from pipeline.qwen_fp8_checkpoint import (
    is_persisted_native_qwen_fp8_checkpoint,
    load_persisted_native_qwen_fp8_model,
)


_DEFAULT_QUANTIZATION = "int8"
_QWEN3_NORM_PATTERNS = (
    r"^model\.layers\.\d+\.self_attn\.[qk]_norm$",
    r"^model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm)$",
    r"^model\.norm$",
)


def qwen_rocm_sync_interval() -> int:
    from pipeline.qwen_cudagraph import qwen_cudagraph_enabled

    if qwen_cudagraph_enabled():
        return 0
    try:
        return max(0, int(os.environ.get("NAPKIN_ART_QWEN_SYNC_INTERVAL", "1")))
    except ValueError:
        return 1


def flux2_qwen_quantization() -> str:
    raw = os.environ.get("NAPKIN_ART_FLUX2_QWEN_QUANT", _DEFAULT_QUANTIZATION).strip().lower()
    if raw in {"", "0", "false", "off", "none", "no", "bf16", "bfloat16"}:
        return ""
    if raw in {"int8", "int4"}:
        return raw
    raise RuntimeError(
        "Unsupported NAPKIN_ART_FLUX2_QWEN_QUANT value. Use 'int8', 'int4', or 'bf16'. "
        f"Received: {raw!r}."
    )


def _component_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if resolved.name == "text_encoder":
        resolved = resolved.parent
    return resolved


def _has_transformers_weights(path: Path) -> bool:
    return (path / "model.safetensors").is_file() or (
        (path / "model.safetensors.index.json").is_file()
        and any(path.glob("model-*-of-*.safetensors"))
    )


def _text_encoder_path(component_path: Path) -> Path:
    """Prefer persisted native FP8, then the ROCm-native BF16 encoder."""

    fp8_path = component_path / "qwen_fp8_native" / "text_encoder"
    if is_persisted_native_qwen_fp8_checkpoint(fp8_path):
        return fp8_path
    bf16_path = component_path / "qwen_bf16" / "text_encoder"
    if (bf16_path / "config.json").is_file() and _has_transformers_weights(bf16_path):
        return bf16_path
    return component_path / "text_encoder"


def _limit_inference_logits_to_last_token(model: object) -> bool:
    """Avoid the full-vocabulary/all-token LM head during inference.

    FLUX requests intermediate hidden states from a causal-LM wrapper and does
    not consume logits, so that path bypasses the LM head. Qwen3's default
    `logits_to_keep=0` otherwise projects every padded token to its 151k
    vocabulary; ordinary inference is limited to final-token logits, which are
    sufficient for autoregressive generation.
    """

    if getattr(model, "_napkin_limits_inference_logits", False):
        return False
    original_forward = getattr(model, "forward", None)
    if not callable(original_forward):
        return False

    @wraps(original_forward)
    def forward_with_last_token_logits(*args: object, **kwargs: object) -> object:
        if (
            kwargs.get("output_hidden_states") is True
            and kwargs.get("use_cache") is False
            and kwargs.get("labels") is None
            and hasattr(model, "model")
        ):
            from transformers.modeling_outputs import CausalLMOutputWithPast

            base_kwargs = dict(kwargs)
            base_kwargs.pop("logits_to_keep", None)
            base_kwargs.pop("labels", None)
            outputs = model.model(*args, **base_kwargs)
            return CausalLMOutputWithPast(
                loss=None,
                logits=None,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        kwargs.setdefault("logits_to_keep", 1)
        return original_forward(*args, **kwargs)

    model._napkin_original_forward = original_forward
    model.forward = forward_with_last_token_logits
    model._napkin_limits_inference_logits = True
    return True


def _synchronize_decoder_layers_on_rocm(model: object, torch: object) -> int:
    """Keep the Windows ROCm command queue bounded once per decoder pass.

    Autoregressive generation runs one decoder pass per output token. A hook
    on every layer serialized all 36 layers through the CPU and compounded the
    FP8 projection overhead. Synchronizing only after the final layer still
    prevents an unbounded WDDM command queue without interrupting execution
    within the transformer stack.
    """

    sync_interval = qwen_rocm_sync_interval()
    if (
        not getattr(torch.version, "hip", None)
        or sync_interval == 0
        or getattr(model, "_napkin_rocm_layer_sync", False)
    ):
        return 0
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return 0

    decoder_passes = 0

    def synchronize_layer(_module: object, _args: object, _output: object) -> None:
        nonlocal decoder_passes
        decoder_passes += 1
        if decoder_passes % sync_interval == 0:
            torch.cuda.synchronize()

    if not len(layers):
        return 0
    handles = [layers[-1].register_forward_hook(synchronize_layer)]
    model._napkin_rocm_layer_sync = True
    model._napkin_rocm_layer_sync_handles = handles
    model._napkin_rocm_sync_interval = sync_interval
    return len(handles)


class SharedFlux2QwenRuntime:
    """One resident native-FP8 or Quanto-INT8 Qwen3 shared by text and FLUX."""

    def __init__(self, component_path: Path | str) -> None:
        self.component_path = _component_path(component_path)
        self.text_encoder_path = _text_encoder_path(self.component_path)
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.device = "cpu"
        self.native_fp8 = is_persisted_native_qwen_fp8_checkpoint(self.text_encoder_path)
        self.quanto_prequantized = is_persisted_quanto_checkpoint(self.text_encoder_path)
        self.prequantized = self.native_fp8 or self.quanto_prequantized
        if self.native_fp8:
            self.quantization = "fp8"
        elif self.quanto_prequantized:
            self.quantization = quanto_weight_type(self.text_encoder_path)
        elif self.text_encoder_path != self.component_path / "text_encoder":
            self.quantization = ""
        else:
            self.quantization = flux2_qwen_quantization()
        self.dtype_preserving_norms = 0
        self.attention_implementation = ""
        self.limits_inference_logits = False
        self.synchronized_decoder_layers = 0
        self.rocm_sync_interval = qwen_rocm_sync_interval()
        self.native_fp8_linears = 0
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def _validate(self) -> None:
        required = (
            self.text_encoder_path / "config.json",
            self.component_path / "tokenizer" / "tokenizer.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            backend_hint = (
                "flux2-klein-4b-int8"
                if self.quanto_prequantized
                or (self.component_path / "text_encoder" / "quanto_qmap.json").is_file()
                else "flux2-klein-base-shared-qwen"
            )
            raise FileNotFoundError(
                "Shared FLUX.2 Qwen component folder is incomplete; missing "
                + ", ".join(missing)
                + ". Run `python scripts/download_models.py --skip-llm "
                f"--image-backend {backend_hint}`."
            )

    def load(self) -> None:
        with self._lock:
            if self.is_loaded:
                return
            self._validate()
            try:
                import torch
                from transformers import AutoTokenizer, Qwen3ForCausalLM
            except ImportError as exc:
                raise RuntimeError(
                    "The shared FLUX.2 Qwen runtime requires PyTorch and Transformers. "
                    "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                    f"Import error: {exc}"
                ) from exc

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            # The dtype-preserving Q/K norm patch below repairs Qwen3's mixed
            # Q/K/V contract on ROCm, so the memory-efficient SDPA path is safe
            # here. Eager attention materializes the full prompt attention
            # matrix; multi-scene prompts can then spill several GiB into WDDM
            # shared memory and make a single text pass take many minutes.
            self.attention_implementation = "sdpa"
            text_encoder_path = self.text_encoder_path
            kwargs: dict[str, object] = {
                "dtype": dtype,
                "low_cpu_mem_usage": True,
                "local_files_only": True,
                "attn_implementation": self.attention_implementation,
            }
            if self.device == "cuda" and not self.prequantized and not self.quantization:
                # Stream the BF16 shards directly to the GPU. Materializing the
                # 15 GB model on CPU first is both much slower on Windows and
                # briefly duplicates the resident model during the final move.
                kwargs["device_map"] = "cuda"
            if self.native_fp8:
                model, native_fp8_report = load_persisted_native_qwen_fp8_model(
                    Qwen3ForCausalLM,
                    text_encoder_path,
                    device=self.device,
                    compute_dtype=dtype,
                    torch=torch,
                )
                self.native_fp8_linears = native_fp8_report.fp8_linears
            elif self.quanto_prequantized:
                model = load_persisted_quanto_model(
                    Qwen3ForCausalLM,
                    text_encoder_path,
                    device=self.device,
                )
            elif self.quantization:
                try:
                    from transformers import QuantoConfig
                except ImportError as exc:
                    raise RuntimeError(
                        f"Shared FLUX.2 Qwen {self.quantization} loading requires Transformers' Quanto integration."
                    ) from exc
                kwargs["quantization_config"] = QuantoConfig(weights=self.quantization)
                if self.device == "cuda":
                    kwargs["device_map"] = self.device
                model = Qwen3ForCausalLM.from_pretrained(str(text_encoder_path), **kwargs)
            else:
                model = Qwen3ForCausalLM.from_pretrained(str(text_encoder_path), **kwargs)
            if not self.prequantized:
                if self.device == "cuda" and not self.quantization and "device_map" not in kwargs:
                    model = model.to(self.device)
                elif self.device == "cpu":
                    model = model.to(self.device)
            from pipeline.dtype_runtime import preserve_named_module_input_dtype

            self.dtype_preserving_norms = preserve_named_module_input_dtype(
                model,
                target_patterns=_QWEN3_NORM_PATTERNS,
            )
            if hasattr(model, "config"):
                model.config._attn_implementation = self.attention_implementation
            self.limits_inference_logits = _limit_inference_logits_to_last_token(model)
            self.synchronized_decoder_layers = _synchronize_decoder_layers_on_rocm(model, torch)
            if hasattr(model, "eval"):
                model.eval()
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.component_path / "tokenizer"),
                local_files_only=True,
            )
            self.model = model
            self.tokenizer = tokenizer

    def trim_cuda_cache(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload(self) -> None:
        from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

        if shared_pipeline_cache_is_protected():
            return
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.trim_cuda_cache()


_RUNTIME: SharedFlux2QwenRuntime | None = None
_RUNTIME_SIGNATURE: tuple[str, str] | None = None
_RUNTIME_LOCK = threading.RLock()


def _runtime_signature(component_path: Path | str) -> tuple[str, str]:
    path = _component_path(component_path)
    try:
        normalized = str(path.resolve())
    except OSError:
        normalized = str(path)
    text_encoder_path = _text_encoder_path(path)
    quantization = (
        "fp8"
        if is_persisted_native_qwen_fp8_checkpoint(text_encoder_path)
        else quanto_weight_type(text_encoder_path)
        if is_persisted_quanto_checkpoint(text_encoder_path)
        else "bf16"
        if text_encoder_path != path / "text_encoder"
        else flux2_qwen_quantization()
    )
    return f"{normalized.casefold()}|{str(text_encoder_path).casefold()}", quantization


def shared_flux2_qwen_runtime(component_path: Path | str, *, load: bool = True) -> SharedFlux2QwenRuntime:
    global _RUNTIME, _RUNTIME_SIGNATURE
    signature = _runtime_signature(component_path)
    with _RUNTIME_LOCK:
        if _RUNTIME is None or _RUNTIME_SIGNATURE != signature:
            from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

            if _RUNTIME is not None and shared_pipeline_cache_is_protected():
                raise RuntimeError("The startup-loaded shared Qwen runtime cannot be replaced before app shutdown.")
            if _RUNTIME is not None:
                _RUNTIME.unload()
            _RUNTIME = SharedFlux2QwenRuntime(component_path)
            _RUNTIME_SIGNATURE = signature
        runtime = _RUNTIME
    if load:
        runtime.load()
    return runtime


def shared_flux2_qwen_is_loaded(component_path: Path | str | None = None) -> bool:
    with _RUNTIME_LOCK:
        if _RUNTIME is None or not _RUNTIME.is_loaded:
            return False
        if component_path is not None and _RUNTIME_SIGNATURE != _runtime_signature(component_path):
            return False
        return True


def reset_shared_flux2_qwen_runtime(*, force: bool = False) -> bool:
    global _RUNTIME, _RUNTIME_SIGNATURE
    if force:
        from pipeline.model_lifecycle import model_shutdown_is_in_progress

        if not model_shutdown_is_in_progress():
            raise RuntimeError("Forced shared-Qwen release is reserved for application shutdown.")
    if not force:
        from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

        if shared_pipeline_cache_is_protected():
            return False
    with _RUNTIME_LOCK:
        runtime = _RUNTIME
        _RUNTIME = None
        _RUNTIME_SIGNATURE = None
    if runtime is not None:
        runtime.unload()
    return True

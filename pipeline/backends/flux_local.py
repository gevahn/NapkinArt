from __future__ import annotations

import gc
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Callable, TypeVar

from PIL import Image

from models.config import (
    SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    ImageBackendConfig,
    global_config_path,
    napkin_art_home,
)
from pipeline.image_backend import (
    ImageBackend,
    ImageRequest,
    ProgressCallback,
    capped_flux_steps,
    emit_image_progress,
    image_quality_stats,
    validate_generated_image,
)
from pipeline.lora_weights import lora_payload_for_diffusers


QUANTO_QINT8_CONFIG = {
    "quant_method": "quanto",
    "weights_dtype": "int8",
    "modules_to_not_convert": None,
}
FLUX2_KLEIN_FP8_TYPES = {"flux2_klein_fp8_local", "flux2_klein_kv_fp8_local"}
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FLUX2_QWEN_QUANT_DEFAULT = "int8"
T = TypeVar("T")
FLUX2_PROMPT_TOKEN_LIMIT = 512


def qwen_flux_prompt_token_count(tokenizer: object, prompt: str) -> int:
    """Count the chat-templated tokens exactly as Flux2KleinPipeline does."""
    messages = [{"role": "user", "content": str(prompt or "")}]
    text = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(  # type: ignore[operator]
        text,
        padding=False,
        truncation=False,
    )
    input_ids = encoded["input_ids"]
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return len(input_ids)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _safetensors_header(path: Path) -> tuple[dict[str, str], list[str], dict[str, str]]:
    with path.open("rb") as handle:
        encoded_size = handle.read(8)
        if len(encoded_size) != 8:
            raise ValueError(f"Invalid safetensors header in {path}.")
        header_size = struct.unpack("<Q", encoded_size)[0]
        file_size = path.stat().st_size
        if header_size <= 0 or header_size > file_size - 8 or header_size > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size in {path}: {header_size} bytes.")
        header = json.loads(handle.read(header_size))
    metadata = header.get("__metadata__", {}) or {}
    keys = [key for key in header if key != "__metadata__"]
    dtypes = {key: str(value.get("dtype", "")) for key, value in header.items() if key != "__metadata__"}
    return metadata, keys, dtypes


def _is_scaled_fp8_checkpoint(path: Path) -> bool:
    """Detect BFL's prequantized FP8 format from tensor metadata, not its filename."""

    try:
        _, keys, dtypes = _safetensors_header(path)
    except (OSError, ValueError, json.JSONDecodeError, struct.error):
        # Keep lightweight synthetic loader tests and legacy user-renamed files
        # predictable when no readable safetensors header is available.
        return "fp8" in path.stem.lower()
    return any(dtype.startswith("F8_") for dtype in dtypes.values()) and any(
        key.endswith(".weight_scale") for key in keys
    )


def _log_flux_event(event: dict) -> None:
    log_path = Path(__file__).resolve().parents[2] / "artifacts" / "logs" / "flux_backend.jsonl"
    payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid(), **event}
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.write("\n")
    except OSError:
        pass


def _enabled_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE_VALUES


def _disabled_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE_VALUES


class FluxLocalBackend(ImageBackend):
    def __init__(self, config: ImageBackendConfig) -> None:
        self.config = config
        self.pipe = None
        self.device = "cpu"
        self.placement = "cpu"
        self.model_family = "flux1"
        self.last_metadata: dict[str, object] = {}
        self.last_load_metadata: dict[str, object] = {}
        self._skip_text_encoder_load = False
        self._prompt_embed_cache_hit = False
        self._prompt_embed_cache_path: Path | None = None
        self._prompt_token_counts: dict[str, int] = {}
        self._active_lora_signature: tuple[tuple[str, str, str, float], ...] = ()
        self._active_lora_metadata: list[dict[str, object]] = []
        self._active_lokr_signature: tuple[tuple[str, str, str, float], ...] = ()
        self._active_lokr_metadata: list[dict[str, object]] = []
        self._true_fp8_linear_metadata: dict[str, object] = {}
        self._disable_true_fp8_for_lora_request = False
        self._loaded_lora_safe_bf16_transformer = False
        self._progress_callback: ProgressCallback | None = None

    def _stage_label(self, stage: str) -> str:
        labels = {
            "raw_transformer_init": "Initializing transformer",
            "raw_transformer_to_bf16": "Preparing transformer weights",
            "raw_transformer_load_checkpoint_cpu": "Reading checkpoint",
            "raw_transformer_convert_keys": "Mapping checkpoint tensors",
            "raw_transformer_apply_checkpoint": "Applying checkpoint",
            "raw_transformer_to_cuda_bf16": "Moving transformer to GPU",
            "raw_transformer_enable_layerwise_fp8": "Preparing FP8 layer casting",
            "transformer_enable_layerwise_fp8_cuda": "Preparing FP8 layer casting",
            "transformer_enable_true_fp8_scaled_mm": "Preparing experimental FP8 kernels",
            "vae_load": "Loading VAE",
            "shared_qwen_load": "Loading shared Qwen encoder",
            "transformer_load_single_file": "Loading FLUX transformer",
            "transformer_load_prequantized_fp8": "Streaming FP8 FLUX transformer",
            "text_encoder_load_cuda": "Loading Qwen encoder on GPU",
            "text_encoder_load_cpu": "Loading Qwen encoder",
            "text_encoder_to_cuda": "Moving Qwen encoder to GPU",
            "prompt_text_encoder_load_cuda": "Loading Qwen encoder on GPU",
            "prompt_text_encoder_load_cpu": "Loading Qwen encoder",
            "prompt_text_encoder_to_cuda": "Moving Qwen encoder to GPU",
            "prompt_encode": "Encoding prompt with Qwen",
            "quant_transformer_load": "Loading int8 transformer",
            "quant_transformer_to_cuda": "Moving int8 transformer to GPU",
            "quant_text_encoder_config_load": "Reading int8 Qwen config",
            "quant_text_encoder_init": "Initializing int8 Qwen shell",
            "quant_text_encoder_qmap_load": "Reading int8 Qwen map",
            "quant_text_encoder_weights_load": "Reading int8 Qwen weights",
            "quant_text_encoder_apply": "Applying int8 Qwen weights",
            "quant_text_encoder_to_cuda": "Moving int8 Qwen to GPU",
            "prompt_tokenizer_load": "Loading tokenizer",
            "tokenizer_load": "Loading tokenizer",
            "scheduler_load": "Loading scheduler",
            "pipeline_assemble": "Assembling pipeline",
            "disable_progress_bar": "Preparing UI progress",
        }
        return labels.get(stage, stage.replace("_", " ").capitalize())

    def _emit_progress(
        self,
        phase: str,
        label: str,
        *,
        current: int | None = None,
        total: int | None = None,
        detail: str = "",
    ) -> None:
        emit_image_progress(
            self._progress_callback,
            phase,
            label,
            current=current,
            total=total,
            detail=detail,
        )

    def _count_qwen_prompt_tokens(self, prompt: str) -> int | None:
        """Measure the untruncated FLUX.2 input while reusing its loaded tokenizer when possible."""
        cache_key = hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()
        if cache_key in self._prompt_token_counts:
            return self._prompt_token_counts[cache_key]

        tokenizer = getattr(self.pipe, "tokenizer", None) if self.pipe is not None else None
        try:
            if tokenizer is None:
                from transformers import Qwen2TokenizerFast

                model_path = Path(self.config.model_path or "").expanduser()
                if not (model_path / "tokenizer" / "tokenizer.json").is_file():
                    model_path = self._resolve_flux2_klein_component_path(model_path)
                tokenizer = Qwen2TokenizerFast.from_pretrained(
                    str(model_path / "tokenizer"),
                    local_files_only=True,
                )
            count = qwen_flux_prompt_token_count(tokenizer, prompt)
        except Exception as exc:
            _log_flux_event({"event": "prompt_token_count_failed", "error": str(exc)})
            return None

        if len(self._prompt_token_counts) >= 64:
            self._prompt_token_counts.pop(next(iter(self._prompt_token_counts)))
        self._prompt_token_counts[cache_key] = count
        return count

    def _time_stage(self, stages: list[dict[str, object]], stage: str, func: Callable[[], T]) -> T:
        started_at = time.perf_counter()
        self._emit_progress("load", self._stage_label(stage), detail=stage)
        try:
            return func()
        finally:
            seconds = round(time.perf_counter() - started_at, 3)
            stages.append({"stage": stage, "seconds": seconds})
            _log_flux_event(
                {
                    "event": "load_stage",
                    "model_family": self.model_family,
                    "stage": stage,
                    "seconds": seconds,
                }
            )

    def _pipe_supports_kwarg(self, name: str) -> bool:
        if self.pipe is None:
            return False
        try:
            parameters = inspect.signature(self.pipe.__call__).parameters
        except (TypeError, ValueError):
            return False
        return name in parameters or any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())

    def _load_reference_images(self, request: ImageRequest) -> list[Image.Image]:
        if not request.reference_image_paths:
            return []
        if not self._pipe_supports_kwarg("image"):
            raise RuntimeError(
                f"{self.model_family} does not support FLUX reference-image combination. "
                "Select a FLUX.2 Klein backend to anchor recurring character portraits."
            )
        images: list[Image.Image] = []
        for path in request.reference_image_paths:
            reference_path = Path(path)
            if not reference_path.is_file():
                continue
            with Image.open(reference_path) as source:
                images.append(source.convert("RGB").copy())
        return images

    def _add_step_progress_callback(self, pipe_kwargs: dict[str, object], steps: int) -> None:
        if not self._pipe_supports_kwarg("callback_on_step_end"):
            return

        def on_step_end(pipe: object, step_index: int, timestep: object, callback_kwargs: dict[str, object]) -> dict[str, object]:
            current = int(step_index) + 1
            self._emit_progress(
                "denoise_submit",
                "Submitting denoise steps",
                current=current,
                total=steps,
                detail=f"queued step {current} of {steps}; GPU completion is asynchronous",
            )
            if current >= steps:
                self._emit_progress(
                    "denoise",
                    "GPU processing queued denoise",
                    detail=f"all {steps} steps submitted; waiting for GPU completion",
                )
            return callback_kwargs

        pipe_kwargs["callback_on_step_end"] = on_step_end

    def _finish_load_metadata(
        self,
        started_at: float,
        stages: list[dict[str, object]],
        extra: dict[str, object] | None = None,
    ) -> None:
        metadata = {
            "model_family": self.model_family,
            "device": self.device,
            "placement": self.placement,
            "load_elapsed_seconds": round(time.perf_counter() - started_at, 3),
            "load_stage_seconds": stages,
        }
        if extra:
            metadata.update(extra)
        self.last_load_metadata = metadata
        _log_flux_event({"event": "load", **metadata})

    def _enable_fast_loading_defaults(self) -> None:
        if _disabled_env("NAPKIN_ART_DISABLE_PARALLEL_LOADING"):
            os.environ["HF_ENABLE_PARALLEL_LOADING"] = "false"
        else:
            enable_parallel = _enabled_env("NAPKIN_ART_ENABLE_PARALLEL_LOADING")
            if os.name == "nt" and not enable_parallel:
                os.environ["HF_ENABLE_PARALLEL_LOADING"] = "false"
                os.environ.pop("HF_PARALLEL_LOADING_WORKERS", None)
            else:
                os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "true")
                os.environ.setdefault("HF_PARALLEL_LOADING_WORKERS", "4")
        parallel_enabled = os.environ.get("HF_ENABLE_PARALLEL_LOADING", "").strip().lower() == "true"
        for module_name in (
            "diffusers.utils.constants",
            "diffusers.models.modeling_utils",
        ):
            try:
                module = __import__(module_name, fromlist=["HF_ENABLE_PARALLEL_LOADING"])
                setattr(module, "HF_ENABLE_PARALLEL_LOADING", parallel_enabled)
            except Exception:
                pass

    def _prefer_direct_cuda_load(self) -> bool:
        return not _disabled_env("NAPKIN_ART_DISABLE_DIRECT_CUDA_LOAD")

    def _prefer_direct_cuda_text_encoder_load(self) -> bool:
        if _disabled_env("NAPKIN_ART_DISABLE_DIRECT_CUDA_TEXT_ENCODER"):
            return False
        if os.name == "nt" and not _enabled_env("NAPKIN_ART_ENABLE_DIRECT_CUDA_TEXT_ENCODER"):
            return False
        return True

    def _flux2_qwen_quantization(self) -> str:
        raw = os.environ.get("NAPKIN_ART_FLUX2_QWEN_QUANT", _FLUX2_QWEN_QUANT_DEFAULT).strip().lower()
        if raw in {"", "0", "false", "off", "none", "no", "bf16", "bfloat16"}:
            return ""
        if raw in {"int8", "int4"}:
            return raw
        raise RuntimeError(
            "Unsupported NAPKIN_ART_FLUX2_QWEN_QUANT value. Use 'int8', 'int4', or 'bf16'. "
            f"Received: {raw!r}."
        )

    def _flux2_qwen_quantization_metadata(self) -> dict[str, object]:
        quantization = self._flux2_qwen_quantization()
        return {
            "text_encoder_quantization": quantization or "bf16",
            "text_encoder_quantized": bool(quantization),
        }

    def _resident_lora_safe_prompt_encoder_enabled(self) -> bool:
        return bool(self._flux2_qwen_quantization()) and not _enabled_env("NAPKIN_ART_PREENCODE_LORA_SAFE_PROMPTS")

    def _prompt_embed_cache_enabled(self) -> bool:
        return not _disabled_env("NAPKIN_ART_DISABLE_PROMPT_EMBED_CACHE")

    def _supports_flux2_prompt_embed_cache(self) -> bool:
        return self.config.type in {
            "flux2_klein_base_local",
            "flux2_klein_layerwise_fp8_local",
            "flux2_klein_fp8_local",
            "flux2_klein_kv_fp8_local",
        }

    def _drop_prompt_encoder_after_cache(self) -> bool:
        return _enabled_env("NAPKIN_ART_DROP_QWEN_AFTER_PROMPT") or _enabled_env(
            "NAPKIN_ART_DROP_PROMPT_ENCODER_AFTER_CACHE"
        )

    def _true_fp8_linear_status(self, *, force: bool = False) -> tuple[bool, str]:
        if _disabled_env("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR"):
            return False, "disabled by NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR"
        if self._disable_true_fp8_for_lora_request:
            return False, "disabled by NAPKIN_ART_FORCE_BF16_LORA"
        if force or _enabled_env("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR"):
            return True, ""
        if self.config.type in {
            "flux2_klein_layerwise_fp8_local",
            "flux2_klein_fp8_local",
            "flux2_klein_kv_fp8_local",
        }:
            return True, ""
        return False, "experimental; set NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR=1 to enable"

    def _allow_unsafe_diffusers_layerwise_fp8(self) -> bool:
        return _enabled_env("NAPKIN_ART_ENABLE_UNSAFE_DIFFUSERS_LAYERWISE_FP8")

    def _lora_safe_bf16_transformer_requested(self, loras_active: list[dict[str, object]] | None) -> bool:
        if not loras_active or self.config.type != "flux2_klein_layerwise_fp8_local":
            return False
        return _enabled_env("NAPKIN_ART_FORCE_BF16_LORA")

    def _raw_flux2_fp8_enabled(self) -> bool:
        return _enabled_env("NAPKIN_ART_ENABLE_RAW_FLUX2_FP8")

    def _enable_true_fp8_scaled_mm_linear(
        self,
        transformer: object,
        torch: object,
        dtype: object,
        stages: list[dict[str, object]],
        *,
        force: bool = False,
    ) -> dict[str, object]:
        enabled, disabled_reason = self._true_fp8_linear_status(force=force)
        if not enabled:
            metadata = {"enabled": False, "reason": disabled_reason}
            self._true_fp8_linear_metadata = metadata
            return metadata
        try:
            from pipeline.fp8_linear import replace_transformer_block_linears_with_fp8_scaled_mm
        except ImportError as exc:
            metadata = {"enabled": False, "reason": f"FP8 linear module unavailable: {exc}"}
            self._true_fp8_linear_metadata = metadata
            return metadata

        report = self._time_stage(
            stages,
            "transformer_enable_true_fp8_scaled_mm",
            lambda: replace_transformer_block_linears_with_fp8_scaled_mm(
                transformer,
                torch=torch,
                device=self.device,
                compute_dtype=dtype,
                storage_dtype=torch.float8_e4m3fn,
            ),
        )
        metadata = {
            "enabled": report.replaced > 0 and not report.reason,
            "replaced_linears": report.replaced,
            "skipped_linears": report.skipped,
            "reason": report.reason,
        }
        self._true_fp8_linear_metadata = metadata
        _log_flux_event({"event": "true_fp8_scaled_mm_linear", "model_family": self.model_family, **metadata})
        return metadata

    def _enable_flux2_fp8_storage(
        self,
        transformer: object,
        torch: object,
        dtype: object,
        stages: list[dict[str, object]],
        stage_name: str,
    ) -> dict[str, object]:
        true_fp8 = self._enable_true_fp8_scaled_mm_linear(transformer, torch, dtype, stages)
        if true_fp8.get("enabled"):
            return true_fp8

        if self._disable_true_fp8_for_lora_request:
            metadata = {
                **true_fp8,
                "unsafe_diffusers_layerwise_fp8": False,
                "bf16_transformer_for_lora": True,
                "fallback_reason": (
                    "NAPKIN_ART_FORCE_BF16_LORA is enabled, so LoRA adapters are loaded against the BF16 transformer "
                    "instead of Napkin Art's FP8 scaled_mm transformer."
                ),
            }
            self._true_fp8_linear_metadata = metadata
            _log_flux_event({"event": "lora_safe_bf16_transformer", "model_family": self.model_family, **metadata})
            return metadata

        if self._allow_unsafe_diffusers_layerwise_fp8():
            self._time_stage(
                stages,
                stage_name,
                lambda: transformer.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=dtype,
                ),
            )
            metadata = {
                **true_fp8,
                "unsafe_diffusers_layerwise_fp8": True,
            }
            self._true_fp8_linear_metadata = metadata
            _log_flux_event(
                {
                    "event": "unsafe_diffusers_layerwise_fp8_enabled",
                    "model_family": self.model_family,
                    **metadata,
                }
            )
            return metadata

        metadata = {
            **true_fp8,
            "unsafe_diffusers_layerwise_fp8": False,
            "fallback_reason": (
                "Diffusers layerwise FP8 casting is disabled because it can route FP8 weights through "
                "torch.addmm on ROCm. Set NAPKIN_ART_ENABLE_UNSAFE_DIFFUSERS_LAYERWISE_FP8=1 to force it."
            ),
        }
        self._true_fp8_linear_metadata = metadata
        _log_flux_event({"event": "diffusers_layerwise_fp8_skipped", "model_family": self.model_family, **metadata})
        return metadata

    def _layerwise_flux2_placement(self) -> str:
        if self._true_fp8_linear_metadata.get("enabled"):
            return "cuda_true_fp8_scaled_mm_flux2_klein"
        if self._true_fp8_linear_metadata.get("bf16_transformer_for_lora"):
            return "cuda_bf16_lora_safe_flux2_klein"
        if self._true_fp8_linear_metadata.get("unsafe_diffusers_layerwise_fp8"):
            return "cuda_layerwise_fp8_flux2_klein"
        return "cuda_bf16_flux2_klein"

    def _skip_prompt_encoder_on_cache_hit(self) -> bool:
        return _enabled_env("NAPKIN_ART_SKIP_QWEN_ON_CACHE_HIT") or self._drop_prompt_encoder_after_cache()

    def _prompt_embed_cache_key(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> str:
        model_path = Path(self.config.model_path or "").expanduser()
        try:
            model_path_text = str(model_path.resolve())
        except OSError:
            model_path_text = str(model_path)
        transformer_path = str(self.config.transformer_path or "")
        payload = {
            "backend": self.config.type,
            "model_path": model_path_text,
            "transformer_path": transformer_path,
            "prompt": prompt,
            "max_sequence_length": max_sequence_length,
            "text_encoder_out_layers": list(text_encoder_out_layers),
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _prompt_embed_cache_file(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> Path:
        cache_key = self._prompt_embed_cache_key(prompt, max_sequence_length, text_encoder_out_layers)
        return napkin_art_home() / "cache" / "prompt_embeds" / "flux2_klein" / f"{cache_key}.safetensors"

    def _load_prompt_embed_cache(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> object | None:
        if not self._prompt_embed_cache_enabled():
            return None
        cache_path = self._prompt_embed_cache_file(prompt, max_sequence_length, text_encoder_out_layers)
        if not cache_path.is_file():
            return None
        try:
            from safetensors.torch import load_file

            tensors = load_file(str(cache_path), device="cpu")
            prompt_embeds = tensors.get("prompt_embeds")
            if prompt_embeds is None:
                return None
            self._prompt_embed_cache_path = cache_path
            _log_flux_event({"event": "prompt_embed_cache_hit", "path": str(cache_path)})
            return prompt_embeds
        except Exception as exc:
            _log_flux_event({"event": "prompt_embed_cache_read_failed", "path": str(cache_path), "error": str(exc)})
            return None

    def _save_prompt_embed_cache(
        self,
        prompt: str,
        prompt_embeds: object,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> None:
        if not self._prompt_embed_cache_enabled():
            return
        cache_path = self._prompt_embed_cache_file(prompt, max_sequence_length, text_encoder_out_layers)
        try:
            from safetensors.torch import save_file

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp.safetensors")
            tensor = prompt_embeds.detach().to("cpu").contiguous()
            save_file(
                {"prompt_embeds": tensor},
                str(tmp_path),
                metadata={
                    "backend": self.config.type,
                    "max_sequence_length": str(max_sequence_length),
                    "text_encoder_out_layers": ",".join(str(layer) for layer in text_encoder_out_layers),
                },
            )
            tmp_path.replace(cache_path)
            self._prompt_embed_cache_path = cache_path
            _log_flux_event({"event": "prompt_embed_cache_saved", "path": str(cache_path)})
        except Exception as exc:
            _log_flux_event({"event": "prompt_embed_cache_save_failed", "path": str(cache_path), "error": str(exc)})

    def _encode_and_cache_prompt_embeds(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
    ) -> object | None:
        if self.pipe is None or getattr(self.pipe, "text_encoder", None) is None:
            return None
        try:
            import torch

            with torch.inference_mode():
                prompt_embeds, _ = self.pipe.encode_prompt(
                    prompt=prompt,
                    device=self.device,
                    max_sequence_length=max_sequence_length,
                    text_encoder_out_layers=text_encoder_out_layers,
                )
            prompt_embeds = prompt_embeds.detach()
            self._save_prompt_embed_cache(prompt, prompt_embeds, max_sequence_length, text_encoder_out_layers)
            return prompt_embeds
        except Exception as exc:
            _log_flux_event({"event": "prompt_embed_cache_encode_failed", "error": str(exc)})
            return None

    def _encode_layerwise_prompt_embeds_standalone(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
        torch: object,
    ) -> object | None:
        try:
            from diffusers import Flux2KleinPipeline
            from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 [klein] prompt pre-encoding requires Diffusers and Qwen support. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        model_path = Path(self.config.model_path or "").expanduser()
        if self._is_flux2_klein_fp8() or self._is_flux2_klein_base():
            model_path = self._resolve_flux2_klein_component_path(model_path)
        if self.config.type == "flux2_klein_layerwise_fp8_local":
            self.model_family = "flux2_klein_layerwise_fp8"
        stages: list[dict[str, object]] = []
        started_at = time.perf_counter()
        text_encoder = None
        tokenizer = None
        try:
            self._emit_progress("prompt", "Encoding prompt with Qwen", detail="before loading image model")
            _log_flux_event(
                {
                    "event": "prompt_embeds_preencode_start",
                    "model_family": self.model_family,
                    "prompt_length": len(prompt),
                }
            )
            text_encoder = self._load_qwen3_text_encoder(
                Qwen3ForCausalLM,
                model_path / "text_encoder",
                stages,
                "prompt_text_encoder",
                torch,
                torch.bfloat16,
            )
            tokenizer = self._time_stage(
                stages,
                "prompt_tokenizer_load",
                lambda: Qwen2TokenizerFast.from_pretrained(str(model_path / "tokenizer"), local_files_only=True),
            )
            prompt_token_cache_key = hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()
            self._prompt_token_counts[prompt_token_cache_key] = qwen_flux_prompt_token_count(tokenizer, prompt)
            def encode_prompt() -> object:
                with torch.inference_mode():
                    prompt_embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                        text_encoder=text_encoder,
                        tokenizer=tokenizer,
                        prompt=prompt,
                        device=self.device,
                        max_sequence_length=max_sequence_length,
                        hidden_states_layers=text_encoder_out_layers,
                    )
                return prompt_embeds.detach()

            prompt_embeds = self._time_stage(stages, "prompt_encode", encode_prompt)
            self._save_prompt_embed_cache(prompt, prompt_embeds, max_sequence_length, text_encoder_out_layers)
            _log_flux_event(
                {
                    "event": "prompt_embeds_preencoded_before_image_load",
                    "model_family": self.model_family,
                    "seconds": round(time.perf_counter() - started_at, 3),
                    "load_stage_seconds": stages,
                }
            )
            return prompt_embeds
        except Exception as exc:
            _log_flux_event({"event": "prompt_embeds_preencode_failed", "error": str(exc)})
            raise
        finally:
            if tokenizer is not None:
                del tokenizer
            if text_encoder is not None:
                del text_encoder
            self._clear_cuda_cache(torch)

    def _encode_base_prompt_embeds_standalone(
        self,
        prompt: str,
        max_sequence_length: int,
        text_encoder_out_layers: tuple[int, ...],
        torch: object,
    ) -> tuple[object, object]:
        """Encode positive and empty-negative CFG prompts before loading 9B Base."""
        try:
            from diffusers import Flux2KleinPipeline
            from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 Klein Base prompt pre-encoding requires Diffusers and Qwen support. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        component_path = self._resolve_flux2_klein_component_path(
            Path(self.config.model_path or "").expanduser()
        )
        stages: list[dict[str, object]] = []
        started_at = time.perf_counter()
        text_encoder = None
        tokenizer = None
        try:
            self.model_family = "flux2_klein_base"
            self._emit_progress("prompt", "Encoding CFG prompts with Qwen", detail="before loading Base model")
            text_encoder = self._load_qwen3_text_encoder(
                Qwen3ForCausalLM,
                component_path / "text_encoder",
                stages,
                "prompt_text_encoder",
                torch,
                torch.bfloat16,
            )
            tokenizer = self._time_stage(
                stages,
                "prompt_tokenizer_load",
                lambda: Qwen2TokenizerFast.from_pretrained(
                    str(component_path / "tokenizer"),
                    local_files_only=True,
                ),
            )
            prompt_token_cache_key = hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()
            self._prompt_token_counts[prompt_token_cache_key] = qwen_flux_prompt_token_count(tokenizer, prompt)

            def encode_prompts() -> object:
                with torch.inference_mode():
                    return Flux2KleinPipeline._get_qwen3_prompt_embeds(
                        text_encoder=text_encoder,
                        tokenizer=tokenizer,
                        prompt=[prompt, ""],
                        device=self.device,
                        max_sequence_length=max_sequence_length,
                        hidden_states_layers=text_encoder_out_layers,
                    ).detach()

            combined = self._time_stage(stages, "prompt_encode", encode_prompts)
            positive_embeds = combined[0:1].contiguous()
            negative_embeds = combined[1:2].contiguous()
            self._save_prompt_embed_cache(prompt, positive_embeds, max_sequence_length, text_encoder_out_layers)
            self._save_prompt_embed_cache("", negative_embeds, max_sequence_length, text_encoder_out_layers)
            _log_flux_event(
                {
                    "event": "base_cfg_prompt_embeds_preencoded",
                    "model_family": self.model_family,
                    "seconds": round(time.perf_counter() - started_at, 3),
                    "load_stage_seconds": stages,
                }
            )
            return positive_embeds, negative_embeds
        finally:
            if tokenizer is not None:
                del tokenizer
            if text_encoder is not None:
                del text_encoder
            self._clear_cuda_cache(torch)

    def _clear_cuda_cache(self, torch: object) -> None:
        gc.collect()
        try:
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _drop_prompt_encoder(self, torch: object) -> bool:
        if self.pipe is None:
            return False
        dropped = False
        for attr in ("text_encoder", "tokenizer"):
            component = getattr(self.pipe, attr, None)
            if component is not None:
                setattr(self.pipe, attr, None)
                dropped = True
                del component
        if dropped:
            self._clear_cuda_cache(torch)
            _log_flux_event({"event": "prompt_encoder_dropped_after_cache", "model_family": self.model_family})
        return dropped

    def _load_layerwise_fp8_prompt_encoder(self, torch: object) -> bool:
        if self.pipe is None or getattr(self.pipe, "text_encoder", None) is not None:
            return False
        try:
            from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 [klein] prompt encoding requires Qwen tokenizer/model support. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        model_path = Path(self.config.model_path or "").expanduser()
        if self._is_flux2_klein_fp8() or self._is_flux2_klein_base():
            model_path = self._resolve_flux2_klein_component_path(model_path)
        stages: list[dict[str, object]] = []
        started_at = time.perf_counter()
        text_encoder = self._load_qwen3_text_encoder(
            Qwen3ForCausalLM,
            model_path / "text_encoder",
            stages,
            "prompt_text_encoder",
            torch,
            torch.bfloat16,
        )
        tokenizer = self._time_stage(
            stages,
            "prompt_tokenizer_load",
            lambda: Qwen2TokenizerFast.from_pretrained(str(model_path / "tokenizer"), local_files_only=True),
        )
        self.pipe.text_encoder = text_encoder
        self.pipe.tokenizer = tokenizer
        _log_flux_event(
            {
                "event": "prompt_encoder_loaded_for_cache_miss",
                "model_family": self.model_family,
                "seconds": round(time.perf_counter() - started_at, 3),
                "load_stage_seconds": stages,
            }
        )
        return True

    def _adapter_name(self, lora_id: str, index: int) -> str:
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", lora_id).strip("_") or "lora"
        return f"napkin_art_{index}_{base}"

    def _lora_signature(self, loras_active: list[dict[str, object]]) -> tuple[tuple[str, str, str, float], ...]:
        signature: list[tuple[str, str, str, float]] = []
        for item in loras_active:
            path = str(item.get("path", "")).strip()
            if not path:
                continue
            signature.append(
                (
                    str(item.get("id", "")).strip(),
                    path,
                    str(item.get("sha256", "")).strip(),
                    float(item.get("weight", 1.0)),
                )
            )
        return tuple(signature)

    def _clear_lora_adapters(self) -> None:
        if self.pipe is None or not self._active_lora_signature:
            self._active_lora_signature = ()
            self._active_lora_metadata = []
            return
        if hasattr(self.pipe, "unload_lora_weights"):
            self.pipe.unload_lora_weights()
        self._active_lora_signature = ()
        self._active_lora_metadata = []

    def _clear_lokr_adapters(self) -> None:
        if self.pipe is not None:
            from pipeline.lokr import clear_ai_toolkit_flux2_lokr

            clear_ai_toolkit_flux2_lokr(getattr(self.pipe, "transformer", None))
        self._active_lokr_signature = ()
        self._active_lokr_metadata = []

    def _ensure_diffusers_lora_adapters(self, loras_active: list[dict[str, object]]) -> list[dict[str, object]]:
        assert self.pipe is not None
        signature = self._lora_signature(loras_active)
        if not signature:
            self._clear_lora_adapters()
            return []
        if self._active_lora_signature == signature:
            return list(self._active_lora_metadata)
        if not hasattr(self.pipe, "load_lora_weights") or not hasattr(self.pipe, "set_adapters"):
            raise RuntimeError(f"Current image backend does not support LoRA adapters: {self.model_family}.")

        self._clear_lora_adapters()
        adapter_names: list[str] = []
        adapter_weights: list[float] = []
        metadata: list[dict[str, object]] = []
        for index, item in enumerate(loras_active):
            path = Path(str(item.get("path", "")).strip()).expanduser()
            if not path.is_file() and not path.is_dir():
                raise FileNotFoundError(f"LoRA source is missing: {path}")
            adapter_name = self._adapter_name(str(item.get("id", "")), index)
            import torch

            lora_payload, load_info = lora_payload_for_diffusers(path, torch.bfloat16)
            self.pipe.load_lora_weights(lora_payload, adapter_name=adapter_name)
            weight = float(item.get("weight", 1.0))
            adapter_names.append(adapter_name)
            adapter_weights.append(weight)
            metadata.append(
                {
                    "id": str(item.get("id", "")),
                    "display_name": str(item.get("display_name", item.get("id", ""))),
                    "path": str(path),
                    "sha256": str(item.get("sha256", "")),
                    "weight": weight,
                    "scope": str(item.get("scope", "")),
                    "target_family": str(item.get("target_family", "")),
                    "adapter_type": str(item.get("adapter_type", "")),
                    "load_info": load_info,
                }
            )
        self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self._active_lora_signature = signature
        self._active_lora_metadata = metadata
        _log_flux_event({"event": "lora_adapters_loaded", "loras_active": metadata})
        return list(metadata)

    def _ensure_lokr_adapters(self, loras_active: list[dict[str, object]]) -> list[dict[str, object]]:
        assert self.pipe is not None
        signature = self._lora_signature(loras_active)
        if not signature:
            if self._active_lokr_signature:
                self._clear_lokr_adapters()
            return []
        if self._active_lokr_signature == signature:
            return list(self._active_lokr_metadata)
        if not self.model_family.startswith("flux2_klein"):
            raise RuntimeError(f"LoKR adapters are currently supported only for FLUX.2 Klein, not {self.model_family}.")
        transformer = getattr(self.pipe, "transformer", None)
        if transformer is None:
            raise RuntimeError("Current FLUX.2 pipeline does not expose a transformer for LoKR patching.")
        from pipeline.lokr import apply_ai_toolkit_flux2_lokr

        metadata = apply_ai_toolkit_flux2_lokr(transformer, loras_active)
        self._active_lokr_signature = signature
        self._active_lokr_metadata = metadata
        _log_flux_event({"event": "lokr_adapters_loaded", "loras_active": metadata})
        return list(metadata)

    def _ensure_lora_adapters(self, loras_active: list[dict[str, object]]) -> list[dict[str, object]]:
        diffusers_loras = [item for item in loras_active if str(item.get("adapter_type", "")).lower() != "lokr"]
        lokr_loras = [item for item in loras_active if str(item.get("adapter_type", "")).lower() == "lokr"]
        return [
            *self._ensure_diffusers_lora_adapters(diffusers_loras),
            *self._ensure_lokr_adapters(lokr_loras),
        ]

    def _load_diffusers_model_direct_or_cpu(
        self,
        cls: object,
        path: Path | str,
        stages: list[dict[str, object]],
        stage_prefix: str,
        torch: object,
        direct_to_cuda: bool,
        **kwargs: object,
    ) -> object:
        if direct_to_cuda:
            try:
                return self._time_stage(
                    stages,
                    f"{stage_prefix}_load_cuda",
                    lambda: cls.from_pretrained(  # type: ignore[attr-defined]
                        str(path),
                        device_map=self.device,
                        **kwargs,
                    ),
                )
            except Exception as exc:
                _log_flux_event(
                    {
                        "event": "direct_cuda_load_failed",
                        "model_family": self.model_family,
                        "stage": stage_prefix,
                        "error": str(exc),
                    }
                )
                self._clear_cuda_cache(torch)
        model = self._time_stage(
            stages,
            f"{stage_prefix}_load_cpu",
            lambda: cls.from_pretrained(str(path), **kwargs),  # type: ignore[attr-defined]
        )
        return self._time_stage(stages, f"{stage_prefix}_to_cuda", lambda: model.to(self.device))

    def _load_transformers_model_direct_or_cpu(
        self,
        cls: object,
        path: Path | str,
        stages: list[dict[str, object]],
        stage_prefix: str,
        torch: object,
        direct_to_cuda: bool,
        allow_cpu_fallback: bool = True,
        **kwargs: object,
    ) -> object:
        if direct_to_cuda:
            try:
                return self._time_stage(
                    stages,
                    f"{stage_prefix}_load_cuda",
                    lambda: cls.from_pretrained(  # type: ignore[attr-defined]
                        str(path),
                        device_map=self.device,
                        **kwargs,
                    ),
                )
            except Exception as exc:
                _log_flux_event(
                    {
                        "event": "direct_cuda_load_failed",
                        "model_family": self.model_family,
                        "stage": stage_prefix,
                        "error": str(exc),
                    }
                )
                self._clear_cuda_cache(torch)
                if not allow_cpu_fallback:
                    raise RuntimeError(
                        f"Direct CUDA load failed for {stage_prefix}, and CPU staging fallback is disabled for "
                        "this backend because it has been observed to native-crash in torch/safetensors on this "
                        f"environment. Original error: {exc}"
                    ) from exc
        model = self._time_stage(
            stages,
            f"{stage_prefix}_load_cpu",
            lambda: cls.from_pretrained(str(path), **kwargs),  # type: ignore[attr-defined]
        )
        return self._time_stage(stages, f"{stage_prefix}_to_cuda", lambda: model.to(self.device))

    def _load_qwen3_text_encoder(
        self,
        cls: object,
        path: Path | str,
        stages: list[dict[str, object]],
        stage_prefix: str,
        torch: object,
        dtype: object,
        *,
        direct_to_cuda: bool | None = None,
        allow_cpu_fallback: bool = True,
    ) -> object:
        quantization = self._flux2_qwen_quantization()
        kwargs: dict[str, object] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "local_files_only": True,
        }
        if quantization:
            try:
                from transformers import QuantoConfig
            except ImportError as exc:
                raise RuntimeError(
                    f"FLUX.2 Qwen {quantization} loading requires Transformers' Quanto integration. "
                    "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry."
                ) from exc
            kwargs["quantization_config"] = QuantoConfig(weights=quantization)
            direct_to_cuda = True
            allow_cpu_fallback = False
        elif direct_to_cuda is None:
            direct_to_cuda = self._prefer_direct_cuda_text_encoder_load()

        return self._load_transformers_model_direct_or_cpu(
            cls,
            path,
            stages,
            stage_prefix,
            torch,
            bool(direct_to_cuda),
            allow_cpu_fallback=allow_cpu_fallback,
            **kwargs,
        )


    def _model_class_name(self, model_path: Path) -> str:
        index_path = model_path / "model_index.json"
        if not index_path.is_file():
            return ""
        try:
            return str(_read_json(index_path).get("_class_name", ""))
        except Exception:
            return ""

    def _is_flux2_klein(self, model_path: Path | None = None) -> bool:
        if self.config.type in {
            "flux2_klein_local",
            "flux2_klein_base_local",
            SHARED_FLUX2_QWEN_IMAGE_BACKEND,
            "flux2_klein_layerwise_fp8_local",
            "flux2_klein_fp8_local",
            "flux2_klein_kv_fp8_local",
            "flux2_klein_qint8_local",
            "flux2_klein_4b_int8_local",
            SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
        }:
            return True
        if model_path is None:
            model_path = Path(self.config.model_path or "").expanduser()
        return self._model_class_name(model_path) in {"Flux2KleinPipeline", "Flux2KleinKVOffloadPipeline"}

    def _is_flux2_klein_base(self) -> bool:
        return self.config.type in {"flux2_klein_base_local", SHARED_FLUX2_QWEN_IMAGE_BACKEND}

    def _is_flux2_klein_base_shared_qwen(self) -> bool:
        return self.config.type == SHARED_FLUX2_QWEN_IMAGE_BACKEND

    def _is_flux2_klein_qint8(self, model_path: Path | None = None) -> bool:
        if self.config.type == "flux2_klein_qint8_local":
            return True
        if model_path is None:
            model_path = Path(self.config.model_path or "").expanduser()
        return self._model_class_name(model_path) == "Flux2KleinKVOffloadPipeline"

    def _is_flux2_klein_4b_int8(self) -> bool:
        return self.config.type in {"flux2_klein_4b_int8_local", SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND}

    def _is_flux2_klein_4b_int8_shared_qwen(self) -> bool:
        return self.config.type == SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND

    def _is_flux2_klein_fp8(self) -> bool:
        return self.config.type in FLUX2_KLEIN_FP8_TYPES

    def _download_hint(self) -> str:
        image_backend = (
            "flux2-klein-qint8"
            if self.config.type == "flux2_klein_qint8_local"
            else "flux2-klein-4b-int8"
            if self.config.type in {"flux2_klein_4b_int8_local", SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND}
            else "flux2-klein-layerwise-fp8"
            if self.config.type == "flux2_klein_layerwise_fp8_local"
            else "flux2-klein-kv-fp8"
            if self.config.type == "flux2_klein_kv_fp8_local"
            else "flux2-klein-fp8"
            if self.config.type == "flux2_klein_fp8_local"
            else "flux2-klein"
            if self.config.type == "flux2_klein_local"
            else "flux2-klein-base-shared-qwen"
            if self.config.type == SHARED_FLUX2_QWEN_IMAGE_BACKEND
            else "flux2-klein-base"
            if self.config.type == "flux2_klein_base_local"
            else "flux"
        )
        return f"`python scripts/download_models.py --skip-llm --image-backend {image_backend}`"

    def _resolve_transformer_path(self, model_path: Path) -> Path | None:
        if self.config.transformer_path:
            configured_path = Path(self.config.transformer_path).expanduser()
            if not configured_path.exists():
                raise FileNotFoundError(
                    f"Flux quantized transformer not found: {configured_path}. "
                    "Rerun `python scripts/download_models.py --skip-llm --image-backend flux` "
                    f"or update image_backend.transformer_path in {global_config_path()}."
                )
            return configured_path

        candidates = [
            model_path.parent / f"{model_path.name}-transformer-qint8",
            napkin_art_home() / "models" / "flux1-schnell-transformer-qint8",
        ]
        return next((candidate for candidate in candidates if candidate.exists()), None)

    def _validate_transformer_path(self, transformer_path: Path) -> None:
        config_path = transformer_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Flux quantized transformer folder is incomplete: {transformer_path} is missing config.json."
            )
        has_index = (transformer_path / "diffusion_pytorch_model.safetensors.index.json").is_file()
        has_weights = any(transformer_path.glob("diffusion_pytorch_model*.safetensors"))
        if not has_index or not has_weights:
            raise FileNotFoundError(
                f"Flux quantized transformer folder is incomplete: {transformer_path} is missing safetensors weights."
            )

    def _resolve_flux2_klein_fp8_checkpoint(self, model_path: Path) -> Path:
        if model_path.is_file():
            if model_path.suffix.lower() != ".safetensors":
                raise FileNotFoundError(f"FLUX.2 Klein FP8 path is not a safetensors checkpoint: {model_path}.")
            return model_path

        expected_name = (
            "flux-2-klein-9b-kv-fp8.safetensors"
            if self.config.type == "flux2_klein_kv_fp8_local"
            else "flux-2-klein-9b-fp8.safetensors"
        )
        preferred = model_path / expected_name
        if preferred.is_file():
            return preferred

        candidates = sorted(model_path.glob("flux-2-klein-9b*.safetensors")) or sorted(
            model_path.glob("*.safetensors")
        )
        if candidates:
            return candidates[0]

        raise FileNotFoundError(
            f"FLUX.2 Klein FP8 checkpoint is missing from {model_path}. Expected {expected_name}. "
            f"Delete the folder and rerun {self._download_hint()}."
        )

    def _resolve_flux2_klein_base_checkpoint(self, model_path: Path) -> Path:
        if model_path.is_file():
            if model_path.suffix.lower() != ".safetensors":
                raise FileNotFoundError(f"FLUX.2 Klein Base path is not a safetensors checkpoint: {model_path}.")
            return model_path
        preferred = model_path / "flux-2-klein-base-9b.safetensors"
        if preferred.is_file():
            return preferred
        candidates = sorted(model_path.glob("flux-2-klein-base-9b*.safetensors"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(
            f"FLUX.2 Klein Base checkpoint is missing from {model_path}. "
            f"Rerun {self._download_hint()}."
        )

    def _flux2_klein_fp8_checkpoint_format(self, checkpoint_path: Path) -> str:
        metadata, keys, dtypes = _safetensors_header(checkpoint_path)
        has_quant_metadata = "_quantization_metadata" in metadata
        scale_keys = [key for key in keys if key.endswith(".weight_scale") or key.endswith(".input_scale")]
        fp8_keys = [key for key, dtype in dtypes.items() if dtype.startswith("F8_")]
        raw_flux2_shape = (
            "txt_in.weight" in keys
            and "img_in.weight" in keys
            and "final_layer.linear.weight" in keys
            and any(key.startswith("double_blocks.") for key in keys)
            and any(key.startswith("single_blocks.") for key in keys)
        )

        if fp8_keys and raw_flux2_shape and not has_quant_metadata and not scale_keys:
            return "raw_transformer_fp8"
        return "diffusers_fp8"

    def _convert_raw_flux2_klein_state_dict_to_diffusers(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        converted: dict[str, Any] = {}
        exact = {
            "time_in.in_layer.weight": "time_guidance_embed.timestep_embedder.linear_1.weight",
            "time_in.out_layer.weight": "time_guidance_embed.timestep_embedder.linear_2.weight",
            "img_in.weight": "x_embedder.weight",
            "txt_in.weight": "context_embedder.weight",
            "double_stream_modulation_img.lin.weight": "double_stream_modulation_img.linear.weight",
            "double_stream_modulation_txt.lin.weight": "double_stream_modulation_txt.linear.weight",
            "single_stream_modulation.lin.weight": "single_stream_modulation.linear.weight",
            "final_layer.adaLN_modulation.1.weight": "norm_out.linear.weight",
            "final_layer.linear.weight": "proj_out.weight",
        }
        for key, tensor in state_dict.items():
            target = exact.get(key)
            if target is not None:
                converted[target] = tensor
                continue

            match = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_attn\.qkv\.weight", key)
            if match:
                block, stream = match.groups()
                q, k, v = tensor.chunk(3, dim=0)
                if stream == "img":
                    converted[f"transformer_blocks.{block}.attn.to_q.weight"] = q
                    converted[f"transformer_blocks.{block}.attn.to_k.weight"] = k
                    converted[f"transformer_blocks.{block}.attn.to_v.weight"] = v
                else:
                    converted[f"transformer_blocks.{block}.attn.add_q_proj.weight"] = q
                    converted[f"transformer_blocks.{block}.attn.add_k_proj.weight"] = k
                    converted[f"transformer_blocks.{block}.attn.add_v_proj.weight"] = v
                continue

            match = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_attn\.proj\.weight", key)
            if match:
                block, stream = match.groups()
                target = "to_out.0" if stream == "img" else "to_add_out"
                converted[f"transformer_blocks.{block}.attn.{target}.weight"] = tensor
                continue

            match = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_attn\.norm\.(query|key)_norm\.scale", key)
            if match:
                block, stream, norm = match.groups()
                if stream == "img":
                    target = "norm_q" if norm == "query" else "norm_k"
                else:
                    target = "norm_added_q" if norm == "query" else "norm_added_k"
                converted[f"transformer_blocks.{block}.attn.{target}.weight"] = tensor
                continue

            match = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_mlp\.(0|2)\.weight", key)
            if match:
                block, stream, layer = match.groups()
                target = "linear_in" if layer == "0" else "linear_out"
                ff_name = "ff" if stream == "img" else "ff_context"
                converted[f"transformer_blocks.{block}.{ff_name}.{target}.weight"] = tensor
                continue

            match = re.fullmatch(r"single_blocks\.(\d+)\.linear(1|2)\.weight", key)
            if match:
                block, layer = match.groups()
                target = "to_qkv_mlp_proj" if layer == "1" else "to_out"
                converted[f"single_transformer_blocks.{block}.attn.{target}.weight"] = tensor
                continue

            match = re.fullmatch(r"single_blocks\.(\d+)\.norm\.(query|key)_norm\.scale", key)
            if match:
                block, norm = match.groups()
                target = "norm_q" if norm == "query" else "norm_k"
                converted[f"single_transformer_blocks.{block}.attn.{target}.weight"] = tensor
                continue

            converted[key] = tensor
        return converted

    def _load_raw_flux2_klein_fp8_transformer(
        self,
        checkpoint_path: Path,
        component_path: Path,
        dtype: object,
        torch: object,
        transformer_cls: object,
        stages: list[dict[str, object]],
    ) -> object:
        self._true_fp8_linear_metadata = {}
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("Raw FLUX.2 Klein FP8 transformer checkpoints require torch.float8_e4m3fn support.")
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError(
                "Reading raw FLUX.2 Klein FP8 checkpoints requires safetensors. "
                "Run `python launcher/bootstrap.py` and retry."
            ) from exc

        transformer_config = _read_json(component_path / "transformer" / "config.json")
        transformer = self._time_stage(
            stages,
            "raw_transformer_init",
            lambda: transformer_cls.from_config(transformer_config),
        )
        transformer = self._time_stage(
            stages,
            "raw_transformer_to_bf16",
            lambda: transformer.to(dtype=dtype),
        )
        state_dict = self._time_stage(
            stages,
            "raw_transformer_load_checkpoint_cpu",
            lambda: load_file(str(checkpoint_path), device="cpu"),
        )
        state_dict = self._time_stage(
            stages,
            "raw_transformer_convert_keys",
            lambda: self._convert_raw_flux2_klein_state_dict_to_diffusers(state_dict),
        )

        def load_state_dict() -> object:
            return transformer.load_state_dict(state_dict, strict=True)

        self._time_stage(stages, "raw_transformer_apply_checkpoint", load_state_dict)
        del state_dict
        gc.collect()
        transformer = self._time_stage(
            stages,
            "raw_transformer_to_cuda_bf16",
            lambda: transformer.to(self.device),
        )
        self._enable_flux2_fp8_storage(
            transformer,
            torch,
            dtype,
            stages,
            "raw_transformer_enable_layerwise_fp8",
        )
        return transformer

    def _validate_flux2_klein_component_path(self, component_path: Path) -> None:
        required_files = [
            component_path / "model_index.json",
            component_path / "scheduler" / "scheduler_config.json",
            component_path / "text_encoder" / "config.json",
            component_path / "tokenizer" / "tokenizer.json",
            component_path / "transformer" / "config.json",
            component_path / "vae" / "config.json",
        ]
        missing = [str(path.relative_to(component_path)) for path in required_files if not path.is_file()]
        if not any((component_path / "text_encoder").glob("model*.safetensors")):
            missing.append("text_encoder/model*.safetensors")
        if not any((component_path / "vae").glob("*.safetensors")):
            missing.append("vae/*.safetensors")
        if missing:
            raise FileNotFoundError(
                f"FLUX.2 Klein component folder is incomplete: {component_path} is missing {', '.join(missing)}. "
                f"Rerun {self._download_hint()}."
            )

    def _resolve_flux2_klein_component_path(self, model_path: Path) -> Path:
        candidates: list[Path] = []
        if self.config.transformer_path:
            candidates.append(Path(self.config.transformer_path).expanduser())

        fp8_dir = model_path if model_path.is_dir() else model_path.parent
        candidates.extend(
            [
                fp8_dir.parent / "flux2-klein-9b",
                napkin_art_home() / "models" / "flux2-klein-9b",
            ]
        )

        seen: set[str] = set()
        last_error: FileNotFoundError | None = None
        for candidate in candidates:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if not candidate.exists():
                continue
            try:
                self._validate_flux2_klein_component_path(candidate)
            except FileNotFoundError as exc:
                last_error = exc
                continue
            return candidate

        if last_error is not None:
            raise last_error
        raise FileNotFoundError(
            "FLUX.2 Klein FP8 requires the base component folder at "
            f"{napkin_art_home() / 'models' / 'flux2-klein-9b'}. Rerun {self._download_hint()}."
        )

    def _validate_flux2_klein_4b_int8_path(self, model_path: Path) -> None:
        required_files = [
            model_path / "quantized_flux2.py",
            model_path / "config.json",
            model_path / "diffusion_pytorch_model.safetensors",
            model_path / "quanto_qmap.json",
            model_path / "text_encoder" / "config.json",
            model_path / "text_encoder" / "model.safetensors",
            model_path / "text_encoder" / "quanto_qmap.json",
            model_path / "tokenizer" / "tokenizer.json",
            model_path / "vae" / "config.json",
        ]
        missing = [str(path.relative_to(model_path)) for path in required_files if not path.is_file()]
        if not any((model_path / "vae").glob("*.safetensors")):
            missing.append("vae/*.safetensors")
        if missing:
            raise FileNotFoundError(
                f"FLUX.2 Klein 4B int8 folder is incomplete: {model_path} is missing {', '.join(missing)}. "
                f"Delete the folder and rerun {self._download_hint()}."
            )

    def _validate_flux2_klein_4b_component_path(self, component_path: Path) -> None:
        required_files = [
            component_path / "model_index.json",
            component_path / "scheduler" / "scheduler_config.json",
        ]
        missing = [str(path.relative_to(component_path)) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"FLUX.2 Klein 4B component folder is incomplete: {component_path} is missing {', '.join(missing)}. "
                f"Rerun {self._download_hint()}."
            )

    def _resolve_flux2_klein_4b_component_path(self, model_path: Path) -> Path:
        candidates: list[Path] = []
        if self.config.transformer_path:
            candidates.append(Path(self.config.transformer_path).expanduser())
        candidates.extend(
            [
                model_path.parent / "flux2-klein-4b-components",
                napkin_art_home() / "models" / "flux2-klein-4b-components",
            ]
        )

        seen: set[str] = set()
        last_error: FileNotFoundError | None = None
        for candidate in candidates:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if not candidate.exists():
                continue
            try:
                self._validate_flux2_klein_4b_component_path(candidate)
            except FileNotFoundError as exc:
                last_error = exc
                continue
            return candidate

        if last_error is not None:
            raise last_error
        raise FileNotFoundError(
            "FLUX.2 Klein 4B int8 requires the component folder at "
            f"{napkin_art_home() / 'models' / 'flux2-klein-4b-components'}. Rerun {self._download_hint()}."
        )

    def _ensure_quanto_config(self, transformer_path: Path) -> None:
        qmap_path = transformer_path / "quanto_qmap.json"
        config_path = transformer_path / "config.json"
        if not qmap_path.is_file() or not config_path.is_file():
            return

        config = _read_json(config_path)
        if config.get("quantization_config") == QUANTO_QINT8_CONFIG:
            return
        config["quantization_config"] = QUANTO_QINT8_CONFIG
        _write_json(config_path, config)

    def _has_quantized_transformer(self) -> bool:
        model_path = Path(self.config.model_path or "").expanduser()
        transformer_path = self._resolve_transformer_path(model_path)
        return transformer_path is not None

    def load(self) -> None:
        if self.pipe is not None:
            return
        model_path = Path(self.config.model_path or "").expanduser()
        if not model_path.exists():
            raise FileNotFoundError(
                f"Flux model not found: {model_path}. "
                f"Run {self._download_hint()} "
                f"or set image_backend.model_path in {global_config_path()}."
            )
        if (
            not self._is_flux2_klein_base()
            and not self._is_flux2_klein_fp8()
            and not self._is_flux2_klein_4b_int8()
            and not (model_path / "model_index.json").is_file()
        ):
            raise FileNotFoundError(
                f"Flux model folder is incomplete: {model_path} is missing model_index.json. "
                f"Delete the folder and rerun {self._download_hint()}."
            )

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Local Flux dependencies are missing. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self._enable_fast_loading_defaults()

        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU-only image generation is enabled, but PyTorch does not see a CUDA/ROCm GPU. "
                "Napkin Art will not fall back to CPU image generation."
            )

        self.device = "cuda"
        dtype = torch.bfloat16
        if self._is_flux2_klein_base():
            self._load_flux2_klein_base(model_path, dtype, torch)
            return
        if self._is_flux2_klein_4b_int8():
            self._load_flux2_klein_4b_int8(model_path, dtype, torch)
            return
        if self._is_flux2_klein_qint8(model_path):
            self._load_flux2_klein_qint8(model_path, dtype)
            return
        if self.config.type == "flux2_klein_layerwise_fp8_local":
            self._load_flux2_klein_layerwise_fp8(model_path, dtype, torch)
            return
        if self._is_flux2_klein_fp8():
            self._load_flux2_klein_fp8(model_path, dtype, torch)
            return
        if self._is_flux2_klein(model_path):
            self._load_flux2_klein(model_path, dtype, torch)
            return

        try:
            from diffusers import FluxPipeline, FluxTransformer2DModel
        except ImportError as exc:
            raise RuntimeError(
                "Local Flux.1 dependencies are incomplete. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self.model_family = "flux1"
        transformer_path = self._resolve_transformer_path(model_path)
        transformer = None
        if transformer_path is not None:
            self._validate_transformer_path(transformer_path)
            self._ensure_quanto_config(transformer_path)
            transformer = FluxTransformer2DModel.from_pretrained(
                str(transformer_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
            if self.device == "cuda":
                transformer = transformer.to(self.device)

        pipe_kwargs = {
            "torch_dtype": dtype,
            "local_files_only": True,
        }
        if transformer is not None:
            pipe_kwargs["transformer"] = transformer

        try:
            self.pipe = FluxPipeline.from_pretrained(
                str(model_path),
                **pipe_kwargs,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Local Flux dependencies are incomplete. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        if transformer is not None:
            self.pipe = self.pipe.to(self.device)
            self.placement = "cuda_qint8"
        else:
            self.pipe = self.pipe.to(self.device)
            self.placement = "cuda"
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        _log_flux_event(
            {
                "event": "load",
                "model_family": self.model_family,
                "device": self.device,
                "placement": self.placement,
                "transformer_path": str(transformer_path) if transformer_path is not None else None,
            }
        )

    def _load_flux2_klein_qint8(self, model_path: Path, dtype: object) -> None:
        allow_offload = os.environ.get("NAPKIN_ART_ALLOW_CPU_OFFLOAD", "").strip().lower() in {"1", "true", "yes"}
        if not allow_offload:
            raise RuntimeError(
                "FLUX.2 Klein qint8 uses a CPU<->GPU offload pipeline. CPU/offload execution is disabled by "
                "Napkin Art's GPU-only image generation policy."
            )
        pipeline_path = model_path / "pipeline_flux2_klein_kv_offload.py"
        if not pipeline_path.is_file():
            raise FileNotFoundError(
                f"FLUX.2 Klein qint8 pipeline is missing: {pipeline_path}. "
                f"Delete the folder and rerun {self._download_hint()}."
            )
        if self.device != "cuda":
            raise RuntimeError("FLUX.2 Klein qint8 requires a CUDA/ROCm GPU.")

        spec = importlib.util.spec_from_file_location("napkin_art_flux2_klein_kv_offload", pipeline_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import FLUX.2 Klein qint8 pipeline from {pipeline_path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pipeline_cls = getattr(module, "Flux2KleinKVOffloadPipeline")

        self.model_family = "flux2_klein_qint8"
        self.pipe = pipeline_cls.from_quanto(model_path, dtype=dtype, device=self.device)
        self.placement = "cuda_qint8_flux2_klein"
        _log_flux_event(
            {
                "event": "load",
                "model_family": self.model_family,
                "device": self.device,
                "placement": self.placement,
                "transformer_path": None,
            }
        )

    def _load_flux2_klein_4b_int8(self, model_path: Path, dtype: object, torch: object) -> None:
        load_started_at = time.perf_counter()
        stages: list[dict[str, object]] = []
        shared_qwen = self._is_flux2_klein_4b_int8_shared_qwen()
        self._validate_flux2_klein_4b_int8_path(model_path)
        component_path = self._resolve_flux2_klein_4b_component_path(model_path)
        try:
            from accelerate import init_empty_weights
            from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
            from optimum.quanto import requantize
            from safetensors.torch import load_file
            from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 Klein 4B int8 requires Diffusers, Transformers, Accelerate, safetensors, and optimum-quanto. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        pipeline_module_path = model_path / "quantized_flux2.py"
        spec = importlib.util.spec_from_file_location("napkin_art_quantized_flux2_4b", pipeline_module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import FLUX.2 Klein 4B int8 loader from {pipeline_module_path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        transformer_cls = getattr(module, "QuantizedFlux2Transformer2DModel")

        self.model_family = "flux2_klein_4b_int8_shared_qwen" if shared_qwen else "flux2_klein_4b_int8"
        direct_to_cuda = self._prefer_direct_cuda_load()
        shared_runtime = None
        try:
            quantized_transformer = self._time_stage(
                stages,
                "quant_transformer_load",
                lambda: transformer_cls.from_pretrained(str(model_path)),
            )
            self._time_stage(
                stages,
                "quant_transformer_to_cuda",
                lambda: quantized_transformer.to(device=self.device),
            )
            transformer = getattr(quantized_transformer, "_wrapped", quantized_transformer)

            if shared_qwen:
                from pipeline.flux2_qwen_runtime import shared_flux2_qwen_runtime

                shared_runtime = self._time_stage(
                    stages,
                    "shared_qwen_load",
                    lambda: shared_flux2_qwen_runtime(model_path),
                )
                text_encoder = shared_runtime.model
                tokenizer = shared_runtime.tokenizer
            else:
                config = self._time_stage(
                    stages,
                    "quant_text_encoder_config_load",
                    lambda: AutoConfig.from_pretrained(
                        str(model_path / "text_encoder"),
                        trust_remote_code=True,
                        local_files_only=True,
                    ),
                )

                def create_text_encoder() -> object:
                    with init_empty_weights():
                        return Qwen3ForCausalLM(config)

                text_encoder = self._time_stage(stages, "quant_text_encoder_init", create_text_encoder)
                qmap = self._time_stage(
                    stages,
                    "quant_text_encoder_qmap_load",
                    lambda: _read_json(model_path / "text_encoder" / "quanto_qmap.json"),
                )
                state_dict = self._time_stage(
                    stages,
                    "quant_text_encoder_weights_load",
                    lambda: load_file(str(model_path / "text_encoder" / "model.safetensors"), device="cpu"),
                )
                self._time_stage(
                    stages,
                    "quant_text_encoder_apply",
                    lambda: requantize(text_encoder, state_dict=state_dict, quantization_map=qmap),
                )
                del state_dict
                gc.collect()
                if hasattr(text_encoder, "eval"):
                    text_encoder.eval()
                text_encoder = self._time_stage(
                    stages,
                    "quant_text_encoder_to_cuda",
                    lambda: text_encoder.to(self.device),
                )
                tokenizer = self._time_stage(
                    stages,
                    "tokenizer_load",
                    lambda: AutoTokenizer.from_pretrained(str(model_path / "tokenizer"), local_files_only=True),
                )
            vae = self._load_diffusers_model_direct_or_cpu(
                AutoencoderKLFlux2,
                model_path / "vae",
                stages,
                "vae",
                torch,
                direct_to_cuda,
                torch_dtype=dtype,
                local_files_only=True,
            )
            scheduler = self._time_stage(
                stages,
                "scheduler_load",
                lambda: FlowMatchEulerDiscreteScheduler.from_pretrained(
                    str(component_path),
                    subfolder="scheduler",
                    local_files_only=True,
                ),
            )
            self.pipe = self._time_stage(
                stages,
                "pipeline_assemble",
                lambda: Flux2KleinPipeline(
                    scheduler=scheduler,
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=transformer,
                    is_distilled=True,
                ),
            )
        except ImportError as exc:
            raise RuntimeError(
                "Local FLUX.2 Klein 4B int8 dependencies are incomplete. "
                "Run `python launcher/bootstrap.py` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        self.placement = "cuda_qint8_flux2_klein_4b"
        if hasattr(self.pipe, "set_progress_bar_config"):
            self._time_stage(stages, "disable_progress_bar", lambda: self.pipe.set_progress_bar_config(disable=True))
        self._finish_load_metadata(
            load_started_at,
            stages,
            {
                "direct_cuda_load": direct_to_cuda,
                "component_path": str(component_path),
                "transformer_path": str(model_path),
                "text_encoder_quantized": True,
                "transformer_quantized": True,
                "shared_qwen_resident": shared_qwen,
                "text_encoder_quantization": (
                    str(getattr(shared_runtime, "quantization", "int8")) if shared_runtime is not None else "int8"
                ),
            },
        )

    def _load_flux2_klein_base(self, model_path: Path, dtype: object, torch: object) -> None:
        load_started_at = time.perf_counter()
        stages: list[dict[str, object]] = []
        self._true_fp8_linear_metadata = {}
        try:
            from diffusers import (
                AutoencoderKLFlux2,
                FlowMatchEulerDiscreteScheduler,
                Flux2KleinPipeline,
                Flux2Transformer2DModel,
            )
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 Klein Base requires Diffusers with Flux2KleinPipeline support. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        shared_qwen = self._is_flux2_klein_base_shared_qwen()
        self.model_family = "flux2_klein_base_shared_qwen" if shared_qwen else "flux2_klein_base"
        checkpoint_path = self._resolve_flux2_klein_base_checkpoint(model_path)
        checkpoint_is_fp8 = _is_scaled_fp8_checkpoint(checkpoint_path)
        component_path = self._resolve_flux2_klein_component_path(model_path)
        self._validate_flux2_klein_component_path(component_path)
        text_encoder = None
        tokenizer = None
        shared_runtime = None
        if shared_qwen:
            from pipeline.flux2_qwen_runtime import shared_flux2_qwen_runtime

            shared_runtime = self._time_stage(
                stages,
                "shared_qwen_load",
                lambda: shared_flux2_qwen_runtime(component_path),
            )
            text_encoder = shared_runtime.model
            tokenizer = shared_runtime.tokenizer
        if checkpoint_is_fp8:
            from pipeline.flux2_fp8_checkpoint import load_prequantized_flux2_fp8_transformer

            transformer, fp8_report = self._time_stage(
                stages,
                "transformer_load_prequantized_fp8",
                lambda: load_prequantized_flux2_fp8_transformer(
                    Flux2Transformer2DModel,
                    config_path=component_path / "transformer" / "config.json",
                    checkpoint_path=checkpoint_path,
                    device=self.device,
                    compute_dtype=dtype,
                    torch=torch,
                ),
            )
            self._true_fp8_linear_metadata = {
                "enabled": True,
                "prequantized": True,
                "replaced_linears": fp8_report.fp8_linears,
                "regular_tensors": fp8_report.regular_tensors,
                "dtype_preserving_attention_norms": fp8_report.dtype_preserving_attention_norms,
                "reason": "",
            }
        else:
            transformer = self._time_stage(
                stages,
                "transformer_load_single_file",
                lambda: Flux2Transformer2DModel.from_single_file(
                    str(checkpoint_path),
                    config=str(component_path),
                    subfolder="transformer",
                    torch_dtype=dtype,
                    device=self.device,
                    local_files_only=True,
                ),
            )
        vae = self._time_stage(
            stages,
            "vae_load",
            lambda: AutoencoderKLFlux2.from_pretrained(
                str(component_path),
                subfolder="vae",
                torch_dtype=dtype,
                local_files_only=True,
            ).to(self.device),
        )
        scheduler = self._time_stage(
            stages,
            "scheduler_load",
            lambda: self._flux2_base_scheduler(
                FlowMatchEulerDiscreteScheduler.from_pretrained(
                    str(component_path),
                    subfolder="scheduler",
                    local_files_only=True,
                )
            ),
        )
        self.pipe = self._time_stage(
            stages,
            "pipeline_assemble",
            lambda: Flux2KleinPipeline(
                scheduler=scheduler,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=transformer,
                is_distilled=False,
            ),
        )
        precision = "prequantized_fp8" if checkpoint_is_fp8 else "bf16"
        self.placement = f"cuda_{precision}_flux2_klein_base" + ("_shared_qwen" if shared_qwen else "")
        if hasattr(self.pipe, "set_progress_bar_config"):
            self._time_stage(stages, "disable_progress_bar", lambda: self.pipe.set_progress_bar_config(disable=True))
        self._finish_load_metadata(
            load_started_at,
            stages,
            {
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_quantization": precision,
                "component_path": str(component_path),
                "is_distilled": False,
                "prompt_encoder_preloaded": shared_qwen,
                "shared_qwen_resident": shared_qwen,
                "text_encoder_quantization": (
                    shared_runtime.quantization or "bf16" if shared_runtime is not None else None
                ),
                "text_encoder_prequantized": (
                    bool(getattr(shared_runtime, "prequantized", False)) if shared_runtime is not None else None
                ),
                "text_encoder_dtype_preserving_norms": (
                    int(getattr(shared_runtime, "dtype_preserving_norms", 0))
                    if shared_runtime is not None
                    else None
                ),
                "text_encoder_attention": (
                    str(getattr(shared_runtime, "attention_implementation", ""))
                    if shared_runtime is not None
                    else None
                ),
                "text_encoder_last_token_logits": (
                    bool(getattr(shared_runtime, "limits_inference_logits", False))
                    if shared_runtime is not None
                    else None
                ),
                "text_encoder_synchronized_decoder_layers": (
                    int(getattr(shared_runtime, "synchronized_decoder_layers", 0))
                    if shared_runtime is not None
                    else None
                ),
                "text_encoder_native_fp8_linears": (
                    int(getattr(shared_runtime, "native_fp8_linears", 0))
                    if shared_runtime is not None
                    else None
                ),
                "true_fp8_linear": dict(self._true_fp8_linear_metadata),
            },
        )

    def _load_flux2_klein(self, model_path: Path, dtype: object, torch: object) -> None:
        try:
            from diffusers import Flux2KleinPipeline
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 [klein] requires a Diffusers build with Flux2KleinPipeline. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        self.model_family = "flux2_klein"
        try:
            self.pipe = Flux2KleinPipeline.from_pretrained(
                str(model_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Local FLUX.2 [klein] dependencies are incomplete. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self.pipe = self.pipe.to(self.device)
        self.placement = "cuda_flux2_klein"
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        _log_flux_event(
            {
                "event": "load",
                "model_family": self.model_family,
                "device": self.device,
                "placement": self.placement,
                "transformer_path": None,
            }
        )

    @staticmethod
    def _flux2_base_scheduler(scheduler: object) -> object:
        from pipeline.flux2_res_multistep import enable_flux2_res_multistep

        return enable_flux2_res_multistep(scheduler)

    def _load_flux2_klein_layerwise_fp8(self, model_path: Path, dtype: object, torch: object) -> None:
        load_started_at = time.perf_counter()
        stages: list[dict[str, object]] = []
        self._true_fp8_linear_metadata = {}
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("FLUX.2 Klein layerwise FP8 requires a PyTorch build with torch.float8_e4m3fn.")
        try:
            from diffusers import (
                AutoencoderKLFlux2,
                FlowMatchEulerDiscreteScheduler,
                Flux2KleinPipeline,
                Flux2Transformer2DModel,
            )
            from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 [klein] layerwise FP8 requires a Diffusers build with Flux2KleinPipeline. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        self.model_family = "flux2_klein_layerwise_fp8"
        direct_to_cuda = self._prefer_direct_cuda_load()
        try:
            transformer = None
            if direct_to_cuda:
                try:
                    transformer = self._time_stage(
                        stages,
                        "transformer_load_cuda_bf16",
                        lambda: Flux2Transformer2DModel.from_pretrained(
                            str(model_path),
                            subfolder="transformer",
                            torch_dtype=dtype,
                            device_map=self.device,
                            local_files_only=True,
                        ),
                    )
                    self._enable_flux2_fp8_storage(
                        transformer,
                        torch,
                        dtype,
                        stages,
                        "transformer_enable_layerwise_fp8_cuda",
                    )
                except Exception as exc:
                    _log_flux_event(
                        {
                            "event": "direct_cuda_load_failed",
                            "model_family": self.model_family,
                            "stage": "transformer",
                            "error": str(exc),
                        }
                    )
                    self._clear_cuda_cache(torch)
                    raise RuntimeError(
                        "Direct GPU load failed for the FLUX.2 transformer. Napkin Art will not retry this transformer "
                        "through CPU safetensors staging because that path can native-crash on this ROCm/Windows "
                        f"environment. Original error: {exc}"
                    ) from exc

            if transformer is None:
                transformer = self._time_stage(
                    stages,
                    "transformer_load_cpu_bf16",
                    lambda: Flux2Transformer2DModel.from_pretrained(
                        str(model_path),
                        subfolder="transformer",
                        torch_dtype=dtype,
                        local_files_only=True,
                    ),
                )
                transformer = self._time_stage(
                    stages,
                    "transformer_to_cuda_bf16",
                    lambda: transformer.to(self.device),
                )
                self._enable_flux2_fp8_storage(
                    transformer,
                    torch,
                    dtype,
                    stages,
                    "transformer_enable_layerwise_fp8_cuda",
                )

            vae = self._load_diffusers_model_direct_or_cpu(
                AutoencoderKLFlux2,
                model_path,
                stages,
                "vae",
                torch,
                direct_to_cuda,
                subfolder="vae",
                torch_dtype=dtype,
                local_files_only=True,
            )
            if self._skip_text_encoder_load:
                text_encoder = None
                tokenizer = None
                stages.append({"stage": "text_encoder_prompt_embed_cache_hit", "seconds": 0.0})
                _log_flux_event(
                    {
                        "event": "load_stage",
                        "model_family": self.model_family,
                        "stage": "text_encoder_prompt_embed_cache_hit",
                        "seconds": 0.0,
                    }
                )
            else:
                text_encoder = self._load_qwen3_text_encoder(
                    Qwen3ForCausalLM,
                    model_path / "text_encoder",
                    stages,
                    "text_encoder",
                    torch,
                    dtype,
                    direct_to_cuda=direct_to_cuda,
                )
                tokenizer = self._time_stage(
                    stages,
                    "tokenizer_load",
                    lambda: Qwen2TokenizerFast.from_pretrained(str(model_path / "tokenizer"), local_files_only=True),
                )
            scheduler = self._time_stage(
                stages,
                "scheduler_load",
                lambda: FlowMatchEulerDiscreteScheduler.from_pretrained(
                    str(model_path),
                    subfolder="scheduler",
                    local_files_only=True,
                ),
            )
            self.pipe = self._time_stage(
                stages,
                "pipeline_assemble",
                lambda: Flux2KleinPipeline(
                    scheduler=scheduler,
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=transformer,
                    is_distilled=True,
                ),
            )
        except ImportError as exc:
            raise RuntimeError(
                "Local FLUX.2 [klein] dependencies are incomplete. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self.placement = self._layerwise_flux2_placement()
        self._loaded_lora_safe_bf16_transformer = bool(
            self._true_fp8_linear_metadata.get("bf16_transformer_for_lora")
        )
        if hasattr(self.pipe, "set_progress_bar_config"):
            self._time_stage(stages, "disable_progress_bar", lambda: self.pipe.set_progress_bar_config(disable=True))
        self._finish_load_metadata(
            load_started_at,
            stages,
            {
                "direct_cuda_load": direct_to_cuda,
                "prompt_embed_cache_hit": self._skip_text_encoder_load,
                "prompt_embed_cache_path": str(self._prompt_embed_cache_path) if self._prompt_embed_cache_path else None,
                "transformer_path": str(model_path / "transformer"),
                "true_fp8_linear": dict(self._true_fp8_linear_metadata),
                **self._flux2_qwen_quantization_metadata(),
            },
        )

    def _load_flux2_klein_fp8(self, model_path: Path, dtype: object, torch: object) -> None:
        load_started_at = time.perf_counter()
        stages: list[dict[str, object]] = []
        self._true_fp8_linear_metadata = {}
        try:
            from diffusers import (
                AutoencoderKLFlux2,
                FlowMatchEulerDiscreteScheduler,
                Flux2KleinKVPipeline,
                Flux2KleinPipeline,
                Flux2Transformer2DModel,
            )
            from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 [klein] FP8 requires Diffusers and Transformers with FLUX.2 support. "
                "Run `python launcher/bootstrap.py --rebuild-env` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        self.model_family = "flux2_klein_kv_fp8" if self.config.type == "flux2_klein_kv_fp8_local" else "flux2_klein_fp8"
        checkpoint_path = self._resolve_flux2_klein_fp8_checkpoint(model_path)
        component_path = self._resolve_flux2_klein_component_path(model_path)
        checkpoint_format = self._flux2_klein_fp8_checkpoint_format(checkpoint_path)
        if checkpoint_format == "raw_transformer_fp8":
            if not self._raw_flux2_fp8_enabled():
                raise RuntimeError(
                    "This looks like a raw transformer-only FLUX.2 FP8 checkpoint, not a Diffusers/Quanto "
                    "single-file checkpoint: it has FP8 tensors but no scale tensors or quantization metadata. "
                    "Napkin Art disables this path by default because it can produce tiled/static-looking images. "
                    "Use the FLUX.2 Klein folder backend, or set NAPKIN_ART_ENABLE_RAW_FLUX2_FP8=1 only for loader experiments."
                )
            self.model_family = "flux2_klein_raw_fp8"
        try:
            if checkpoint_format == "raw_transformer_fp8":
                transformer = self._load_raw_flux2_klein_fp8_transformer(
                    checkpoint_path,
                    component_path,
                    dtype,
                    torch,
                    Flux2Transformer2DModel,
                    stages,
                )
            else:
                transformer = self._time_stage(
                    stages,
                    "transformer_load_single_file",
                    lambda: Flux2Transformer2DModel.from_single_file(
                        str(checkpoint_path),
                        config=str(component_path),
                        subfolder="transformer",
                        torch_dtype=dtype,
                        device=self.device,
                        local_files_only=True,
                    ),
                )
                self._enable_true_fp8_scaled_mm_linear(transformer, torch, dtype, stages)
            vae = self._time_stage(
                stages,
                "vae_load",
                lambda: AutoencoderKLFlux2.from_pretrained(
                    str(component_path),
                    subfolder="vae",
                    torch_dtype=dtype,
                    local_files_only=True,
                ).to(self.device),
            )
            text_encoder = self._load_qwen3_text_encoder(
                Qwen3ForCausalLM,
                component_path / "text_encoder",
                stages,
                "text_encoder",
                torch,
                dtype,
                direct_to_cuda=self._prefer_direct_cuda_text_encoder_load() or checkpoint_format == "raw_transformer_fp8",
                allow_cpu_fallback=checkpoint_format != "raw_transformer_fp8",
            )
            tokenizer = self._time_stage(
                stages,
                "tokenizer_load",
                lambda: Qwen2TokenizerFast.from_pretrained(str(component_path / "tokenizer"), local_files_only=True),
            )
            scheduler = self._time_stage(
                stages,
                "scheduler_load",
                lambda: FlowMatchEulerDiscreteScheduler.from_pretrained(
                    str(component_path),
                    subfolder="scheduler",
                    local_files_only=True,
                ),
            )
            pipeline_cls = (
                Flux2KleinKVPipeline
                if self.config.type == "flux2_klein_kv_fp8_local" and checkpoint_format != "raw_transformer_fp8"
                else Flux2KleinPipeline
            )
            self.pipe = self._time_stage(
                stages,
                "pipeline_assemble",
                lambda: pipeline_cls(
                    scheduler=scheduler,
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=transformer,
                    is_distilled=True,
                ),
            )
        except RuntimeError as exc:
            if "chunk expects at least a 1-dimensional tensor" in str(exc):
                raise RuntimeError(
                    "The official FLUX.2 Klein single-file FP8 checkpoint exposes FP8 scale tensors that this "
                    "Diffusers build cannot load yet. Use image_backend.type='flux2_klein_layerwise_fp8_local' "
                    f"with model_path='{component_path}' for the tested GPU-only FP8-storage path."
                ) from exc
            raise
        except ImportError as exc:
            raise RuntimeError(
                "Local FLUX.2 [klein] FP8 dependencies are incomplete. "
                "Run `python launcher/bootstrap.py` from this repo, then retry. "
                f"Import error: {exc}"
            ) from exc

        self.placement = (
            "cuda_true_fp8_scaled_mm_flux2_klein"
            if self._true_fp8_linear_metadata.get("enabled")
            else "cuda_fp8_flux2_klein"
        )
        if hasattr(self.pipe, "set_progress_bar_config"):
            self._time_stage(stages, "disable_progress_bar", lambda: self.pipe.set_progress_bar_config(disable=True))
        self._finish_load_metadata(
            load_started_at,
            stages,
            {
                "checkpoint_format": checkpoint_format,
                "checkpoint_path": str(checkpoint_path),
                "component_path": str(component_path),
                "true_fp8_linear": dict(self._true_fp8_linear_metadata),
                **self._flux2_qwen_quantization_metadata(),
            },
        )

    def unload(self) -> None:
        if self._is_flux2_klein_base_shared_qwen():
            from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

            if shared_pipeline_cache_is_protected():
                return
        self._clear_lokr_adapters()
        self.pipe = None
        self._loaded_lora_safe_bf16_transformer = False
        self._active_lora_signature = ()
        self._active_lora_metadata = []
        self._active_lokr_signature = ()
        self._active_lokr_metadata = []
        gc.collect()
        try:
            import torch

            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, request: ImageRequest) -> Image.Image:
        start = time.perf_counter()
        previous_progress_callback = self._progress_callback
        previous_lora_fp8_disabled = self._disable_true_fp8_for_lora_request
        self._progress_callback = request.progress_callback
        max_sequence_length = 512
        text_encoder_out_layers = (9, 18, 27)
        prompt_embeds = None
        negative_prompt_embeds = None
        prompt_token_count: int | None = None
        try:
            lora_safe_bf16_requested = self._lora_safe_bf16_transformer_requested(request.loras_active)
            self._disable_true_fp8_for_lora_request = lora_safe_bf16_requested
            self._emit_progress("torch", "Preparing PyTorch/ROCm")
            _log_flux_event({"event": "torch_prepare", "model_family": self.model_family})
            import torch

            if lora_safe_bf16_requested and self.device != "cuda" and torch.cuda.is_available():
                self.device = "cuda"
            _log_flux_event(
                {
                    "event": "torch_ready",
                    "model_family": self.model_family,
                    "seconds": round(time.perf_counter() - start, 3),
                }
            )
            self._skip_text_encoder_load = False
            self._prompt_embed_cache_hit = False
            self._prompt_embed_cache_path = None
            is_base = self._is_flux2_klein_base()
            is_shared_base = self._is_flux2_klein_base_shared_qwen()
            if is_base and not is_shared_base:
                prompt_embeds = self._load_prompt_embed_cache(
                    request.prompt,
                    max_sequence_length,
                    text_encoder_out_layers,
                )
                negative_prompt_embeds = self._load_prompt_embed_cache(
                    "",
                    max_sequence_length,
                    text_encoder_out_layers,
                )
                self._prompt_embed_cache_hit = prompt_embeds is not None and negative_prompt_embeds is not None
                if not self._prompt_embed_cache_hit:
                    if self.pipe is not None:
                        self._emit_progress("load", "Freeing Base model before CFG prompt encoding")
                        self.unload()
                    prompt_embeds, negative_prompt_embeds = self._encode_base_prompt_embeds_standalone(
                        request.prompt,
                        max_sequence_length,
                        text_encoder_out_layers,
                        torch,
                    )
            is_layerwise_fp8 = self.config.type == "flux2_klein_layerwise_fp8_local"
            resident_lora_safe_prompt_encoder = (
                lora_safe_bf16_requested and self._resident_lora_safe_prompt_encoder_enabled()
            )
            if is_layerwise_fp8 and request.prompt.strip():
                prompt_embeds = self._load_prompt_embed_cache(
                    request.prompt,
                    max_sequence_length,
                    text_encoder_out_layers,
                )
            self._prompt_embed_cache_hit = prompt_embeds is not None
            if resident_lora_safe_prompt_encoder and prompt_embeds is None and self.pipe is not None:
                if getattr(self.pipe, "text_encoder", None) is None:
                    _log_flux_event({"event": "lora_safe_prompt_embed_load_resident_prompt_encoder"})
                    self._load_layerwise_fp8_prompt_encoder(torch)
                prompt_embeds = self._encode_and_cache_prompt_embeds(
                    request.prompt,
                    max_sequence_length,
                    text_encoder_out_layers,
                )
            if lora_safe_bf16_requested and prompt_embeds is None and not resident_lora_safe_prompt_encoder:
                if self.pipe is not None and not self._loaded_lora_safe_bf16_transformer:
                    if getattr(self.pipe, "text_encoder", None) is None:
                        _log_flux_event({"event": "lora_safe_prompt_embed_load_prompt_encoder_before_reload"})
                        self._load_layerwise_fp8_prompt_encoder(torch)
                    prompt_embeds = self._encode_and_cache_prompt_embeds(
                        request.prompt,
                        max_sequence_length,
                        text_encoder_out_layers,
                    )
                else:
                    if self.pipe is not None:
                        self._emit_progress("load", "Freeing image model before prompt encoding")
                        _log_flux_event(
                            {
                                "event": "unload_lora_safe_bf16_for_prompt_preencode",
                                "model_family": self.model_family,
                                "previous_placement": self.placement,
                            }
                        )
                        self.unload()
                    prompt_embeds = self._encode_layerwise_prompt_embeds_standalone(
                        request.prompt,
                        max_sequence_length,
                        text_encoder_out_layers,
                        torch,
                    )
            if lora_safe_bf16_requested and prompt_embeds is None and not resident_lora_safe_prompt_encoder:
                raise RuntimeError(
                    "LoRA-safe FLUX.2 generation could not pre-encode the prompt before loading the image model. "
                    "The BF16 transformer was not loaded, avoiding the known native crash path."
                )
            if lora_safe_bf16_requested and self.pipe is not None and not self._loaded_lora_safe_bf16_transformer:
                self._emit_progress("load", "Reloading image model for forced BF16 LoRA mode")
                _log_flux_event(
                    {
                        "event": "reload_for_lora_safe_bf16_transformer",
                        "model_family": self.model_family,
                        "previous_placement": self.placement,
                    }
                )
                self.unload()
            was_loaded = self.pipe is not None
            self._skip_text_encoder_load = (
                (not was_loaded)
                and prompt_embeds is not None
                and (
                    (self._prompt_embed_cache_hit and self._skip_prompt_encoder_on_cache_hit())
                    or lora_safe_bf16_requested
                )
                and not resident_lora_safe_prompt_encoder
            )
            self._emit_progress("load", "Reusing image model" if was_loaded else "Loading image model")
            from pipeline.model_lifecycle import shared_pipeline_is_managed

            if is_shared_base and shared_pipeline_is_managed(image_backend=self.config):
                if self.pipe is None:
                    raise RuntimeError("The startup-loaded shared image pipeline is unexpectedly unavailable.")
                self._skip_text_encoder_load = False
            else:
                try:
                    self.load()
                finally:
                    self._skip_text_encoder_load = False
            assert self.pipe is not None
            if self.model_family.startswith("flux2_klein"):
                prompt_token_count = self._count_qwen_prompt_tokens(request.prompt)
                if prompt_token_count is not None and prompt_token_count >= FLUX2_PROMPT_TOKEN_LIMIT:
                    truncated = prompt_token_count > FLUX2_PROMPT_TOKEN_LIMIT
                    self._emit_progress(
                        "prompt_limit",
                        "FLUX prompt limit reached",
                        current=min(prompt_token_count, FLUX2_PROMPT_TOKEN_LIMIT),
                        total=FLUX2_PROMPT_TOKEN_LIMIT,
                        detail=(
                            f"{prompt_token_count} tokens after FLUX chat formatting; "
                            + ("the ending will be truncated" if truncated else "no token space remains")
                        ),
                    )
                    _log_flux_event(
                        {
                            "event": "prompt_token_limit_reached",
                            "prompt_token_count": prompt_token_count,
                            "prompt_token_limit": FLUX2_PROMPT_TOKEN_LIMIT,
                            "prompt_truncated": truncated,
                        }
                    )
            if (
                self.model_family == "flux2_klein_layerwise_fp8"
                and prompt_embeds is None
                and request.prompt.strip()
                and getattr(self.pipe, "text_encoder", None) is None
                and (not lora_safe_bf16_requested or resident_lora_safe_prompt_encoder)
            ):
                _log_flux_event({"event": "prompt_embed_cache_miss_load_prompt_encoder"})
                self._load_layerwise_fp8_prompt_encoder(torch)

            generator_device = self.device if self.model_family.startswith("flux2_klein") and self.device == "cuda" else "cpu"
            try:
                generator = torch.Generator(device=generator_device).manual_seed(request.seed)
            except Exception:
                generator = torch.Generator(device="cpu").manual_seed(request.seed)
            steps = capped_flux_steps(request.steps)
            if self.model_family == "flux2_klein_4b_int8":
                steps = min(steps, 4)
            if (
                self.model_family == "flux2_klein_layerwise_fp8"
                and prompt_embeds is None
                and request.prompt.strip()
                and getattr(self.pipe, "text_encoder", None) is not None
                and (not lora_safe_bf16_requested or resident_lora_safe_prompt_encoder)
            ):
                self._emit_progress("prompt", "Encoding prompt with Qwen")
                prompt_embeds = self._encode_and_cache_prompt_embeds(
                    request.prompt,
                    max_sequence_length,
                    text_encoder_out_layers,
                )
                if prompt_embeds is not None and self._drop_prompt_encoder_after_cache():
                    self._drop_prompt_encoder(torch)
            if lora_safe_bf16_requested and prompt_embeds is None:
                raise RuntimeError(
                    "LoRA-safe FLUX.2 generation could not encode the prompt. "
                    "The resident int8 Qwen prompt encoder did not return prompt embeddings."
                )
            lora_metadata = self._ensure_lora_adapters(request.loras_active)
            reference_images = self._load_reference_images(request)
            scheduler = getattr(self.pipe, "scheduler", None)
            if is_base and scheduler is not None:
                from pipeline.flux2_res_multistep import use_flux2_sampler

                use_flux2_sampler(scheduler, request.sampler)
            _log_flux_event(
                {
                    "event": "denoise_start",
                    "model_family": self.model_family,
                    "device": self.device,
                    "width": request.width,
                    "height": request.height,
                    "steps": steps,
                    "sampler": request.sampler,
                    "loras_active": lora_metadata,
                    "identity_reference_count": len(reference_images),
                }
            )
            self._emit_progress("denoise", "Starting denoise", current=0, total=steps)
            try:
                if self.model_family == "flux2_klein_qint8":
                    pipe_kwargs = {
                        "prompt": request.prompt,
                        "width": request.width,
                        "height": request.height,
                        "num_inference_steps": steps,
                        "generator": generator,
                        "max_sequence_length": 512,
                    }
                    if request.negative_prompt.strip() and self._pipe_supports_kwarg("negative_prompt"):
                        pipe_kwargs["negative_prompt"] = request.negative_prompt
                    if reference_images:
                        pipe_kwargs["image"] = reference_images
                    self._add_step_progress_callback(pipe_kwargs, steps)
                    image = self.pipe(**pipe_kwargs)
                else:
                    pipe_kwargs = {
                        "prompt": request.prompt,
                        "width": request.width,
                        "height": request.height,
                        "num_inference_steps": steps,
                        "guidance_scale": 0.0 if self.model_family == "flux2_klein_4b_int8" else request.cfg_scale,
                        "generator": generator,
                    }
                    if is_base and not is_shared_base:
                        if prompt_embeds is None or negative_prompt_embeds is None:
                            raise RuntimeError("FLUX.2 Klein Base CFG prompt embeddings were not prepared.")
                        pipe_kwargs["prompt"] = None
                        pipe_kwargs["prompt_embeds"] = prompt_embeds.to(
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                        pipe_kwargs["negative_prompt_embeds"] = negative_prompt_embeds.to(
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                        pipe_kwargs["max_sequence_length"] = max_sequence_length
                        pipe_kwargs["text_encoder_out_layers"] = text_encoder_out_layers
                    if request.negative_prompt.strip() and self._pipe_supports_kwarg("negative_prompt"):
                        pipe_kwargs["negative_prompt"] = request.negative_prompt
                    if reference_images:
                        pipe_kwargs["image"] = reference_images
                    if self.model_family == "flux2_klein_layerwise_fp8" and prompt_embeds is not None:
                        pipe_kwargs["prompt"] = None
                        pipe_kwargs["prompt_embeds"] = prompt_embeds.to(device=self.device, dtype=torch.bfloat16)
                        pipe_kwargs["max_sequence_length"] = max_sequence_length
                        pipe_kwargs["text_encoder_out_layers"] = text_encoder_out_layers
                    if not self.model_family.startswith("flux2_klein"):
                        pipe_kwargs["max_sequence_length"] = 128
                    self._add_step_progress_callback(pipe_kwargs, steps)
                    image = self.pipe(**pipe_kwargs).images[0]
            except TypeError as exc:
                if "callback_on_step_end" not in str(exc):
                    raise
                self._emit_progress(
                    "denoise",
                    "GPU processing denoise",
                    detail="pipeline does not expose submission callbacks",
                )
                pipe_kwargs.pop("callback_on_step_end", None)
                fallback_result = self.pipe(**pipe_kwargs)
                image = fallback_result if self.model_family == "flux2_klein_qint8" else fallback_result.images[0]
            except Exception as exc:
                _log_flux_event(
                    {
                        "event": "denoise_failed",
                        "model_family": self.model_family,
                        "device": self.device,
                        "seconds": round(time.perf_counter() - start, 3),
                        "loras_active": lora_metadata,
                        "error": str(exc),
                    }
                )
                raise
            self._emit_progress("finalize", "Checking image")
            image_stats = image_quality_stats(image)
            _log_flux_event(
                {
                    "event": "denoise_done",
                    "model_family": self.model_family,
                    "device": self.device,
                    "seconds": round(time.perf_counter() - start, 3),
                    "loras_active": lora_metadata,
                    "image_stats": image_stats,
                }
            )
            try:
                validate_generated_image(image, self.model_family)
            except Exception as exc:
                _log_flux_event(
                    {
                        "event": "invalid_image",
                        "model_family": self.model_family,
                        "device": self.device,
                        "seconds": round(time.perf_counter() - start, 3),
                        "loras_active": lora_metadata,
                        "image_stats": image_stats,
                        "error": str(exc),
                    }
                )
                raise
            if request.output_path is not None:
                self._emit_progress("save", "Writing image file")
                request.output_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(request.output_path)
            allocated_gb = None
            free_gb = None
            total_gb = None
            try:
                if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    free_gb = round(free / 1024**3, 3)
                    total_gb = round(total / 1024**3, 3)
                    allocated_gb = round(torch.cuda.memory_allocated() / 1024**3, 3)
            except Exception as exc:
                _log_flux_event({"event": "gpu_metadata_unavailable", "error": str(exc)})
            load_metadata = self.last_load_metadata if not was_loaded else {}
            text_encoder_metadata = (
                self._flux2_qwen_quantization_metadata()
                if self.model_family in {"flux2_klein_layerwise_fp8", "flux2_klein_fp8", "flux2_klein_kv_fp8"}
                else {}
            )
            self.last_metadata = {
                "backend": "flux_local",
                "model_family": self.model_family,
                "execution": "inprocess",
                "device": self.device,
                "placement": self.placement,
                "width": request.width,
                "height": request.height,
                "requested_steps": request.steps,
                "actual_steps": steps,
                "guidance_scale": request.cfg_scale,
                "is_distilled": False if is_base else (True if self.model_family.startswith("flux2_klein") else None),
                "shared_qwen_resident": is_shared_base,
                "sampler": (
                    getattr(getattr(self.pipe, "scheduler", None), "_napkin_sampler_name", request.sampler)
                    if is_base
                    else "flow_match_euler"
                ),
                "sigma_schedule": "flux2_empirical" if is_base else "pipeline_default",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "torch_cuda_allocated_gb": allocated_gb,
                "gpu_free_gb": free_gb,
                "gpu_total_gb": total_gb,
                **text_encoder_metadata,
                **load_metadata,
                "prompt_embed_cache_hit": self._prompt_embed_cache_hit,
                "prompt_embed_cache_path": str(self._prompt_embed_cache_path) if self._prompt_embed_cache_path else None,
                "loras_active": lora_metadata,
                "identity_reference_count": len(reference_images),
                "identity_reference_labels": list(request.reference_image_labels[: len(reference_images)]),
                "prompt_token_count": prompt_token_count,
                "prompt_token_limit": FLUX2_PROMPT_TOKEN_LIMIT,
                "prompt_at_token_limit": (
                    prompt_token_count is not None and prompt_token_count >= FLUX2_PROMPT_TOKEN_LIMIT
                ),
                "prompt_truncated": (
                    prompt_token_count is not None and prompt_token_count > FLUX2_PROMPT_TOKEN_LIMIT
                ),
                "image_stats": image_stats,
            }
            _log_flux_event({"event": "generate", **self.last_metadata})
            self._emit_progress("done", "Preview ready", current=steps, total=steps)
            return image
        finally:
            self._skip_text_encoder_load = False
            self._disable_true_fp8_for_lora_request = previous_lora_fp8_disabled
            self._progress_callback = previous_progress_callback

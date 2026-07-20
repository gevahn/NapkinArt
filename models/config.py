from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


SHARED_FLUX2_QWEN_LLM_BACKEND = "flux2_qwen_shared"
SHARED_FLUX2_QWEN_IMAGE_BACKEND = "flux2_klein_base_shared_qwen_local"
SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND = "flux2_klein_4b_int8_shared_qwen_local"
SHARED_FLUX2_QWEN_IMAGE_BACKENDS = frozenset(
    {SHARED_FLUX2_QWEN_IMAGE_BACKEND, SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND}
)
DEFAULT_LLM_MODEL_PATH = "~/.napkin-art/models/flux2-klein-9b"
DEFAULT_IMAGE_MODEL_PATH = "~/.napkin-art/models/flux2-klein-base-9b-fp8"
DEFAULT_IMAGE_COMPONENT_PATH = "~/.napkin-art/models/flux2-klein-9b"
MIN_UI_TEXT_SCALE = 0.85
MAX_UI_TEXT_SCALE = 1.40


def clamp_ui_text_scale(value: float) -> float:
    return max(MIN_UI_TEXT_SCALE, min(MAX_UI_TEXT_SCALE, float(value)))


def napkin_art_home() -> Path:
    return Path(os.environ.get("NAPKIN_ART_HOME", Path.home() / ".napkin-art")).expanduser()


def global_config_path() -> Path:
    return napkin_art_home() / "models.json"


@dataclass
class LlmConfig:
    backend: str = "llama_cpp"
    model_path: str = "~/.napkin-art/models/llm/Qwen3-30B-A3B-Q4_K_M.gguf"
    n_ctx: int = 32768
    n_gpu_layers: int = -1

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LlmConfig":
        data = data or {}
        return cls(
            backend=str(data.get("backend", cls.backend)),
            model_path=str(data.get("model_path", cls.model_path)),
            n_ctx=int(data.get("n_ctx", cls.n_ctx)),
            n_gpu_layers=int(data.get("n_gpu_layers", cls.n_gpu_layers)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
        }


@dataclass(frozen=True)
class LlmModelPreset:
    key: str
    label: str
    backend: str
    model_path: str
    n_ctx: int
    n_gpu_layers: int

    def to_config(self) -> LlmConfig:
        return LlmConfig(
            backend=self.backend,
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
        )


@dataclass
class ImageBackendConfig:
    type: str = "flux_local"
    model_path: str | None = "~/.napkin-art/models/flux1-dev"
    transformer_path: str | None = None
    endpoint_url: str | None = None
    api_key: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ImageBackendConfig":
        data = data or {}
        return cls(
            type=str(data.get("type", cls.type)),
            model_path=data.get("model_path", cls.model_path),
            transformer_path=data.get("transformer_path", cls.transformer_path),
            endpoint_url=data.get("endpoint_url"),
            api_key=data.get("api_key"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "type": self.type,
            "model_path": self.model_path,
            "transformer_path": self.transformer_path,
            "endpoint_url": self.endpoint_url,
            "api_key": self.api_key,
        }
        return {key: value for key, value in payload.items() if value is not None}


@dataclass
class UiConfig:
    text_scale: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "UiConfig":
        data = data or {}
        return cls(text_scale=clamp_ui_text_scale(float(data.get("text_scale", 1.0))))

    def to_dict(self) -> dict[str, Any]:
        return {"text_scale": clamp_ui_text_scale(self.text_scale)}


@dataclass(frozen=True)
class ImageModelPreset:
    key: str
    label: str
    backend_type: str
    model_path: str
    transformer_path: str | None = None

    def to_config(self) -> ImageBackendConfig:
        return ImageBackendConfig(
            type=self.backend_type,
            model_path=self.model_path,
            transformer_path=self.transformer_path,
        )


@dataclass(frozen=True)
class ImageQualityPreset:
    key: str
    label: str
    model_preset_key: str
    description: str


@dataclass(frozen=True)
class GenerationPipelinePreset:
    """A tested, indivisible text-and-image model stack.

    The individual preset keys remain implementation details so existing model
    loaders and configuration files stay compatible.  User-facing selection is
    intentionally made at this paired-pipeline level.
    """

    key: str
    label: str
    llm_preset_key: str
    image_model_preset_key: str
    quality_key: str
    description: str
    hardware: str
    capabilities: tuple[str, ...]
    health_test_steps: int


LLM_MODEL_PRESETS: tuple[LlmModelPreset, ...] = (
    LlmModelPreset(
        key="flux2-qwen3-8b-shared",
        label="FLUX.2 Qwen3 8B native FP8 shared",
        backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
        model_path="~/.napkin-art/models/flux2-klein-9b",
        n_ctx=16384,
        n_gpu_layers=-1,
    ),
    LlmModelPreset(
        key="flux2-qwen3-4b-shared-int8",
        label="FLUX.2 Qwen3 4B Quanto INT8 shared",
        backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
        model_path="~/.napkin-art/models/flux2-klein-4b-int8",
        n_ctx=4096,
        n_gpu_layers=-1,
    ),
    LlmModelPreset(
        key="qwen2.5-0.5b-q2",
        label="Qwen 2.5 0.5B GGUF Q2",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/qwen2.5-0.5b-instruct-q2_k.gguf",
        n_ctx=2048,
        n_gpu_layers=0,
    ),
    LlmModelPreset(
        key="qwen3-0.6b-q8",
        label="Qwen 3 0.6B GGUF Q8",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/Qwen3-0.6B-Q8_0.gguf",
        n_ctx=4096,
        n_gpu_layers=0,
    ),
    LlmModelPreset(
        key="qwen2.5-1.5b-q4_k_m",
        label="Qwen 2.5 1.5B GGUF Q4_K_M",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        n_ctx=4096,
        n_gpu_layers=0,
    ),
    LlmModelPreset(
        key="qwen2.5-3b-q4_k_m",
        label="Qwen 2.5 3B GGUF Q4_K_M",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
        n_ctx=4096,
        n_gpu_layers=0,
    ),
    LlmModelPreset(
        key="qwen2.5-3b-q4_k_m-gpu",
        label="Qwen 2.5 3B GGUF Q4_K_M GPU",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
        n_ctx=4096,
        n_gpu_layers=-1,
    ),
    LlmModelPreset(
        key="qwen3-30b-a3b-q4_k_m-gpu",
        label="Qwen 3 30B-A3B GGUF Q4_K_M GPU",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/Qwen3-30B-A3B-Q4_K_M.gguf",
        n_ctx=32768,
        n_gpu_layers=-1,
    ),
    LlmModelPreset(
        key="qwen2.5-7b-q3_k_m",
        label="Qwen 2.5 7B GGUF Q3_K_M",
        backend="llama_cpp",
        model_path="~/.napkin-art/models/llm/qwen2.5-7b-instruct-q3_k_m.gguf",
        n_ctx=4096,
        n_gpu_layers=0,
    ),
    LlmModelPreset(
        key="qwen2.5-7b-hf",
        label="Qwen 2.5 7B Transformers",
        backend="transformers",
        model_path="~/.napkin-art/models/llm/qwen2.5-7b-instruct",
        n_ctx=4096,
        n_gpu_layers=0,
    ),
)


IMAGE_MODEL_PRESETS: tuple[ImageModelPreset, ...] = (
    ImageModelPreset(
        key="sd-tiny",
        label="Tiny SD smoke test",
        backend_type="sd_local",
        model_path="~/.napkin-art/models/sd/segmind-tiny-sd",
    ),
    ImageModelPreset(
        key="illustrious-xl-v2",
        label="Illustrious XL v2.0 Stable (SDXL)",
        backend_type="sdxl_local",
        model_path="~/.napkin-art/models/sdxl/Illustrious-XL-v2.0.safetensors",
    ),
    ImageModelPreset(
        key="flux1-schnell-qint8",
        label="FLUX.1 Schnell qint8 transformer",
        backend_type="flux_local",
        model_path="~/.napkin-art/models/flux1-schnell",
        transformer_path="~/.napkin-art/models/flux1-schnell-transformer-qint8",
    ),
    ImageModelPreset(
        key="flux1-schnell-full",
        label="FLUX.1 Schnell full transformer",
        backend_type="flux_local",
        model_path="~/.napkin-art/models/flux1-schnell",
    ),
    ImageModelPreset(
        key="flux2-klein-9b",
        label="FLUX.2 Klein 9B",
        backend_type="flux2_klein_local",
        model_path="~/.napkin-art/models/flux2-klein-9b",
    ),
    ImageModelPreset(
        key="flux2-klein-base-9b",
        label="FLUX.2 Klein Base 9B (LoRA)",
        backend_type="flux2_klein_base_local",
        model_path="~/.napkin-art/models/flux2-klein-base-9b",
        transformer_path="~/.napkin-art/models/flux2-klein-9b",
    ),
    ImageModelPreset(
        key="flux2-klein-base-9b-shared-qwen",
        label="FLUX.2 Klein Base 9B FP8 + shared Qwen native FP8",
        backend_type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
        model_path="~/.napkin-art/models/flux2-klein-base-9b-fp8",
        transformer_path="~/.napkin-art/models/flux2-klein-9b",
    ),
    ImageModelPreset(
        key="flux2-klein-4b-int8",
        label="FLUX.2 Klein 4B INT8 + shared Qwen INT8",
        backend_type=SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND,
        model_path="~/.napkin-art/models/flux2-klein-4b-int8",
        transformer_path="~/.napkin-art/models/flux2-klein-4b-components",
    ),
    ImageModelPreset(
        key="flux2-klein-layerwise-fp8",
        label="FLUX.2 Klein layerwise FP8 folder",
        backend_type="flux2_klein_layerwise_fp8_local",
        model_path="~/.napkin-art/models/flux2-klein-9b",
    ),
    ImageModelPreset(
        key="flux2-klein-fp8",
        label="FLUX.2 Klein FP8 .safetensors checkpoint",
        backend_type="flux2_klein_fp8_local",
        model_path="~/.napkin-art/models/flux2-klein-9b-fp8",
    ),
    ImageModelPreset(
        key="flux2-klein-kv-fp8",
        label="FLUX.2 Klein KV FP8 .safetensors checkpoint",
        backend_type="flux2_klein_kv_fp8_local",
        model_path="~/.napkin-art/models/flux2-klein-9b-kv-fp8",
    ),
    ImageModelPreset(
        key="flux2-klein-qint8",
        label="FLUX.2 Klein qint8 local",
        backend_type="flux2_klein_qint8_local",
        model_path="~/.napkin-art/models/flux2-klein-kv-qint8-offload",
    ),
)


IMAGE_QUALITY_PRESETS: tuple[ImageQualityPreset, ...] = (
    ImageQualityPreset(
        key="low",
        label="Low",
        model_preset_key="flux2-klein-4b-int8",
        description="Resident distilled 4B INT8 and shared Qwen INT8 for 12-16 GB consumer GPUs.",
    ),
    ImageQualityPreset(
        key="high",
        label="High",
        model_preset_key="flux2-klein-base-9b-shared-qwen",
        description="Resident FP8 9B Base and shared Qwen with CFG, configurable steps, and LoRA fidelity.",
    ),
)


GENERATION_PIPELINE_PRESETS: tuple[GenerationPipelinePreset, ...] = (
    GenerationPipelinePreset(
        key="flux2-klein-base-9b-qwen3-8b-fp8",
        label="High - FLUX.2 Base 9B + Qwen3 8B",
        llm_preset_key="flux2-qwen3-8b-shared",
        image_model_preset_key="flux2-klein-base-9b-shared-qwen",
        quality_key="high",
        description=(
            "Undistilled FP8 image generation paired with a resident native-FP8 Qwen3 text model."
        ),
        hardware="32 GB-class GPU recommended",
        capabilities=("16K text context", "CFG", "LoRA/LoKr", "portrait references"),
        health_test_steps=8,
    ),
    GenerationPipelinePreset(
        key="flux2-klein-4b-qwen3-4b-int8",
        label="Low - FLUX.2 4B + Qwen3 4B",
        llm_preset_key="flux2-qwen3-4b-shared-int8",
        image_model_preset_key="flux2-klein-4b-int8",
        quality_key="low",
        description="Distilled INT8 image generation paired with its resident INT8 Qwen3 text model.",
        hardware="12-16 GB GPU; conservative resolutions on 12 GB",
        capabilities=("4K text context", "few-step generation", "portrait references"),
        health_test_steps=4,
    ),
)


def _normalized_path(value: str | None) -> str:
    if not value:
        return ""
    return str(Path(value).expanduser()).casefold()


def shared_flux2_qwen_component_path(image_backend: ImageBackendConfig) -> str | None:
    """Return the folder containing the Qwen instance shared by an image backend."""
    if image_backend.type == SHARED_FLUX2_QWEN_IMAGE_BACKEND:
        return image_backend.transformer_path
    if image_backend.type == SHARED_FLUX2_QWEN_4B_IMAGE_BACKEND:
        return image_backend.model_path
    return None


def uses_shared_flux2_qwen(llm: LlmConfig, image_backend: ImageBackendConfig) -> bool:
    """Return whether both configs intentionally share one FLUX.2 Qwen runtime."""
    component_path = shared_flux2_qwen_component_path(image_backend)
    return (
        llm.backend == SHARED_FLUX2_QWEN_LLM_BACKEND
        and image_backend.type in SHARED_FLUX2_QWEN_IMAGE_BACKENDS
        and bool(llm.model_path)
        and _normalized_path(llm.model_path) == _normalized_path(component_path)
    )


def get_image_model_preset(key: str) -> ImageModelPreset | None:
    for preset in IMAGE_MODEL_PRESETS:
        if preset.key == key:
            return preset
    return None


def get_llm_model_preset(key: str) -> LlmModelPreset | None:
    for preset in LLM_MODEL_PRESETS:
        if preset.key == key:
            return preset
    return None


def get_generation_pipeline_preset(key: str) -> GenerationPipelinePreset | None:
    for preset in GENERATION_PIPELINE_PRESETS:
        if preset.key == key:
            return preset
    return None


def generation_pipeline_configs(
    preset: GenerationPipelinePreset,
) -> tuple[LlmConfig, ImageBackendConfig]:
    llm_preset = get_llm_model_preset(preset.llm_preset_key)
    image_preset = get_image_model_preset(preset.image_model_preset_key)
    if llm_preset is None or image_preset is None:
        raise ValueError(f"Generation pipeline '{preset.key}' refers to a missing component preset.")
    return llm_preset.to_config(), image_preset.to_config()


def get_image_quality_preset(key: str) -> ImageQualityPreset | None:
    for preset in IMAGE_QUALITY_PRESETS:
        if preset.key == key:
            return preset
    return None


def find_llm_preset(config: LlmConfig) -> LlmModelPreset | None:
    model_path = _normalized_path(config.model_path)
    for preset in LLM_MODEL_PRESETS:
        if (
            preset.backend == config.backend
            and _normalized_path(preset.model_path) == model_path
            and preset.n_ctx == config.n_ctx
            and preset.n_gpu_layers == config.n_gpu_layers
        ):
            return preset
    return None


def find_image_model_preset(config: ImageBackendConfig) -> ImageModelPreset | None:
    model_path = _normalized_path(config.model_path)
    transformer_path = _normalized_path(config.transformer_path)
    for preset in IMAGE_MODEL_PRESETS:
        if (
            preset.backend_type == config.type
            and _normalized_path(preset.model_path) == model_path
            and _normalized_path(preset.transformer_path) == transformer_path
        ):
            return preset
    return None


def find_image_quality_preset(config: ImageBackendConfig) -> ImageQualityPreset | None:
    image_preset = find_image_model_preset(config)
    if image_preset is None:
        return None
    for quality in IMAGE_QUALITY_PRESETS:
        if quality.model_preset_key == image_preset.key:
            return quality
    return None


def find_generation_pipeline_preset(
    llm: LlmConfig,
    image_backend: ImageBackendConfig,
) -> GenerationPipelinePreset | None:
    for preset in GENERATION_PIPELINE_PRESETS:
        preset_llm, preset_image = generation_pipeline_configs(preset)
        if (
            preset_llm.backend == llm.backend
            and _normalized_path(preset_llm.model_path) == _normalized_path(llm.model_path)
            and preset_llm.n_ctx == llm.n_ctx
            and preset_llm.n_gpu_layers == llm.n_gpu_layers
            and preset_image.type == image_backend.type
            and _normalized_path(preset_image.model_path) == _normalized_path(image_backend.model_path)
            and _normalized_path(preset_image.transformer_path)
            == _normalized_path(image_backend.transformer_path)
        ):
            return preset
    return None


def default_shared_llm_config() -> LlmConfig:
    return LlmConfig(
        backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
        model_path=DEFAULT_LLM_MODEL_PATH,
        n_ctx=16384,
        n_gpu_layers=-1,
    )


def default_shared_image_backend_config() -> ImageBackendConfig:
    return ImageBackendConfig(
        type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
        model_path=DEFAULT_IMAGE_MODEL_PATH,
        transformer_path=DEFAULT_IMAGE_COMPONENT_PATH,
    )


@dataclass
class GlobalConfig:
    llm: LlmConfig = field(default_factory=default_shared_llm_config)
    image_backend: ImageBackendConfig = field(default_factory=default_shared_image_backend_config)
    pipeline_key: str | None = None
    ui: UiConfig = field(default_factory=UiConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GlobalConfig":
        data = data or {}
        llm = LlmConfig.from_dict(data["llm"]) if "llm" in data else default_shared_llm_config()
        image_backend = (
            ImageBackendConfig.from_dict(data["image_backend"])
            if "image_backend" in data
            else default_shared_image_backend_config()
        )
        declared_pipeline = str(data.get("pipeline_key") or "").strip() or None
        matched_pipeline = find_generation_pipeline_preset(llm, image_backend)
        pipeline_key = (
            declared_pipeline
            if matched_pipeline is not None and declared_pipeline == matched_pipeline.key
            else matched_pipeline.key if matched_pipeline is not None else None
        )
        return cls(
            llm=llm,
            image_backend=image_backend,
            pipeline_key=pipeline_key,
            ui=UiConfig.from_dict(data.get("ui")),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "llm": self.llm.to_dict(),
            "image_backend": self.image_backend.to_dict(),
            "ui": self.ui.to_dict(),
        }
        if self.pipeline_key:
            payload["pipeline_key"] = self.pipeline_key
        return payload


def load_global_config() -> GlobalConfig:
    path = global_config_path()
    if not path.exists():
        return GlobalConfig()
    with path.open("r", encoding="utf-8-sig") as handle:
        return GlobalConfig.from_dict(json.load(handle))


def save_global_config(config: GlobalConfig) -> None:
    path = global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")

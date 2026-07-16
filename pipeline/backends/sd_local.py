from __future__ import annotations

from pathlib import Path
import re

from PIL import Image

from models.config import ImageBackendConfig, global_config_path, napkin_art_home
from pipeline.image_backend import ImageBackend, ImageRequest, emit_image_progress, validate_generated_image
from pipeline.lora_weights import lora_payload_for_diffusers


def _diffusers_pipeline_class(is_sdxl: bool) -> object:
    try:
        if is_sdxl:
            from diffusers import StableDiffusionXLPipeline

            return StableDiffusionXLPipeline
        from diffusers import StableDiffusionPipeline

        return StableDiffusionPipeline
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Local SD dependencies are missing or incompatible. Run `python launcher/bootstrap.py` from this repo, "
            f"then retry. Import error: {exc}"
        ) from exc


class StableDiffusionLocalBackend(ImageBackend):
    def __init__(self, config: ImageBackendConfig) -> None:
        self.config = config
        self.pipe = None
        self.device = "cpu"
        self._active_lora_signature: tuple[tuple[str, str, str, float], ...] = ()
        self._active_lora_metadata: list[dict[str, object]] = []

    def _is_sdxl(self) -> bool:
        return self.config.type == "sdxl_local"

    def _model_label(self) -> str:
        return "SDXL" if self._is_sdxl() else "Stable Diffusion"

    def _sdxl_single_file_config_path(self, model_path: Path) -> Path:
        candidates = [
            model_path.parent / "sdxl-base-config",
            napkin_art_home() / "models" / "sdxl" / "sdxl-base-config",
        ]
        for candidate in candidates:
            if (candidate / "model_index.json").is_file():
                return candidate
        raise FileNotFoundError(
            "SDXL single-file checkpoints require local Diffusers config files. "
            f"Expected {candidates[0] / 'model_index.json'}. "
            "Run `python scripts/download_models.py --skip-llm --image-backend illustrious-xl-v2`."
        )

    def load(self) -> None:
        if self.pipe is not None:
            return
        model_path = Path(self.config.model_path or "").expanduser()
        if not model_path.exists():
            raise FileNotFoundError(
                f"{self._model_label()} model not found: {model_path}. "
                f"Run `python scripts/download_models.py --skip-llm` or set image_backend.model_path in {global_config_path()}."
            )
        is_single_file = model_path.is_file()
        if is_single_file and (not self._is_sdxl() or model_path.suffix.lower() != ".safetensors"):
            raise FileNotFoundError(
                f"{self._model_label()} model path is not a supported Diffusers folder: {model_path}. "
                "Use a folder with model_index.json."
            )
        if not is_single_file and not (model_path / "model_index.json").is_file():
            raise FileNotFoundError(
                f"{self._model_label()} model folder is incomplete: {model_path} is missing model_index.json. "
                "Delete the folder and rerun `python scripts/download_models.py --skip-llm`."
            )

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Local SD dependency torch is missing. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU-only image generation is enabled, but PyTorch does not see a CUDA/ROCm GPU. "
                "Napkin Art will not fall back to CPU image generation."
            )

        single_file_config: Path | None = None
        if is_single_file and self._is_sdxl():
            single_file_config = self._sdxl_single_file_config_path(model_path)

        pipeline_cls = _diffusers_pipeline_class(self._is_sdxl())

        self.device = "cuda"
        dtype = torch.float16
        try:
            if is_single_file:
                pipe_kwargs = {
                    "torch_dtype": dtype,
                    "use_safetensors": True,
                    "local_files_only": True,
                }
                if single_file_config is not None:
                    pipe_kwargs["config"] = str(single_file_config)
                self.pipe = pipeline_cls.from_single_file(
                    str(model_path),
                    **pipe_kwargs,
                )
            elif self._is_sdxl():
                self.pipe = pipeline_cls.from_pretrained(
                    str(model_path),
                    torch_dtype=dtype,
                    local_files_only=True,
                )
            else:
                self.pipe = pipeline_cls.from_pretrained(
                    str(model_path),
                    torch_dtype=dtype,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=True,
                )
        except ImportError as exc:
            raise RuntimeError(
                "Local SD dependencies are incomplete. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc
        self.pipe = self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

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

    def _ensure_lora_adapters(self, loras_active: list[dict[str, object]]) -> list[dict[str, object]]:
        assert self.pipe is not None
        signature = self._lora_signature(loras_active)
        if not signature:
            self._clear_lora_adapters()
            return []
        if self._active_lora_signature == signature:
            return list(self._active_lora_metadata)
        if not hasattr(self.pipe, "load_lora_weights") or not hasattr(self.pipe, "set_adapters"):
            raise RuntimeError("Current Stable Diffusion pipeline does not support LoRA adapters.")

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

            lora_payload, load_info = lora_payload_for_diffusers(path, torch.float16)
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
        return list(metadata)

    def unload(self) -> None:
        self.pipe = None
        self._active_lora_signature = ()
        self._active_lora_metadata = []

    def generate(self, request: ImageRequest) -> Image.Image:
        emit_image_progress(request.progress_callback, "load", f"Loading {self._model_label()}")
        self.load()
        assert self.pipe is not None
        import torch

        generator = torch.Generator(device=self.device).manual_seed(request.seed)
        lora_metadata = self._ensure_lora_adapters(request.loras_active)
        emit_image_progress(request.progress_callback, "denoise", "Starting denoise", current=0, total=request.steps)

        def on_step_end(pipe: object, step_index: int, timestep: object, callback_kwargs: dict[str, object]) -> dict[str, object]:
            current = int(step_index) + 1
            label = "Finalizing image" if current >= request.steps else "Denoising image"
            phase = "finalize" if current >= request.steps else "denoise"
            emit_image_progress(
                request.progress_callback,
                phase,
                label,
                current=current,
                total=request.steps,
                detail=f"step {current} of {request.steps}",
            )
            return callback_kwargs

        pipe_kwargs = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "width": request.width,
            "height": request.height,
            "num_inference_steps": request.steps,
            "guidance_scale": request.cfg_scale,
            "generator": generator,
        }
        try:
            import inspect

            parameters = inspect.signature(self.pipe.__call__).parameters
            if "callback_on_step_end" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            ):
                pipe_kwargs["callback_on_step_end"] = on_step_end
        except (TypeError, ValueError):
            pass
        try:
            image = self.pipe(**pipe_kwargs).images[0]
        except TypeError as exc:
            if "callback_on_step_end" not in str(exc):
                raise
            pipe_kwargs.pop("callback_on_step_end", None)
            image = self.pipe(**pipe_kwargs).images[0]
        emit_image_progress(request.progress_callback, "finalize", "Checking image")
        image_stats = validate_generated_image(image, self._model_label())
        if request.output_path is not None:
            emit_image_progress(request.progress_callback, "save", "Writing image file")
            request.output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(request.output_path)
        self.last_metadata = {
            "backend": self.config.type,
            "device": self.device,
            "model_family": "sdxl" if self._is_sdxl() else "sd",
            "loras_active": lora_metadata,
            "image_stats": image_stats,
        }
        emit_image_progress(request.progress_callback, "done", "Preview ready", current=request.steps, total=request.steps)
        return image

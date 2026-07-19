from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import shutil
import threading
import uuid
from typing import Callable

from bible.project import GENERIC_NEGATIVE_PROMPT
from models.config import (
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    global_config_path,
    uses_shared_flux2_qwen,
)
from pipeline.backends.flux_local import FluxLocalBackend
from pipeline.backends.sd_local import StableDiffusionLocalBackend
from pipeline.generation_lock import image_generation_lock as _file_image_generation_lock
from pipeline.image_backend import ImageBackend, ImageRequest, ProgressCallback, capped_flux_steps, emit_image_progress
from pipeline.model_lifecycle import runtime_config as load_global_config


FLUX_BACKEND_TYPES = {
    "flux_local",
    "flux2_klein_local",
    "flux2_klein_base_local",
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    "flux2_klein_layerwise_fp8_local",
    "flux2_klein_fp8_local",
    "flux2_klein_kv_fp8_local",
    "flux2_klein_qint8_local",
    "flux2_klein_4b_int8_local",
}
FLUX_REFERENCE_BACKEND_TYPES = FLUX_BACKEND_TYPES - {"flux_local"}

FLUX_HUMAN_ANATOMY_PROMPT = (
    "Render exactly the described number of people as distinct complete bodies with coherent human anatomy. "
    "Keep every limb correctly connected to its owner, bend every visible joint naturally, and preserve the described "
    "pose, handedness, action, gaze, and weight-bearing support. Make every visible hand meet its intended person, "
    "surface, or prop with clear physically plausible contact."
)

HUMAN_SCENE_MARKERS = re.compile(
    r"\b(man|men|woman|women|person|people|girl|boy|child|children|adult|couple|wife|husband|"
    r"mother|father|body|bodies|face|faces|hand|hands|arm|arms|leg|legs|gaze|posture|his|her)\b",
    flags=re.IGNORECASE,
)

_CACHED_BACKEND: ImageBackend | None = None
_CACHED_SIGNATURE: tuple[str, str, str, str, str] | None = None
_LAST_BACKEND_METADATA: dict[str, object] = {}
_PROCESS_LOCK = threading.RLock()


def _backend_signature(config: ImageBackendConfig) -> tuple[str, str, str, str, str]:
    model_path = str(Path(config.model_path or "").expanduser())
    transformer_path = str(Path(config.transformer_path or "").expanduser()) if config.transformer_path else ""
    return (config.type, model_path, transformer_path, str(config.endpoint_url or ""), str(config.api_key or ""))


def reset_backend_cache(*, force: bool = False) -> bool:
    global _CACHED_BACKEND, _CACHED_SIGNATURE, _LAST_BACKEND_METADATA
    if force:
        from pipeline.model_lifecycle import model_shutdown_is_in_progress

        if not model_shutdown_is_in_progress():
            raise RuntimeError("Forced image-model release is reserved for application shutdown.")
    if not force:
        from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

        if shared_pipeline_cache_is_protected():
            return False
    if _CACHED_BACKEND is not None:
        _CACHED_BACKEND.unload()
    _CACHED_BACKEND = None
    _CACHED_SIGNATURE = None
    _LAST_BACKEND_METADATA = {}
    return True


def get_last_backend_metadata() -> dict[str, object]:
    return dict(_LAST_BACKEND_METADATA)


def backend_cache_is_loaded(config: ImageBackendConfig | None = None) -> bool:
    if _CACHED_BACKEND is None:
        return False
    if config is not None and _CACHED_SIGNATURE != _backend_signature(config):
        return False
    if hasattr(_CACHED_BACKEND, "is_loaded"):
        return bool(getattr(_CACHED_BACKEND, "is_loaded"))
    return getattr(_CACHED_BACKEND, "pipe", None) is not None


def preload_shared_flux2_qwen_pipeline(
    config: GlobalConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> bool:
    """Eagerly load both consumers of the paired Qwen/FLUX runtime.

    Other model combinations remain lazy.  The image pipeline is loaded first;
    constructing the cached text wrapper then reuses the exact Qwen model and
    tokenizer already attached to that pipeline.
    """
    config = config or load_global_config()
    if not uses_shared_flux2_qwen(config.llm, config.image_backend):
        return False

    with _PROCESS_LOCK:
        emit_image_progress(progress_callback, "startup", "Loading combined Qwen and FLUX pipeline")
        backend = _image_backend(config.image_backend)
        previous_progress_callback = getattr(backend, "_progress_callback", None)
        if hasattr(backend, "_progress_callback"):
            setattr(backend, "_progress_callback", progress_callback)
        try:
            backend.load()
        finally:
            if hasattr(backend, "_progress_callback"):
                setattr(backend, "_progress_callback", previous_progress_callback)

        # Keep the text-facing wrapper warm as well as the Diffusers pipeline.
        # This import is local to avoid a generation <-> LLM module cycle.
        from pipeline.llm import cached_text_llm

        emit_image_progress(progress_callback, "startup", "Connecting shared text inference")
        text_llm = cached_text_llm(config.llm)
        text_llm.load()
        emit_image_progress(progress_callback, "startup", "Combined model ready", current=1, total=1)
    return True


def _make_backend(config: ImageBackendConfig) -> ImageBackend:
    if config.type in {"sd_local", "sdxl_local"}:
        return StableDiffusionLocalBackend(config)
    if config.type in FLUX_BACKEND_TYPES:
        return FluxLocalBackend(config)
    raise ValueError(
        f"Unsupported image backend: {config.type}. "
        "Napkin Art's current local preview path supports image_backend.type='sd_local', 'sdxl_local', "
        "'flux_local', 'flux2_klein_local', 'flux2_klein_base_local', "
        "'flux2_klein_base_shared_qwen_local', 'flux2_klein_layerwise_fp8_local', "
        "'flux2_klein_fp8_local', "
        "'flux2_klein_kv_fp8_local', 'flux2_klein_qint8_local', or 'flux2_klein_4b_int8_local'. "
        f"Run `python scripts/download_models.py` or edit {global_config_path()}."
    )


def _image_backend(config: ImageBackendConfig) -> ImageBackend:
    global _CACHED_BACKEND, _CACHED_SIGNATURE
    from pipeline.model_lifecycle import require_shared_pipeline_ready, shared_pipeline_cache_is_protected

    require_shared_pipeline_ready(image_backend=config)
    signature = _backend_signature(config)
    if _CACHED_BACKEND is None:
        _CACHED_BACKEND = _make_backend(config)
        _CACHED_SIGNATURE = signature
    elif _CACHED_SIGNATURE != signature:
        if not reset_backend_cache() and shared_pipeline_cache_is_protected():
            raise RuntimeError("The startup-loaded shared image pipeline cannot be replaced before app shutdown.")
        _CACHED_BACKEND = _make_backend(config)
        _CACHED_SIGNATURE = signature
    return _CACHED_BACKEND


@contextmanager
def image_generation_lock(
    timeout_seconds: float = 1800.0,
    wait_callback: Callable[[float], None] | None = None,
) -> object:
    with _PROCESS_LOCK:
        with _file_image_generation_lock(
            timeout_seconds=timeout_seconds,
            wait_callback=wait_callback,
            root=Path(__file__).resolve().parents[1],
        ):
            yield


def _atomic_promote_image(temp_path: Path, output_path: Path) -> None:
    if not temp_path.exists():
        raise FileNotFoundError(f"Image backend did not create its output file: {temp_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        temp_path.replace(output_path)
    except OSError:
        shutil.copy2(temp_path, output_path)
        temp_path.unlink(missing_ok=True)


def _temp_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")


def _default_cfg_scale(backend_type: str, is_flux: bool) -> float:
    if backend_type == "flux2_klein_4b_int8_local":
        return 0.0
    if backend_type in {"flux2_klein_base_local", SHARED_FLUX2_QWEN_IMAGE_BACKEND}:
        return 5.0
    if backend_type.startswith("flux2_klein"):
        return 1.0
    if is_flux:
        return 0.0
    return 1.0


def combine_negative_prompts(*prompts: str) -> str:
    phrases: list[str] = []
    seen: set[str] = set()
    for prompt in prompts:
        for phrase in str(prompt or "").split(","):
            cleaned = " ".join(phrase.strip(" .;:").split())
            key = cleaned.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            phrases.append(cleaned)
    return ", ".join(phrases)


def effective_prompt_for_backend(prompt: str, backend_type: str, *, has_people: bool = False) -> str:
    """Add affirmative anatomy constraints where FLUX cannot consume negative-prompt text."""
    cleaned = " ".join(str(prompt or "").split()).strip()
    if "identity reference portrait" in cleaned.lower():
        return cleaned
    if backend_type not in FLUX_BACKEND_TYPES or not (has_people or HUMAN_SCENE_MARKERS.search(cleaned)):
        return cleaned
    if "correctly connected to its owner" in cleaned.lower() or "correctly connected limbs" in cleaned.lower():
        return cleaned
    separator = " " if cleaned.endswith((".", "!", "?")) else ". "
    return f"{cleaned}{separator}{FLUX_HUMAN_ANATOMY_PROMPT}"


def prompt_with_identity_references(prompt: str, labels: list[str]) -> str:
    """Tell FLUX.2 which recurring identity each ordered reference image represents."""
    cleaned = " ".join(str(prompt or "").split()).strip()
    usable_labels = [" ".join(str(label).split()).strip() for label in labels if str(label).strip()]
    if not usable_labels:
        return cleaned
    anchors = " ".join(
        f"Reference image {index} depicts {label}."
        for index, label in enumerate(usable_labels, start=1)
    )
    return (
        f"{cleaned} {anchors} Preserve each referenced character's facial identity, face shape, hair, "
        "facial makeup, scars, freckles, and other distinctive facial traits while adapting expression, pose, "
        "clothing, lighting, and camera angle to the described scene."
    ).strip()


def _generate_preview_to_file_inprocess(
    prompt: str,
    seed: int,
    output_path: Path,
    width: int = 512,
    height: int = 512,
    steps: int = 16,
    loras_active: list[dict[str, object]] | None = None,
    negative_prompt: str = "",
    reference_image_paths: list[Path] | None = None,
    reference_image_labels: list[str] | None = None,
    config: GlobalConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    sampler: str = "res_multistep",
) -> Path:
    global _LAST_BACKEND_METADATA
    config = config or load_global_config()
    from pipeline.model_lifecycle import require_shared_pipeline_ready

    require_shared_pipeline_ready(config.llm, config.image_backend)
    # Model residency is exclusive. Portraits and other direct image callers
    # may bypass the app task dispatcher, so enforce the transition here too.
    from pipeline.llm import reset_text_llm_cache, text_llm_cache_is_loaded

    if text_llm_cache_is_loaded() and not uses_shared_flux2_qwen(config.llm, config.image_backend):
        emit_image_progress(progress_callback, "llm_release", "Releasing text model before image generation")
        reset_text_llm_cache()
    backend = _image_backend(config.image_backend)
    is_flux = config.image_backend.type in FLUX_BACKEND_TYPES
    references = [Path(path) for path in (reference_image_paths or []) if Path(path).is_file()]
    labels = list(reference_image_labels or [])[: len(references)]
    if references and config.image_backend.type not in FLUX_REFERENCE_BACKEND_TYPES:
        raise RuntimeError(
            "Recurring-character portrait anchoring requires a FLUX.2 Klein image backend; "
            f"the configured backend is '{config.image_backend.type}'."
        )
    effective_prompt = effective_prompt_for_backend(prompt, config.image_backend.type)
    if references:
        effective_prompt = prompt_with_identity_references(effective_prompt, labels)
    cfg_scale = _default_cfg_scale(config.image_backend.type, is_flux)
    requested_steps = capped_flux_steps(steps) if is_flux else steps
    temp_path = _temp_output_path(output_path)

    def emit_lock_wait(elapsed: float) -> None:
        emit_image_progress(
            progress_callback,
            "lock",
            "Waiting for image slot",
            detail=f"waiting {elapsed:.0f}s",
        )

    emit_image_progress(progress_callback, "lock", "Waiting for image slot")
    with image_generation_lock(wait_callback=emit_lock_wait):
        try:
            emit_image_progress(progress_callback, "prepare", "Preparing image backend")
            backend.generate(
                ImageRequest(
                    prompt=effective_prompt,
                    negative_prompt=(
                        "" if is_flux else combine_negative_prompts(GENERIC_NEGATIVE_PROMPT, negative_prompt)
                    ),
                    width=width,
                    height=height,
                    steps=requested_steps,
                    cfg_scale=cfg_scale,
                    seed=seed,
                    sampler=sampler,
                    loras_active=list(loras_active or []),
                    reference_image_paths=references,
                    reference_image_labels=labels,
                    output_path=temp_path,
                    progress_callback=progress_callback,
                )
            )
            emit_image_progress(progress_callback, "save", "Saving preview")
            _atomic_promote_image(temp_path, output_path)
            emit_image_progress(progress_callback, "done", "Preview saved", current=1, total=1)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
        metadata = getattr(backend, "last_metadata", None)
    _LAST_BACKEND_METADATA = dict(metadata) if isinstance(metadata, dict) else {"backend": config.image_backend.type}
    _LAST_BACKEND_METADATA["execution"] = "inprocess"
    return output_path


def generate_preview_to_file(
    prompt: str,
    seed: int,
    output_path: Path,
    width: int = 512,
    height: int = 512,
    steps: int = 16,
    loras_active: list[dict[str, object]] | None = None,
    negative_prompt: str = "",
    reference_image_paths: list[Path] | None = None,
    reference_image_labels: list[str] | None = None,
    progress_callback: ProgressCallback | None = None,
    sampler: str = "res_multistep",
) -> Path:
    return _generate_preview_to_file_inprocess(
        prompt=prompt,
        seed=seed,
        output_path=output_path,
        width=width,
        height=height,
        steps=steps,
        loras_active=loras_active,
        negative_prompt=negative_prompt,
        reference_image_paths=reference_image_paths,
        reference_image_labels=reference_image_labels,
        progress_callback=progress_callback,
        sampler=sampler,
    )

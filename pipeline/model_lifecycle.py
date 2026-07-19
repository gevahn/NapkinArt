from __future__ import annotations

from threading import RLock
from typing import Callable

from models.config import GlobalConfig, ImageBackendConfig, LlmConfig, load_global_config, uses_shared_flux2_qwen


_IDLE = "idle"
_CONFIGURED = "configured"
_LOADING = "loading"
_RESIDENT = "resident"
_FAILED = "failed"
_SHUTTING_DOWN = "shutting_down"

_LOCK = RLock()
_STATE = _IDLE
_ACTIVE_CONFIG: GlobalConfig | None = None
_STARTUP_ERROR = ""


def _copy_config(config: GlobalConfig) -> GlobalConfig:
    return GlobalConfig.from_dict(config.to_dict())


def _same_llm(left: LlmConfig, right: LlmConfig) -> bool:
    return left.to_dict() == right.to_dict()


def _same_image_backend(left: ImageBackendConfig, right: ImageBackendConfig) -> bool:
    return left.to_dict() == right.to_dict()


def runtime_config() -> GlobalConfig:
    """Return the immutable configuration selected when this process started."""
    with _LOCK:
        active = _copy_config(_ACTIVE_CONFIG) if _ACTIVE_CONFIG is not None else None
    return active or load_global_config()


def lifecycle_state() -> str:
    with _LOCK:
        return _STATE


def startup_error() -> str:
    with _LOCK:
        return _STARTUP_ERROR


def shared_pipeline_is_managed(
    llm: LlmConfig | None = None,
    image_backend: ImageBackendConfig | None = None,
) -> bool:
    """Return whether the process owns the configured shared pipeline for its lifetime."""
    with _LOCK:
        active = _ACTIVE_CONFIG
        state = _STATE
        if active is None or state in {_IDLE, _CONFIGURED}:
            return False
        if not uses_shared_flux2_qwen(active.llm, active.image_backend):
            return False
        if llm is not None and not _same_llm(llm, active.llm):
            return False
        if image_backend is not None and not _same_image_backend(image_backend, active.image_backend):
            return False
        return True


def shared_pipeline_is_resident() -> bool:
    with _LOCK:
        return _STATE == _RESIDENT and _ACTIVE_CONFIG is not None


def shared_pipeline_cache_is_protected() -> bool:
    """Block all cache mutation between startup loading and process shutdown."""
    with _LOCK:
        active = _ACTIVE_CONFIG
        return bool(
            active is not None
            and uses_shared_flux2_qwen(active.llm, active.image_backend)
            and _STATE in {_LOADING, _RESIDENT, _FAILED}
        )


def model_shutdown_is_in_progress() -> bool:
    with _LOCK:
        return _STATE == _SHUTTING_DOWN


def require_shared_pipeline_ready(
    llm: LlmConfig | None = None,
    image_backend: ImageBackendConfig | None = None,
) -> None:
    """Reject inference that would lazily reload or replace the managed shared pipeline."""
    with _LOCK:
        active = _ACTIVE_CONFIG
        state = _STATE
        error = _STARTUP_ERROR
        if active is None or not uses_shared_flux2_qwen(active.llm, active.image_backend):
            return
        if llm is not None and not _same_llm(llm, active.llm):
            raise RuntimeError("Model settings changed during this session. Restart Napkin Art to use them.")
        if image_backend is not None and not _same_image_backend(image_backend, active.image_backend):
            raise RuntimeError("Model settings changed during this session. Restart Napkin Art to use them.")
        # The startup owner is the only caller while loading; application UI is
        # not entered until this synchronous phase completes.
        if state in {_LOADING, _RESIDENT}:
            return
        if state == _FAILED:
            raise RuntimeError(
                "The shared Qwen/FLUX pipeline failed to load at startup and will not be retried during this "
                f"session. Restart Napkin Art after correcting the problem. {error}"
            )


def start_configured_models(
    config: GlobalConfig | None = None,
    progress_callback: Callable[[object], None] | None = None,
) -> bool:
    """Freeze process configuration and eagerly load the shared pipeline once."""
    global _ACTIVE_CONFIG, _STARTUP_ERROR, _STATE
    selected = _copy_config(config or load_global_config())
    with _LOCK:
        if _STATE != _IDLE:
            if _ACTIVE_CONFIG is not None and _ACTIVE_CONFIG.to_dict() == selected.to_dict():
                return _STATE == _RESIDENT
            raise RuntimeError("Models are already configured for this process. Restart to apply a different preset.")
        _ACTIVE_CONFIG = selected
        _STARTUP_ERROR = ""
        if not uses_shared_flux2_qwen(selected.llm, selected.image_backend):
            _STATE = _CONFIGURED
            return False
        _STATE = _LOADING

    try:
        from pipeline.generation import preload_shared_flux2_qwen_pipeline

        if progress_callback is None:
            loaded = preload_shared_flux2_qwen_pipeline(selected)
        else:
            loaded = preload_shared_flux2_qwen_pipeline(selected, progress_callback=progress_callback)
        if not loaded:
            raise RuntimeError("The startup configuration was not recognized as the paired shared preset.")
    except Exception as exc:
        with _LOCK:
            _STATE = _FAILED
            _STARTUP_ERROR = str(exc)
        raise

    with _LOCK:
        _STATE = _RESIDENT
    return True


def shutdown_models() -> None:
    """Release process-owned model memory. This is the only shared unload owner."""
    global _ACTIVE_CONFIG, _STARTUP_ERROR, _STATE
    with _LOCK:
        if _STATE == _SHUTTING_DOWN:
            return
        _STATE = _SHUTTING_DOWN
    try:
        from pipeline.generation import reset_backend_cache
        from pipeline.llm import reset_text_llm_cache
        from pipeline.flux2_qwen_runtime import reset_shared_flux2_qwen_runtime

        reset_backend_cache(force=True)
        reset_text_llm_cache(force=True)
        reset_shared_flux2_qwen_runtime(force=True)
    finally:
        with _LOCK:
            _ACTIVE_CONFIG = None
            _STARTUP_ERROR = ""
            _STATE = _IDLE

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any


def is_persisted_quanto_checkpoint(path: Path | str) -> bool:
    model_path = Path(path).expanduser()
    return (
        (model_path / "config.json").is_file()
        and (model_path / "model.safetensors").is_file()
        and (model_path / "quanto_qmap.json").is_file()
    )


def quanto_weight_type(path: Path | str) -> str:
    qmap_path = Path(path).expanduser() / "quanto_qmap.json"
    if not qmap_path.is_file():
        return ""
    qmap = json.loads(qmap_path.read_text(encoding="utf-8"))
    weights = {
        str(spec.get("weights", "")).strip().lower()
        for spec in qmap.values()
        if isinstance(spec, dict) and spec.get("weights")
    }
    if len(weights) == 1:
        return next(iter(weights)).removeprefix("q")
    return "quanto"


def load_persisted_quanto_model(
    model_class: Any,
    path: Path | str,
    *,
    device: str,
) -> Any:
    """Load an Optimum Quanto checkpoint without recreating full-precision weights."""

    model_path = Path(path).expanduser()
    if not is_persisted_quanto_checkpoint(model_path):
        raise FileNotFoundError(
            f"Persisted Quanto checkpoint is incomplete: {model_path}. Expected config.json, "
            "model.safetensors, and quanto_qmap.json."
        )

    try:
        from accelerate import init_empty_weights
        from optimum.quanto import requantize
        from safetensors.torch import load_file
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError(
            "Persisted Quanto checkpoints require Accelerate, Transformers, safetensors, and optimum-quanto."
        ) from exc

    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    with init_empty_weights():
        model = model_class(config)

    qmap = json.loads((model_path / "quanto_qmap.json").read_text(encoding="utf-8"))
    state_dict = load_file(str(model_path / "model.safetensors"), device="cpu")
    try:
        requantize(model, state_dict=state_dict, quantization_map=qmap)
    finally:
        del state_dict
        gc.collect()

    if hasattr(model, "eval"):
        model.eval()
    return model.to(device)

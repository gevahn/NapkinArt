from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageStat


DEFAULT_FLUX_MAX_STEPS = 50
ProgressCallback = Callable[["ImageProgress"], None]


class ImageValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ImageProgress:
    phase: str
    label: str
    current: int | None = None
    total: int | None = None
    detail: str = ""

    @property
    def fraction(self) -> float | None:
        if self.current is None or self.total is None or self.total <= 0:
            return None
        return max(0.0, min(float(self.current) / float(self.total), 1.0))


def emit_image_progress(
    callback: ProgressCallback | None,
    phase: str,
    label: str,
    *,
    current: int | None = None,
    total: int | None = None,
    detail: str = "",
) -> None:
    if callback is None:
        return
    try:
        callback(ImageProgress(phase=phase, label=label, current=current, total=total, detail=detail))
    except Exception:
        pass


def flux_max_steps() -> int:
    raw = os.environ.get("NAPKIN_ART_MAX_FLUX_STEPS", "").strip()
    if not raw:
        return DEFAULT_FLUX_MAX_STEPS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_FLUX_MAX_STEPS


def capped_flux_steps(steps: int) -> int:
    try:
        requested = int(steps)
    except (TypeError, ValueError):
        requested = 1
    return max(1, min(requested, flux_max_steps()))


def image_quality_stats(image: Image.Image) -> dict[str, object]:
    rgb = image.convert("RGB")
    extrema = rgb.getextrema()
    stat = ImageStat.Stat(rgb)
    lows = [int(channel[0]) for channel in extrema]
    highs = [int(channel[1]) for channel in extrema]
    spans = [high - low for low, high in zip(lows, highs)]
    return {
        "mode": image.mode,
        "size": image.size,
        "extrema": extrema,
        "mean": [round(float(value), 3) for value in stat.mean],
        "min_value": min(lows),
        "max_value": max(highs),
        "max_channel_span": max(spans),
    }


def validate_generated_image(image: Image.Image, backend_name: str = "image backend") -> dict[str, object]:
    stats = image_quality_stats(image)
    if int(stats["max_value"]) <= 2 and int(stats["max_channel_span"]) <= 2:
        raise ImageValidationError(
            f"{backend_name} returned a flat black image, so Napkin Art rejected it before saving. "
            "This usually means the model produced invalid pixels or rejected unsupported prompt content."
        )
    return stats


@dataclass
class ImageRequest:
    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 8
    cfg_scale: float = 1.0
    seed: int = 1
    sampler: str = "res_multistep"
    loras_active: list[dict[str, Any]] = field(default_factory=list)
    reference_image_paths: list[Path] = field(default_factory=list)
    reference_image_labels: list[str] = field(default_factory=list)
    output_path: Path | None = None
    progress_callback: ProgressCallback | None = field(default=None, repr=False, compare=False)


class ImageBackend(ABC):
    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: ImageRequest) -> Image.Image:
        raise NotImplementedError

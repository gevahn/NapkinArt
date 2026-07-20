from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bible.project import GENERIC_NEGATIVE_PROMPT
from models.config import ImageBackendConfig, load_global_config
from pipeline.backends.flux_local import FLUX2_KLEIN_FP8_TYPES, FluxLocalBackend
from pipeline.backends.sd_local import StableDiffusionLocalBackend
from pipeline.image_backend import ImageBackend, ImageRequest, image_quality_stats


FLUX_BACKEND_TYPES = {
    "flux_local",
    "flux2_klein_local",
    "flux2_klein_layerwise_fp8_local",
    "flux2_klein_fp8_local",
    "flux2_klein_kv_fp8_local",
    "flux2_klein_qint8_local",
    "flux2_klein_4b_int8_local",
    "flux2_klein_4b_int8_shared_qwen_local",
}


def _now_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _sync_cuda(torch: Any) -> None:
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed_seconds(torch: Any, func: Callable[[], Any]) -> tuple[Any, float]:
    _sync_cuda(torch)
    started_at = time.perf_counter()
    result = func()
    _sync_cuda(torch)
    return result, time.perf_counter() - started_at


def _package_versions() -> dict[str, str | None]:
    packages = [
        "torch",
        "torchvision",
        "torchaudio",
        "triton",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "optimum-quanto",
        "pillow",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _windows_gpu_names() -> list[str]:
    if os.name != "nt":
        return []
    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _torch_environment(torch: Any) -> dict[str, Any]:
    cuda_available = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    data: dict[str, Any] = {
        "python": sys.executable,
        "platform": platform.platform(),
        "gpu_names_windows": _windows_gpu_names(),
        "packages": _package_versions(),
        "torch_version": getattr(torch, "__version__", None),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "env": {
            key: os.environ.get(key)
            for key in [
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "HSA_OVERRIDE_GFX_VERSION",
                "PYTORCH_HIP_ALLOC_CONF",
                "PYTORCH_CUDA_ALLOC_CONF",
                "TORCH_BLAS_PREFER_HIPBLASLT",
                "HF_ENABLE_PARALLEL_LOADING",
                "HF_PARALLEL_LOADING_WORKERS",
                "NAPKIN_ART_DISABLE_DIRECT_CUDA_LOAD",
                "NAPKIN_ART_ENABLE_DIRECT_CUDA_TEXT_ENCODER",
                "NAPKIN_ART_DISABLE_DIRECT_CUDA_TEXT_ENCODER",
                "NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR",
                "NAPKIN_ART_DROP_QWEN_AFTER_PROMPT",
                "NAPKIN_ART_SKIP_QWEN_ON_CACHE_HIT",
            ]
        },
    }
    if cuda_available:
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info()
        data.update(
            {
                "cuda_current_device": index,
                "cuda_device_name": torch.cuda.get_device_name(index),
                "cuda_properties": {
                    key: getattr(props, key)
                    for key in [
                        "name",
                        "major",
                        "minor",
                        "total_memory",
                        "multi_processor_count",
                    ]
                    if hasattr(props, key)
                },
                "gpu_free_gb": round(free / 1024**3, 3),
                "gpu_total_gb": round(total / 1024**3, 3),
            }
        )
        for optional_attr in ["gcnArchName", "arch"]:
            if hasattr(props, optional_attr):
                data["cuda_properties"][optional_attr] = getattr(props, optional_attr)
    return data


def _stats(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "seconds": [round(value, 4) for value in values],
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "p90": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))], 4),
    }


def _run_matmul_benchmark(torch: Any, dtype: Any, size: int, warmup: int, iterations: int) -> dict[str, Any]:
    device = "cuda"
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    out = None
    with torch.no_grad():
        for _ in range(warmup):
            out = a @ b
        _sync_cuda(torch)
        seconds: list[float] = []
        for _ in range(iterations):
            _, elapsed = _timed_seconds(torch, lambda: a @ b)
            seconds.append(elapsed)
    del a, b, out
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    mean = statistics.mean(seconds) if seconds else 0.0
    tflops = (2.0 * size**3 / mean / 1e12) if mean else 0.0
    return {
        "dtype": str(dtype),
        "size": size,
        "warmup": warmup,
        "iterations": iterations,
        "timing": _stats(seconds),
        "approx_tflops_mean": round(tflops, 3),
    }


def _run_microbenchmarks(torch: Any, size: int, warmup: int, iterations: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"skipped": "torch.cuda.is_available() is false"}
    results: dict[str, Any] = {}
    for dtype_name in ["float16", "bfloat16", "float32"]:
        dtype = getattr(torch, dtype_name)
        try:
            results[f"matmul_{dtype_name}"] = _run_matmul_benchmark(torch, dtype, size, warmup, iterations)
        except Exception as exc:
            results[f"matmul_{dtype_name}"] = {"error": str(exc)}
    return results


def _make_backend(config: ImageBackendConfig) -> ImageBackend:
    if config.type in {"sd_local", "sdxl_local"}:
        return StableDiffusionLocalBackend(config)
    if config.type in FLUX_BACKEND_TYPES:
        return FluxLocalBackend(config)
    raise ValueError(f"Unsupported image backend: {config.type}")


def _backend_preflight(backend: ImageBackend, config: ImageBackendConfig) -> dict[str, Any]:
    if not isinstance(backend, FluxLocalBackend):
        return {}
    model_path = Path(config.model_path or "").expanduser()
    data: dict[str, Any] = {"model_path_exists": model_path.exists()}
    if config.type in FLUX2_KLEIN_FP8_TYPES and model_path.exists():
        try:
            checkpoint = backend._resolve_flux2_klein_fp8_checkpoint(model_path)
            component = backend._resolve_flux2_klein_component_path(model_path)
            data.update(
                {
                    "resolved_checkpoint": str(checkpoint),
                    "checkpoint_format": backend._flux2_klein_fp8_checkpoint_format(checkpoint),
                    "resolved_component_path": str(component),
                }
            )
        except Exception as exc:
            data["preflight_error"] = str(exc)
    return data


def _profile_backend(
    torch: Any,
    config: ImageBackendConfig,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    warmup: int,
    iterations: int,
    output_dir: Path,
    write_images: bool,
    defer_load_to_generate: bool,
) -> dict[str, Any]:
    backend = _make_backend(config)
    result: dict[str, Any] = {
        "config": config.to_dict(),
        "preflight": _backend_preflight(backend, config),
    }

    if defer_load_to_generate:
        result["load_seconds"] = None
        result["load_metadata"] = {"deferred_to_first_generate": True}
    else:
        _, load_seconds = _timed_seconds(torch, backend.load)
        result["load_seconds"] = round(load_seconds, 4)
        result["load_metadata"] = getattr(backend, "last_load_metadata", {})

    warmup_seconds: list[float] = []
    timed_seconds: list[float] = []
    generations: list[dict[str, Any]] = []

    def run_once(index: int, phase: str) -> None:
        output_path = output_dir / f"{phase}_{index:02d}.png" if write_images else None
        request = ImageRequest(
            prompt=prompt,
            negative_prompt=GENERIC_NEGATIVE_PROMPT,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed + index,
            output_path=output_path,
        )
        image, elapsed = _timed_seconds(torch, lambda: backend.generate(request))
        timing = warmup_seconds if phase == "warmup" else timed_seconds
        timing.append(elapsed)
        metadata = dict(getattr(backend, "last_metadata", {}) or {})
        generations.append(
            {
                "phase": phase,
                "index": index,
                "external_seconds": round(elapsed, 4),
                "backend_elapsed_seconds": metadata.get("elapsed_seconds"),
                "actual_steps": metadata.get("actual_steps"),
                "torch_cuda_allocated_gb": metadata.get("torch_cuda_allocated_gb"),
                "gpu_free_gb": metadata.get("gpu_free_gb"),
                "gpu_total_gb": metadata.get("gpu_total_gb"),
                "image_stats": image_quality_stats(image),
                "metadata": metadata,
                "output_path": str(output_path) if output_path else None,
            }
        )

    try:
        for index in range(warmup):
            run_once(index, "warmup")
        for index in range(iterations):
            run_once(index, "timed")
    finally:
        backend.unload()
        _sync_cuda(torch)

    result["warmup"] = _stats(warmup_seconds)
    result["timed"] = _stats(timed_seconds)
    result["generations"] = generations
    if defer_load_to_generate and generations:
        first_metadata = generations[0].get("metadata", {})
        result["load_metadata"] = {
            key: first_metadata.get(key)
            for key in [
                "model_family",
                "device",
                "placement",
                "load_elapsed_seconds",
                "load_stage_seconds",
                "prompt_embed_cache_hit",
                "prompt_embed_cache_path",
                "transformer_path",
            ]
            if key in first_metadata
        }
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config = load_global_config().image_backend
    parser = argparse.ArgumentParser(description="Profile Napkin Art image backend inference outside the UI.")
    parser.add_argument("--backend", default=config.type, help="Image backend type.")
    parser.add_argument("--model-path", default=config.model_path or "", help="Image model folder/checkpoint.")
    parser.add_argument("--transformer-path", default=config.transformer_path or "", help="Optional component/transformer path.")
    parser.add_argument("--prompt", default="early nineteenth-century Geneva family portrait, painterly historical illustration")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1850)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--micro-size", type=int, default=4096)
    parser.add_argument("--micro-warmup", type=int, default=3)
    parser.add_argument("--micro-iterations", type=int, default=10)
    parser.add_argument("--skip-microbench", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--write-images", action="store_true")
    parser.add_argument(
        "--defer-load-to-generate",
        action="store_true",
        help="Let the first generation perform model load, useful for prompt-cache based Qwen skipping.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "profiles" / f"profile-{_now_stamp()}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import torch

    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": _torch_environment(torch),
    }

    if not args.skip_microbench:
        print("Running GPU microbenchmarks...")
        report["microbenchmarks"] = _run_microbenchmarks(
            torch,
            size=args.micro_size,
            warmup=args.micro_warmup,
            iterations=args.micro_iterations,
        )

    config = ImageBackendConfig(
        type=args.backend,
        model_path=args.model_path or None,
        transformer_path=args.transformer_path or None,
    )
    if not args.skip_generate:
        print("Loading and profiling image backend...")
        report["backend_profile"] = _profile_backend(
            torch=torch,
            config=config,
            prompt=args.prompt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed,
            warmup=max(0, args.warmup),
            iterations=max(1, args.iterations),
            output_dir=args.output_dir,
            write_images=args.write_images,
            defer_load_to_generate=args.defer_load_to_generate,
        )

    report_path = args.output_dir / "profile.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print(f"Wrote profile: {report_path}")
    env = report["environment"]
    print(f"Torch: {env.get('torch_version')}  HIP: {env.get('torch_hip')}  CUDA available: {env.get('cuda_available')}")
    if env.get("cuda_device_name"):
        print(f"Device: {env.get('cuda_device_name')}  VRAM: {env.get('gpu_total_gb')} GB")
    if "backend_profile" in report:
        profile = report["backend_profile"]
        print(f"Backend: {config.type}")
        print(f"Preflight: {json.dumps(profile.get('preflight', {}), ensure_ascii=False)}")
        load_seconds = profile.get("load_seconds")
        print("Load: deferred to first generation" if load_seconds is None else f"Load: {load_seconds}s")
        print(f"Timed generations: {json.dumps(profile.get('timed', {}), ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

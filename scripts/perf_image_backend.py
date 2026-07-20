from __future__ import annotations

import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bible.project import GENERIC_NEGATIVE_PROMPT
from models.config import ImageBackendConfig, load_global_config
from pipeline.backends.flux_local import FluxLocalBackend
from pipeline.backends.sd_local import StableDiffusionLocalBackend
from pipeline.image_backend import ImageBackend, ImageProgress, ImageRequest, image_quality_stats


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


def _gb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / 1024**3, 3)


def _sync_cuda(torch: Any) -> None:
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_memory(torch: Any) -> None:
    try:
        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _process_memory_windows() -> dict[str, float | None]:
    if os.name != "nt":
        return {}
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return {}
        return {
            "rss_gb": _gb(counters.WorkingSetSize),
            "peak_rss_gb": _gb(counters.PeakWorkingSetSize),
            "pagefile_gb": _gb(counters.PagefileUsage),
            "peak_pagefile_gb": _gb(counters.PeakPagefileUsage),
        }
    except Exception:
        return {}


def _process_memory_unix() -> dict[str, float | None]:
    if os.name == "nt":
        return {}
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        multiplier = 1024 if sys.platform != "darwin" else 1
        return {"peak_rss_gb": _gb(int(usage.ru_maxrss) * multiplier)}
    except Exception:
        return {}


def process_memory_snapshot() -> dict[str, float | None]:
    return _process_memory_windows() or _process_memory_unix()


def gpu_snapshot(torch: Any) -> dict[str, object]:
    data: dict[str, object] = {
        "cuda_available": bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available()),
        "device": None,
        "allocated_gb": None,
        "reserved_gb": None,
        "max_allocated_gb": None,
        "max_reserved_gb": None,
        "free_gb": None,
        "total_gb": None,
    }
    if not data["cuda_available"]:
        return data
    try:
        free, total = torch.cuda.mem_get_info()
        data.update(
            {
                "device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "allocated_gb": _gb(torch.cuda.memory_allocated()),
                "reserved_gb": _gb(torch.cuda.memory_reserved()) if hasattr(torch.cuda, "memory_reserved") else None,
                "max_allocated_gb": _gb(torch.cuda.max_memory_allocated())
                if hasattr(torch.cuda, "max_memory_allocated")
                else None,
                "max_reserved_gb": _gb(torch.cuda.max_memory_reserved())
                if hasattr(torch.cuda, "max_memory_reserved")
                else None,
                "free_gb": _gb(free),
                "total_gb": _gb(total),
            }
        )
    except Exception as exc:
        data["error"] = str(exc)
    return data


def memory_snapshot(torch: Any, label: str) -> dict[str, object]:
    _sync_cuda(torch)
    return {
        "label": label,
        "seconds_since_epoch": round(time.time(), 3),
        "gpu": gpu_snapshot(torch),
        "process": process_memory_snapshot(),
    }


def package_versions() -> dict[str, str | None]:
    packages = [
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "optimum-quanto",
        "Pillow",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def windows_gpu_names() -> list[str]:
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


def environment_snapshot(torch: Any) -> dict[str, object]:
    return {
        "python": sys.executable,
        "platform": platform.platform(),
        "packages": package_versions(),
        "torch_version": getattr(torch, "__version__", None),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "windows_gpu_names": windows_gpu_names(),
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
                "NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR",
                "NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR",
                "NAPKIN_ART_DROP_QWEN_AFTER_PROMPT",
                "NAPKIN_ART_SKIP_QWEN_ON_CACHE_HIT",
                "NAPKIN_ART_DISABLE_PROMPT_EMBED_CACHE",
            ]
        },
        "memory": memory_snapshot(torch, "environment"),
    }


def stats(values: list[float]) -> dict[str, object]:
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


def make_backend(config: ImageBackendConfig) -> ImageBackend:
    if config.type in {"sd_local", "sdxl_local"}:
        return StableDiffusionLocalBackend(config)
    if config.type in FLUX_BACKEND_TYPES:
        return FluxLocalBackend(config)
    raise ValueError(f"Unsupported image backend: {config.type}")


def prompt_for_iteration(base_prompt: str, index: int, mode: str) -> str:
    if mode == "same":
        return base_prompt
    return f"{base_prompt}\nBenchmark scene variation {index + 1}."


def timed_stage(torch: Any, label: str, func: Callable[[], Any]) -> tuple[Any, dict[str, object]]:
    gc.collect()
    _sync_cuda(torch)
    _reset_peak_memory(torch)
    before = memory_snapshot(torch, f"{label}:before")
    started = time.perf_counter()
    try:
        result = func()
        error = None
        traceback_text = None
    except Exception as exc:
        result = None
        error = str(exc)
        traceback_text = traceback.format_exc()
    _sync_cuda(torch)
    seconds = time.perf_counter() - started
    after = memory_snapshot(torch, f"{label}:after")
    record = {
        "label": label,
        "seconds": round(seconds, 4),
        "before": before,
        "after": after,
        "error": error,
        "traceback": traceback_text,
    }
    if error is not None:
        raise RuntimeError(error) from None
    return result, record


def flatten_run_for_csv(run: dict[str, object]) -> dict[str, object]:
    after = run.get("after", {})
    gpu = after.get("gpu", {}) if isinstance(after, dict) else {}
    process = after.get("process", {}) if isinstance(after, dict) else {}
    metadata = run.get("metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    return {
        "phase": run.get("phase"),
        "index": run.get("index"),
        "total_seconds": run.get("total_seconds"),
        "load_seconds": run.get("load_seconds"),
        "generate_seconds": run.get("generate_seconds"),
        "backend_elapsed_seconds": metadata.get("elapsed_seconds"),
        "actual_steps": metadata.get("actual_steps"),
        "model_family": metadata.get("model_family"),
        "placement": metadata.get("placement"),
        "prompt_embed_cache_hit": metadata.get("prompt_embed_cache_hit"),
        "gpu_allocated_after_gb": gpu.get("allocated_gb"),
        "gpu_reserved_after_gb": gpu.get("reserved_gb"),
        "gpu_max_allocated_gb": gpu.get("max_allocated_gb"),
        "gpu_free_after_gb": gpu.get("free_gb"),
        "gpu_total_gb": gpu.get("total_gb"),
        "process_rss_after_gb": process.get("rss_gb"),
        "process_peak_rss_after_gb": process.get("peak_rss_gb"),
        "output_path": run.get("output_path"),
        "error": run.get("error"),
    }


def write_runs_csv(path: Path, runs: list[dict[str, object]]) -> None:
    rows = [flatten_run_for_csv(run) for run in runs]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_profile(args: argparse.Namespace) -> dict[str, object]:
    import torch

    config = ImageBackendConfig(
        type=args.backend,
        model_path=args.model_path or None,
        transformer_path=args.transformer_path or None,
    )
    backend = make_backend(config)
    snapshots: list[dict[str, object]] = [memory_snapshot(torch, "start")]
    runs: list[dict[str, object]] = []
    load_record: dict[str, object] | None = None

    if not args.defer_load:
        _, load_record = timed_stage(torch, "cold_load", backend.load)
        snapshots.append(memory_snapshot(torch, "after_cold_load"))

    def unload_backend(current_backend: ImageBackend) -> None:
        try:
            current_backend.unload()
        finally:
            gc.collect()
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_runs = max(0, args.warmup) + max(1, args.iterations)
    try:
        for run_index in range(total_runs):
            phase = "warmup" if run_index < max(0, args.warmup) else "timed"
            phase_index = run_index if phase == "warmup" else run_index - max(0, args.warmup)
            if args.reload_between and run_index > 0:
                unload_backend(backend)
                backend = make_backend(config)
                load_result, per_run_load = timed_stage(torch, f"{phase}_{phase_index}_load", backend.load)
                del load_result
            else:
                per_run_load = None
            if args.clear_cache_between and run_index > 0:
                gc.collect()
                if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            progress_events: list[dict[str, object]] = []

            def progress_callback(progress: ImageProgress) -> None:
                if not args.capture_progress:
                    return
                progress_events.append(
                    {
                        "phase": progress.phase,
                        "label": progress.label,
                        "current": progress.current,
                        "total": progress.total,
                        "detail": progress.detail,
                    }
                )

            output_path = None
            if args.write_images:
                output_path = args.output_dir / "images" / f"{phase}_{phase_index:02d}.png"
            request = ImageRequest(
                prompt=prompt_for_iteration(args.prompt, run_index, args.prompt_mode),
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                steps=args.steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed + run_index,
                output_path=output_path,
                progress_callback=progress_callback,
            )
            started = time.perf_counter()
            try:
                image, generate_record = timed_stage(
                    torch,
                    f"{phase}_{phase_index}_generate",
                    lambda: backend.generate(request),
                )
                total_seconds = time.perf_counter() - started
                metadata = dict(getattr(backend, "last_metadata", {}) or {})
                run = {
                    "phase": phase,
                    "index": phase_index,
                    "total_seconds": round(total_seconds, 4),
                    "load_seconds": per_run_load.get("seconds") if per_run_load else None,
                    "generate_seconds": generate_record["seconds"],
                    "after": generate_record["after"],
                    "metadata": metadata,
                    "image_stats": image_quality_stats(image),
                    "output_path": str(output_path) if output_path else None,
                    "progress": progress_events,
                    "error": None,
                }
            except Exception as exc:
                run = {
                    "phase": phase,
                    "index": phase_index,
                    "total_seconds": round(time.perf_counter() - started, 4),
                    "load_seconds": per_run_load.get("seconds") if per_run_load else None,
                    "generate_seconds": None,
                    "after": memory_snapshot(torch, f"{phase}_{phase_index}_error"),
                    "metadata": dict(getattr(backend, "last_metadata", {}) or {}),
                    "output_path": str(output_path) if output_path else None,
                    "progress": progress_events,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                if not args.continue_on_error:
                    runs.append(run)
                    raise
            runs.append(run)
    finally:
        unload_backend(backend)
        snapshots.append(memory_snapshot(torch, "after_unload"))

    timed_seconds = [
        float(run["generate_seconds"])
        for run in runs
        if run.get("phase") == "timed" and isinstance(run.get("generate_seconds"), (float, int))
    ]
    load_seconds = [float(load_record["seconds"])] if load_record is not None else []
    load_seconds.extend(
        float(run["load_seconds"])
        for run in runs
        if isinstance(run.get("load_seconds"), (float, int))
    )
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "backend": args.backend,
            "model_path": args.model_path or None,
            "transformer_path": args.transformer_path or None,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "cfg_scale": args.cfg_scale,
            "prompt_mode": args.prompt_mode,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "reload_between": args.reload_between,
            "defer_load": args.defer_load,
        },
        "environment": environment_snapshot(torch),
        "load": load_record,
        "load_stats": stats(load_seconds),
        "timed_generation_stats": stats(timed_seconds),
        "snapshots": snapshots,
        "runs": runs,
    }


def print_summary(report: dict[str, object], report_path: Path) -> None:
    print(f"Profile: {report_path}")
    print(f"Backend: {report.get('config', {}).get('backend') if isinstance(report.get('config'), dict) else ''}")
    load_stats = report.get("load_stats", {})
    gen_stats = report.get("timed_generation_stats", {})
    print(f"Load: {json.dumps(load_stats, ensure_ascii=False)}")
    print(f"Timed generation: {json.dumps(gen_stats, ensure_ascii=False)}")
    print()
    print(f"{'phase':8} {'idx':>3} {'load s':>9} {'gen s':>9} {'alloc GB':>9} {'free GB':>8} {'placement':>28}")
    print("-" * 86)
    for run in report.get("runs", []):
        if not isinstance(run, dict):
            continue
        after = run.get("after", {})
        gpu = after.get("gpu", {}) if isinstance(after, dict) else {}
        metadata = run.get("metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        print(
            f"{str(run.get('phase', '')):8} "
            f"{int(run.get('index', 0)):3d} "
            f"{str(run.get('load_seconds') or ''):>9} "
            f"{str(run.get('generate_seconds') or ''):>9} "
            f"{str(gpu.get('allocated_gb') or ''):>9} "
            f"{str(gpu.get('free_gb') or ''):>8} "
            f"{str(metadata.get('placement') or ''):>28}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    current = load_global_config().image_backend
    parser = argparse.ArgumentParser(
        description="Measure Napkin Art image backend load time, generation time, and memory footprint."
    )
    parser.add_argument("--backend", default=current.type)
    parser.add_argument("--model-path", default=current.model_path or "")
    parser.add_argument("--transformer-path", default=current.transformer_path or "")
    parser.add_argument("--prompt", default="early nineteenth-century Geneva family portrait, painterly illustration")
    parser.add_argument("--negative-prompt", default=GENERIC_NEGATIVE_PROMPT)
    parser.add_argument("--prompt-mode", choices=["same", "vary"], default="vary")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1850)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--defer-load", action="store_true", help="Let the first generate call include cold load.")
    parser.add_argument("--reload-between", action="store_true", help="Unload and cold-load the backend for every run.")
    parser.add_argument("--clear-cache-between", action="store_true", help="Call gc/torch empty_cache between runs.")
    parser.add_argument("--capture-progress", action="store_true", help="Record backend progress events in JSON.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--write-images", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "perf" / f"image-backend-{_now_stamp()}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = run_profile(args)
    report_path = args.output_dir / "profile.json"
    runs_csv_path = args.output_dir / "runs.csv"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_runs_csv(runs_csv_path, [run for run in report.get("runs", []) if isinstance(run, dict)])
    print_summary(report, report_path)
    print(f"Runs CSV: {runs_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass
import faulthandler
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_IMAGE_CASES = "512x512@4,1024x1024@4"
DEFAULT_TEXT_SCENES = (
    (
        "At the rain-darkened doorway, Elena steadies Victor by his left forearm while he turns back toward "
        "the carriage. Her right hand remains on the brass latch; his gloved right hand holds a sealed letter.",
        ["elena", "victor", "geneva_house", "sealed_letter"],
    ),
    (
        "Victor and Henry cross the narrow laboratory together. Victor reaches across the worktable for the "
        "galvanic switch while Henry braces the glass apparatus with both hands; cold dawn enters behind them.",
        ["victor", "henry", "laboratory"],
    ),
    (
        "On the alpine path above the lake, Elena pauses beside a weathered stone wall and watches storm clouds "
        "gather over the distant ridge. Wind pulls one loose ribbon toward screen left.",
        ["elena", "alpine_path"],
    ),
    (
        "Henry sits at the edge of the library table beneath a single oil lamp, comparing two maps while Victor "
        "stands behind his right shoulder. Shelves and a tall arched window recede into shadow.",
        ["victor", "henry", "library"],
    ),
)


@dataclass(frozen=True)
class ImageCase:
    width: int
    height: int
    steps: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}_{self.steps}step"


def parse_image_cases(value: str) -> list[ImageCase]:
    cases: list[ImageCase] = []
    for raw_case in str(value or "").split(","):
        raw_case = raw_case.strip().lower()
        if not raw_case:
            continue
        match = re.fullmatch(r"(\d+)x(\d+)@(\d+)", raw_case)
        if match is None:
            raise ValueError(
                f"Invalid image case {raw_case!r}; use WIDTHxHEIGHT@STEPS, for example 1024x1024@4."
            )
        width, height, steps = (int(part) for part in match.groups())
        if min(width, height) < 64 or width % 16 or height % 16:
            raise ValueError(f"Image dimensions must be at least 64 and divisible by 16: {raw_case!r}.")
        if steps < 1:
            raise ValueError(f"Image steps must be positive: {raw_case!r}.")
        cases.append(ImageCase(width=width, height=height, steps=steps))
    if not cases:
        raise ValueError("At least one image benchmark case is required.")
    return cases


def _timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _gb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / 1024**3, 3)


def _emit(event: str, **payload: object) -> None:
    print(json.dumps({"event": event, **payload}, default=str), flush=True)


def _write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temp_path.replace(path)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "diffusers", "accelerate", "safetensors", "optimum-quanto", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _git_value(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _source_hashes() -> dict[str, str]:
    paths = (
        "pipeline/fp8_linear.py",
        "pipeline/flux2_qwen_runtime.py",
        "pipeline/llm.py",
        "pipeline/preview_pipeline.py",
        "pipeline/generation.py",
        "pipeline/backends/flux_local.py",
    )
    hashes: dict[str, str] = {}
    for relative in paths:
        path = ROOT / relative
        if path.is_file():
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _process_memory() -> dict[str, float | None]:
    if os.name != "nt":
        return {}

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

    try:
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return {}
        return {
            "rss_gb": _gb(counters.WorkingSetSize),
            "peak_rss_gb": _gb(counters.PeakWorkingSetSize),
            "pagefile_gb": _gb(counters.PagefileUsage),
            "peak_pagefile_gb": _gb(counters.PeakPagefileUsage),
        }
    except Exception:
        return {}


def _windows_gpu_process_memory() -> dict[str, float | None]:
    if os.name != "nt":
        return {}
    target_pid = os.getpid()
    command = (
        f"$target={target_pid}; "
        "$samples=Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage',"
        "'\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue | "
        "Select-Object -ExpandProperty CounterSamples | "
        "Where-Object {$_.InstanceName -match ('^pid_' + $target + '_')}; "
        "$dedicated=($samples | Where-Object {$_.Path -like '*\\dedicated usage'} | "
        "Measure-Object CookedValue -Sum).Sum; "
        "$shared=($samples | Where-Object {$_.Path -like '*\\shared usage'} | "
        "Measure-Object CookedValue -Sum).Sum; "
        "[pscustomobject]@{dedicated_bytes=$dedicated;shared_bytes=$shared} | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        payload = json.loads(result.stdout.strip()) if result.returncode == 0 and result.stdout.strip() else {}
        return {
            "dedicated_gb": _gb(payload.get("dedicated_bytes")),
            "shared_gb": _gb(payload.get("shared_bytes")),
        }
    except Exception:
        return {}


def _sync(torch: Any) -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _reset_peak_memory(torch: Any) -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def memory_snapshot(torch: Any, label: str) -> dict[str, object]:
    _sync(torch)
    gpu: dict[str, object] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info()
            gpu.update(
                {
                    "device": torch.cuda.get_device_name(torch.cuda.current_device()),
                    "allocated_gb": _gb(torch.cuda.memory_allocated()),
                    "reserved_gb": _gb(torch.cuda.memory_reserved()),
                    "max_allocated_gb": _gb(torch.cuda.max_memory_allocated()),
                    "max_reserved_gb": _gb(torch.cuda.max_memory_reserved()),
                    "free_gb": _gb(free),
                    "total_gb": _gb(total),
                }
            )
        except Exception as exc:
            gpu["error"] = str(exc)
    return {
        "label": label,
        "gpu": gpu,
        "windows_gpu_process": _windows_gpu_process_memory(),
        "process": _process_memory(),
    }


def _timed_stage(torch: Any, label: str, function: Callable[[], object]) -> tuple[object | None, dict[str, object]]:
    _sync(torch)
    _reset_peak_memory(torch)
    before = memory_snapshot(torch, f"{label}:before")
    _emit("stage_start", stage=label)
    started_at = time.perf_counter()
    try:
        result = function()
        error = None
        traceback_text = None
    except Exception as exc:
        result = None
        error = str(exc)
        traceback_text = traceback.format_exc()
    _sync(torch)
    elapsed = time.perf_counter() - started_at
    after = memory_snapshot(torch, f"{label}:after")
    record = {
        "label": label,
        "seconds": round(elapsed, 4),
        "before": before,
        "after": after,
        "error": error,
        "traceback": traceback_text,
    }
    _emit("stage_done", stage=label, seconds=record["seconds"], error=error)
    return result, record


def _benchmark_bible() -> object:
    from bible.bible import Bible, Character, Location, StoryObject, WorldSetting

    return Bible(
        world_setting=WorldSetting(
            period="early nineteenth-century Europe",
            geography="Geneva and the surrounding Alpine region",
            register="literary gothic realism",
            visual_tone="grounded, tense, intimate",
            art_style="painterly realism with restrained brushwork",
            palette="slate blue, umber, weathered brass, muted burgundy",
        ),
        characters={
            "elena": Character(
                id="elena",
                display_name="Elena",
                approximate_age="late twenties",
                skin_tone="warm olive skin",
                hair="dark brown hair pinned in a practical braided coil",
                eye_color="hazel",
                facial_features="straight nose and a small scar through the left eyebrow",
            ),
            "victor": Character(
                id="victor",
                display_name="Victor",
                approximate_age="early thirties",
                skin_tone="pale skin",
                hair="untidy black collar-length hair",
                eye_color="gray",
                facial_features="lean angular face with pronounced fatigue beneath the eyes",
            ),
            "henry": Character(
                id="henry",
                display_name="Henry",
                approximate_age="early thirties",
                skin_tone="light brown skin",
                hair="short dark curls",
                eye_color="dark brown",
                facial_features="broad open face and neatly trimmed sideburns",
            ),
        },
        locations={
            "geneva_house": Location(
                id="geneva_house",
                display_name="Geneva townhouse",
                type="residence",
                physical="stucco townhouse with dark oak doors, shallow stone steps, and wrought-iron lamps",
            ),
            "laboratory": Location(
                id="laboratory",
                display_name="Victor's laboratory",
                type="laboratory",
                physical="narrow stone room with copper instruments, glass vessels, a long worktable, and tall windows",
            ),
            "alpine_path": Location(
                id="alpine_path",
                display_name="Alpine path",
                type="mountain path",
                physical="rocky trail above a cold lake, low stone walls, sparse grasses, and distant glaciated ridges",
            ),
            "library": Location(
                id="library",
                display_name="Townhouse library",
                type="library",
                physical="dark walnut shelves, worn green leather table, arched window, and brass oil lamps",
            ),
        },
        objects={
            "sealed_letter": StoryObject(
                id="sealed_letter",
                display_name="sealed letter",
                description="cream laid paper closed with dark red wax",
            )
        },
    )


def _text_requests(scene_count: int) -> list[object]:
    from pipeline.preview_pipeline import PreviewTextBatchRequest

    requests: list[PreviewTextBatchRequest] = []
    for index in range(max(1, scene_count)):
        passage, entity_ids = DEFAULT_TEXT_SCENES[index % len(DEFAULT_TEXT_SCENES)]
        if index >= len(DEFAULT_TEXT_SCENES):
            passage = f"{passage} This is scene variation {index + 1}."
        requests.append(
            PreviewTextBatchRequest(
                index=index,
                passage=passage,
                fallback_prompt=passage,
                entity_ids=list(entity_ids),
                refresh_text=True,
                illustration_directions="Prioritize clear hand contact, spatial relationships, and readable staging.",
            )
        )
    return requests


def text_decode_metrics(progress_events: list[dict[str, object]]) -> dict[str, float | None]:
    samples: list[tuple[int, float]] = []
    for event in progress_events:
        match = re.search(r" - (\d+)/(?:\d+) tokens", str(event.get("label") or ""))
        if match is None:
            continue
        generated = int(match.group(1))
        elapsed = float(event.get("elapsed_seconds") or 0.0)
        if generated > 0 and (not samples or generated != samples[-1][0]):
            samples.append((generated, elapsed))
    if not samples:
        return {"time_to_first_token_seconds": None, "decode_tokens_per_second": None}
    first_tokens, first_seconds = samples[0]
    last_tokens, last_seconds = samples[-1]
    generated_after_first = max(0, last_tokens - first_tokens)
    decode_seconds = max(0.0, last_seconds - first_seconds)
    return {
        "time_to_first_token_seconds": round(first_seconds, 4),
        "decode_tokens_per_second": (
            round(generated_after_first / decode_seconds, 4)
            if generated_after_first > 0 and decode_seconds > 0
            else None
        ),
    }


def _run_text_case(torch: Any, config: object, scene_count: int) -> dict[str, object]:
    from pipeline.llm import cached_text_llm
    from pipeline.preview_pipeline import prepare_preview_text_batch

    # Managed startup deliberately rejects newly constructed wrappers so UI
    # interactions can never trigger a second load. Use the same cached wrapper
    # that startup connected and that the application passes to text work.
    llm = cached_text_llm(config.llm)
    progress_events: list[dict[str, object]] = []
    progress_started_at = time.perf_counter()
    last_print_at = 0.0

    def progress_callback(index: int, progress: object) -> None:
        nonlocal last_print_at
        elapsed = time.perf_counter() - progress_started_at
        if index == 0 and len(progress_events) < 1000:
            progress_events.append(
                {
                    "elapsed_seconds": round(elapsed, 3),
                    "phase": progress.phase,
                    "label": progress.label,
                    "current": progress.current,
                    "total": progress.total,
                    "detail": progress.detail,
                }
            )
        if index == 0 and (elapsed - last_print_at >= 15.0 or progress.phase.endswith("done")):
            last_print_at = elapsed
            _emit("text_progress", elapsed_seconds=round(elapsed, 1), label=progress.label)

    torch.manual_seed(1847)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1847)
    results = prepare_preview_text_batch(
        _text_requests(scene_count),
        use_llm=True,
        bible=_benchmark_bible(),
        llm=llm,
        progress_callback=progress_callback,
    )
    stats = llm.last_completion_stats
    decode_metrics = text_decode_metrics(progress_events)
    rendered = {
        str(index): {
            "blurb": text.blurb,
            "prompt": text.prompt,
            "animation_prompt": text.animation_prompt,
            "aspect_ratio": text.aspect_ratio,
        }
        for index, text in results.items()
    }
    return {
        "workload": "prepare_preview_text_batch",
        "requested_scenes": scene_count,
        "completed_scenes": len(results),
        "all_scenes_completed": len(results) == scene_count,
        "completion_stats": (
            {
                "input_tokens": stats.input_tokens,
                "generated_tokens": stats.generated_tokens,
                "max_tokens": stats.max_tokens,
                "elapsed_seconds": round(stats.elapsed_seconds, 4),
                "tokens_per_second": round(stats.tokens_per_second, 4),
                **decode_metrics,
            }
            if stats is not None
            else None
        ),
        "progress_events": progress_events,
        "results": rendered,
    }


def _image_prompt(text_result: dict[str, object] | None) -> str:
    if text_result:
        results = text_result.get("results")
        if isinstance(results, dict):
            first = results.get("0")
            if isinstance(first, dict) and str(first.get("prompt") or "").strip():
                return str(first["prompt"])
    return (
        "A rain-darkened early nineteenth-century Geneva townhouse doorway. Elena steadies Victor by his left "
        "forearm while keeping her right hand on the brass latch; Victor turns toward a waiting carriage and holds "
        "a sealed letter in his gloved right hand. Full coherent bodies, plausible hand contact, three-quarter eye-level "
        "view, layered street depth, cold overcast daylight and warm wrought-iron lamp light."
    )


@contextmanager
def _measure_vae_decode(torch: Any) -> object:
    """Measure the VAE decoder inside the otherwise unchanged app image call."""

    from pipeline import generation

    config = generation.load_global_config()
    backend = generation._image_backend(config.image_backend)
    pipe = getattr(backend, "pipe", None)
    vae = getattr(pipe, "vae", None)
    decoder = getattr(vae, "decoder", None)
    timing: dict[str, object] = {"vae_decode_seconds": None, "vae_decode_calls": 0}
    handles: list[object] = []
    started_at = 0.0

    if decoder is not None and hasattr(decoder, "register_forward_pre_hook"):
        def before_decode(_module: object, _args: object) -> None:
            nonlocal started_at
            _sync(torch)
            started_at = time.perf_counter()

        def after_decode(_module: object, _args: object, _output: object) -> None:
            _sync(torch)
            elapsed = max(0.0, time.perf_counter() - started_at)
            previous = timing.get("vae_decode_seconds")
            timing["vae_decode_seconds"] = round(float(previous or 0.0) + elapsed, 4)
            timing["vae_decode_calls"] = int(timing["vae_decode_calls"]) + 1

        handles = [
            decoder.register_forward_pre_hook(before_decode),
            decoder.register_forward_hook(after_decode),
        ]
    try:
        yield timing
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass


def _run_image_case(
    *,
    torch: Any,
    case: ImageCase,
    prompt: str,
    output_path: Path,
    seed: int,
    sampler: str,
    instrument_stages: bool,
) -> dict[str, object]:
    from pipeline.generation import generate_preview_to_file, get_last_backend_metadata

    progress_events: list[dict[str, object]] = []
    started_at = time.perf_counter()
    last_print_at = 0.0

    def progress_callback(progress: object) -> None:
        nonlocal last_print_at
        elapsed = time.perf_counter() - started_at
        if len(progress_events) < 1000:
            progress_events.append(
                {
                    "elapsed_seconds": round(elapsed, 3),
                    "phase": progress.phase,
                    "label": progress.label,
                    "current": progress.current,
                    "total": progress.total,
                    "detail": progress.detail,
                }
            )
        if elapsed - last_print_at >= 15.0 or progress.phase == "done":
            last_print_at = elapsed
            _emit("image_progress", elapsed_seconds=round(elapsed, 1), label=progress.label)

    measurement = _measure_vae_decode(torch) if instrument_stages else nullcontext({})
    with measurement as stage_timings:
        generated_path = generate_preview_to_file(
            prompt=prompt,
            seed=seed,
            output_path=output_path,
            width=case.width,
            height=case.height,
            steps=case.steps,
            progress_callback=progress_callback,
            sampler=sampler,
        )
    return {
        "workload": "generate_preview_to_file",
        "case": asdict(case),
        "output_path": str(generated_path.resolve()),
        "output_bytes": generated_path.stat().st_size,
        "progress_events": progress_events,
        "stage_timings": stage_timings,
        "backend_metadata": get_last_backend_metadata(),
    }


def _environment(torch: Any, config: object) -> dict[str, object]:
    runtime_path = Path(config.llm.model_path).expanduser()
    native_marker = runtime_path / "qwen_fp8_native" / "text_encoder" / "napkin_native_fp8.json"
    marker: object = None
    if native_marker.is_file():
        try:
            marker = json.loads(native_marker.read_text(encoding="utf-8"))
        except Exception:
            marker = {"path": str(native_marker), "error": "could not parse"}
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.executable,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "git_revision": _git_value("rev-parse", "HEAD"),
        "git_branch": _git_value("branch", "--show-current"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
        "source_sha256": _source_hashes(),
        "config": {
            "llm": config.llm.to_dict(),
            "image_backend": {
                "type": config.image_backend.type,
                "model_path": config.image_backend.model_path,
                "transformer_path": config.image_backend.transformer_path,
            },
        },
        "native_qwen_fp8": marker,
        "environment_variables": {
            key: os.environ.get(key)
            for key in (
                "HSA_OVERRIDE_GFX_VERSION",
                "PYTORCH_HIP_ALLOC_CONF",
                "PYTORCH_CUDA_ALLOC_CONF",
                "TORCH_BLAS_PREFER_HIPBLASLT",
                "NAPKIN_ART_FLUX2_QWEN_QUANT",
                "NAPKIN_ART_QWEN_SYNC_INTERVAL",
                "NAPKIN_ART_FP8_DECODE_SCALE_CACHE",
                "NAPKIN_ART_FP8_DECODE_SCALE_MARGIN",
                "NAPKIN_ART_QWEN_CUDAGRAPH",
                "NAPKIN_ART_MAX_FLUX_STEPS",
            )
        },
        "initial_memory": memory_snapshot(torch, "initial"),
    }


def run_benchmark(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    import torch

    from models.config import load_global_config, uses_shared_flux2_qwen
    from pipeline.model_lifecycle import shutdown_models, start_configured_models

    config = load_global_config()
    cases = parse_image_cases(args.image_cases)
    if not uses_shared_flux2_qwen(config.llm, config.image_backend):
        raise RuntimeError("The configured models are not the paired shared Qwen/FLUX stack.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP is unavailable; the configured stack cannot be benchmarked.")

    report: dict[str, object] = {
        "schema": "napkin-model-stack-benchmark-v1",
        "status": "running",
        "arguments": {
            "text_scenes": args.text_scenes,
            "image_cases": [asdict(case) for case in cases],
            "cache_repeat": not args.no_cache_repeat,
            "sampler": args.sampler,
            "seed": args.seed,
            "skip_text": args.skip_text,
            "skip_image": args.skip_image,
            "instrument_stages": args.instrument_stages,
        },
        "environment": _environment(torch, config),
        "stages": [],
        "summary": {},
    }
    _write_report(args.report_path, report)
    stages = report["stages"]
    assert isinstance(stages, list)
    exit_code = 0

    load_progress: list[dict[str, object]] = []
    load_started_at = time.perf_counter()
    last_load_label = ""

    def load_progress_callback(progress: object) -> None:
        nonlocal last_load_label
        elapsed = time.perf_counter() - load_started_at
        load_progress.append(
            {
                "elapsed_seconds": round(elapsed, 3),
                "phase": progress.phase,
                "label": progress.label,
                "detail": progress.detail,
            }
        )
        if progress.label != last_load_label:
            last_load_label = progress.label
            _emit("load_progress", elapsed_seconds=round(elapsed, 1), label=progress.label, detail=progress.detail)

    load_result, load_record = _timed_stage(
        torch,
        "combined_model_startup",
        lambda: start_configured_models(config, progress_callback=load_progress_callback),
    )
    load_record["progress_events"] = load_progress
    load_record["resident"] = bool(load_result)
    stages.append(load_record)
    _write_report(args.report_path, report)
    if load_record["error"]:
        report["status"] = "failed"
        report["summary"] = {"error": load_record["error"]}
        _write_report(args.report_path, report)
        return report, 1

    text_result: dict[str, object] | None = None
    if not args.skip_text:
        text_payload, text_record = _timed_stage(
            torch,
            f"text_scene_batch_{args.text_scenes}",
            lambda: _run_text_case(torch, config, args.text_scenes),
        )
        text_result = text_payload if isinstance(text_payload, dict) else None
        text_record["result"] = text_result
        stages.append(text_record)
        if text_record["error"] or not text_result or not text_result.get("all_scenes_completed"):
            exit_code = 1
        _write_report(args.report_path, report)

    image_records: list[dict[str, object]] = []
    if not args.skip_image:
        base_prompt = _image_prompt(text_result)
        image_dir = args.output_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        image_plan: list[tuple[str, ImageCase, str, int]] = []
        for index, case in enumerate(cases):
            case_prompt = (
                base_prompt
                if index == 0
                else f"{base_prompt} Use a wider composition with more environmental depth for variation {index + 1}."
            )
            image_plan.append((f"image_{case.label}_new_prompt", case, case_prompt, args.seed + index * 10))
            if index == 0 and not args.no_cache_repeat:
                image_plan.append((f"image_{case.label}_repeat_prompt", case, case_prompt, args.seed + 1))

        for label, case, prompt, seed in image_plan:
            output_path = image_dir / f"{label}.png"
            payload, record = _timed_stage(
                torch,
                label,
                lambda case=case, prompt=prompt, output_path=output_path, seed=seed: _run_image_case(
                    torch=torch,
                    case=case,
                    prompt=prompt,
                    output_path=output_path,
                    seed=seed,
                    sampler=args.sampler,
                    instrument_stages=args.instrument_stages,
                ),
            )
            record["result"] = payload
            stages.append(record)
            image_records.append(record)
            if record["error"]:
                exit_code = 1
                if not args.continue_on_error:
                    break
            _write_report(args.report_path, report)

    successful_images = [record for record in image_records if not record.get("error")]
    text_stats = None
    if text_result and isinstance(text_result.get("completion_stats"), dict):
        text_stats = text_result["completion_stats"]
    report["summary"] = {
        "startup_seconds": load_record["seconds"],
        "text": text_stats,
        "images": [
            {
                "label": record["label"],
                "seconds": record["seconds"],
                "prompt_embed_cache_hit": (
                    record.get("result", {}).get("backend_metadata", {}).get("prompt_embed_cache_hit")
                    if isinstance(record.get("result"), dict)
                    else None
                ),
                "actual_steps": (
                    record.get("result", {}).get("backend_metadata", {}).get("actual_steps")
                    if isinstance(record.get("result"), dict)
                    else None
                ),
            }
            for record in successful_images
        ],
    }

    unload_payload, unload_record = _timed_stage(torch, "model_shutdown", shutdown_models)
    del unload_payload
    stages.append(unload_record)
    if unload_record["error"]:
        exit_code = 1
    report["status"] = "complete" if exit_code == 0 else "complete_with_errors"
    _write_report(args.report_path, report)
    return report, exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Napkin's real shared-Qwen text and FLUX image inference paths."
    )
    parser.add_argument("--text-scenes", type=int, default=2)
    parser.add_argument("--image-cases", default=DEFAULT_IMAGE_CASES, help="Comma-separated WIDTHxHEIGHT@STEPS cases.")
    parser.add_argument("--sampler", choices=("res_multistep", "flow_match_euler"), default="res_multistep")
    parser.add_argument("--seed", type=int, default=1847)
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--skip-image", action="store_true")
    parser.add_argument("--no-cache-repeat", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--instrument-stages",
        action="store_true",
        help="Add synchronization boundaries around VAE decode to isolate stage timing; this can change ROCm scheduling.",
    )
    parser.add_argument(
        "--traceback-after",
        type=int,
        default=300,
        help="Dump Python stacks after this many seconds in one stage; zero disables the watchdog.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "benchmarks" / "model_stack" / _timestamp(),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.text_scenes < 1:
        parser.error("--text-scenes must be positive")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_path = args.output_dir / "baseline.json"
    _emit("benchmark_start", output_dir=str(args.output_dir), report_path=str(args.report_path))
    if args.traceback_after > 0:
        faulthandler.dump_traceback_later(args.traceback_after, repeat=True)
    try:
        report, exit_code = run_benchmark(args)
    except Exception as exc:
        report = {
            "schema": "napkin-model-stack-benchmark-v1",
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_report(args.report_path, report)
        _emit("benchmark_failed", error=str(exc), report_path=str(args.report_path))
        return 1
    finally:
        if args.traceback_after > 0:
            faulthandler.cancel_dump_traceback_later()
    _emit(
        "benchmark_done",
        status=report.get("status"),
        summary=report.get("summary"),
        report_path=str(args.report_path),
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

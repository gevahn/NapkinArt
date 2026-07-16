from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import MethodType
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.config import ImageBackendConfig, napkin_art_home
from pipeline.backends.flux_local import FluxLocalBackend


class StepTimer:
    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.calls: dict[str, list[float]] = {}

    def sync(self) -> None:
        if getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def time_call(self, name: str, func: Callable[[], Any]) -> Any:
        self.sync()
        started = time.perf_counter()
        try:
            return func()
        finally:
            self.sync()
            self.calls.setdefault(name, []).append(time.perf_counter() - started)

    def summary(self) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for name, values in sorted(self.calls.items()):
            result[name] = {
                "count": len(values),
                "total_ms": round(sum(values) * 1000.0, 3),
                "mean_ms": round(statistics.mean(values) * 1000.0, 3),
                "min_ms": round(min(values) * 1000.0, 3),
                "max_ms": round(max(values) * 1000.0, 3),
            }
        return result


def _patch_bound_method(obj: Any, attr: str, timer: StepTimer, name: str) -> None:
    original = getattr(obj, attr)

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        return timer.time_call(name, lambda: original(*args, **kwargs))

    setattr(obj, attr, MethodType(wrapped, obj))


def _patch_plain_callable(obj: Any, attr: str, timer: StepTimer, name: str) -> None:
    original = getattr(obj, attr)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return timer.time_call(name, lambda: original(*args, **kwargs))

    setattr(obj, attr, wrapped)


def _install_timers(pipe: Any, timer: StepTimer) -> None:
    _patch_bound_method(pipe, "encode_prompt", timer, "prompt.encode")
    _patch_bound_method(pipe, "prepare_latents", timer, "latents.prepare")
    _patch_bound_method(pipe, "_unpack_latents_with_ids", timer, "latents.unpack")
    _patch_bound_method(pipe, "_unpatchify_latents", timer, "latents.unpatchify")
    _patch_bound_method(pipe.transformer, "forward", timer, "denoise.transformer")
    _patch_bound_method(pipe.scheduler, "step", timer, "denoise.scheduler_step")
    _patch_bound_method(pipe.vae, "decode", timer, "vae.decode")
    _patch_plain_callable(pipe.image_processor, "postprocess", timer, "image.postprocess")


def _gpu_snapshot(torch: Any) -> dict[str, float | str | bool | None]:
    data: dict[str, float | str | bool | None] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device": None,
        "allocated_gb": None,
        "free_gb": None,
        "total_gb": None,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        data.update(
            {
                "device": torch.cuda.get_device_name(0),
                "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                "free_gb": round(free / 1024**3, 3),
                "total_gb": round(total / 1024**3, 3),
            }
        )
    return data


def _stats(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        return {}
    return {
        "seconds": [round(value, 4) for value in values],
        "mean": round(statistics.mean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _describe_output(output: Any) -> dict[str, Any]:
    if output is None:
        return {"type": "none", "count": 0}
    if hasattr(output, "shape"):
        return {"type": type(output).__name__, "shape": list(output.shape)}
    if isinstance(output, (list, tuple)):
        return {"type": type(output).__name__, "count": len(output)}
    return {"type": type(output).__name__}


def _print_table(run_summary: dict[str, Any]) -> None:
    print("\nStep timings:")
    print(f"{'step':28} {'count':>6} {'total ms':>12} {'mean ms':>12}")
    print("-" * 62)
    for name, item in sorted(run_summary.items(), key=lambda pair: pair[1]["total_ms"], reverse=True):
        print(f"{name:28} {item['count']:6d} {item['total_ms']:12.3f} {item['mean_ms']:12.3f}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile FLUX.2 Klein pipeline step timings.")
    parser.add_argument("--backend", default="flux2_klein_layerwise_fp8_local")
    parser.add_argument("--model-path", default=str(napkin_art_home() / "models" / "flux2-klein-9b"))
    parser.add_argument("--transformer-path", default="")
    parser.add_argument("--prompt", default="early nineteenth-century Geneva family portrait, painterly illustration")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1850)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--output-type", default="pil", choices=["pil", "latent"])
    parser.add_argument("--disable-true-fp8", action="store_true")
    parser.add_argument(
        "--enable-true-fp8",
        action="store_true",
        help="Opt into Napkin Art's experimental torch._scaled_mm FP8 linear wrapper.",
    )
    parser.add_argument(
        "--preencode-drop-qwen",
        action="store_true",
        help="Encode the prompt once, drop the Qwen text encoder, then profile generation from prompt embeds.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "profiles" / f"flux2-steps-{time.strftime('%Y%m%d-%H%M%S')}")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.disable_true_fp8:
        os.environ["NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR"] = "1"
    elif args.enable_true_fp8:
        os.environ["NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR"] = "1"
        os.environ.pop("NAPKIN_ART_DISABLE_TRUE_FP8_LINEAR", None)
    else:
        os.environ.pop("NAPKIN_ART_ENABLE_TRUE_FP8_LINEAR", None)
    os.environ.pop("NAPKIN_ART_SKIP_QWEN_ON_CACHE_HIT", None)
    os.environ.pop("NAPKIN_ART_DROP_QWEN_AFTER_PROMPT", None)
    os.environ.pop("NAPKIN_ART_DROP_PROMPT_ENCODER_AFTER_CACHE", None)
    os.environ["NAPKIN_ART_DISABLE_PROMPT_EMBED_CACHE"] = "1"

    import torch

    config = ImageBackendConfig(
        type=args.backend,
        model_path=args.model_path,
        transformer_path=args.transformer_path or None,
    )
    backend = FluxLocalBackend(config)
    backend.device = "cuda" if torch.cuda.is_available() else "cpu"

    load_started = time.perf_counter()
    backend.load()
    load_seconds = time.perf_counter() - load_started
    pipe = backend.pipe
    if pipe is None:
        raise RuntimeError("Backend did not load a pipeline.")
    qwen_resident = getattr(pipe, "text_encoder", None) is not None

    timer = StepTimer(torch)
    _install_timers(pipe, timer)
    text_encoder_out_layers = (9, 18, 27)
    preencoded_prompt_embeds = None
    preencode_seconds = None
    qwen_resident_after_preencode = qwen_resident
    if args.preencode_drop_qwen:
        preencode_started = time.perf_counter()
        preencoded_prompt_embeds = backend._encode_and_cache_prompt_embeds(
            args.prompt,
            args.max_sequence_length,
            text_encoder_out_layers,
        )
        timer.sync()
        preencode_seconds = time.perf_counter() - preencode_started
        if preencoded_prompt_embeds is None:
            raise RuntimeError("Prompt pre-encode did not return prompt embeds.")
        backend._drop_prompt_encoder(torch)
        qwen_resident_after_preencode = getattr(pipe, "text_encoder", None) is not None

    run_seconds: list[float] = []
    run_details: list[dict[str, Any]] = []
    timed_timer_started = False
    try:
        for index in range(max(0, args.warmup) + max(1, args.iterations)):
            phase = "warmup" if index < max(0, args.warmup) else "timed"
            if phase == "timed" and not timed_timer_started:
                timer.calls = {}
                timed_timer_started = True
            generator_device = backend.device if backend.device == "cuda" else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(args.seed + index)
            before = {key: len(value) for key, value in timer.calls.items()}
            timer.sync()
            started = time.perf_counter()
            pipe_kwargs = {
                "prompt": args.prompt,
                "width": args.width,
                "height": args.height,
                "num_inference_steps": args.steps,
                "guidance_scale": args.cfg_scale,
                "generator": generator,
                "max_sequence_length": args.max_sequence_length,
                "text_encoder_out_layers": text_encoder_out_layers,
                "output_type": args.output_type,
            }
            if preencoded_prompt_embeds is not None:
                pipe_kwargs["prompt"] = None
                pipe_kwargs["prompt_embeds"] = preencoded_prompt_embeds.to(device=backend.device, dtype=torch.bfloat16)
            result = pipe(**pipe_kwargs)
            timer.sync()
            elapsed = time.perf_counter() - started
            after = {key: len(value) for key, value in timer.calls.items()}
            if phase == "timed":
                run_seconds.append(elapsed)
            run_details.append(
                {
                    "phase": phase,
                    "index": index,
                    "seconds": round(elapsed, 4),
                    "new_step_calls": {key: after.get(key, 0) - before.get(key, 0) for key in sorted(after)},
                    "gpu": _gpu_snapshot(torch),
                    "output": _describe_output(getattr(result, "images", None)),
                }
            )
    finally:
        backend.unload()
        timer.sync()

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "backend": args.backend,
            "model_path": args.model_path,
            "transformer_path": args.transformer_path or None,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "cfg_scale": args.cfg_scale,
            "max_sequence_length": args.max_sequence_length,
            "output_type": args.output_type,
            "disable_true_fp8": args.disable_true_fp8,
            "enable_true_fp8": args.enable_true_fp8,
            "preencode_drop_qwen": args.preencode_drop_qwen,
        },
        "environment": {
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "gpu": _gpu_snapshot(torch),
            "qwen_resident": qwen_resident,
            "qwen_resident_after_preencode": qwen_resident_after_preencode,
            "true_fp8_linear": backend.last_load_metadata.get("true_fp8_linear"),
            "placement": backend.last_load_metadata.get("placement"),
        },
        "load_seconds": round(load_seconds, 4),
        "preencode_seconds": round(preencode_seconds, 4) if preencode_seconds is not None else None,
        "load_metadata": backend.last_load_metadata,
        "timed": _stats(run_seconds),
        "runs": run_details,
        "steps": timer.summary(),
    }
    report_path = args.output_dir / "flux2_step_profile.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Profile: {report_path}")
    print(f"Load: {load_seconds:.3f}s")
    print(f"Qwen resident: {qwen_resident}")
    if preencode_seconds is not None:
        print(f"Pre-encode + drop Qwen: {preencode_seconds:.3f}s, resident after drop: {qwen_resident_after_preencode}")
    print(f"Placement: {report['environment']['placement']}")
    print(f"Timed runs: {report['timed']}")
    _print_table(report["steps"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from models.config import napkin_art_home


DEFAULT_COMPONENT_PATH = "~/.napkin-art/models/flux2-klein-9b"
DEFAULT_PROMPT = (
    "early nineteenth-century literary illustration, a composed figure in period clothing "
    "stands beside a rain-streaked Geneva window, painterly muted palette"
)


def _gb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / 1024**3, 3)


def _sync_cuda(torch: Any) -> None:
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def memory_snapshot(torch: Any, label: str) -> dict[str, object]:
    _sync_cuda(torch)
    data: dict[str, object] = {
        "label": label,
        "time": round(time.time(), 3),
        "cuda_available": bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available()),
    }
    if not data["cuda_available"]:
        return data
    free, total = torch.cuda.mem_get_info()
    data.update(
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
    return data


def package_versions() -> dict[str, str | None]:
    packages = ["torch", "diffusers", "transformers", "accelerate", "safetensors", "optimum-quanto"]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def timed_step(torch: Any, report: dict[str, object], label: str, func: Any) -> Any:
    _sync_cuda(torch)
    started_at = time.perf_counter()
    result = func()
    _sync_cuda(torch)
    report.setdefault("steps", []).append(
        {
            "label": label,
            "seconds": round(time.perf_counter() - started_at, 3),
            "memory": memory_snapshot(torch, label),
        }
    )
    return result


def load_transformer_bf16(torch: Any, component_path: Path, report: dict[str, object]) -> object:
    from diffusers import Flux2Transformer2DModel

    return timed_step(
        torch,
        report,
        "transformer_bf16_direct_cuda",
        lambda: Flux2Transformer2DModel.from_pretrained(
            str(component_path),
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
        ),
    )


def load_qwen_bf16(torch: Any, component_path: Path, report: dict[str, object]) -> object:
    from transformers import Qwen3ForCausalLM

    return timed_step(
        torch,
        report,
        "qwen_bf16_direct_cuda",
        lambda: Qwen3ForCausalLM.from_pretrained(
            str(component_path / "text_encoder"),
            dtype=torch.bfloat16,
            device_map="cuda",
            low_cpu_mem_usage=True,
            local_files_only=True,
        ),
    )


def load_qwen_quanto(torch: Any, component_path: Path, report: dict[str, object], weights: str) -> object:
    from transformers import QuantoConfig, Qwen3ForCausalLM

    quantization_config = QuantoConfig(weights=weights)
    return timed_step(
        torch,
        report,
        f"qwen_quanto_{weights}_direct_cuda",
        lambda: Qwen3ForCausalLM.from_pretrained(
            str(component_path / "text_encoder"),
            dtype=torch.bfloat16,
            device_map="cuda",
            quantization_config=quantization_config,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ),
    )


def encode_prompt(torch: Any, component_path: Path, text_encoder: object, report: dict[str, object], prompt: str) -> object:
    from diffusers import Flux2KleinPipeline
    from transformers import Qwen2TokenizerFast

    tokenizer = timed_step(
        torch,
        report,
        "tokenizer_load",
        lambda: Qwen2TokenizerFast.from_pretrained(str(component_path / "tokenizer"), local_files_only=True),
    )

    def do_encode() -> object:
        with torch.inference_mode():
            embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                prompt=prompt,
                device="cuda",
                max_sequence_length=512,
                hidden_states_layers=(9, 18, 27),
            )
        return embeds.detach()

    return timed_step(torch, report, "prompt_encode", do_encode)


def run_child(args: argparse.Namespace) -> dict[str, object]:
    import torch

    component_path = Path(args.component_path).expanduser()
    report: dict[str, object] = {
        "case": args.case,
        "component_path": str(component_path),
        "packages": package_versions(),
        "torch_version": getattr(torch, "__version__", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "env": {
            key: os.environ.get(key)
            for key in [
                "PYTORCH_HIP_ALLOC_CONF",
                "PYTORCH_CUDA_ALLOC_CONF",
                "HF_ENABLE_PARALLEL_LOADING",
                "HF_PARALLEL_LOADING_WORKERS",
            ]
        },
        "steps": [],
    }
    report["steps"].append({"label": "start", "memory": memory_snapshot(torch, "start")})
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false")

    transformer = None
    text_encoder = None
    prompt_embeds = None

    if args.case == "transformer-bf16":
        transformer = load_transformer_bf16(torch, component_path, report)
    elif args.case == "qwen-bf16":
        text_encoder = load_qwen_bf16(torch, component_path, report)
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
    elif args.case == "qwen-int8":
        text_encoder = load_qwen_quanto(torch, component_path, report, "int8")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
    elif args.case == "qwen-int4":
        text_encoder = load_qwen_quanto(torch, component_path, report, "int4")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
    elif args.case == "transformer-bf16-then-qwen-int8":
        transformer = load_transformer_bf16(torch, component_path, report)
        text_encoder = load_qwen_quanto(torch, component_path, report, "int8")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
    elif args.case == "transformer-bf16-then-qwen-int4":
        transformer = load_transformer_bf16(torch, component_path, report)
        text_encoder = load_qwen_quanto(torch, component_path, report, "int4")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
    elif args.case == "qwen-int8-then-transformer-bf16":
        text_encoder = load_qwen_quanto(torch, component_path, report, "int8")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
        transformer = load_transformer_bf16(torch, component_path, report)
    elif args.case == "qwen-int4-then-transformer-bf16":
        text_encoder = load_qwen_quanto(torch, component_path, report, "int4")
        prompt_embeds = encode_prompt(torch, component_path, text_encoder, report, args.prompt)
        transformer = load_transformer_bf16(torch, component_path, report)
    else:
        raise ValueError(f"Unknown probe case: {args.case}")

    report["result"] = {
        "transformer_loaded": transformer is not None,
        "text_encoder_loaded": text_encoder is not None,
        "prompt_embeds_shape": list(prompt_embeds.shape) if hasattr(prompt_embeds, "shape") else None,
    }
    report["steps"].append({"label": "finish", "memory": memory_snapshot(torch, "finish")})
    return report


def run_case(args: argparse.Namespace, case: str, output_dir: Path) -> dict[str, object]:
    env = os.environ.copy()
    if args.disable_parallel_loading:
        env["HF_ENABLE_PARALLEL_LOADING"] = "false"
        env.pop("HF_PARALLEL_LOADING_WORKERS", None)
    if args.expandable_segments:
        env.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--case",
        case,
        "--component-path",
        args.component_path,
        "--prompt",
        args.prompt,
    ]
    started_at = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=args.case_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        payload = {
            "case": case,
            "returncode": "timeout",
            "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "report": None,
        }
        output_path = output_dir / f"{case}.json"
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    payload: dict[str, object] = {
        "case": case,
        "returncode": result.returncode,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    try:
        payload["report"] = json.loads(result.stdout)
    except json.JSONDecodeError:
        payload["report"] = None
    output_path = output_dir / f"{case}.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe FLUX.2/Qwen quantization residency on the local GPU.")
    parser.add_argument("--component-path", default=DEFAULT_COMPONENT_PATH)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--case", default="")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--expandable-segments", action="store_true")
    parser.add_argument("--disable-parallel-loading", action="store_true", default=True)
    parser.add_argument("--case-timeout-seconds", type=float, default=420.0)
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[
            "transformer-bf16",
            "qwen-bf16",
            "qwen-int8",
            "qwen-int4",
            "transformer-bf16-then-qwen-int8",
            "transformer-bf16-then-qwen-int4",
            "qwen-int8-then-transformer-bf16",
            "qwen-int4-then-transformer-bf16",
        ],
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "artifacts" / "probes" / f"flux2-quant-residency-{time.strftime('%Y%m%d-%H%M%S')}"),
    )
    args = parser.parse_args()

    if args.child:
        try:
            report = run_child(args)
            print(json.dumps(report), flush=True)
            return 0
        except Exception:
            traceback.print_exc()
            return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []
    for case in args.cases:
        result = run_case(args, case, output_dir)
        summary.append(
            {
                "case": case,
                "returncode": result["returncode"],
                "elapsed_seconds": result["elapsed_seconds"],
                "report_available": result["report"] is not None,
            }
        )
        print(json.dumps(summary[-1]), flush=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

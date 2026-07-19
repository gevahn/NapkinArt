from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _memory(torch: object) -> dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
        "free_gb": round(free / 1024**3, 3),
        "total_gb": round(total / 1024**3, 3),
    }


def _stage(torch: object, name: str, function: object) -> object:
    print(json.dumps({"stage": f"{name}_start"}), flush=True)
    started_at = time.perf_counter()
    result = function()
    print(
        json.dumps(
            {
                "stage": name,
                "seconds": round(time.perf_counter() - started_at, 3),
            }
        ),
        flush=True,
    )
    return result


def _write_result(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _text_completion(torch: object, runtime: object, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": "/no_think\nReply with exactly: stack text works"}]
    text = runtime.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = runtime.tokenizer([text], return_tensors="pt").to(runtime.device)
    with torch.inference_mode():
        output_ids = runtime.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=runtime.tokenizer.eos_token_id,
            eos_token_id=runtime.tokenizer.eos_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[-1] :]
    return str(runtime.tokenizer.decode(generated, skip_special_tokens=True)).strip()


def _install_qwen_trace(runtime: object, trace_path: Path, *, synchronize_layers: bool = False) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("", encoding="utf-8")

    def write_event(name: str, phase: str) -> None:
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.time(), "module": name, "phase": phase}) + "\n")

    def hook(name: str, phase: str) -> object:
        def record(*_args: object, **_kwargs: object) -> None:
            write_event(name, phase)
            if synchronize_layers and name.startswith("layer.") and name.count(".") == 1 and phase == "done":
                import torch

                torch.cuda.synchronize()
                write_event(name, "synced")

        return record

    layers = runtime.model.model.layers
    for index, layer in enumerate(layers):
        layer.register_forward_pre_hook(hook(f"layer.{index}", "start"))
        layer.register_forward_hook(hook(f"layer.{index}", "done"))
    first_attention = layers[0].self_attn
    for name in ("q_proj", "q_norm", "k_proj", "k_norm", "v_proj", "o_proj"):
        child = getattr(first_attention, name)
        child.register_forward_pre_hook(hook(f"layer.0.attn.{name}", "start"))
        child.register_forward_hook(hook(f"layer.0.attn.{name}", "done"))
    runtime.model.model.norm.register_forward_pre_hook(hook("model.final_norm", "start"))
    runtime.model.model.norm.register_forward_hook(hook("model.final_norm", "done"))
    runtime.model.lm_head.register_forward_pre_hook(hook("model.lm_head", "start"))
    runtime.model.lm_head.register_forward_hook(hook("model.lm_head", "done"))
    runtime.model.model.register_forward_pre_hook(hook("model.decoder", "start"))
    runtime.model.model.register_forward_hook(hook("model.decoder", "done"))
    runtime.model.register_forward_pre_hook(hook("model.causal_lm", "start"))
    runtime.model.register_forward_hook(hook("model.causal_lm", "done"))
    write_event("trace", "installed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the resident Qwen + FP8 FLUX.2 stack.")
    parser.add_argument("--prompt", default="A small red house beneath a clear blue sky, simple centered composition.")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--max-sequence-length", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--skip-text-generation", action="store_true")
    parser.add_argument(
        "--backend-generate",
        action="store_true",
        help="Generate through FluxLocalBackend.generate(), matching the application's request path.",
    )
    parser.add_argument("--qwen-only", action="store_true")
    parser.add_argument("--trace-qwen", action="store_true")
    parser.add_argument("--trace-sync-layers", action="store_true")
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=ROOT / "artifacts" / "smoke" / "qwen_layer_trace.jsonl",
    )
    parser.add_argument(
        "--stack-trace-path",
        type=Path,
        default=ROOT / "artifacts" / "smoke" / "qwen_python_stack.txt",
    )
    parser.add_argument(
        "--result-path",
        type=Path,
        default=ROOT / "artifacts" / "smoke" / "shared_flux2_stack_result.json",
    )
    parser.add_argument("--condition-image", type=Path)
    parser.add_argument("--lokr", type=Path)
    parser.add_argument("--lokr-weight", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "smoke" / "shared_flux2_stack.png")
    parser.add_argument(
        "--stop-after",
        choices=("load", "text", "prompt", "image"),
        default="image",
    )
    args = parser.parse_args()
    smoke_result: dict[str, object] = {"status": "starting"}
    _write_result(args.result_path, smoke_result)

    stack_trace_handle = None
    if args.trace_qwen:
        args.stack_trace_path.parent.mkdir(parents=True, exist_ok=True)
        stack_trace_handle = args.stack_trace_path.open("w", encoding="utf-8")
        faulthandler.dump_traceback_later(45, repeat=True, file=stack_trace_handle)

    import torch

    from models.config import load_global_config
    from pipeline.backends.flux_local import FluxLocalBackend
    from pipeline.flux2_qwen_runtime import shared_flux2_qwen_runtime

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP is unavailable.")

    config = load_global_config()
    backend = None
    if not args.qwen_only:
        backend = FluxLocalBackend(config.image_backend)
        _stage(torch, "combined_pipeline_load", backend.load)
    runtime = shared_flux2_qwen_runtime(config.llm.model_path)
    parameter_devices: dict[str, int] = {}
    parameter_dtypes: dict[str, int] = {}
    buffer_devices: dict[str, int] = {}
    buffer_dtypes: dict[str, int] = {}
    for parameter in runtime.model.parameters():
        device_name = str(parameter.device)
        dtype_name = str(parameter.dtype)
        parameter_devices[device_name] = parameter_devices.get(device_name, 0) + 1
        parameter_dtypes[dtype_name] = parameter_dtypes.get(dtype_name, 0) + 1
    for buffer in runtime.model.buffers():
        device_name = str(buffer.device)
        dtype_name = str(buffer.dtype)
        buffer_devices[device_name] = buffer_devices.get(device_name, 0) + 1
        buffer_dtypes[dtype_name] = buffer_dtypes.get(dtype_name, 0) + 1
    print(
        json.dumps(
            {
                "stage": "runtime_ready",
                "device": runtime.device,
                "quantization": runtime.quantization,
                "qwen_attention": runtime.attention_implementation,
                "qwen_last_token_logits": runtime.limits_inference_logits,
                "qwen_synchronized_decoder_layers": runtime.synchronized_decoder_layers,
                "qwen_native_fp8_linears": runtime.native_fp8_linears,
                "dtype_preserving_norms": runtime.dtype_preserving_norms,
                "transformer_dtype_preserving_norms": (
                    backend._true_fp8_linear_metadata.get("dtype_preserving_attention_norms")
                    if backend is not None
                    else None
                ),
                "qwen_parameter_devices": parameter_devices,
                "qwen_parameter_dtypes": parameter_dtypes,
                "qwen_buffer_devices": buffer_devices,
                "qwen_buffer_dtypes": buffer_dtypes,
                "memory": _memory(torch),
            }
        ),
        flush=True,
    )
    smoke_result.update(
        {
            "status": "loaded",
            "qwen_quantization": runtime.quantization or "bf16",
            "qwen_attention": runtime.attention_implementation,
            "qwen_synchronized_decoder_layers": runtime.synchronized_decoder_layers,
        }
    )
    _write_result(args.result_path, smoke_result)
    if args.trace_qwen:
        _install_qwen_trace(runtime, args.trace_path, synchronize_layers=args.trace_sync_layers)
    if args.stop_after == "load":
        return 0

    if not args.skip_text_generation:
        completion = _stage(
            torch,
            "text_generation",
            lambda: _text_completion(torch, runtime, args.max_new_tokens),
        )
        if not str(completion).strip():
            raise RuntimeError("Shared Qwen returned an empty text completion.")
        print(json.dumps({"stage": "text_result", "text": completion}), flush=True)
        smoke_result.update({"status": "text_ok", "text": str(completion)})
        _write_result(args.result_path, smoke_result)
    if args.stop_after == "text":
        return 0

    if args.backend_generate:
        if backend is None:
            raise RuntimeError("Backend generation requires the combined pipeline; omit --qwen-only.")
        from pipeline.image_backend import ImageRequest

        loras_active = []
        if args.lokr is not None:
            loras_active.append(
                {
                    "id": args.lokr.stem,
                    "display_name": args.lokr.stem,
                    "path": str(args.lokr),
                    "sha256": "",
                    "weight": args.lokr_weight,
                    "scope": "style",
                    "target_family": "flux2_klein",
                    "adapter_type": "lokr",
                }
            )
        request = ImageRequest(
            prompt=args.prompt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg_scale=args.guidance_scale,
            seed=1,
            loras_active=loras_active,
            reference_image_paths=[args.condition_image] if args.condition_image is not None else [],
            reference_image_labels=["smoke reference"] if args.condition_image is not None else [],
            output_path=args.output,
        )
        image = _stage(torch, "backend_image_generation", lambda: backend.generate(request))
        print(
            json.dumps(
                {
                    "stage": "image_result",
                    "path": str(args.output.resolve()),
                    "size": list(image.size),
                    "mode": image.mode,
                    "backend_metadata": backend.last_metadata,
                },
                default=str,
            ),
            flush=True,
        )
        smoke_result.update(
            {
                "status": "image_ok",
                "image_path": str(args.output.resolve()),
                "image_size": list(image.size),
                "image_mode": image.mode,
                "backend_metadata": backend.last_metadata,
            }
        )
        _write_result(args.result_path, smoke_result)
        return 0

    pipe = backend.pipe if backend is not None else None

    def encode_prompts() -> tuple[object, object]:
        from diffusers import Flux2KleinPipeline

        if args.trace_qwen:
            def trace_stage(name: str) -> None:
                with args.trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"time": time.time(), "module": "prompt", "phase": name}) + "\n")

            ids = []
            masks = []
            for prompt in (args.prompt, ""):
                text = runtime.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                inputs = runtime.tokenizer(
                    text,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=args.max_sequence_length,
                )
                ids.append(inputs["input_ids"])
                masks.append(inputs["attention_mask"])
            input_ids = torch.cat(ids, dim=0).to("cuda")
            attention_mask = torch.cat(masks, dim=0).to("cuda")
            trace_stage("tokenized")
            with torch.inference_mode():
                output = runtime.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
            trace_stage("model_returned")
            torch.cuda.synchronize()
            trace_stage("model_synced")
            out = torch.stack([output.hidden_states[k] for k in (9, 18, 27)], dim=1)
            trace_stage("hidden_states_stacked")
            torch.cuda.synchronize()
            trace_stage("stack_synced")
            batch_size, num_channels, seq_len, hidden_dim = out.shape
            combined = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)
            trace_stage("reshaped")
            return combined[0:1].detach(), combined[1:2].detach()

        with torch.inference_mode():
            combined = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                text_encoder=runtime.model,
                tokenizer=runtime.tokenizer,
                prompt=[args.prompt, ""],
                device="cuda",
                max_sequence_length=args.max_sequence_length,
                hidden_states_layers=(9, 18, 27),
            )
        return combined[0:1].detach(), combined[1:2].detach()

    positive_embeds, negative_embeds = _stage(torch, "flux_prompt_encoding", encode_prompts)
    print(
        json.dumps(
            {
                "stage": "prompt_result",
                "positive_shape": list(positive_embeds.shape),
                "positive_dtype": str(positive_embeds.dtype),
                "negative_shape": list(negative_embeds.shape),
                "negative_dtype": str(negative_embeds.dtype),
            }
        ),
        flush=True,
    )
    smoke_result.update(
        {
            "status": "prompt_ok",
            "positive_shape": list(positive_embeds.shape),
            "positive_dtype": str(positive_embeds.dtype),
        }
    )
    _write_result(args.result_path, smoke_result)
    if args.stop_after == "prompt":
        return 0
    if pipe is None:
        raise RuntimeError("Image generation requires the combined pipeline; omit --qwen-only.")

    if args.lokr is not None:
        from pipeline.lokr import apply_ai_toolkit_flux2_lokr

        _stage(
            torch,
            "lokr_apply",
            lambda: apply_ai_toolkit_flux2_lokr(
                pipe.transformer,
                [
                    {
                        "id": args.lokr.stem,
                        "display_name": args.lokr.stem,
                        "path": str(args.lokr),
                        "sha256": "",
                        "weight": args.lokr_weight,
                        "scope": "style",
                        "target_family": "flux2_klein",
                        "adapter_type": "lokr",
                    }
                ],
            ),
        )

    condition_image = None
    if args.condition_image is not None:
        from PIL import Image

        condition_image = Image.open(args.condition_image).convert("RGB")

    generator = torch.Generator(device="cuda").manual_seed(1)

    def generate_image() -> object:
        with torch.inference_mode():
            return pipe(
                image=condition_image,
                prompt=None,
                prompt_embeds=positive_embeds,
                negative_prompt_embeds=negative_embeds,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
                output_type="pil",
                max_sequence_length=args.max_sequence_length,
            ).images[0]

    image = _stage(torch, "image_generation", generate_image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(
        json.dumps(
            {
                "stage": "image_result",
                "path": str(args.output.resolve()),
                "size": list(image.size),
                "mode": image.mode,
            }
        ),
        flush=True,
    )
    smoke_result.update(
        {
            "status": "image_ok",
            "image_path": str(args.output.resolve()),
            "image_size": list(image.size),
            "image_mode": image.mode,
        }
    )
    _write_result(args.result_path, smoke_result)
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), int(exit_code))
    else:
        os._exit(exit_code)

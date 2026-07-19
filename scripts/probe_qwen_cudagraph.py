from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import types


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _decode_once(model: object, cache: object, input_ids: object) -> object:
    return model(
        input_ids=input_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )


def _install_cached_rope(model: object, torch: object, max_cache_len: int) -> None:
    rotary = model.model.rotary_emb
    parameter = next(model.parameters())
    positions = torch.arange(max_cache_len, device=parameter.device, dtype=torch.float32)
    frequencies = torch.outer(positions, rotary.inv_freq.to(device=parameter.device, dtype=torch.float32))
    embeddings = torch.cat((frequencies, frequencies), dim=-1)
    dtype = parameter.dtype
    rotary.register_buffer(
        "_napkin_graph_cos",
        (embeddings.cos() * rotary.attention_scaling).to(dtype=dtype),
        persistent=False,
    )
    rotary.register_buffer(
        "_napkin_graph_sin",
        (embeddings.sin() * rotary.attention_scaling).to(dtype=dtype),
        persistent=False,
    )

    def cached_forward(self: object, x: object, position_ids: object) -> tuple[object, object]:
        flat_positions = position_ids.reshape(-1)
        shape = (*position_ids.shape, self._napkin_graph_cos.shape[-1])
        cos = self._napkin_graph_cos.index_select(0, flat_positions).reshape(shape)
        sin = self._napkin_graph_sin.index_select(0, flat_positions).reshape(shape)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    rotary.forward = types.MethodType(cached_forward, rotary)


def run_probe(*, tokens: int, max_cache_len: int, batch_size: int) -> None:
    import torch
    from transformers import StaticCache

    from models.config import load_global_config
    from pipeline.llm import cached_text_llm
    from pipeline.model_lifecycle import shutdown_models, start_configured_models

    config = load_global_config()
    try:
        start_configured_models(config)
        llm = cached_text_llm(config.llm)
        model = llm._model
        tokenizer = llm._tokenizer
        assert model is not None and tokenizer is not None
        device = next(model.parameters()).device
        _install_cached_rope(model, torch, max_cache_len)
        prompt = tokenizer(
            ["Explain in concise JSON how a lantern lights a rain-darkened doorway."] * batch_size,
            return_tensors="pt",
        )["input_ids"].to(device)

        # Exercise all lazy allocations and attention kernels before capture.
        warm_cache = StaticCache(model.config, max_cache_len=max_cache_len)
        with torch.inference_mode():
            warm_outputs = _decode_once(model, warm_cache, prompt)
            warm_token = warm_outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(2):
                warm_outputs = _decode_once(model, warm_cache, warm_token)
                warm_token = warm_outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        del warm_outputs, warm_cache

        cache = StaticCache(model.config, max_cache_len=max_cache_len)
        with torch.inference_mode():
            outputs = _decode_once(model, cache, prompt)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        first_token = next_token.clone()
        static_token = torch.empty_like(next_token)
        static_token.copy_(next_token)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            graph_outputs = _decode_once(model, cache, static_token)
            graph_next_token = graph_outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            static_token.copy_(graph_next_token)
        torch.cuda.synchronize()

        # Capture executed once. Rewind its cache write so the first replay
        # processes the actual first generated token at the same position.
        with torch.inference_mode():
            for layer in cache.layers:
                layer.cumulative_length.sub_(1)
            static_token.copy_(first_token)
        torch.cuda.synchronize()

        generated = torch.empty((tokens, batch_size), device=device, dtype=torch.long)
        started_at = time.perf_counter()
        for index in range(tokens):
            graph.replay()
            generated[index].copy_(static_token[:, 0])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started_at
        generated_ids = generated.cpu().tolist()
        print(
            {
                "tokens": tokens,
                "batch_size": batch_size,
                "elapsed_seconds": round(elapsed, 4),
                "per_sequence_tokens_per_second": round(tokens / elapsed, 4),
                "aggregate_tokens_per_second": round(tokens * batch_size / elapsed, 4),
                "decoded": tokenizer.decode([row[0] for row in generated_ids], skip_special_tokens=True),
            },
            flush=True,
        )
    finally:
        shutdown_models()


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe eager Qwen decode under a reusable HIP/CUDA graph.")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    run_probe(
        tokens=max(1, args.tokens),
        max_cache_len=max(128, args.max_cache_len),
        batch_size=max(1, args.batch_size),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

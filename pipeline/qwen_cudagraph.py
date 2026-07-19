from __future__ import annotations

import math
import os
import time
import types
from typing import Any, Callable


class QwenCUDAGraphUnavailable(RuntimeError):
    pass


def qwen_cudagraph_enabled() -> bool:
    return os.environ.get("NAPKIN_ART_QWEN_CUDAGRAPH", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def qwen_cudagraph_cache_capacity(required_tokens: int, context_length: int) -> int:
    required = max(1, int(required_tokens))
    limit = max(1, int(context_length))
    if required > limit:
        raise ValueError(f"Qwen decode requires {required} tokens but the context limit is {limit}.")
    return min(limit, max(2048, 1 << math.ceil(math.log2(required))))


def _install_cached_rope(model: Any, torch: Any, context_length: int) -> None:
    """Replace capture-hostile per-token RoPE construction with table lookup."""

    rotary = model.model.rotary_emb
    installed_length = int(getattr(rotary, "_napkin_cached_rope_length", 0))
    if installed_length >= context_length:
        return
    if installed_length:
        raise QwenCUDAGraphUnavailable("The resident Qwen RoPE table cannot be resized after graph capture.")

    parameter = model.model.embed_tokens.weight
    positions = torch.arange(context_length, device=parameter.device, dtype=torch.float32)
    frequencies = torch.outer(
        positions,
        rotary.inv_freq.to(device=parameter.device, dtype=torch.float32),
    )
    embeddings = torch.cat((frequencies, frequencies), dim=-1)
    rotary.register_buffer(
        "_napkin_cached_rope_cos",
        (embeddings.cos() * rotary.attention_scaling).to(dtype=parameter.dtype),
        persistent=False,
    )
    rotary.register_buffer(
        "_napkin_cached_rope_sin",
        (embeddings.sin() * rotary.attention_scaling).to(dtype=parameter.dtype),
        persistent=False,
    )

    def cached_forward(self: Any, x: Any, position_ids: Any) -> tuple[Any, Any]:
        flat_positions = position_ids.reshape(-1)
        shape = (*position_ids.shape, self._napkin_cached_rope_cos.shape[-1])
        cos = self._napkin_cached_rope_cos.index_select(0, flat_positions).reshape(shape)
        sin = self._napkin_cached_rope_sin.index_select(0, flat_positions).reshape(shape)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    rotary.forward = types.MethodType(cached_forward, rotary)
    rotary._napkin_cached_rope_length = int(context_length)


class QwenCUDAGraphDecoder:
    """Reusable batched autoregressive decoder backed by a HIP/CUDA graph."""

    def __init__(self, model: Any, *, torch: Any, context_length: int) -> None:
        if not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
            raise QwenCUDAGraphUnavailable("HIP/CUDA graph capture is unavailable.")
        self.model = model
        self.torch = torch
        self.context_length = max(1, int(context_length))
        self.capacity = 0
        self.batch_size = 0
        self.cache: Any | None = None
        self.graph: Any | None = None
        self.graph_outputs: Any | None = None
        self.static_token: Any | None = None
        self.static_attention_mask: Any | None = None
        _install_cached_rope(model, torch, self.context_length)

    def _reset(self, capacity: int, batch_size: int, device: Any) -> None:
        from transformers import StaticCache

        self.capacity = int(capacity)
        self.batch_size = int(batch_size)
        self.cache = StaticCache(self.model.config, max_cache_len=self.capacity)
        self.graph = None
        self.graph_outputs = None
        self.static_token = None
        self.static_attention_mask = self.torch.zeros(
            (self.batch_size, self.capacity),
            device=device,
            dtype=self.torch.long,
        )

    def _reset_cache_length(self) -> None:
        if self.cache is None:
            return
        with self.torch.inference_mode():
            for layer in self.cache.layers:
                if getattr(layer, "is_initialized", False):
                    layer.cumulative_length.zero_()

    def release(self) -> None:
        self.cache = None
        self.graph = None
        self.graph_outputs = None
        self.static_token = None
        self.static_attention_mask = None
        self.capacity = 0
        self.batch_size = 0

    def _forward(self, input_ids: Any, attention_mask: Any | None = None) -> Any:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )

    def _capture(self, first_token: Any) -> None:
        torch = self.torch
        assert self.static_attention_mask is not None
        self.static_token = torch.empty_like(first_token)
        self.static_token.copy_(first_token)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        try:
            with torch.inference_mode(), torch.cuda.graph(graph):
                graph_outputs = self._forward(self.static_token, self.static_attention_mask)
        except Exception as exc:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            raise QwenCUDAGraphUnavailable(f"Qwen graph capture failed: {exc}") from exc
        torch.cuda.synchronize()
        with torch.inference_mode():
            for layer in self.cache.layers:
                layer.cumulative_length.sub_(1)
            self.static_token.copy_(first_token)
        torch.cuda.synchronize()
        self.graph = graph
        self.graph_outputs = graph_outputs

    def _sample(self, logits: Any, *, temperature: float, top_k: int, top_p: float) -> Any:
        torch = self.torch
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        scores = logits.float() / max(float(temperature), 1.0e-5)
        if top_k > 0 and top_k < scores.shape[-1]:
            scores, token_indices = torch.topk(scores, k=int(top_k), dim=-1)
        else:
            token_indices = None
        probabilities = torch.softmax(scores, dim=-1)
        if 0.0 < top_p < 1.0:
            cumulative = torch.cumsum(probabilities, dim=-1)
            remove = cumulative - probabilities >= float(top_p)
            probabilities = probabilities.masked_fill(remove, 0.0)
            probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        sampled = torch.multinomial(probabilities, num_samples=1)
        return sampled if token_indices is None else token_indices.gather(-1, sampled)

    def generate(
        self,
        input_ids: Any,
        *,
        max_new_tokens: int,
        eos_token_id: int,
        temperature: float,
        top_k: int,
        top_p: float,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Any:
        attention_mask = self.torch.ones_like(input_ids, dtype=self.torch.long)
        return self.generate_batch(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            progress_callback=progress_callback,
        )[0]

    def generate_batch(
        self,
        input_ids: Any,
        *,
        attention_mask: Any,
        max_new_tokens: int,
        eos_token_id: int,
        temperature: float,
        top_k: int,
        top_p: float,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[Any]:
        torch = self.torch
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise QwenCUDAGraphUnavailable("The shared-Qwen graph decoder requires matching 2D token and mask batches.")
        batch_size = int(input_ids.shape[0])
        input_tokens = int(input_ids.shape[-1])
        if batch_size < 1:
            return []
        max_new_tokens = max(1, int(max_new_tokens))
        capacity = qwen_cudagraph_cache_capacity(input_tokens + max_new_tokens, self.context_length)
        if self.cache is None or self.capacity != capacity or self.batch_size != batch_size:
            self._reset(capacity, batch_size, input_ids.device)
        else:
            self._reset_cache_length()
        assert self.static_attention_mask is not None
        self.static_attention_mask.zero_()
        self.static_attention_mask[:, :input_tokens].copy_(attention_mask)

        with torch.inference_mode():
            prefill = self._forward(input_ids, attention_mask)
            token = self._sample(
                prefill.logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        first_token_ids = [int(value) for value in token[:, 0].tolist()]
        generated: list[list[int]] = [[value] for value in first_token_ids]
        finished = [value == int(eos_token_id) for value in first_token_ids]
        total_budget = batch_size * max_new_tokens
        if progress_callback is not None:
            progress_callback(sum(len(values) for values in generated), total_budget)
        if all(finished):
            return [torch.tensor(values, device=input_ids.device, dtype=input_ids.dtype) for values in generated]
        active = torch.tensor(
            [0 if done else 1 for done in finished],
            device=input_ids.device,
            dtype=self.static_attention_mask.dtype,
        )
        self.static_attention_mask[:, input_tokens].copy_(active)
        if self.graph is None:
            self._capture(token)
        assert self.graph is not None and self.graph_outputs is not None and self.static_token is not None

        last_update = 0.0
        current_position = input_tokens
        while not all(finished) and max(len(values) for values in generated) < max_new_tokens:
            self.static_token.copy_(token)
            self.static_attention_mask[:, current_position].copy_(active)
            self.graph.replay()
            token = self._sample(
                self.graph_outputs.logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            token_ids = [int(value) for value in token[:, 0].tolist()]
            for index, token_id in enumerate(token_ids):
                if finished[index]:
                    token[index, 0] = int(eos_token_id)
                    continue
                generated[index].append(token_id)
                if token_id == int(eos_token_id) or len(generated[index]) >= max_new_tokens:
                    finished[index] = True
                    token[index, 0] = int(eos_token_id)
            active.copy_(
                torch.tensor(
                    [0 if done else 1 for done in finished],
                    device=input_ids.device,
                    dtype=active.dtype,
                )
            )
            current_position += 1
            now = time.monotonic()
            if progress_callback is not None and now - last_update >= 0.25:
                last_update = now
                progress_callback(sum(len(values) for values in generated), total_budget)
        return [torch.tensor(values, device=input_ids.device, dtype=input_ids.dtype) for values in generated]

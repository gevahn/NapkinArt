from __future__ import annotations

import json
import gc
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from models.config import (
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    LlmConfig,
    global_config_path,
    uses_shared_flux2_qwen,
)
from pipeline.model_lifecycle import runtime_config as load_global_config


CompletionProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class CompletionStats:
    input_tokens: int
    generated_tokens: int
    max_tokens: int
    elapsed_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return float(self.generated_tokens) / self.elapsed_seconds


class LLM:
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self._llm: Any | None = None
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._shared_qwen_runtime: Any | None = None
        self._qwen_graph_decoder: Any | None = None
        self._device = "cpu"
        self.last_completion_stats: CompletionStats | None = None

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None or self._model is not None

    @property
    def supports_parallel_completions(self) -> bool:
        if self.config.backend != SHARED_FLUX2_QWEN_LLM_BACKEND:
            return False
        from pipeline.qwen_cudagraph import qwen_cudagraph_enabled

        return qwen_cudagraph_enabled()

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Tokenize without inference and return source character spans."""
        if not self.is_loaded or self._tokenizer is None:
            raise RuntimeError("The text tokenizer is not resident.")
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise RuntimeError("The configured tokenizer does not expose source offsets.")
        encoding = backend.encode(str(text), add_special_tokens=False)
        return [
            (int(start), int(end))
            for start, end in encoding.offsets
            if int(end) > int(start)
        ]

    def _uses_qwen3_thinking_controls(self) -> bool:
        return self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND or "qwen3" in Path(
            self.config.model_path
        ).name.lower()

    def _user_prompt(self, prompt: str, thinking: bool) -> str:
        if not self._uses_qwen3_thinking_controls():
            return f"/think\n{prompt}" if thinking else prompt
        return f"{'/think' if thinking else '/no_think'}\n{prompt}"

    def _clean_completion(self, output: str, thinking: bool) -> str:
        cleaned = str(output).strip()
        if self._uses_qwen3_thinking_controls() and not thinking:
            cleaned = re.sub(r"^\s*<think>.*?</think>\s*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    def load(self) -> None:
        if self.is_loaded:
            return
        if self.config.backend == "llama_cpp":
            self._load_llama_cpp()
            return
        if self.config.backend == "transformers":
            self._load_transformers()
            return
        if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND:
            self._load_shared_flux2_qwen()
            return
        raise ValueError(
            "Unsupported LLM backend: "
            f"{self.config.backend}. Use 'llama_cpp', 'transformers', or '{SHARED_FLUX2_QWEN_LLM_BACKEND}'."
        )

    def _load_llama_cpp(self) -> None:
        model_path = Path(self.config.model_path).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(
                f"LLM model not found: {model_path}. "
                f"Run `python scripts/download_models.py --skip-image` or set llm.model_path in {global_config_path()}."
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "Local LLM dependency llama-cpp-python is missing. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=self.config.n_ctx,
            n_gpu_layers=self.config.n_gpu_layers,
            verbose=False,
        )

    def _load_transformers(self) -> None:
        model_path = Path(self.config.model_path).expanduser()
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Transformers LLM model folder not found: {model_path}. "
                "Run `python scripts/download_models.py --llm qwen2.5-7b-hf --skip-image` "
                f"or set llm.model_path in {global_config_path()}."
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local Transformers LLM dependencies are missing. Run `python launcher/bootstrap.py` from this repo, "
                f"then retry. Import error: {exc}"
            ) from exc

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        if self._device == "cuda":
            self._model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                torch_dtype=dtype,
                device_map={"": 0},
                local_files_only=True,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                torch_dtype=dtype,
                local_files_only=True,
            ).to(self._device)
        self._model.eval()

    def _load_shared_flux2_qwen(self) -> None:
        from pipeline.flux2_qwen_runtime import shared_flux2_qwen_runtime

        runtime = shared_flux2_qwen_runtime(self.config.model_path)
        self._shared_qwen_runtime = runtime
        self._model = runtime.model
        self._tokenizer = runtime.tokenizer
        self._device = runtime.device

    def unload(self) -> None:
        if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND:
            from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

            if shared_pipeline_cache_is_protected():
                return
        self._llm = None
        self._model = None
        self._tokenizer = None
        self._shared_qwen_runtime = None
        self._qwen_graph_decoder = None
        if self.config.backend == "transformers":
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        thinking: bool = False,
        progress_callback: CompletionProgressCallback | None = None,
    ) -> str:
        if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND:
            from pipeline.model_lifecycle import require_shared_pipeline_ready, shared_pipeline_is_managed

            require_shared_pipeline_ready(llm=self.config)
            if shared_pipeline_is_managed(llm=self.config):
                if not self.is_loaded:
                    raise RuntimeError("The startup-loaded shared text wrapper is unexpectedly unavailable.")
            else:
                self.load()
        else:
            self.load()
        if self.config.backend in {"transformers", SHARED_FLUX2_QWEN_LLM_BACKEND}:
            return self._complete_transformers(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                progress_callback=progress_callback,
            )
        assert self._llm is not None
        user_prompt = (
            prompt
            if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND
            else self._user_prompt(prompt, thinking)
        )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        _emit_completion_progress(progress_callback, 0, max_tokens)
        started_at = time.monotonic()
        result = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        completion = self._clean_completion(str(result["choices"][0]["message"]["content"]), thinking)
        elapsed = time.monotonic() - started_at
        generated_tokens = max_tokens
        try:
            generated_tokens = len(self._llm.tokenize(completion.encode("utf-8"), add_bos=False))
        except Exception:
            pass
        self.last_completion_stats = CompletionStats(0, generated_tokens, max_tokens, elapsed)
        _emit_completion_progress(progress_callback, generated_tokens, max_tokens)
        return completion

    def _complete_transformers(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        thinking: bool = False,
        progress_callback: CompletionProgressCallback | None = None,
    ) -> str:
        assert self._model is not None
        assert self._tokenizer is not None
        import torch

        user_prompt = self._user_prompt(prompt, thinking)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND:
            template_kwargs["enable_thinking"] = thinking
        text = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        model_device = next(self._model.parameters()).device
        input_budget = max(512, int(self.config.n_ctx) - max(1, int(max_tokens)))
        inputs = self._tokenizer(
            [text],
            return_tensors="pt",
            truncation=True,
            max_length=input_budget,
        ).to(model_device)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
        else:
            generate_kwargs["do_sample"] = False
        input_tokens = int(inputs["input_ids"].shape[-1])
        _emit_completion_progress(progress_callback, 0, max_tokens)
        if progress_callback is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class _ProgressCriteria(StoppingCriteria):
                def __init__(self) -> None:
                    self.last_tokens = 0
                    self.last_update = 0.0

                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    generated = max(0, int(input_ids.shape[-1]) - input_tokens)
                    now = time.monotonic()
                    if generated != self.last_tokens and (
                        generated == max_tokens or now - self.last_update >= 0.25
                    ):
                        self.last_tokens = generated
                        self.last_update = now
                        _emit_completion_progress(progress_callback, generated, max_tokens)
                    return False

            generate_kwargs["stopping_criteria"] = StoppingCriteriaList([_ProgressCriteria()])
        started_at = time.monotonic()
        try:
            with torch.inference_mode():
                if self.config.backend == SHARED_FLUX2_QWEN_LLM_BACKEND and self._device == "cuda":
                    from pipeline.qwen_cudagraph import (
                        QwenCUDAGraphDecoder,
                        QwenCUDAGraphUnavailable,
                        qwen_cudagraph_enabled,
                    )

                    generated_ids = None
                    if qwen_cudagraph_enabled():
                        generation_config = getattr(self._model, "generation_config", None)
                        try:
                            if self._qwen_graph_decoder is None:
                                self._qwen_graph_decoder = QwenCUDAGraphDecoder(
                                    self._model,
                                    torch=torch,
                                    context_length=self.config.n_ctx,
                                )
                            generated_ids = self._qwen_graph_decoder.generate(
                                inputs["input_ids"],
                                max_new_tokens=max_tokens,
                                eos_token_id=int(self._tokenizer.eos_token_id),
                                temperature=float(temperature),
                                top_k=int(getattr(generation_config, "top_k", 20) or 0),
                                top_p=float(getattr(generation_config, "top_p", 1.0) or 1.0),
                                progress_callback=progress_callback,
                            )
                        except QwenCUDAGraphUnavailable:
                            self._qwen_graph_decoder = None
                    if generated_ids is None:
                        output_ids = self._model.generate(**inputs, **generate_kwargs)
                        generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
                else:
                    output_ids = self._model.generate(**inputs, **generate_kwargs)
                    generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
            generated_tokens = int(generated_ids.shape[-1])
            self.last_completion_stats = CompletionStats(
                input_tokens=input_tokens,
                generated_tokens=generated_tokens,
                max_tokens=max_tokens,
                elapsed_seconds=time.monotonic() - started_at,
            )
            _emit_completion_progress(progress_callback, generated_tokens, max_tokens)
            return self._clean_completion(
                str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)),
                thinking,
            )
        finally:
            if self._shared_qwen_runtime is not None:
                self._shared_qwen_runtime.trim_cuda_cache()

    def complete_batch(
        self,
        prompts: list[str],
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        thinking: bool = False,
        progress_callback: CompletionProgressCallback | None = None,
    ) -> list[str]:
        if not prompts:
            return []
        if len(prompts) == 1 or not self.supports_parallel_completions:
            return self._complete_batch_sequentially(
                prompts,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                progress_callback=progress_callback,
            )
        parallel_limit = 4 if int(self.config.n_ctx) < 6144 else 8
        if len(prompts) > parallel_limit:
            outputs: list[str] = []
            total_input_tokens = 0
            total_generated_tokens = 0
            completed_budget = 0
            total_budget = max(1, int(max_tokens)) * len(prompts)
            started_at = time.monotonic()
            for offset in range(0, len(prompts), parallel_limit):
                chunk = prompts[offset : offset + parallel_limit]

                def chunk_progress(current: int, _total: int, *, budget_offset: int = completed_budget) -> None:
                    _emit_completion_progress(progress_callback, budget_offset + current, total_budget)

                outputs.extend(
                    self.complete_batch(
                        chunk,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        thinking=thinking,
                        progress_callback=chunk_progress,
                    )
                )
                if self.last_completion_stats is not None:
                    total_input_tokens += self.last_completion_stats.input_tokens
                    total_generated_tokens += self.last_completion_stats.generated_tokens
                completed_budget += max(1, int(max_tokens)) * len(chunk)
            self.last_completion_stats = CompletionStats(
                input_tokens=total_input_tokens,
                generated_tokens=total_generated_tokens,
                max_tokens=total_budget,
                elapsed_seconds=time.monotonic() - started_at,
            )
            _emit_completion_progress(progress_callback, total_generated_tokens, total_budget)
            return outputs
        if self.config.backend != SHARED_FLUX2_QWEN_LLM_BACKEND:
            return self._complete_batch_sequentially(
                prompts,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                progress_callback=progress_callback,
            )

        from pipeline.model_lifecycle import require_shared_pipeline_ready, shared_pipeline_is_managed

        require_shared_pipeline_ready(llm=self.config)
        if shared_pipeline_is_managed(llm=self.config):
            if not self.is_loaded:
                raise RuntimeError("The startup-loaded shared text wrapper is unexpectedly unavailable.")
        else:
            self.load()
        if self._device != "cuda":
            return self._complete_batch_sequentially(
                prompts,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                progress_callback=progress_callback,
            )
        assert self._model is not None and self._tokenizer is not None

        import torch
        from pipeline.qwen_cudagraph import QwenCUDAGraphDecoder, QwenCUDAGraphUnavailable

        texts: list[str] = []
        for prompt in prompts:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": self._user_prompt(prompt, thinking)})
            texts.append(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            )
        model_device = next(self._model.parameters()).device
        input_budget = max(512, int(self.config.n_ctx) - max(1, int(max_tokens)))
        original_padding_side = getattr(self._tokenizer, "padding_side", "right")
        try:
            self._tokenizer.padding_side = "left"
            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=input_budget,
            )
        finally:
            self._tokenizer.padding_side = original_padding_side
        input_tokens = int(inputs["attention_mask"].sum().item())
        inputs = inputs.to(model_device)
        total_budget = max(1, int(max_tokens)) * len(prompts)
        _emit_completion_progress(progress_callback, 0, total_budget)
        generation_config = getattr(self._model, "generation_config", None)
        started_at = time.monotonic()
        try:
            with torch.inference_mode():
                if self._qwen_graph_decoder is None:
                    self._qwen_graph_decoder = QwenCUDAGraphDecoder(
                        self._model,
                        torch=torch,
                        context_length=self.config.n_ctx,
                    )
                generated_batches = self._qwen_graph_decoder.generate_batch(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_tokens,
                    eos_token_id=int(self._tokenizer.eos_token_id),
                    temperature=float(temperature),
                    top_k=int(getattr(generation_config, "top_k", 20) or 0),
                    top_p=float(getattr(generation_config, "top_p", 1.0) or 1.0),
                    progress_callback=progress_callback,
                )
        except QwenCUDAGraphUnavailable:
            self._qwen_graph_decoder = None
            return self._complete_batch_sequentially(
                prompts,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                progress_callback=progress_callback,
            )
        finally:
            if self._qwen_graph_decoder is not None and self._qwen_graph_decoder.batch_size > 1:
                self._qwen_graph_decoder.release()
                self._qwen_graph_decoder = None
            if self._shared_qwen_runtime is not None:
                self._shared_qwen_runtime.trim_cuda_cache()

        generated_tokens = sum(int(tokens.shape[-1]) for tokens in generated_batches)
        self.last_completion_stats = CompletionStats(
            input_tokens=input_tokens,
            generated_tokens=generated_tokens,
            max_tokens=total_budget,
            elapsed_seconds=time.monotonic() - started_at,
        )
        _emit_completion_progress(progress_callback, generated_tokens, total_budget)
        return [
            self._clean_completion(str(self._tokenizer.decode(tokens, skip_special_tokens=True)), thinking)
            for tokens in generated_batches
        ]

    def _complete_batch_sequentially(
        self,
        prompts: list[str],
        *,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        thinking: bool,
        progress_callback: CompletionProgressCallback | None,
    ) -> list[str]:
        outputs: list[str] = []
        completed_budget = 0
        total_budget = max(1, int(max_tokens)) * len(prompts)
        started_at = time.monotonic()
        total_input_tokens = 0
        total_generated_tokens = 0
        for prompt in prompts:
            def sequential_progress(current: int, _total: int, *, offset: int = completed_budget) -> None:
                _emit_completion_progress(progress_callback, offset + current, total_budget)

            outputs.append(
                self.complete(
                    prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    thinking=thinking,
                    progress_callback=sequential_progress,
                )
            )
            if self.last_completion_stats is not None:
                total_input_tokens += self.last_completion_stats.input_tokens
                total_generated_tokens += self.last_completion_stats.generated_tokens
            completed_budget += max(1, int(max_tokens))
        self.last_completion_stats = CompletionStats(
            input_tokens=total_input_tokens,
            generated_tokens=total_generated_tokens,
            max_tokens=total_budget,
            elapsed_seconds=time.monotonic() - started_at,
        )
        _emit_completion_progress(progress_callback, total_generated_tokens, total_budget)
        return outputs

    def complete_json(
        self,
        prompt: str,
        system_prompt: str = "",
        schema: dict[str, Any] | None = None,
        max_tokens: int = 768,
    ) -> dict[str, Any]:
        schema_text = json.dumps(schema, indent=2) if schema else "{}"
        output = self.complete(
            prompt=f"{prompt}\n\nReturn ONLY JSON matching this schema:\n{schema_text}",
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return extract_json_object(output)


def _emit_completion_progress(
    callback: CompletionProgressCallback | None,
    generated_tokens: int,
    max_tokens: int,
) -> None:
    if callback is None:
        return
    try:
        callback(max(0, int(generated_tokens)), max(1, int(max_tokens)))
    except Exception:
        pass


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    last_error: json.JSONDecodeError | None = None
    for match in re.finditer(r"\{", text):
        try:
            payload, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(payload, dict):
            return payload
    if last_error is not None:
        raise last_error
    raise json.JSONDecodeError("No JSON object found", text, 0)


def assemble_context(system: str, bible_entries: str, source_text: str, output_instruction: str) -> str:
    return "\n\n".join(part for part in [system, bible_entries, source_text, output_instruction] if part)


_CACHED_TEXT_LLM: LLM | None = None
_CACHED_TEXT_LLM_SIGNATURE: tuple[str, str, int, int] | None = None


def llm_signature(config: LlmConfig) -> tuple[str, str, int, int]:
    return (
        config.backend,
        str(Path(config.model_path).expanduser()),
        config.n_ctx,
        config.n_gpu_layers,
    )


def reset_text_llm_cache(*, force: bool = False) -> bool:
    global _CACHED_TEXT_LLM, _CACHED_TEXT_LLM_SIGNATURE
    if force:
        from pipeline.model_lifecycle import model_shutdown_is_in_progress

        if not model_shutdown_is_in_progress():
            raise RuntimeError("Forced text-model release is reserved for application shutdown.")
    if not force:
        from pipeline.model_lifecycle import shared_pipeline_cache_is_protected

        if shared_pipeline_cache_is_protected():
            return False
    if _CACHED_TEXT_LLM is not None:
        _CACHED_TEXT_LLM.unload()
    _CACHED_TEXT_LLM = None
    _CACHED_TEXT_LLM_SIGNATURE = None
    return True


def text_llm_cache_is_loaded(config: LlmConfig | None = None) -> bool:
    if _CACHED_TEXT_LLM is None:
        return False
    if config is not None and _CACHED_TEXT_LLM_SIGNATURE != llm_signature(config):
        return False
    return _CACHED_TEXT_LLM.is_loaded


def cached_text_llm(config: LlmConfig) -> LLM:
    global _CACHED_TEXT_LLM, _CACHED_TEXT_LLM_SIGNATURE
    # Model residency is exclusive. This backstop covers text features that do
    # not run through the app's background-task dispatcher.
    from pipeline.generation import backend_cache_is_loaded, reset_backend_cache

    from pipeline.model_lifecycle import (
        require_shared_pipeline_ready,
        shared_pipeline_cache_is_protected,
        shared_pipeline_is_managed,
    )

    active_config = load_global_config()
    require_shared_pipeline_ready(llm=config)
    shares_image_qwen = shared_pipeline_is_managed(config, active_config.image_backend) or uses_shared_flux2_qwen(
        config,
        active_config.image_backend,
    )
    if backend_cache_is_loaded() and not shares_image_qwen:
        reset_backend_cache()
    signature = llm_signature(config)
    if _CACHED_TEXT_LLM is None:
        _CACHED_TEXT_LLM = LLM(config)
        _CACHED_TEXT_LLM_SIGNATURE = signature
    elif _CACHED_TEXT_LLM_SIGNATURE != signature:
        if not reset_text_llm_cache() and shared_pipeline_cache_is_protected():
            raise RuntimeError("The startup-loaded shared text model cannot be replaced before app shutdown.")
        _CACHED_TEXT_LLM = LLM(config)
        _CACHED_TEXT_LLM_SIGNATURE = signature
    return _CACHED_TEXT_LLM

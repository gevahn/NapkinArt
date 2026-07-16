from __future__ import annotations

import json
import gc
import re
from pathlib import Path
from typing import Any

from models.config import LlmConfig, global_config_path


class LLM:
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self._llm: Any | None = None
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._device = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None or self._model is not None

    def _uses_qwen3_thinking_controls(self) -> bool:
        return "qwen3" in Path(self.config.model_path).name.lower()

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
        raise ValueError("Unsupported LLM backend: " f"{self.config.backend}. Use 'llama_cpp' or 'transformers'.")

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

    def unload(self) -> None:
        self._llm = None
        self._model = None
        self._tokenizer = None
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
    ) -> str:
        self.load()
        if self.config.backend == "transformers":
            return self._complete_transformers(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
            )
        assert self._llm is not None
        user_prompt = self._user_prompt(prompt, thinking)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        result = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return self._clean_completion(str(result["choices"][0]["message"]["content"]), thinking)

    def _complete_transformers(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        thinking: bool = False,
    ) -> str:
        assert self._model is not None
        assert self._tokenizer is not None
        import torch

        user_prompt = self._user_prompt(prompt, thinking)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_device = next(self._model.parameters()).device
        inputs = self._tokenizer([text], return_tensors="pt").to(model_device)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
        else:
            generate_kwargs["do_sample"] = False
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generate_kwargs)
        generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
        return self._clean_completion(str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)), thinking)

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


def reset_text_llm_cache() -> None:
    global _CACHED_TEXT_LLM, _CACHED_TEXT_LLM_SIGNATURE
    if _CACHED_TEXT_LLM is not None:
        _CACHED_TEXT_LLM.unload()
    _CACHED_TEXT_LLM = None
    _CACHED_TEXT_LLM_SIGNATURE = None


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

    if backend_cache_is_loaded():
        reset_backend_cache()
    signature = llm_signature(config)
    if _CACHED_TEXT_LLM is None or _CACHED_TEXT_LLM_SIGNATURE != signature:
        reset_text_llm_cache()
        _CACHED_TEXT_LLM = LLM(config)
        _CACHED_TEXT_LLM_SIGNATURE = signature
    return _CACHED_TEXT_LLM

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from models.config import (
    SHARED_FLUX2_QWEN_IMAGE_BACKEND,
    SHARED_FLUX2_QWEN_LLM_BACKEND,
    GlobalConfig,
    ImageBackendConfig,
    LlmConfig,
)
from pipeline.llm import (
    LLM,
    cached_text_llm,
    extract_json_object,
    reset_text_llm_cache,
)


class LlmTests(unittest.TestCase):
    def tearDown(self) -> None:
        reset_text_llm_cache()

    def test_cached_text_llm_releases_loaded_image_backend_first(self) -> None:
        config = LlmConfig(model_path="parser.gguf")

        with (
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
            patch("pipeline.generation.reset_backend_cache") as reset_image,
        ):
            cached_text_llm(config)

        reset_image.assert_called_once()

    def test_cached_shared_qwen_does_not_release_paired_image_backend(self) -> None:
        config = LlmConfig(
            backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
            model_path="shared-components",
            n_ctx=8192,
        )
        global_config = GlobalConfig(
            llm=config,
            image_backend=ImageBackendConfig(
                type=SHARED_FLUX2_QWEN_IMAGE_BACKEND,
                model_path="base-model",
                transformer_path="shared-components",
            ),
        )

        with (
            patch("pipeline.llm.load_global_config", return_value=global_config),
            patch("pipeline.generation.backend_cache_is_loaded", return_value=True),
            patch("pipeline.generation.reset_backend_cache") as reset_image,
        ):
            cached_text_llm(config)

        reset_image.assert_not_called()

    def test_shared_qwen_load_reuses_runtime_model_and_tokenizer(self) -> None:
        runtime = type(
            "Runtime",
            (),
            {"model": object(), "tokenizer": object(), "device": "cuda"},
        )()
        llm = LLM(
            LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
            )
        )

        with patch("pipeline.flux2_qwen_runtime.shared_flux2_qwen_runtime", return_value=runtime):
            llm.load()

        self.assertIs(llm._model, runtime.model)
        self.assertIs(llm._tokenizer, runtime.tokenizer)
        self.assertEqual(llm._device, "cuda")
        llm.unload()
        self.assertIsNone(llm._model)
        self.assertIsNone(llm._tokenizer)

    def test_resident_tokenizer_reports_offsets_without_model_inference(self) -> None:
        class FakeEncoding:
            offsets = [(0, 3), (4, 8)]

        class FakeBackendTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> FakeEncoding:
                self.call = (text, add_special_tokens)
                return FakeEncoding()

        backend = FakeBackendTokenizer()
        tokenizer = type("Tokenizer", (), {"backend_tokenizer": backend})()
        llm = LLM(LlmConfig(backend=SHARED_FLUX2_QWEN_LLM_BACKEND, model_path="shared-components"))
        llm._model = object()
        llm._tokenizer = tokenizer

        offsets = llm.token_offsets("one four")

        self.assertEqual(offsets, [(0, 3), (4, 8)])
        self.assertEqual(backend.call, ("one four", False))

    def test_managed_shared_completion_performs_inference_without_loading(self) -> None:
        llm = LLM(
            LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
            )
        )
        llm._model = object()
        llm._tokenizer = object()
        with (
            patch("pipeline.model_lifecycle.shared_pipeline_is_managed", return_value=True),
            patch.object(llm, "load") as load,
            patch.object(llm, "_complete_transformers", return_value="done") as infer,
        ):
            self.assertEqual(llm.complete("prompt"), "done")

        load.assert_not_called()
        infer.assert_called_once()

    def test_shared_qwen_completion_uses_non_thinking_template_and_bounded_context(self) -> None:
        import torch

        class FakeBatch(dict[str, object]):
            def to(self, device: object) -> "FakeBatch":
                return self

        class FakeTokenizer:
            eos_token_id = 0

            def __init__(self) -> None:
                self.template_kwargs: dict[str, object] = {}
                self.tokenize_kwargs: dict[str, object] = {}

            def apply_chat_template(self, messages: object, **kwargs: object) -> str:
                self.template_kwargs = kwargs
                return "formatted prompt"

            def __call__(self, text: object, **kwargs: object) -> FakeBatch:
                self.tokenize_kwargs = kwargs
                return FakeBatch(input_ids=torch.tensor([[1, 2]], dtype=torch.long))

            def decode(self, tokens: object, skip_special_tokens: bool = True) -> str:
                return '{"ok": true}'

        class FakeModel:
            def __init__(self) -> None:
                self.parameter = torch.nn.Parameter(torch.ones(1))
                self.generate_kwargs: dict[str, object] = {}

            def parameters(self):
                return iter([self.parameter])

            def generate(self, **kwargs: object) -> object:
                self.generate_kwargs = dict(kwargs)
                input_ids = kwargs["input_ids"]
                return torch.cat([input_ids, torch.tensor([[3, 4]], dtype=torch.long)], dim=1)

        class FakeRuntime:
            def __init__(self) -> None:
                self.trim_calls = 0

            def trim_cuda_cache(self) -> None:
                self.trim_calls += 1

        tokenizer = FakeTokenizer()
        runtime = FakeRuntime()
        llm = LLM(
            LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
                n_ctx=8192,
            )
        )
        llm._model = FakeModel()
        llm._tokenizer = tokenizer
        llm._shared_qwen_runtime = runtime
        progress: list[tuple[int, int]] = []

        completion = llm._complete_transformers(
            "Return JSON.",
            max_tokens=512,
            temperature=0.0,
            progress_callback=lambda current, total: progress.append((current, total)),
        )

        self.assertEqual(completion, '{"ok": true}')
        self.assertFalse(tokenizer.template_kwargs["enable_thinking"])
        self.assertTrue(tokenizer.tokenize_kwargs["truncation"])
        self.assertEqual(tokenizer.tokenize_kwargs["max_length"], 7680)
        self.assertTrue(llm._model.generate_kwargs["use_cache"])
        self.assertEqual(progress[0], (0, 512))
        self.assertEqual(progress[-1], (2, 512))
        self.assertEqual(llm.last_completion_stats.input_tokens, 2)
        self.assertEqual(llm.last_completion_stats.generated_tokens, 2)
        self.assertEqual(runtime.trim_calls, 1)

    def test_shared_qwen_parallel_completion_reports_aggregate_tokens(self) -> None:
        import torch

        class FakeBatch(dict[str, object]):
            def to(self, _device: object) -> "FakeBatch":
                return self

        class FakeTokenizer:
            eos_token_id = 0
            padding_side = "right"

            def apply_chat_template(self, messages: object, **_kwargs: object) -> str:
                return str(messages)

            def __call__(self, texts: object, **_kwargs: object) -> FakeBatch:
                return FakeBatch(
                    input_ids=torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long),
                    attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.long),
                )

            def decode(self, tokens: object, skip_special_tokens: bool = True) -> str:
                return "decoded:" + ",".join(str(value) for value in tokens.tolist())

        class FakeModel:
            def __init__(self) -> None:
                self.parameter = torch.nn.Parameter(torch.ones(1))
                self.generation_config = type("Generation", (), {"top_k": 20, "top_p": 0.95})()

            def parameters(self):
                return iter([self.parameter])

        class FakeDecoder:
            batch_size = 2

            def __init__(self) -> None:
                self.release_calls = 0

            def generate_batch(self, input_ids: object, **kwargs: object) -> list[object]:
                kwargs["progress_callback"](3, 12)
                return [torch.tensor([7, 8]), torch.tensor([9])]

            def release(self) -> None:
                self.release_calls += 1

        class FakeRuntime:
            def __init__(self) -> None:
                self.trim_calls = 0

            def trim_cuda_cache(self) -> None:
                self.trim_calls += 1

        llm = LLM(
            LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="shared-components",
                n_ctx=8192,
            )
        )
        llm._model = FakeModel()
        llm._tokenizer = FakeTokenizer()
        llm._shared_qwen_runtime = FakeRuntime()
        decoder = FakeDecoder()
        llm._qwen_graph_decoder = decoder
        llm._device = "cuda"
        progress: list[tuple[int, int]] = []

        with (
            patch("pipeline.model_lifecycle.require_shared_pipeline_ready"),
            patch("pipeline.model_lifecycle.shared_pipeline_is_managed", return_value=True),
        ):
            outputs = llm.complete_batch(
                ["first", "second"],
                max_tokens=6,
                temperature=0.0,
                progress_callback=lambda current, total: progress.append((current, total)),
            )

        self.assertEqual(outputs, ["decoded:7,8", "decoded:9"])
        self.assertEqual(progress[0], (0, 12))
        self.assertIn((3, 12), progress)
        self.assertEqual(llm.last_completion_stats.input_tokens, 5)
        self.assertEqual(llm.last_completion_stats.generated_tokens, 3)
        self.assertEqual(llm.last_completion_stats.max_tokens, 12)
        self.assertEqual(llm._shared_qwen_runtime.trim_calls, 1)
        self.assertEqual(decoder.release_calls, 1)
        self.assertIsNone(llm._qwen_graph_decoder)

    def test_low_context_shared_qwen_limits_parallel_batches_to_four(self) -> None:
        import torch

        class FakeBatch(dict[str, object]):
            def to(self, _device: object) -> "FakeBatch":
                return self

        class FakeTokenizer:
            eos_token_id = 0
            padding_side = "right"

            def apply_chat_template(self, messages: object, **_kwargs: object) -> str:
                return str(messages)

            def __call__(self, texts: list[str], **_kwargs: object) -> FakeBatch:
                batch_size = len(texts)
                return FakeBatch(
                    input_ids=torch.ones((batch_size, 3), dtype=torch.long),
                    attention_mask=torch.ones((batch_size, 3), dtype=torch.long),
                )

            def decode(self, tokens: object, skip_special_tokens: bool = True) -> str:
                return str(int(tokens[0]))

        class FakeModel:
            def __init__(self) -> None:
                self.parameter = torch.nn.Parameter(torch.ones(1))
                self.generation_config = type("Generation", (), {"top_k": 20, "top_p": 0.95})()

            def parameters(self):
                return iter([self.parameter])

        batch_sizes: list[int] = []

        class FakeDecoder:
            def __init__(self, _model: object, *, torch: object, context_length: int) -> None:
                self.batch_size = 0

            def generate_batch(self, input_ids: object, **_kwargs: object) -> list[object]:
                self.batch_size = int(input_ids.shape[0])
                batch_sizes.append(self.batch_size)
                return [torch.tensor([index + 1]) for index in range(self.batch_size)]

            def release(self) -> None:
                pass

        llm = LLM(
            LlmConfig(
                backend=SHARED_FLUX2_QWEN_LLM_BACKEND,
                model_path="low-model",
                n_ctx=4096,
            )
        )
        llm._model = FakeModel()
        llm._tokenizer = FakeTokenizer()
        llm._device = "cuda"

        with (
            patch("pipeline.model_lifecycle.require_shared_pipeline_ready"),
            patch("pipeline.model_lifecycle.shared_pipeline_is_managed", return_value=True),
            patch("pipeline.qwen_cudagraph.QwenCUDAGraphDecoder", FakeDecoder),
        ):
            outputs = llm.complete_batch([f"scene {index}" for index in range(6)], max_tokens=4, temperature=0.0)

        self.assertEqual(batch_sizes, [4, 2])
        self.assertEqual(len(outputs), 6)
        self.assertEqual(llm.last_completion_stats.max_tokens, 24)

    def test_extract_json_object_uses_first_valid_object(self) -> None:
        payload = extract_json_object('preface {"first": true} trailing {"second": true}')

        self.assertEqual(payload, {"first": True})

    def test_extract_json_object_skips_invalid_brace_noise(self) -> None:
        payload = extract_json_object('not json { definitely not } then {"ok": 1}')

        self.assertEqual(payload, {"ok": 1})

    def test_llm_missing_model_error_includes_setup_hint(self) -> None:
        llm = LLM(LlmConfig(model_path=str(Path("definitely_missing_model.gguf"))))

        with self.assertRaises(FileNotFoundError) as error:
            llm.load()

        self.assertIn("scripts/download_models.py", str(error.exception))
        self.assertIn("llm.model_path", str(error.exception))

    def test_transformers_missing_model_folder_error_includes_setup_hint(self) -> None:
        llm = LLM(
            LlmConfig(
                backend="transformers",
                model_path=str(Path("definitely_missing_transformers_model")),
            )
        )

        with self.assertRaises(FileNotFoundError) as error:
            llm.load()

        self.assertIn("qwen2.5-7b-hf", str(error.exception))
        self.assertIn("llm.model_path", str(error.exception))

    def test_unsupported_llm_backend_is_rejected(self) -> None:
        llm = LLM(LlmConfig(backend="mystery", model_path="unused"))

        with self.assertRaises(ValueError) as error:
            llm.load()

        self.assertIn("Unsupported LLM backend", str(error.exception))

    def test_qwen3_defaults_to_non_thinking_control(self) -> None:
        llm = LLM(LlmConfig(model_path="Qwen3-30B-A3B-Q4_K_M.gguf"))

        self.assertEqual(llm._user_prompt("Return JSON.", thinking=False), "/no_think\nReturn JSON.")
        self.assertEqual(llm._user_prompt("Solve this.", thinking=True), "/think\nSolve this.")

    def test_non_qwen3_prompt_is_not_modified_when_thinking_is_disabled(self) -> None:
        llm = LLM(LlmConfig(model_path="qwen2.5-3b-instruct-q4_k_m.gguf"))

        self.assertEqual(llm._user_prompt("Return JSON.", thinking=False), "Return JSON.")

    def test_qwen3_non_thinking_wrapper_is_removed_from_completion(self) -> None:
        llm = LLM(LlmConfig(model_path="Qwen3-30B-A3B-Q4_K_M.gguf"))

        self.assertEqual(
            llm._clean_completion('<think>\n\n</think>\n\n{"ok":true}', thinking=False),
            '{"ok":true}',
        )


if __name__ == "__main__":
    unittest.main()

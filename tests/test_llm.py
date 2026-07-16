from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from models.config import LlmConfig
from pipeline.llm import LLM, cached_text_llm, extract_json_object, reset_text_llm_cache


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

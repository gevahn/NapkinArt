from __future__ import annotations

import unittest

from bible.bible import Bible
from bible.vignette import Vignette
from pipeline.error_context import build_error_context
from pipeline.error_explainer import MAX_EXPLANATION_CHARS, error_prompt, explain_error


class _FakeLLM:
    def complete(self, **_: object) -> str:
        return "Message: The prompt is too vague for this scene.\nAction: Add one concrete subject and regenerate."


class _FailingLLM:
    def complete(self, **_: object) -> str:
        raise RuntimeError("offline")


class _VerboseLLM:
    def complete(self, **_: object) -> str:
        message = " ".join(["The renderer produced an unusably long explanation"] * 20)
        action = " ".join(["Open the settings panel and make one targeted change"] * 20)
        return f"Message: {message}\nAction: {action}"


class ErrorExplainerTests(unittest.TestCase):
    def test_explain_error_parses_llm_response(self) -> None:
        context = build_error_context("prompt was empty", Bible(), Vignette(id="v001", chapter=1, index=1))

        explanation = explain_error(_FakeLLM(), context)

        self.assertEqual(explanation.message, "The prompt is too vague for this scene.")
        self.assertEqual(explanation.suggested_action, "Add one concrete subject and regenerate.")
        self.assertEqual(explanation.action_type, "bad_prompt")

    def test_explain_error_uses_static_fallback_when_llm_fails(self) -> None:
        context = build_error_context("CUDA out of memory", Bible(), Vignette(id="v001", chapter=1, index=1))

        explanation = explain_error(_FailingLLM(), context)

        self.assertIn("heavy", explanation.message)
        self.assertEqual(explanation.action_type, "oom")

    def test_explain_error_caps_verbose_llm_response(self) -> None:
        context = build_error_context("prompt was empty", Bible(), Vignette(id="v001", chapter=1, index=1))

        explanation = explain_error(_VerboseLLM(), context)

        self.assertLessEqual(len(explanation.message), MAX_EXPLANATION_CHARS)
        self.assertLessEqual(len(explanation.suggested_action), MAX_EXPLANATION_CHARS)
        self.assertTrue(explanation.message.endswith("..."))
        self.assertTrue(explanation.suggested_action.endswith("..."))

    def test_error_prompt_contains_focused_context(self) -> None:
        context = build_error_context("prompt was empty", Bible(), Vignette(id="v001", chapter=1, index=1))

        prompt = error_prompt(context)

        self.assertIn("Error type: bad_prompt", prompt)
        self.assertIn("Technical detail: prompt was empty", prompt)


if __name__ == "__main__":
    unittest.main()

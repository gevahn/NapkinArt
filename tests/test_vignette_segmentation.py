from __future__ import annotations

import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.config import GlobalConfig
from pipeline.vignette_segmentation import (
    _ranges_from_endpoints,
    fallback_segment_passages,
    normalize_prose_for_segmentation,
    segment_passages_with_llm,
    text_units,
)


class FakeLLM:
    def __init__(self, output: str) -> None:
        self.output = output
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        return self.output


class ChunkRangeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        indexes = [int(match.group(1)) for match in re.finditer(r"^(\d+)\. ", prompt, re.MULTILINE)]
        return f'{{"vignettes":[{{"start":{indexes[0]},"end":{indexes[-1]},"reason":"chunk beat"}}]}}'


class FullContextLLM:
    def __init__(self, ends: list[int]) -> None:
        self.config = SimpleNamespace(n_ctx=32768)
        self.ends = ends
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        return '{"vignettes":[' + ",".join(
            f'{{"end":{end},"beat":"visual beat {index}"}}' for index, end in enumerate(self.ends, start=1)
        ) + "]}"


class VignetteSegmentationTests(unittest.TestCase):
    def test_32k_llm_segments_complete_chapter_in_one_compact_boundary_call(self) -> None:
        text = " ".join(f"Sentence {index} shows a distinct narrative moment." for index in range(1, 121))
        units = text_units(text)
        llm = FullContextLLM([20, 65, len(units)])

        result = segment_passages_with_llm(text, llm=llm, target_count=3)

        self.assertEqual(result.source, "llm")
        self.assertEqual(result.note, "single full-chapter context pass")
        self.assertEqual(len(result.passages), 3)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn('Return only compact JSON in this form: {"vignettes"', llm.prompts[0])
        self.assertIn("Vignette lengths may vary dramatically", llm.prompts[0])
        self.assertIn("Do not use evenly spaced endpoints", llm.prompts[0])
        self.assertIn("sitting or working in the same office", llm.prompts[0])
        self.assertIn("same subject + same central activity + same setting + same dramatic state", llm.prompts[0].lower())
        self.assertIn("fewer entries than the maximum", llm.prompts[0])
        self.assertLessEqual(llm.max_tokens[0], 512)

    def test_full_chapter_accepts_fewer_distinct_vignettes_than_target(self) -> None:
        text = " ".join(f"Sentence {index} continues one coherent visual situation." for index in range(1, 41))
        units = text_units(text)
        llm = FullContextLLM([20, len(units)])

        result = segment_passages_with_llm(text, llm=llm, target_count=6)

        self.assertEqual(result.source, "llm")
        self.assertEqual(len(result.passages), 2)
        self.assertEqual(len(llm.prompts), 1)

    def test_full_chapter_endpoints_reject_budget_exhaustion_catch_all(self) -> None:
        with self.assertRaises(ValueError) as error:
            _ranges_from_endpoints({"ends": [*range(1, 20), 100]}, last_index=100, target_count=20)

        self.assertIn("catch-all final segment", str(error.exception))

    def test_full_chapter_segmentation_retries_rejected_catch_all(self) -> None:
        text = " ".join(f"Sentence {index} shows a distinct narrative moment." for index in range(1, 101))
        units = text_units(text)

        class CorrectingLLM(FullContextLLM):
            def complete(self, **kwargs: object) -> str:
                self.prompts.append(str(kwargs["prompt"]))
                self.max_tokens.append(int(kwargs["max_tokens"]))
                ends = [*range(1, 20), len(units)] if len(self.prompts) == 1 else list(range(5, 101, 5))
                return '{"ends":[' + ",".join(str(end) for end in ends) + "]}"

        llm = CorrectingLLM([])
        result = segment_passages_with_llm(text, llm=llm, target_count=20)

        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("CORRECTION REQUIRED", llm.prompts[1])
        self.assertEqual(len(result.passages), 20)
        self.assertIn("corrected after catch-all rejection", result.note)

    def test_text_units_split_sentences_and_long_clauses(self) -> None:
        units = text_units(
            "Chapter 1\n\n"
            "A short sentence.\n\n"
            "This clause is first; this clause is second; this clause is third."
        )

        self.assertEqual(units[0].text, "A short sentence.")
        self.assertGreaterEqual(len(units), 3)
        self.assertTrue(all("Chapter 1" not in unit.text for unit in units))

    def test_hard_wrapped_lines_are_not_vignette_boundaries(self) -> None:
        hard_wrapped = (
            "Chapter 1\n\n"
            "The old house stood\n\n"
            "at the edge of the marsh,\n\n"
            "and the candle in its highest window\n\n"
            "burned through the rain. The boy saw it\n\n"
            "and stopped in the road.\n\n"
            "Far behind him, the town bell rang."
        )

        normalized = normalize_prose_for_segmentation(hard_wrapped)
        units = text_units(hard_wrapped)
        passages = fallback_segment_passages(hard_wrapped)

        self.assertNotIn("Chapter 1", normalized)
        self.assertIn("The old house stood at the edge of the marsh", units[0].text)
        self.assertLessEqual(len(units), 3)
        self.assertLess(len(passages), 4)

    def test_punctuation_free_text_is_split_into_bounded_units(self) -> None:
        text = " ".join(f"word{index}" for index in range(300))

        units = text_units(text)

        self.assertGreater(len(units), 1)
        self.assertTrue(all(len(unit.text.split()) <= 70 for unit in units))

    def test_llm_segmentation_prompts_are_bounded_for_punctuation_free_input(self) -> None:
        text = " ".join(f"word{index}" for index in range(2000))
        llm = ChunkRangeLLM()

        result = segment_passages_with_llm(text, llm=llm)

        self.assertEqual(result.source, "llm")
        self.assertGreater(len(llm.prompts), 1)
        self.assertTrue(all(len(prompt.split()) < 1300 for prompt in llm.prompts))

    def test_llm_segmentation_uses_ranges_without_rewriting_source(self) -> None:
        text = (
            "The father entered the room. He placed the letter on the table.\n\n"
            "Outside, rain struck the shutters. The child hid behind the chair."
        )
        llm = FakeLLM(
            '{"vignettes":['
            '{"start":1,"end":2,"reason":"interior action"},'
            '{"start":3,"end":4,"reason":"weather and reaction"}'
            "]}"
        )

        result = segment_passages_with_llm(text, llm=llm)

        self.assertEqual(result.source, "llm")
        self.assertEqual(
            result.passages,
            [
                "The father entered the room. He placed the letter on the table.",
                "Outside, rain struck the shutters. The child hid behind the chair.",
            ],
        )
        self.assertIn("Use contiguous ranges only", llm.prompts[0])

    def test_default_llm_segmentation_uses_shared_text_llm_cache(self) -> None:
        text = "The father entered the room. He placed the letter on the table."
        llm = FakeLLM('{"vignettes":[{"start":1,"end":2,"reason":"one beat"}]}')

        with (
            patch("pipeline.vignette_segmentation.load_global_config", return_value=GlobalConfig()),
            patch("pipeline.vignette_segmentation.cached_text_llm", return_value=llm) as cached,
        ):
            result = segment_passages_with_llm(text)

        cached.assert_called_once()
        self.assertEqual(result.source, "llm")
        self.assertEqual(result.passages, ["The father entered the room. He placed the letter on the table."])

    def test_llm_segmentation_receives_target_count(self) -> None:
        text = "One waits. Two arrives. Three leaves. Four watches."
        llm = FakeLLM(
            '{"vignettes":['
            '{"start":1,"end":2,"reason":"first beat"},'
            '{"start":3,"end":4,"reason":"second beat"}'
            "]}",
        )

        result = segment_passages_with_llm(text, llm=llm, target_count=2)

        self.assertEqual(len(result.passages), 2)
        self.assertIn("Return at most 2 vignettes", llm.prompts[0])
        self.assertEqual(llm.max_tokens[0], 768)

    def test_chunked_segmentation_does_not_inflate_meaningful_llm_ranges_to_target(self) -> None:
        text = "One waits. Two remains beside him. Three leaves. Four follows."
        llm = FakeLLM(
            '{"vignettes":['
            '{"start":1,"end":2,"reason":"waiting together"},'
            '{"start":3,"end":4,"reason":"leaving together"}'
            "]}",
        )

        result = segment_passages_with_llm(text, llm=llm, target_count=4)

        self.assertEqual(len(result.passages), 2)
        self.assertEqual(result.source, "llm")

    def test_llm_segmentation_scales_response_budget_for_many_targets(self) -> None:
        text = " ".join(f"Sentence {index} shows motion." for index in range(1, 21))
        llm = ChunkRangeLLM()

        result = segment_passages_with_llm(text, llm=llm, target_count=20)

        self.assertEqual(len(result.passages), 1)
        self.assertGreaterEqual(llm.max_tokens[0], 2048)

    def test_fallback_segmentation_can_target_scene_count(self) -> None:
        passages = fallback_segment_passages(
            "One waits. Two arrives. Three leaves. Four watches. Five follows.",
            target_count=3,
        )

        self.assertLessEqual(len(passages), 3)

    def test_chunked_llm_segmentation_enforces_chapter_target_count(self) -> None:
        text = " ".join(f"Sentence {index} shows a clear visual beat." for index in range(1, 90))
        llm = ChunkRangeLLM()

        result = segment_passages_with_llm(text, llm=llm, target_count=2)

        self.assertEqual(len(llm.prompts), 0)
        self.assertEqual(len(result.passages), 2)
        self.assertEqual(result.source, "targeted")
        self.assertIn("pre-grouped large chapter into 2 target regions", result.note)

    def test_invalid_llm_ranges_fall_back_for_that_chunk(self) -> None:
        text = "One figure waits. Another arrives. They embrace."
        llm = FakeLLM('{"vignettes":[{"start":1,"end":1},{"start":3,"end":3}]}')

        result = segment_passages_with_llm(text, llm=llm)

        self.assertEqual(result.source, "mixed")
        self.assertEqual(result.passages, fallback_segment_passages(text))
        self.assertIn("non-contiguous", result.note)

    def test_fallback_combines_tiny_transitional_sentences(self) -> None:
        passages = fallback_segment_passages(
            "He waited.\n\n"
            "The door opened.\n\n"
            "A woman entered with a lantern, and the room changed at once."
        )

        self.assertLess(len(passages), 3)
        self.assertIn("He waited.", passages[0])


if __name__ == "__main__":
    unittest.main()

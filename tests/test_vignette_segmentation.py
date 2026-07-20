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
        if "Candidate beats:" in prompt:
            target_match = re.search(r"to approximately (\d+) final", prompt)
            target = int(target_match.group(1)) if target_match is not None else len(indexes)
            count = max(1, min(target, len(indexes)))
            ends = [max(1, round(position * len(indexes) / count)) for position in range(1, count + 1)]
            ends[-1] = indexes[-1]
            return '{"ends":[' + ",".join(str(end) for end in ends) + "]}"
        target_match = re.search(r"Aim for about (\d+) vignettes", prompt)
        count = min(int(target_match.group(1)), len(indexes)) if target_match is not None else 1
        end_positions = [max(1, round(position * len(indexes) / count)) for position in range(1, count + 1)]
        end_positions[-1] = len(indexes)
        start_position = 1
        entries: list[str] = []
        for end_position in end_positions:
            entries.append(
                f'{{"start":{indexes[start_position - 1]},"end":{indexes[end_position - 1]},"reason":"chunk beat"}}'
            )
            start_position = end_position + 1
        return '{"vignettes":[' + ",".join(entries) + "]}"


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


class UnderProducingLLM:
    def __init__(self) -> None:
        self.config = SimpleNamespace(n_ctx=8192)
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        self.prompts.append(prompt)
        indexes = [int(match.group(1)) for match in re.finditer(r"^(\d+)\. ", prompt, re.MULTILINE)]
        if "Candidate beats:" in prompt:
            return f'{{"ends":[{indexes[-1]}]}}'
        return (
            '{"vignettes":['
            f'{{"start":{indexes[0]},"end":{indexes[-1]},"reason":"one oversized catch-all"}}'
            "]}"
        )


class VignetteSegmentationTests(unittest.TestCase):
    def test_32k_llm_segments_complete_chapter_in_one_compact_boundary_call(self) -> None:
        text = " ".join(f"Sentence {index} shows a distinct narrative moment." for index in range(1, 121))
        units = text_units(text)
        llm = FullContextLLM([20, 65, len(units)])

        result = segment_passages_with_llm(
            text,
            llm=llm,
            target_count=3,
            illustration_directions="Focus on consequential actions performed by Victor.",
        )

        self.assertEqual(result.source, "llm")
        self.assertEqual(result.note, "single full-chapter context pass")
        self.assertEqual(len(result.passages), 3)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn('Return only compact JSON in this form: {"vignettes"', llm.prompts[0])
        self.assertIn("Vignette lengths may vary dramatically", llm.prompts[0])
        self.assertIn("Do not use evenly spaced endpoints", llm.prompts[0])
        self.assertIn("sitting or working in the same office", llm.prompts[0])
        self.assertIn("same subject + same central activity + same setting + same dramatic state", llm.prompts[0].lower())
        self.assertIn("do not fall below 2 entries", llm.prompts[0])
        self.assertIn("Choose approximately 3", llm.prompts[0])
        self.assertIn("aiming closest to 3", llm.prompts[0])
        self.assertIn("Optional project illustration direction", llm.prompts[0])
        self.assertIn("consequential actions performed by Victor", llm.prompts[0])
        self.assertIn("cannot invent, omit, reorder, or rewrite manuscript events", llm.prompts[0])
        self.assertLessEqual(llm.max_tokens[0], 512)

    def test_chunked_segmentation_receives_free_form_illustration_direction(self) -> None:
        text = "The father waits. Victor opens the door. Victor runs into the storm. The room falls silent."
        llm = FakeLLM(
            '{"vignettes":['
            '{"start":1,"end":2,"reason":"waiting and opening"},'
            '{"start":3,"end":4,"reason":"departure and aftermath"}'
            "]}"
        )

        result = segment_passages_with_llm(
            text,
            llm=llm,
            illustration_directions="Showcase the physical consequences of Victor's choices.",
        )

        self.assertEqual(result.source, "llm")
        self.assertIn("Showcase the physical consequences of Victor's choices.", llm.prompts[0])
        self.assertIn("relative emphasis and vignette boundaries", llm.prompts[0])

    def test_segmentation_omits_direction_block_when_project_has_none(self) -> None:
        text = "The father waits. Victor opens the door."
        llm = FakeLLM('{"vignettes":[{"start":1,"end":2,"reason":"one situation"}]}')

        segment_passages_with_llm(text, llm=llm)

        self.assertNotIn("Optional project illustration direction", llm.prompts[0])

    def test_full_chapter_rejects_a_count_far_below_the_requested_density(self) -> None:
        text = " ".join(f"Sentence {index} continues one coherent visual situation." for index in range(1, 41))
        units = text_units(text)
        llm = FullContextLLM([20, len(units)])

        result = segment_passages_with_llm(text, llm=llm, target_count=6)

        self.assertEqual(result.source, "mixed")
        self.assertEqual(len(result.passages), 6)
        self.assertGreaterEqual(len(llm.prompts), 4)
        self.assertIn("expected between 5 and 7", result.note)

    def test_full_chapter_endpoints_reject_budget_exhaustion_catch_all(self) -> None:
        with self.assertRaises(ValueError) as error:
            _ranges_from_endpoints({"ends": [*range(1, 20), 100]}, last_index=100, target_count=20)

        self.assertIn("catch-all final segment", str(error.exception))

    def test_preferred_scene_count_allows_a_modest_semantic_tolerance(self) -> None:
        accepted = _ranges_from_endpoints(
            {"ends": [9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 100]},
            last_index=100,
            target_count=10,
        )

        self.assertEqual(len(accepted), 11)
        with self.assertRaises(ValueError) as error:
            _ranges_from_endpoints(
                {"ends": [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 100]},
                last_index=100,
                target_count=10,
            )

        self.assertIn("expected between 8 and 12", str(error.exception))

    def test_requested_twenty_scenes_cannot_collapse_to_five_long_passages(self) -> None:
        text = " ".join(
            f"Sentence {index} shows a character crossing the room and beginning another visible action."
            for index in range(1, 701)
        )
        llm = UnderProducingLLM()

        result = segment_passages_with_llm(text, llm=llm, target_count=20)
        passage_word_counts = [len(passage.split()) for passage in result.passages]

        self.assertGreaterEqual(len(result.passages), 16)
        self.assertLessEqual(len(result.passages), 24)
        self.assertLess(max(passage_word_counts), 600)
        self.assertTrue(any("CORRECTION REQUIRED" in prompt for prompt in llm.prompts))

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
        self.assertTrue(all(len(prompt.split()) < 3300 for prompt in llm.prompts))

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
        self.assertIn("Aim for about 2 vignettes", llm.prompts[0])
        self.assertEqual(llm.max_tokens[0], 768)

    def test_chunked_segmentation_allows_meaningful_ranges_within_tolerance(self) -> None:
        text = "One waits. Two remains beside him. Three leaves. Four follows."
        llm = FakeLLM(
            '{"vignettes":['
            '{"start":1,"end":2,"reason":"waiting together"},'
            '{"start":3,"end":4,"reason":"leaving together"}'
            "]}",
        )

        result = segment_passages_with_llm(text, llm=llm, target_count=3)

        self.assertEqual(len(result.passages), 2)
        self.assertEqual(result.source, "llm")

    def test_llm_segmentation_scales_response_budget_for_many_targets(self) -> None:
        text = " ".join(f"Sentence {index} shows motion." for index in range(1, 21))
        llm = ChunkRangeLLM()

        result = segment_passages_with_llm(text, llm=llm, target_count=20)

        self.assertEqual(len(result.passages), 20)
        self.assertGreaterEqual(llm.max_tokens[0], 2048)

    def test_fallback_segmentation_can_target_scene_count(self) -> None:
        passages = fallback_segment_passages(
            "One waits. Two arrives. Three leaves. Four watches. Five follows.",
            target_count=3,
        )

        self.assertLessEqual(len(passages), 3)

    def test_chunked_llm_segmentation_enforces_chapter_target_count(self) -> None:
        text = " ".join(f"Sentence {index} shows a clear visual beat." for index in range(1, 401))
        llm = ChunkRangeLLM()

        result = segment_passages_with_llm(
            text,
            llm=llm,
            target_count=2,
            illustration_directions="Favor Victor's consequential actions.",
        )

        self.assertGreaterEqual(len(llm.prompts), 2)
        self.assertIn("Candidate beats:", llm.prompts[-1])
        self.assertIn("Favor Victor's consequential actions.", llm.prompts[-1])
        self.assertEqual(len(result.passages), 2)
        self.assertEqual(result.source, "llm")
        self.assertIn("mapped", result.note)
        self.assertIn("reduced candidate beats", result.note)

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

from __future__ import annotations

import unittest
from unittest.mock import patch

from pipeline.bible_synthesis import (
    MAX_SYNTHESIZED_CHARACTERS,
    MAX_SYNTHESIZED_LOCATIONS,
    analyze_bible,
    bible_from_payload,
    merge_bible_evidence,
    merge_bible_supplement,
    representative_excerpts,
    synthesize_bible_with_llm,
)


class BibleSynthesisTests(unittest.TestCase):
    def test_bible_from_payload_normalizes_llm_entities(self) -> None:
        bible = bible_from_payload(
            {
                "world_setting": {
                    "prose_card": "A sober European household drama.",
                    "period": "early nineteenth century",
                    "geography": "Geneva",
                    "art_style": "restrained ink wash illustration",
                },
                "characters": [
                    {
                        "id": "Elizabeth Lavenza",
                        "display_name": "Elizabeth Lavenza",
                        "blurb": "A fair child adopted into Victor's family.",
                        "prompt_tokens": "fair child, golden hair",
                    }
                ],
                "locations": {
                    "Lake Como": {
                        "display_name": "Lake Como",
                        "type": "lakeside",
                        "physical": "A bright lakeside with poor cottages.",
                    }
                },
            }
        )

        self.assertEqual(bible.world_setting.prose_card, "A sober European household drama.")
        self.assertEqual(bible.world_setting.art_style, "restrained ink wash illustration")
        self.assertIn("elizabeth_lavenza", bible.characters)
        self.assertEqual(bible.characters["elizabeth_lavenza"].prompt_tokens, "fair child, golden hair")
        self.assertIn("lake_como", bible.locations)
        self.assertEqual(bible.locations["lake_como"].type, "lakeside")

    def test_bible_from_payload_preserves_explicit_character_identity_lock(self) -> None:
        bible = bible_from_payload(
            {
                "world_setting": {"prose_card": "A contemporary coastal city."},
                "characters": [
                    {
                        "id": "mara",
                        "display_name": "Mara",
                        "blurb": "A methodical harbor investigator.",
                        "approximate_age": "late 30s",
                        "race_or_ethnicity": "Black British",
                        "skin_tone": "deep brown skin",
                        "hair": "black shoulder-length microbraids, center part",
                        "eye_color": "dark brown",
                        "facial_features": "oval face, high cheekbones, small scar through left eyebrow",
                        "prompt_tokens": "athletic build, navy field coat",
                    }
                ],
                "locations": [],
            }
        )

        mara = bible.characters["mara"]
        self.assertEqual(mara.approximate_age, "late 30s")
        self.assertEqual(mara.eye_color, "dark brown")
        self.assertIn("black shoulder-length microbraids", mara.appearance_prompt())
        self.assertIn("small scar through left eyebrow", mara.appearance_prompt())
        self.assertIn("dark brown eyes", mara.appearance_prompt())

    def test_representative_excerpts_cover_beginning_middle_and_end(self) -> None:
        text = " ".join(f"word{index}" for index in range(100))

        excerpts = representative_excerpts(text, max_words=20, max_excerpts=3)

        self.assertEqual(len(excerpts), 3)
        self.assertTrue(excerpts[0].startswith("word0 "))
        self.assertIn("word50", excerpts[1])
        self.assertTrue(excerpts[-1].endswith(" word99"))

    def test_representative_excerpts_overlap_on_sentence_boundaries(self) -> None:
        text = " ".join(
            f"Sentence {index} keeps a complete narrative boundary."
            for index in range(30)
        )

        excerpts = representative_excerpts(text, max_words=48, max_excerpts=6)

        self.assertGreater(len(excerpts), 1)
        self.assertTrue(all(excerpt.endswith(".") for excerpt in excerpts))
        first_words = set(excerpts[0].split())
        second_words = set(excerpts[1].split())
        self.assertTrue(first_words.intersection(second_words))

    def test_merge_bible_evidence_deduplicates_aliases_and_overlap(self) -> None:
        evidence = merge_bible_evidence(
            [
                {
                    "world": {"period": ["early nineteenth century"]},
                    "characters": [
                        {
                            "id": "roy",
                            "display_name": "Roy",
                            "aliases": ["the foreman"],
                            "hair": ["short black hair"],
                            "facts": ["supervises the moving crew"],
                        }
                    ],
                    "locations": [],
                },
                {
                    "world": {"period": ["early nineteenth century"]},
                    "characters": [
                        {
                            "id": "the_foreman",
                            "display_name": "The Foreman",
                            "aliases": ["Roy"],
                            "facts": ["supervises the moving crew", "speaks to Tara"],
                        }
                    ],
                    "locations": [],
                },
            ]
        )

        self.assertEqual(evidence["world"]["period"], ["early nineteenth century"])
        self.assertEqual(len(evidence["characters"]), 1)
        self.assertEqual(
            evidence["characters"][0]["facts"],
            ["supervises the moving crew", "speaks to Tara"],
        )

    def test_bible_from_payload_skips_sentence_artifacts(self) -> None:
        bible = bible_from_payload(
            {
                "world_setting": {"prose_card": "A setting card."},
                "characters": [
                    {"id": "but", "display_name": "But"},
                    {"id": "caroline_beaufort", "display_name": "Caroline Beaufort"},
                ],
                "locations": [{"id": "genevese", "display_name": "Genevese"}],
            }
        )

        self.assertNotIn("but", bible.characters)
        self.assertIn("caroline_beaufort", bible.characters)
        self.assertEqual(bible.locations, {})

    def test_bible_from_payload_accepts_compact_world_setting(self) -> None:
        bible = bible_from_payload(
            {
                "world_setting": "Genevese republic",
                "characters": {"Beaufort": {"display_name": "Beaufort", "blurb": "A fallen merchant."}},
                "locations": {"Lucerne": {"display_name": "Lucerne", "type": "town"}},
            }
        )

        self.assertEqual(bible.world_setting.prose_card, "Genevese republic")
        self.assertIn("beaufort", bible.characters)
        self.assertIn("lucerne", bible.locations)

    def test_bible_from_payload_caps_oversized_entity_lists(self) -> None:
        bible = bible_from_payload(
            {
                "world_setting": {"prose_card": "A setting card."},
                "characters": [
                    {"id": f"person_{index}", "display_name": f"Person {index}"}
                    for index in range(MAX_SYNTHESIZED_CHARACTERS + 10)
                ],
                "locations": [
                    {"id": f"place_{index}", "display_name": f"Place {index}"}
                    for index in range(MAX_SYNTHESIZED_LOCATIONS + 10)
                ],
            }
        )

        self.assertEqual(len(bible.characters), MAX_SYNTHESIZED_CHARACTERS)
        self.assertEqual(len(bible.locations), MAX_SYNTHESIZED_LOCATIONS)

    def test_merge_supplement_keeps_llm_cards_and_adds_missing_entities(self) -> None:
        primary = bible_from_payload(
            {
                "world_setting": {
                    "prose_card": "An LLM setting card with enough detail to keep.",
                    "geography": "Lucerne",
                },
                "characters": [{"id": "beaufort", "display_name": "Beaufort", "blurb": "LLM blurb."}],
                "locations": [{"id": "lucerne", "display_name": "Lucerne"}],
            }
        )
        supplement = bible_from_payload(
            {
                "world_setting": {"geography": "Lake of Como"},
                "characters": [
                    {"id": "caroline_beaufort", "display_name": "Caroline Beaufort"},
                    {"id": "elizabeth_lavenza", "display_name": "Elizabeth Lavenza"},
                ],
                "locations": [{"id": "lake_of_como", "display_name": "Lake of Como"}],
            }
        )

        merged = merge_bible_supplement(primary, supplement)

        self.assertEqual(merged.world_setting.prose_card, "An LLM setting card with enough detail to keep.")
        self.assertEqual(merged.characters["beaufort"].blurb, "LLM blurb.")
        self.assertIn("caroline_beaufort", merged.characters)
        self.assertIn("elizabeth_lavenza", merged.characters)
        self.assertIn("lake_of_como", merged.locations)
        self.assertIn("Lake of Como", merged.world_setting.geography)

    def test_merge_supplement_fills_missing_identity_fields_without_recasting_character(self) -> None:
        primary = bible_from_payload(
            {
                "world_setting": {"prose_card": "A city."},
                "characters": [
                    {
                        "id": "mara",
                        "display_name": "Mara",
                        "hair": "short black curls",
                        "eye_color": "hazel",
                    }
                ],
            }
        )
        supplement = bible_from_payload(
            {
                "world_setting": {"prose_card": "A city at night."},
                "characters": [
                    {
                        "id": "mara",
                        "display_name": "Mara",
                        "approximate_age": "early 30s",
                        "hair": "long red hair",
                        "eye_color": "blue",
                        "facial_features": "square face, arched brows, dimpled chin",
                    }
                ],
            }
        )

        merged = merge_bible_supplement(primary, supplement)

        self.assertEqual(merged.characters["mara"].hair, "short black curls")
        self.assertEqual(merged.characters["mara"].eye_color, "hazel")
        self.assertEqual(merged.characters["mara"].approximate_age, "early 30s")
        self.assertIn("dimpled chin", merged.characters["mara"].facial_features)

    def test_analyze_bible_surfaces_llm_failure_without_fallback(self) -> None:
        with patch(
            "pipeline.bible_synthesis.synthesize_bible_with_llm",
            side_effect=RuntimeError("model unavailable"),
        ):
            result = analyze_bible("Caroline Beaufort went to Lucerne.", use_llm=True)

        self.assertEqual(result.source, "failed")
        self.assertIn("model unavailable", result.note)
        self.assertEqual(result.bible.characters, {})
        self.assertEqual(result.bible.locations, {})
        self.assertEqual(result.bible.world_setting.period, "")

    def test_bible_synthesis_uses_shared_text_llm_cache(self) -> None:
        class FakeBibleLLM:
            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                return (
                    '{"world_setting":{"prose_card":"A lake city.","period":"winter"},'
                    '"characters":[{"id":"mara","display_name":"Mara"}],"locations":[]}'
                )

        with patch("pipeline.bible_synthesis.cached_text_llm", return_value=FakeBibleLLM()) as cached:
            bible = synthesize_bible_with_llm("Mara crossed the lake city in winter.")

        cached.assert_called_once()
        self.assertEqual(bible.world_setting.period, "winter")
        self.assertIn("mara", bible.characters)

    def test_bible_synthesis_requests_specific_missing_character_appearance(self) -> None:
        class CapturingBibleLLM:
            prompt = ""
            system_prompt = ""

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.prompt = prompt
                self.system_prompt = system_prompt
                return (
                    '{"world_setting":{"prose_card":"A harbor city."},'
                    '"characters":[{"id":"mara","display_name":"Mara",'
                    '"approximate_age":"late 30s","race_or_ethnicity":"Black British",'
                    '"skin_tone":"deep brown","hair":"black shoulder-length microbraids",'
                    '"eye_color":"dark brown","facial_features":"oval face, high cheekbones",'
                    '"prompt_tokens":"late 30s, deep brown skin, black microbraids, dark brown eyes"}],'
                    '"locations":[]}'
                )

        llm = CapturingBibleLLM()
        with patch("pipeline.bible_synthesis.cached_text_llm", return_value=llm):
            bible = synthesize_bible_with_llm("Mara crossed the harbor.")

        self.assertIn("Never write unspecified", llm.prompt)
        self.assertIn("race_or_ethnicity", llm.prompt)
        self.assertIn("color, length, texture, and style", llm.prompt)
        self.assertIn("Do not rely on stereotypes", llm.system_prompt)
        self.assertEqual(bible.characters["mara"].approximate_age, "late 30s")

    def test_long_bible_synthesis_batches_evidence_then_reduces_once(self) -> None:
        class BatchedBibleLLM:
            supports_parallel_completions = True

            def __init__(self) -> None:
                self.batch_prompts: list[str] = []
                self.final_prompts: list[str] = []

            def complete_batch(
                self,
                prompts: list[str],
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> list[str]:
                self.batch_prompts = prompts
                outputs = []
                for index, _prompt in enumerate(prompts):
                    fact = "crosses the winter harbor" if index == 0 else "returns to the harbor office"
                    outputs.append(
                        '{"world":{"period":["winter"]},"characters":['
                        '{"id":"mara","display_name":"Mara","aliases":[],"facts":["'
                        + fact
                        + '"]}],"locations":[{"id":"harbor","display_name":"Harbor",'
                        '"aliases":[],"physical":["stone quay"]}]}'
                    )
                return outputs

            def complete(
                self,
                prompt: str,
                system_prompt: str = "",
                max_tokens: int = 512,
                temperature: float = 0.2,
            ) -> str:
                self.final_prompts.append(prompt)
                return (
                    '{"world_setting":{"prose_card":"A winter harbor story.","period":"winter"},'
                    '"characters":[{"id":"mara","display_name":"Mara","approximate_age":"late 30s",'
                    '"race_or_ethnicity":"Black British","skin_tone":"deep brown",'
                    '"hair":"black shoulder-length microbraids","eye_color":"dark brown",'
                    '"facial_features":"oval face with high cheekbones"}],'
                    '"locations":[{"id":"harbor","display_name":"Harbor","physical":"stone quay"}]}'
                )

        llm = BatchedBibleLLM()
        manuscript = " ".join(
            f"Mara crosses the winter harbor during passage {index}."
            for index in range(320)
        )
        with patch("pipeline.bible_synthesis.cached_text_llm", return_value=llm):
            bible = synthesize_bible_with_llm(manuscript)

        self.assertGreater(len(llm.batch_prompts), 1)
        self.assertEqual(len(llm.final_prompts), 1)
        self.assertIn("crosses the winter harbor", llm.final_prompts[0])
        self.assertIn("returns to the harbor office", llm.final_prompts[0])
        self.assertIn("mara", bible.characters)
        self.assertIn("harbor", bible.locations)

    def test_analyze_bible_disabled_does_not_run_heuristic_fallback(self) -> None:
        result = analyze_bible("Caroline Beaufort went to Lucerne.", use_llm=False)

        self.assertEqual(result.source, "disabled")
        self.assertEqual(result.bible.characters, {})
        self.assertEqual(result.bible.locations, {})


if __name__ == "__main__":
    unittest.main()

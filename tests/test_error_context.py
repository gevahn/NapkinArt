from __future__ import annotations

import unittest

from bible.bible import Bible, Character, WorldSetting
from bible.vignette import LoraActive, Vignette
from pipeline.error_context import MAX_TECHNICAL_DETAIL_CHARS, build_error_context, classify_error, static_error_explanation


class ErrorContextTests(unittest.TestCase):
    def test_classify_error_detects_common_generation_failures(self) -> None:
        self.assertEqual(classify_error("CUDA out of memory while allocating"), "oom")
        self.assertEqual(classify_error("Requested tokens exceed context window"), "llm_timeout")
        self.assertEqual(classify_error("missing lora file"), "lora_conflict")
        self.assertEqual(classify_error("prompt was empty"), "bad_prompt")
        self.assertEqual(classify_error("Flux returned a flat black image"), "invalid_image")

    def test_build_error_context_includes_vignette_and_bible(self) -> None:
        bible = Bible(
            world_setting=WorldSetting(prose_card="A wet city."),
            characters={"elena": Character(id="elena", display_name="Elena", blurb="A tired investigator.")},
        )
        vignette = Vignette(
            id="v001",
            chapter=1,
            index=1,
            source_text="Elena waits in the rain.",
            image_prompt="Elena in rain, painterly illustration",
            entities_present=["elena"],
            loras_active=[LoraActive(id="watercolor", weight=0.7, sha256="abc")],
        )

        context = build_error_context("CUDA out of memory", bible, vignette, resolution=(768, 768), steps=16)

        self.assertEqual(context.error_type, "oom")
        self.assertEqual(context.vignette_id, "v001")
        self.assertEqual(context.loras_active[0]["id"], "watercolor")
        self.assertEqual(context.bible_snapshot["characters"]["elena"], "A tired investigator.")
        self.assertEqual(context.to_dict()["resolution"], [768, 768])

    def test_static_error_explanation_returns_actionable_text(self) -> None:
        context = build_error_context("prompt was empty", Bible(), Vignette(id="v001", chapter=1, index=1))

        message, action = static_error_explanation(context)

        self.assertIn("prompt", message.lower())
        self.assertIn("regenerate", action.lower())

    def test_static_error_explanation_for_invalid_image_mentions_previous_preview(self) -> None:
        context = build_error_context(
            "Flux returned a flat black image",
            Bible(),
            Vignette(id="v001", chapter=1, index=1),
        )

        message, action = static_error_explanation(context)

        self.assertEqual(context.error_type, "invalid_image")
        self.assertIn("previous preview", message.lower())
        self.assertIn("regenerate", action.lower())

    def test_error_context_is_defensive_with_bad_lora_shapes_and_large_bible(self) -> None:
        bible = Bible(
            characters={
                f"c{i}": Character(id=f"c{i}", display_name=f"Character {i}", blurb="word " * 200)
                for i in range(20)
            }
        )
        vignette = Vignette(id="v001", chapter=1, index=1)
        vignette.loras_active = ["loose_lora_value"]  # type: ignore[list-item]

        context = build_error_context("something failed", bible, vignette)

        self.assertEqual(context.loras_active, [{"id": "loose_lora_value"}])
        self.assertLessEqual(len(context.bible_snapshot["characters"]), 12)
        self.assertTrue(next(iter(context.bible_snapshot["characters"].values())).endswith("..."))

    def test_error_context_caps_technical_detail_and_accepts_single_entity_id(self) -> None:
        bible = Bible(characters={"elena": Character(id="elena", display_name="Elena", blurb="Grounded card.")})
        vignette = Vignette(id="v001", chapter=1, index=1, entities_present="elena")  # type: ignore[arg-type]

        context = build_error_context("x" * 5000, bible, vignette)

        self.assertLessEqual(len(context.technical_detail), MAX_TECHNICAL_DETAIL_CHARS)
        self.assertEqual(context.bible_snapshot["characters"], {"elena": "Grounded card."})


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from dataclasses import dataclass

from bible.bible import Bible, Character, WorldSetting
from pipeline.sanity_check import check_pipeline_output


@dataclass
class _VignetteStub:
    source_text: str
    narrative_weight: str = "significant"


class SanityCheckTests(unittest.TestCase):
    def test_flags_empty_bible_before_generation(self) -> None:
        flags = check_pipeline_output(Bible(), [_VignetteStub("A scene.")])

        codes = {flag.code for flag in flags}
        self.assertIn("missing_world_setting", codes)
        self.assertIn("no_named_characters", codes)
        self.assertTrue(all(flag.can_continue for flag in flags))

    def test_flags_all_transitional_vignettes(self) -> None:
        bible = Bible(
            world_setting=WorldSetting(prose_card="A wet city."),
            characters={"elena": Character(id="elena", display_name="Elena")},
        )

        flags = check_pipeline_output(
            bible,
            [_VignetteStub("A bridge.", "transitional"), _VignetteStub("A pause.", "transitional")],
        )

        self.assertEqual([flag.code for flag in flags], ["all_transitional"])

    def test_flags_unusually_sparse_segmentation(self) -> None:
        bible = Bible(
            world_setting=WorldSetting(prose_card="A wet city."),
            characters={"elena": Character(id="elena", display_name="Elena")},
        )
        text = "word " * 3000

        flags = check_pipeline_output(bible, [_VignetteStub("One scene.")], input_text=text)

        self.assertEqual([flag.code for flag in flags], ["few_vignettes"])

    def test_good_output_has_no_flags(self) -> None:
        bible = Bible(
            world_setting=WorldSetting(prose_card="A wet city."),
            characters={"elena": Character(id="elena", display_name="Elena")},
        )
        vignettes = [_VignetteStub("Scene text.") for _ in range(5)]

        self.assertEqual(check_pipeline_output(bible, vignettes, input_text="word " * 1500), [])


if __name__ == "__main__":
    unittest.main()

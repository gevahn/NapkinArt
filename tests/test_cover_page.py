from __future__ import annotations

import unittest
from pathlib import Path

from bible.bible import Bible, Character, Location, WorldSetting
from ui.app_state import NapkinArtProjectView, VignetteView
from ui.cover_page import cover_page_summary


class CoverPageTests(unittest.TestCase):
    def test_cover_page_summary_counts_project_state(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("."),
            name="Cover Fixture",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="one two three",
            passages=["one two three"],
            vignettes=[VignetteView(1, "one two three", "A scene.", "prompt", "pending", False, False)],
            vignette_count=1,
            bible=Bible(
                world_setting=WorldSetting(prose_card="A wet city."),
                characters={"elena": Character(id="elena", display_name="Elena")},
                locations={"harbor": Location(id="harbor", display_name="Harbor")},
            ),
        )

        summary = cover_page_summary(project)

        self.assertEqual(summary.title, "Cover Fixture")
        self.assertEqual(summary.word_count, 3)
        self.assertEqual(summary.passage_count, 1)
        self.assertEqual(summary.character_count, 1)
        self.assertEqual(summary.location_count, 1)


if __name__ == "__main__":
    unittest.main()

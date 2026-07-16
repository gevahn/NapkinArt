from __future__ import annotations

import unittest

from bible.bible import Character, Location, WorldSetting
from bible.snapshot import BibleSnapshot
from ui.snapshot_viewer import snapshot_to_prose


class SnapshotViewerTests(unittest.TestCase):
    def test_snapshot_to_prose_renders_bible_sections(self) -> None:
        snapshot = BibleSnapshot(
            generated_at="2026-06-29T00:00:00Z",
            napkin_art_version="0.1.0",
            world_setting=WorldSetting(
                prose_card="A wet city.",
                period="late nineteenth century",
                geography="Harbor district",
                palette="green glass, rain-black stone",
            ),
            characters={
                "elena": Character(
                    id="elena",
                    display_name="Elena",
                    blurb="A tired investigator.",
                    prompt_tokens="silver-streaked hair, linen jacket",
                )
            },
            locations={
                "harbor": Location(
                    id="harbor",
                    display_name="Old Harbor",
                    type="exterior",
                    physical="Wet cobblestones under gaslight.",
                )
            },
        )

        prose = snapshot_to_prose(snapshot, chapter_title="Chapter 3")

        self.assertIn("Chapter 3 Bible (snapshot)", prose)
        self.assertIn("Generated: 2026-06-29T00:00:00Z", prose)
        self.assertIn("World Setting", prose)
        self.assertIn("A wet city.", prose)
        self.assertIn("- Elena - A tired investigator.", prose)
        self.assertIn("- Old Harbor - exterior - Wet cobblestones under gaslight.", prose)

    def test_snapshot_to_prose_names_empty_sections(self) -> None:
        prose = snapshot_to_prose(BibleSnapshot(), chapter_title="Chapter 1")

        self.assertIn("No world setting was captured", prose)
        self.assertIn("No characters were captured", prose)
        self.assertIn("No locations were captured", prose)


if __name__ == "__main__":
    unittest.main()

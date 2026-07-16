from __future__ import annotations

import unittest

from bible.screenplay import detect_screenplay_scene_entries, storyboard_passages_for_scene, storyboard_prompt


class ScreenplayTests(unittest.TestCase):
    def test_detects_scene_headings_and_splits_shot_note_panels(self) -> None:
        text = """Title: Fixture

EXT. ROAD - DAY

[WIDE - car on empty road]
A car passes a line of bare trees.

[CLOSE - driver's hands]
The driver grips the wheel.

DRIVER
Almost there.

INT. HOUSE - NIGHT

The room is quiet except for the radio.
"""

        entries = detect_screenplay_scene_entries(text)
        first_scene = text[int(entries[0]["_start"]) : int(entries[0]["_end"])]
        second_scene = text[int(entries[1]["_start"]) : int(entries[1]["_end"])]

        self.assertEqual([entry["title"] for entry in entries], ["EXT. ROAD - DAY", "INT. HOUSE - NIGHT"])
        self.assertEqual(len(storyboard_passages_for_scene(first_scene)), 2)
        self.assertEqual(len(storyboard_passages_for_scene(second_scene)), 1)
        self.assertIn("Dialogue: DRIVER", storyboard_passages_for_scene(first_scene)[1])

    def test_storyboard_prompt_uses_heading_and_shot_note(self) -> None:
        prompt = storyboard_prompt(
            "EXT. ROAD - DAY\n[WIDE - car on empty road]\nA car passes a line of bare trees."
        )

        self.assertIn("wide - car on empty road", prompt)
        self.assertIn("ROAD", prompt)
        self.assertIn("day", prompt)
        self.assertIn("cinematic storyboard frame", prompt)
        self.assertNotIn("Frankenstein", prompt)


if __name__ == "__main__":
    unittest.main()

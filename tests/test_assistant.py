from __future__ import annotations

import unittest
from pathlib import Path

from bible.bible import Bible, Character
from pipeline.assistant import ASSISTANT_SYSTEM_PROMPT, AssistantContext, assistant_context_text, assistant_prompt, build_assistant_context
from ui.app_state import NapkinArtProjectView, VignetteView


class AssistantTests(unittest.TestCase):
    def test_assistant_context_references_scene_and_bible_state(self) -> None:
        project = NapkinArtProjectView(
            folder=Path("."),
            name="Assistant Fixture",
            mode="illustrate",
            chapter_title="Chapter 1",
            input_text="Elena waits in the rain.",
            passages=["Elena waits in the rain."],
            vignettes=[],
            vignette_count=1,
            bible=Bible(characters={"elena": Character(id="elena", display_name="Elena")}),
        )
        vignette = VignetteView(
            index=1,
            source_text="Elena waits in the rain.",
            blurb="Elena stands in a rain-dark street.",
            image_prompt="Elena in rain, painterly illustration",
            status="pending",
            dirty=False,
            locked=False,
        )

        context = build_assistant_context(project, vignette, queue_status="ready")
        text = assistant_context_text(context)
        prompt = assistant_prompt("Why is this too dark?", context)

        self.assertIn("Assistant Fixture", text)
        self.assertIn("1 characters", text)
        self.assertIn("Elena stands", prompt)
        self.assertIn("illustration assistant", ASSISTANT_SYSTEM_PROMPT)

    def test_assistant_context_text_tolerates_partial_counts(self) -> None:
        text = assistant_context_text(
            AssistantContext(
                project_name="Project",
                chapter_title="Chapter",
                vignette_index=1,
                vignette_count=1,
                blurb="",
                image_prompt="",
                source_excerpt="",
                bible_counts={},
            )
        )

        self.assertIn("0 characters, 0 locations", text)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from types import SimpleNamespace

from ui.fonts import manuscript_uses_serif


def _project_with_tone(*, name: str = "Untitled", period: str = "", register: str = "", visual_tone: str = ""):
    world = SimpleNamespace(
        prose_card="",
        period=period,
        register=register,
        visual_tone=visual_tone,
        palette="",
    )
    bible = SimpleNamespace(world_setting=world)
    return SimpleNamespace(name=name, mode="illustrate", bible=bible)


class FontToneTests(unittest.TestCase):
    def test_classical_literary_projects_use_serif_manuscript_text(self) -> None:
        project = _project_with_tone(
            name="Frankenstein Chapters 1-2",
            period="early nineteenth-century Europe",
            register="elevated prose, melancholy reflection",
        )

        self.assertTrue(manuscript_uses_serif(project))

    def test_modern_projects_use_sans_manuscript_text(self) -> None:
        project = _project_with_tone(
            name="Transit Notes",
            period="present day",
            register="modern clipped dialogue",
            visual_tone="minimal contemporary realism",
        )

        self.assertFalse(manuscript_uses_serif(project))

    def test_serif_terms_override_modern_when_tone_is_gothic(self) -> None:
        project = _project_with_tone(
            name="Modern Gothic",
            period="modern",
            register="literary gothic prose",
        )

        self.assertTrue(manuscript_uses_serif(project))


if __name__ == "__main__":
    unittest.main()

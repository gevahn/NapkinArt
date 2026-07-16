from __future__ import annotations

import unittest

from ui.hints import HINTS, hint_text


class HintTests(unittest.TestCase):
    def test_hint_text_returns_registered_hint(self) -> None:
        self.assertIn("natural prose", hint_text("scene_blurb").lower())
        self.assertEqual(hint_text("unknown"), "")
        self.assertIn("lora_registry", HINTS)


if __name__ == "__main__":
    unittest.main()

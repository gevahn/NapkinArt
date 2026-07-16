from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ui import branding
from ui.branding import (
    FOLDED_NAPKIN_ART_ICON_PATH,
    WINDOWS_APP_ICON_PATH,
    ensure_native_app_icon,
    native_icon_sizes_for_dpi,
    toolbar_icon_path,
)
from ui.texture import Texture, release_texture


ROOT = Path(__file__).resolve().parents[1]


class TextureTests(unittest.TestCase):
    def test_release_texture_deletes_gl_texture_once(self) -> None:
        texture = Texture(texture_id=7, width=16, height=16, source_path=Path("preview.png"))

        with patch("ui.texture.GL.glDeleteTextures") as delete:
            release_texture(texture)
            release_texture(texture)

        delete.assert_called_once_with([7])
        self.assertEqual(texture.texture_id, 0)

    def test_toolbar_icons_are_transparent_png_assets(self) -> None:
        icon_dir = ROOT / "ui" / "assets" / "icons"
        expected = {
            "chapters.png",
            "manuscript.png",
            "assistant.png",
            "settings.png",
            "world.png",
            "characters.png",
            "locations.png",
            "trash.png",
        }

        self.assertEqual({path.name for path in icon_dir.glob("*.png")}, expected)
        for icon_name in expected:
            with Image.open(icon_dir / icon_name) as image:
                self.assertEqual(image.size, (64, 64))
                self.assertEqual(image.mode, "RGBA")
                alpha = image.getchannel("A")
                self.assertLess(alpha.getextrema()[0], 255)
                self.assertGreater(alpha.getextrema()[1], 0)

    def test_assistant_uses_folded_napkin_art_branding_icon(self) -> None:
        self.assertEqual(toolbar_icon_path("assistant"), FOLDED_NAPKIN_ART_ICON_PATH)
        self.assertTrue(FOLDED_NAPKIN_ART_ICON_PATH.is_file())
        self.assertTrue(WINDOWS_APP_ICON_PATH.is_file())
        with Image.open(FOLDED_NAPKIN_ART_ICON_PATH) as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.width, image.height)
            self.assertGreaterEqual(image.width, 256)
            alpha_bounds = image.getchannel("A").getbbox()
            self.assertIsNotNone(alpha_bounds)
            assert alpha_bounds is not None
            self.assertGreaterEqual((alpha_bounds[2] - alpha_bounds[0]) / image.width, 0.80)
            self.assertGreaterEqual((alpha_bounds[3] - alpha_bounds[1]) / image.height, 0.70)
        with Image.open(WINDOWS_APP_ICON_PATH) as icon:
            expected_sizes = {(16, 16), (24, 24), (36, 36), (48, 48), (72, 72), (96, 96), (256, 256)}
            self.assertTrue(expected_sizes.issubset(icon.ico.sizes()))

    def test_native_icon_is_retried_until_the_window_exists(self) -> None:
        branding._native_app_icon_applied = False
        try:
            with patch("ui.branding.set_native_app_icon", side_effect=[False, True]) as apply_icon:
                self.assertFalse(ensure_native_app_icon())
                self.assertTrue(ensure_native_app_icon())
                self.assertTrue(ensure_native_app_icon())

            self.assertEqual(apply_icon.call_count, 2)
        finally:
            branding._native_app_icon_applied = False

    def test_native_icon_handles_match_taskbar_size_and_dpi(self) -> None:
        self.assertEqual(native_icon_sizes_for_dpi(96), (48, 24))
        self.assertEqual(native_icon_sizes_for_dpi(144), (72, 36))
        self.assertEqual(native_icon_sizes_for_dpi(192), (96, 48))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from bible.vignette import Vignette, VignetteLayers, VignetteStatus, load_version
from pipeline.versions import (
    clear_vignette,
    current_image_path,
    delete_version,
    list_versions,
    make_current,
    save_version,
    version_image_path,
)


class VersionManagerTests(unittest.TestCase):
    def test_save_make_current_delete_and_clear_preview_versions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir) / "project"
            chapter = project / "chapters" / "ch01"
            vignette = Vignette(
                id="v001",
                chapter=1,
                index=1,
                blurb="First blurb.",
                layers=VignetteLayers(setting="old city"),
                image_prompt="first prompt",
                negative_prompt="blur",
                seed=111,
            )

            red = Image.new("RGB", (4, 4), (255, 0, 0))
            first = save_version(vignette, red, chapter, is_preview=True, steps=8)

            self.assertEqual(first, 1)
            self.assertEqual(vignette.current_version, 1)
            self.assertEqual(vignette.next_version, 2)
            self.assertEqual(vignette.status, VignetteStatus.PREVIEW)
            self.assertEqual(vignette.preview_path, "chapters/ch01/images/v001_preview.png")
            self.assertTrue(current_image_path(vignette, chapter, is_preview=True).is_file())
            self.assertTrue(version_image_path(chapter, 1, 1, is_preview=True).is_file())
            self.assertEqual(load_version(chapter, 1, 1).image_prompt, "first prompt")

            vignette.blurb = "Second blurb."
            vignette.image_prompt = "second prompt"
            vignette.seed = 222
            blue = Image.new("RGB", (4, 4), (0, 0, 255))
            second = save_version(vignette, blue, chapter, is_preview=True, steps=12)

            self.assertEqual(second, 2)
            self.assertEqual(list_versions(vignette, chapter), [1, 2])
            self.assertEqual(Image.open(current_image_path(vignette, chapter, is_preview=True)).getpixel((0, 0)), (0, 0, 255))

            make_current(vignette, 1, chapter)

            self.assertEqual(vignette.current_version, 1)
            self.assertEqual(vignette.blurb, "First blurb.")
            self.assertEqual(vignette.image_prompt, "first prompt")
            self.assertEqual(vignette.seed, 111)
            self.assertEqual(Image.open(current_image_path(vignette, chapter, is_preview=True)).getpixel((0, 0)), (255, 0, 0))

            with self.assertRaises(ValueError):
                delete_version(vignette, 1, chapter)

            delete_version(vignette, 2, chapter)
            self.assertEqual(list_versions(vignette, chapter), [1])
            self.assertFalse(version_image_path(chapter, 1, 2, is_preview=True).exists())

            clear_vignette(vignette, chapter)

            self.assertEqual(vignette.current_version, 0)
            self.assertEqual(vignette.next_version, 1)
            self.assertEqual(vignette.status, VignetteStatus.PENDING)
            self.assertIsNone(vignette.preview_path)
            self.assertEqual(list_versions(vignette, chapter), [])
            self.assertFalse(current_image_path(vignette, chapter, is_preview=True).exists())


if __name__ == "__main__":
    unittest.main()

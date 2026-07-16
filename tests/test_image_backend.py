from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from models.config import ImageBackendConfig
from pipeline.backends.sd_local import StableDiffusionLocalBackend
from pipeline.image_backend import ImageRequest, ImageValidationError, validate_generated_image


class _PipeResult:
    def __init__(self, image: Image.Image) -> None:
        self.images = [image]


class _FakeBlackPipe:
    def __call__(self, **kwargs: object) -> _PipeResult:
        return _PipeResult(Image.new("RGB", (16, 16), (0, 0, 0)))


class _LoadedStableDiffusionBackend(StableDiffusionLocalBackend):
    def load(self) -> None:
        self.pipe = self.pipe or _FakeBlackPipe()
        self.device = "cpu"


class ImageBackendValidationTests(unittest.TestCase):
    def test_rejects_flat_black_generated_image(self) -> None:
        image = Image.new("RGB", (16, 16), (0, 0, 0))

        with self.assertRaises(ImageValidationError) as error:
            validate_generated_image(image, "test backend")

        self.assertIn("flat black image", str(error.exception))

    def test_accepts_dark_but_nonblank_generated_image(self) -> None:
        image = Image.new("RGB", (16, 16), (0, 0, 0))
        image.putpixel((8, 8), (24, 18, 12))

        stats = validate_generated_image(image, "test backend")

        self.assertGreater(stats["max_value"], 2)

    def test_stable_diffusion_does_not_save_flat_black_output(self) -> None:
        backend = _LoadedStableDiffusionBackend(ImageBackendConfig(type="sd_local", model_path="model"))

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "black.png"
            with self.assertRaises(ImageValidationError):
                backend.generate(ImageRequest(prompt="blocked prompt", output_path=output, width=16, height=16))

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from scripts.benchmark_model_stack import ImageCase, parse_image_cases, text_decode_metrics


class ModelStackBenchmarkTests(unittest.TestCase):
    def test_image_case_parser_accepts_repeatable_app_workloads(self) -> None:
        self.assertEqual(
            parse_image_cases("512x512@4, 1024x768@8"),
            [ImageCase(512, 512, 4), ImageCase(1024, 768, 8)],
        )

    def test_image_case_parser_rejects_unaligned_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            parse_image_cases("513x512@4")

    def test_image_case_parser_rejects_missing_cases(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            parse_image_cases("")

    def test_text_decode_metrics_separates_prefill_from_decode_rate(self) -> None:
        metrics = text_decode_metrics(
            [
                {"elapsed_seconds": 0.0, "label": "Writing scenes - 0/608 tokens"},
                {"elapsed_seconds": 2.5, "label": "Writing scenes - 1/608 tokens"},
                {"elapsed_seconds": 4.5, "label": "Writing scenes - 25/608 tokens"},
            ]
        )

        self.assertEqual(metrics["time_to_first_token_seconds"], 2.5)
        self.assertEqual(metrics["decode_tokens_per_second"], 12.0)


if __name__ == "__main__":
    unittest.main()

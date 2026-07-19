from __future__ import annotations

import unittest
from unittest.mock import patch

from pipeline.qwen_cudagraph import qwen_cudagraph_cache_capacity, qwen_cudagraph_enabled


class QwenCUDAGraphTests(unittest.TestCase):
    def test_cache_capacity_uses_reusable_power_of_two_buckets(self) -> None:
        self.assertEqual(qwen_cudagraph_cache_capacity(1400, 8192), 2048)
        self.assertEqual(qwen_cudagraph_cache_capacity(2049, 8192), 4096)
        self.assertEqual(qwen_cudagraph_cache_capacity(7000, 8192), 8192)

    def test_cache_capacity_rejects_context_overflow(self) -> None:
        with self.assertRaises(ValueError):
            qwen_cudagraph_cache_capacity(8193, 8192)

    def test_graph_decode_defaults_on_and_has_an_off_switch(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertTrue(qwen_cudagraph_enabled())
        with patch.dict("os.environ", {"NAPKIN_ART_QWEN_CUDAGRAPH": "0"}):
            self.assertFalse(qwen_cudagraph_enabled())


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Phase 4 performance benchmarking helpers."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.benchmarking import (
    export_benchmark_results,
    get_process_memory_mb,
    save_latency_comparison_plot,
    summarize_latencies,
)


class TestBenchmarking(unittest.TestCase):
    def test_summarize_latencies_exact(self) -> None:
        stats = summarize_latencies([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(stats["count"], 4)
        self.assertAlmostEqual(stats["mean_ms"], 25.0)
        self.assertAlmostEqual(stats["median_ms"], 25.0)
        self.assertAlmostEqual(stats["fps_mean"], 40.0)
        self.assertGreater(stats["p95_ms"], 30.0)
        self.assertGreaterEqual(stats["p99_ms"], stats["p95_ms"])

        empty = summarize_latencies([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["mean_ms"])

        with self.assertRaises(ValueError):
            summarize_latencies([-1.0, 10.0])

    def test_process_memory_positive(self) -> None:
        self.assertGreater(get_process_memory_mb(), 0.0)

    def test_export_and_plot(self) -> None:
        cuda_s = summarize_latencies([20.0, 22.0, 24.0])
        cpu_s = summarize_latencies([90.0, 95.0, 100.0])
        rows = [
            {"device": "cuda:0", "mean_ms": cuda_s["mean_ms"], "fps_mean": cuda_s["fps_mean"]},
            {"device": "cpu", "mean_ms": cpu_s["mean_ms"], "fps_mean": cpu_s["fps_mean"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jp, cp = export_benchmark_results({"cuda": cuda_s, "cpu": cpu_s}, rows, tmp)
            self.assertEqual(json.loads(jp.read_text(encoding="utf-8"))["cuda"]["count"], 3)
            with cp.open("r", encoding="utf-8") as f:
                loaded_rows = list(csv.DictReader(f))
            self.assertEqual(len(loaded_rows), 2)
            png = save_latency_comparison_plot(cuda_s, cpu_s, Path(tmp) / "lat.png")
            self.assertTrue(png.is_file())


if __name__ == "__main__":
    unittest.main()

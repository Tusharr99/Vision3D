"""Unit tests for Phase 1 depth map preprocessing and comparison utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.depth_preprocess import (
    DepthPreprocessConfig,
    compute_valid_mask,
    depth_to_meters,
    preprocess_depth,
    save_depth_comparison_figure,
)
from src.io_utils import load_rgbd_pil, resolve_redwood_sample


class TestDepthPreprocessing(unittest.TestCase):
    def test_invalid_values_sanitized_and_masked(self) -> None:
        raw = np.full((32, 32), 1.5, dtype=np.float32)
        raw[0, 0] = np.nan
        raw[0, 1] = np.inf
        raw[0, 2] = -np.inf
        raw[0, 3] = -0.5
        raw[0, 4] = 0.0
        raw[0, 5] = 0.05  # below min_depth=0.1
        raw[0, 6] = 4.5   # above max_depth=3.0

        cfg = DepthPreprocessConfig(
            min_depth=0.1,
            max_depth=3.0,
            inpaint_missing=False,
            median_ksize=0,
            bilateral_d=0,
        )
        proc, mask, report = preprocess_depth(raw, cfg)

        self.assertEqual(proc.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(proc)))
        self.assertEqual(report["raw_stats"]["nan_count"], 1)
        self.assertEqual(report["raw_stats"]["inf_count"], 2)
        for col in range(7):
            self.assertFalse(bool(mask[0, col]))
            self.assertEqual(float(proc[0, col]), 0.0)
        self.assertAlmostEqual(float(proc[16, 16]), 1.5, places=5)

    def test_median_removes_salt_and_pepper_spikes(self) -> None:
        rng = np.random.default_rng(42)
        clean = np.full((64, 64), 1.8, dtype=np.float32)
        noisy = clean.copy()
        spike_mask = rng.random(clean.shape) < 0.05
        noisy[spike_mask] = rng.choice([0.3, 2.9], size=int(spike_mask.sum()))

        cfg = DepthPreprocessConfig(
            inpaint_missing=False,
            median_ksize=5,
            bilateral_d=0,
        )
        proc, _, _ = preprocess_depth(noisy, cfg)
        err_before = float(np.mean(np.abs(noisy - clean)))
        err_after = float(np.mean(np.abs(proc - clean)))
        self.assertLess(err_after, err_before * 0.25)

    def test_bilateral_reduces_noise_and_preserves_step_edge(self) -> None:
        rng = np.random.default_rng(7)
        clean = np.full((64, 64), 1.2, dtype=np.float32)
        clean[:, 32:] = 2.4  # sharp 1.2 m step edge
        noisy = clean + rng.normal(0.0, 0.02, size=clean.shape).astype(np.float32)

        cfg = DepthPreprocessConfig(
            inpaint_missing=False,
            median_ksize=0,
            bilateral_d=7,
            bilateral_sigma_color=0.06,
            bilateral_sigma_space=5.0,
        )
        proc, _, report = preprocess_depth(noisy, cfg)

        # Flat region noise reduced
        flat_err_raw = float(np.std(noisy[:, :25] - 1.2))
        flat_err_proc = float(np.std(proc[:, :25] - 1.2))
        self.assertLess(flat_err_proc, flat_err_raw * 0.7)

        # Step edge preserved cleanly (contrast across boundary remains near 1.2 m)
        edge_jump = float(np.mean(proc[:, 33]) - np.mean(proc[:, 30]))
        self.assertGreater(edge_jump, 1.1)
        self.assertGreater(report["comparison"]["roughness_reduction_pct"], 0.0)

    def test_small_hole_inpainted_large_void_preserved(self) -> None:
        depth = np.full((80, 80), 1.6, dtype=np.float32)
        # Small interior hole: 5x5 = 25 px (<= max_hole_area_px=100)
        depth[20:25, 20:25] = 0.0
        # Large void: 25x25 = 625 px (> max_hole_area_px=100)
        depth[45:70, 45:70] = 0.0

        cfg = DepthPreprocessConfig(
            inpaint_missing=True,
            max_hole_area_px=100,
            inpaint_radius=3.0,
            median_ksize=0,
            bilateral_d=0,
        )
        proc, mask, report = preprocess_depth(depth, cfg)

        self.assertEqual(report["filled_hole_pixels"], 25)
        self.assertTrue(np.all(mask[20:25, 20:25]))
        np.testing.assert_allclose(proc[20:25, 20:25], 1.6, atol=0.02)

        # Large void must remain invalid (0.0)
        self.assertFalse(np.any(mask[45:70, 45:70]))
        self.assertTrue(np.all(proc[45:70, 45:70] == 0.0))

    def test_invalid_border_does_not_bleed_into_valid_surface(self) -> None:
        depth = np.full((48, 48), 0.15, dtype=np.float32)  # close to min_depth=0.1
        depth[:, :20] = 0.0  # large invalid region right next to valid surface

        cfg = DepthPreprocessConfig(
            min_depth=0.1,
            max_depth=3.0,
            inpaint_missing=False,
            median_ksize=5,
            bilateral_d=7,
            bilateral_sigma_color=0.05,
            bilateral_sigma_space=5.0,
        )
        proc, mask, _ = preprocess_depth(depth, cfg)

        self.assertTrue(np.all(proc[:, :20] == 0.0))
        self.assertTrue(np.all(mask[:, 20:]))
        # Adjacent valid column must stay at 0.15 m without zero-bleed
        np.testing.assert_allclose(proc[:, 20], 0.15, atol=1e-4)

    def test_config_validation_rejects_bad_params(self) -> None:
        with self.assertRaises(ValueError):
            DepthPreprocessConfig(median_ksize=4).validate()
        with self.assertRaises(ValueError):
            DepthPreprocessConfig(min_depth=2.0, max_depth=1.0).validate()
        with self.assertRaises(ValueError):
            DepthPreprocessConfig(depth_scale=0.0).validate()

    def test_redwood_frame_preprocessing_and_plot_export(self) -> None:
        frames, _ = resolve_redwood_sample()
        color_rgb, depth_raw = load_rgbd_pil(frames[0].color_path, frames[0].depth_path)
        cfg = DepthPreprocessConfig(depth_scale=1000.0, min_depth=0.1, max_depth=3.0)

        proc_m, mask, report = preprocess_depth(depth_raw, cfg)
        self.assertEqual(proc_m.shape, depth_raw.shape)
        self.assertEqual(proc_m.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(proc_m)))
        self.assertGreater(int(mask.sum()), int(0.5 * mask.size))
        self.assertTrue(np.all(proc_m[mask] >= cfg.min_depth))
        self.assertTrue(np.all(proc_m[mask] <= cfg.max_depth))
        self.assertTrue(np.all(proc_m[~mask] == 0.0))
        self.assertLessEqual(
            report["comparison"]["roughness_processed_m"],
            report["comparison"]["roughness_raw_m"],
        )

        # Ensure helper consistency
        raw_m = depth_to_meters(depth_raw, depth_scale=1000.0)
        np.testing.assert_array_equal(mask, compute_valid_mask(proc_m, cfg.min_depth, cfg.max_depth))

        with tempfile.TemporaryDirectory() as tmp:
            out_png = save_depth_comparison_figure(
                raw_m,
                proc_m,
                report["comparison"],
                Path(tmp) / "compare.png",
                color_rgb=color_rgb,
                max_depth=cfg.max_depth,
            )
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()

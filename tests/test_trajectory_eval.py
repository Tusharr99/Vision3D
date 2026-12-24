"""Unit tests for Phase 4 ATE / RPE trajectory evaluation (rigid SE(3), no Sim(3))."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.trajectory_eval import (
    align_se3_kabsch,
    evaluate_trajectory,
    save_trajectory_plots,
)


def _pose(yaw_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    a = np.radians(yaw_deg)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [tx, ty, tz]
    return T


class TestTrajectoryEval(unittest.TestCase):
    def test_align_se3_kabsch_exact_no_scaling(self) -> None:
        src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.5]])
        T_true = _pose(35.0, 0.4, -0.3, 0.8)
        tgt = (T_true[:3, :3] @ src.T).T + T_true[:3, 3]

        T_est = align_se3_kabsch(src, tgt)
        np.testing.assert_allclose(T_est, T_true, atol=1e-10)

        # Scaled cloud MUST NOT be rescaled (det(R)=1, rigid SE(3) only)
        tgt_scaled = tgt * 2.0
        T_rigid = align_se3_kabsch(src, tgt_scaled)
        np.testing.assert_allclose(np.linalg.det(T_rigid[:3, :3]), 1.0, atol=1e-10)
        aligned = (T_rigid[:3, :3] @ src.T).T + T_rigid[:3, 3]
        residual = float(np.sqrt(np.mean(np.sum((aligned - tgt_scaled) ** 2, axis=1))))
        self.assertGreater(residual, 0.5)

    def test_zero_error_on_matching_trajectory(self) -> None:
        gt = {i: _pose(i * 4.0, i * 0.05, 0.0, i * 0.01) for i in range(6)}
        # Convert GT into Frame-0 anchored T_{0 <- i}
        G0_inv = np.linalg.inv(gt[0])
        est = {i: G0_inv @ gt[i] for i in range(6)}
        res = evaluate_trajectory(est, gt, rpe_deltas=(1, 2))
        self.assertAlmostEqual(res["ate_frame0_anchored_m"]["rmse"], 0.0, places=9)
        self.assertAlmostEqual(res["ate_se3_aligned_m"]["rmse"], 0.0, places=9)
        self.assertAlmostEqual(res["rpe"]["delta_1"]["trans_err_m"]["rmse"], 0.0, places=9)
        self.assertAlmostEqual(res["rpe"]["delta_1"]["rot_err_deg"]["rmse"], 0.0, places=9)

    def test_known_drift_and_plot_export(self) -> None:
        gt = {i: _pose(0.0, i * 0.1, 0.0, 0.0) for i in range(5)}
        # Add constant 0.02 m per step drift along X
        est = {i: _pose(0.0, i * 0.12, 0.0, 0.0) for i in range(5)}
        res = evaluate_trajectory(est, gt, rpe_deltas=(1,))
        expected_ate = float(np.sqrt(np.mean((np.arange(5) * 0.02) ** 2)))
        self.assertAlmostEqual(res["ate_frame0_anchored_m"]["rmse"], expected_ate, places=6)
        self.assertAlmostEqual(res["rpe"]["delta_1"]["trans_err_m"]["rmse"], 0.02, places=6)
        # SE(3) alignment centers the linear drift -> strictly lower than anchored ATE
        self.assertLess(res["ate_se3_aligned_m"]["rmse"], res["ate_frame0_anchored_m"]["rmse"])

        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = save_trajectory_plots(res, tmp)
            self.assertTrue(p1.is_file())
            self.assertTrue(p2.is_file())

    def test_insufficient_poses_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_trajectory({0: np.eye(4)}, {0: np.eye(4)})


if __name__ == "__main__":
    unittest.main()

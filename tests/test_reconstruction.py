"""Unit and integration tests for Phase 2 multi-frame ICP reconstruction."""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from src.depth_preprocess import DepthPreprocessConfig
from src.io_utils import (
    RGBDFramePaths,
    load_intrinsics_json,
    resolve_redwood_sample,
    validate_point_cloud_geometry,
)
from src.reconstruction import (
    ICPConfig,
    accumulate_global_transforms,
    compose_transforms,
    compute_pose_error,
    export_reconstruction_metrics,
    load_redwood_pose_log,
    reconstruct_sequence,
    register_pair_icp,
    relative_transform_from_extrinsics,
    validate_rigid_transform,
)


def _make_rt(yaw_deg: float, pitch_deg: float, trans: tuple[float, float, float]) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    Rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]]
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Rx
    T[:3, 3] = np.asarray(trans, dtype=np.float64)
    return T


def _make_synthetic_corner_cloud() -> o3d.geometry.PointCloud:
    """Create a 3D orthogonal L-corner + floor scene so all 6 DoF are constrained."""
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 28), np.linspace(0.0, 1.0, 28))
    floor = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 1.5)], axis=-1)
    wall_x = np.stack([np.zeros(xs.size), ys.ravel(), 1.5 + xs.ravel()], axis=-1)
    wall_y = np.stack([xs.ravel(), np.zeros(xs.size), 1.5 + ys.ravel()], axis=-1)
    pts = np.vstack([floor, wall_x, wall_y])

    cols = np.vstack(
        [
            np.tile([0.2, 0.7, 0.4], (len(floor), 1)),
            np.tile([0.8, 0.3, 0.3], (len(wall_x), 1)),
            np.tile([0.3, 0.4, 0.9], (len(wall_y), 1)),
        ]
    )
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30)
    )
    pcd.orient_normals_towards_camera_location(np.array([2.0, 2.0, 0.0]))
    return pcd


class TestTransformMath(unittest.TestCase):
    def test_validate_rigid_transform_accepts_and_rejects(self) -> None:
        T_ok = _make_rt(12.0, -5.0, (0.2, -0.1, 0.3))
        np.testing.assert_allclose(validate_rigid_transform(T_ok), T_ok)

        # Wrong shape
        with self.assertRaises(ValueError):
            validate_rigid_transform(np.eye(3))

        # Reflection (det = -1)
        T_ref = np.eye(4)
        T_ref[0, 0] = -1.0
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_ref)

        # Non-orthogonal rotation
        T_bad = np.eye(4)
        T_bad[0, 0] = 2.0
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_bad)

        # Bad homogeneous row
        T_row = np.eye(4)
        T_row[3, 0] = 0.5
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_row)

    def test_compose_and_accumulate_transforms(self) -> None:
        T01 = _make_rt(5.0, 0.0, (0.1, 0.0, 0.0))
        T12 = _make_rt(-3.0, 4.0, (0.0, 0.2, -0.05))
        composed = compose_transforms(T01, T12)
        acc = accumulate_global_transforms([T01, T12])
        self.assertEqual(len(acc), 3)
        np.testing.assert_allclose(acc[0], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(acc[1], T01, atol=1e-12)
        np.testing.assert_allclose(acc[2], composed, atol=1e-12)

        # Check point mapping consistency: p0 = T01 @ (T12 @ p2) == T02 @ p2
        p2 = np.array([0.4, -0.3, 1.8, 1.0])
        np.testing.assert_allclose(T01 @ (T12 @ p2), acc[2] @ p2, atol=1e-12)

    def test_relative_transform_from_extrinsics_convention(self) -> None:
        E0 = _make_rt(10.0, 0.0, (1.0, 2.0, -0.3))
        E1 = _make_rt(14.0, 2.0, (1.1, 1.9, -0.25))
        T01 = relative_transform_from_extrinsics(E0, E1)

        p_world = np.array([0.3, -0.5, 2.1, 1.0])
        p_cam0 = E0 @ p_world
        p_cam1 = E1 @ p_world
        np.testing.assert_allclose(T01 @ p_cam1, p_cam0, atol=1e-10)

    def test_compute_pose_error(self) -> None:
        T_a = _make_rt(0.0, 0.0, (0.0, 0.0, 0.0))
        T_b = _make_rt(6.0, 0.0, (0.3, 0.4, 0.0))
        rot_err, trans_err = compute_pose_error(T_a, T_b)
        self.assertAlmostEqual(rot_err, 6.0, places=5)
        self.assertAlmostEqual(trans_err, 0.5, places=6)


class TestPairwiseICP(unittest.TestCase):
    def test_point_to_point_recovers_known_transform(self) -> None:
        target = _make_synthetic_corner_cloud()
        T_tgt_from_src = _make_rt(4.0, -2.5, (0.05, -0.04, 0.03))
        source = copy.deepcopy(target)
        source.transform(np.linalg.inv(T_tgt_from_src))

        cfg = ICPConfig(
            method="point_to_point",
            voxel_size=0.04,
            max_correspondence_distance=0.15,
            max_iteration=80,
            coarse_to_fine=False,
            min_fitness=0.90,
            max_rmse=0.02,
        )
        res = register_pair_icp(source, target, cfg, init_transform=np.eye(4))
        self.assertTrue(res.accepted, f"Unexpected rejection: {res.rejection_reason}")
        rot_err, trans_err = compute_pose_error(res.transformation, T_tgt_from_src)
        self.assertLess(rot_err, 1.0)
        self.assertLess(trans_err, 0.015)

    def test_point_to_plane_coarse_to_fine_recovers_larger_transform(self) -> None:
        target = _make_synthetic_corner_cloud()
        T_tgt_from_src = _make_rt(9.0, -5.0, (0.12, -0.08, 0.06))
        source = copy.deepcopy(target)
        source.transform(np.linalg.inv(T_tgt_from_src))

        cfg = ICPConfig(
            method="point_to_plane",
            voxel_size=0.04,
            normal_radius=0.15,
            max_correspondence_distance=0.10,
            coarse_to_fine=True,
            coarse_voxel_size=0.08,
            coarse_correspondence_distance=0.25,
            coarse_max_iteration=60,
            max_iteration=60,
            min_fitness=0.90,
            max_rmse=0.02,
        )
        res = register_pair_icp(source, target, cfg, init_transform=np.eye(4))
        self.assertTrue(res.accepted, f"Unexpected rejection: {res.rejection_reason}")
        self.assertEqual(len(res.stages), 2)
        rot_err, trans_err = compute_pose_error(res.transformation, T_tgt_from_src)
        self.assertLess(rot_err, 0.5)
        self.assertLess(trans_err, 0.01)

    def test_invalid_inputs_raise_errors(self) -> None:
        empty = o3d.geometry.PointCloud()
        non_empty = _make_synthetic_corner_cloud()
        cfg = ICPConfig(method="point_to_point", coarse_to_fine=False)

        with self.assertRaises(ValueError):
            register_pair_icp(empty, non_empty, cfg)

        with self.assertRaises(ValueError):
            register_pair_icp(non_empty, non_empty, cfg, init_transform=np.zeros((4, 4)))

        no_normals = o3d.geometry.PointCloud()
        no_normals.points = o3d.utility.Vector3dVector(np.asarray(non_empty.points))
        cfg_plane = ICPConfig(method="point_to_plane", coarse_to_fine=False)
        with self.assertRaises(ValueError):
            register_pair_icp(no_normals, no_normals, cfg_plane)

        with self.assertRaises(ValueError):
            ICPConfig(method="invalid_method").validate()

    def test_poor_alignment_is_rejected_not_merged(self) -> None:
        target = _make_synthetic_corner_cloud()
        source = copy.deepcopy(target)
        # Shift 10 meters away so zero correspondences exist within max_correspondence_distance
        source.translate([10.0, 10.0, 10.0])

        cfg = ICPConfig(
            method="point_to_plane",
            max_correspondence_distance=0.05,
            coarse_to_fine=False,
            min_fitness=0.50,
            max_rmse=0.04,
        )
        res = register_pair_icp(source, target, cfg)
        self.assertFalse(res.accepted)
        self.assertIsNotNone(res.rejection_reason)
        self.assertEqual(res.num_correspondences, 0)


class TestRedwoodReconstructionIntegration(unittest.TestCase):
    def test_five_frame_redwood_reconstruction_and_exports(self) -> None:
        frames, intr_path = resolve_redwood_sample()
        self.assertEqual(len(frames), 5)
        intr = load_intrinsics_json(intr_path)
        odom = load_redwood_pose_log(intr_path.parent / "odometry.log")
        traj = load_redwood_pose_log(intr_path.parent / "trajectory.log")

        prep_cfg = DepthPreprocessConfig(depth_scale=1000.0, min_depth=0.1, max_depth=3.0)
        icp_cfg = ICPConfig(
            method="point_to_plane",
            init_mode="odometry",
            voxel_size=0.02,
            normal_radius=0.06,
            max_correspondence_distance=0.05,
            coarse_to_fine=True,
            coarse_voxel_size=0.05,
            coarse_correspondence_distance=0.12,
            min_fitness=0.80,
            max_rmse=0.03,
            merge_voxel_size=0.015,
        )

        with tempfile.TemporaryDirectory() as tmp:
            res = reconstruct_sequence(
                frames=frames,
                intrinsic=intr,
                prep_cfg=prep_cfg,
                icp_cfg=icp_cfg,
                odometry_extrinsics=odom,
                trajectory_extrinsics=traj,
                frame_ply_dir=Path(tmp) / "frames",
            )
            self.assertEqual(res.accepted_frame_indices, [0, 1, 2, 3, 4])
            self.assertEqual(len(res.rejected_frame_indices), 0)
            self.assertEqual(len(res.skipped_frames), 0)
            self.assertEqual(len(res.pairwise_results), 4)

            for r in res.pairwise_results:
                self.assertTrue(r.accepted)
                self.assertGreater(r.fitness, 0.90)
                self.assertLess(r.inlier_rmse, 0.02)
                self.assertIsNotNone(r.odometry_rot_err_deg)
                self.assertIsNotNone(r.trajectory_rot_err_deg)

            geom = validate_point_cloud_geometry(
                res.merged_aligned_pcd, depth_trunc=None, require_colors=True
            )
            self.assertGreater(geom["num_points"], 1000)

            json_path, csv_path = export_reconstruction_metrics(res, tmp)
            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())
            loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded_json["pairwise_registrations"]), 4)
            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)

    def test_missing_middle_frame_handled_gracefully(self) -> None:
        frames, intr_path = resolve_redwood_sample()
        intr = load_intrinsics_json(intr_path)
        bad_frame = RGBDFramePaths(
            index=2,
            color_path=Path("nonexistent_color.jpg"),
            depth_path=Path("nonexistent_depth.png"),
        )
        subset = [frames[0], frames[1], bad_frame, frames[3]]

        prep_cfg = DepthPreprocessConfig(depth_scale=1000.0, min_depth=0.1, max_depth=3.0)
        icp_cfg = ICPConfig(
            method="point_to_plane",
            init_mode="odometry",
            voxel_size=0.03,
            max_correspondence_distance=0.06,
            coarse_to_fine=False,
            save_frame_clouds=False,
        )
        res = reconstruct_sequence(subset, intr, prep_cfg, icp_cfg)
        self.assertEqual(len(res.skipped_frames), 1)
        self.assertEqual(res.skipped_frames[0]["frame_index"], 2)
        self.assertEqual(res.accepted_frame_indices, [0, 1, 3])


if __name__ == "__main__":
    unittest.main()

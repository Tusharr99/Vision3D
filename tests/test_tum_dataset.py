"""Unit tests for Phase 4 TUM RGB-D dataset loader, timestamp association, and pose adapter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.reconstruction import relative_transform_from_extrinsics
from src.tum_dataset import (
    load_tum_sequence,
    parse_tum_file_list,
    parse_tum_groundtruth,
    quaternion_to_rotation_matrix,
    tum_poses_to_open3d_extrinsics,
)


class TestQuaternionAndParsing(unittest.TestCase):
    def test_quaternion_to_rotation_matrix_exact(self) -> None:
        # Identity
        np.testing.assert_allclose(quaternion_to_rotation_matrix(0, 0, 0, 1), np.eye(3), atol=1e-12)

        # +90 deg around Z axis: (0, 0, sin(45), cos(45))
        s = np.sqrt(0.5)
        Rz = quaternion_to_rotation_matrix(0.0, 0.0, s, s)
        expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(Rz, expected, atol=1e-12)

        # Non-unit quaternion is normalized safely
        Rz_scaled = quaternion_to_rotation_matrix(0.0, 0.0, 3.0 * s, 3.0 * s)
        np.testing.assert_allclose(Rz_scaled, expected, atol=1e-12)

        # Zero quaternion rejected
        with self.assertRaises(ValueError):
            quaternion_to_rotation_matrix(0.0, 0.0, 0.0, 0.0)

    def test_parse_lists_and_groundtruth_with_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rgb.txt").write_text(
                "# color images\n\n10.00 rgb/a.png\n10.03 rgb/b.png\n", encoding="utf-8"
            )
            (root / "groundtruth.txt").write_text(
                "# tx ty tz qx qy qz qw\n10.00 0.1 0.2 0.3 0 0 0 1\n", encoding="utf-8"
            )
            files = parse_tum_file_list(root / "rgb.txt", root)
            poses = parse_tum_groundtruth(root / "groundtruth.txt")
            self.assertEqual(len(files), 2)
            self.assertEqual(files[0].rel_path, "rgb/a.png")
            self.assertEqual(len(poses), 1)
            np.testing.assert_allclose(poses[0].pose_world_from_cam[:3, 3], [0.1, 0.2, 0.3])


class TestTUMAssociationAndAdapter(unittest.TestCase):
    def _build_fake_tum(self, root: Path) -> None:
        (root / "rgb").mkdir()
        (root / "depth").mkdir()
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        dep = np.full((16, 16), 5000, dtype=np.uint16)  # 1.0 m at scale 5000
        for name in ["a.png", "b.png", "c.png"]:
            Image.fromarray(img).save(root / "rgb" / name)
        for name in ["a.png", "b.png", "missing_pair.png"]:
            Image.fromarray(dep).save(root / "depth" / name)

        # a matches within 5ms; b matches within 10ms; c has NO depth within 20ms; d missing file
        (root / "rgb.txt").write_text(
            "# rgb\n1.000 rgb/a.png\n1.033 rgb/b.png\n1.066 rgb/c.png\n1.100 rgb/missing.png\n",
            encoding="utf-8",
        )
        (root / "depth.txt").write_text(
            "# depth\n1.005 depth/a.png\n1.043 depth/b.png\n1.105 depth/missing_pair.png\n",
            encoding="utf-8",
        )
        s = np.sqrt(0.5)
        (root / "groundtruth.txt").write_text(
            "# gt\n"
            f"1.002 0.0 0.0 0.0 0 0 0 1\n"
            f"1.035 0.1 0.0 0.0 0 0 {np.sin(np.radians(5)):.10f} {np.cos(np.radians(5)):.10f}\n",
            encoding="utf-8",
        )

    def test_timestamp_association_and_missing_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_fake_tum(root)
            recs, intr, report = load_tum_sequence(root, max_rgbd_time_diff_s=0.02, max_gt_time_diff_s=0.02)

            self.assertEqual(len(recs), 2)
            self.assertEqual(report["unmatched_rgb_to_depth"], 1)
            self.assertEqual(report["missing_image_files"], 1)
            self.assertAlmostEqual(recs[0].rgbd_time_diff_s, 0.005, places=6)
            self.assertAlmostEqual(recs[1].rgbd_time_diff_s, 0.010, places=6)
            self.assertEqual(intr.width, 640)
            self.assertAlmostEqual(intr.get_focal_length()[0], 517.306408, places=4)

            # Verify G_i -> E_i = inv(G_i) adapter matches Phase 2 relative convention
            ext = tum_poses_to_open3d_extrinsics(recs)
            self.assertIsNotNone(ext)
            T01_via_adapter = relative_transform_from_extrinsics(ext[0], ext[1])
            T01_direct = np.linalg.inv(recs[0].gt_world_from_cam) @ recs[1].gt_world_from_cam
            np.testing.assert_allclose(T01_via_adapter, T01_direct, atol=1e-10)

    def test_stride_and_partial_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_fake_tum(root)
            # Tight GT tolerance makes frame 1 lose GT pose while keeping frame 0
            recs, _, report = load_tum_sequence(root, max_rgbd_time_diff_s=0.02, max_gt_time_diff_s=0.001)
            self.assertEqual(report["unmatched_rgb_to_gt"], 2)
            self.assertIsNone(tum_poses_to_open3d_extrinsics(recs))


if __name__ == "__main__":
    unittest.main()

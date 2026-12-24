"""Unit tests for Phase 0 I/O, camera intrinsics, and geometry validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

from src.io_utils import (
    build_rgbd_from_arrays,
    compare_numpy_and_open3d,
    get_default_primesense_intrinsics,
    load_intrinsics_json,
    load_rgbd_pairs_from_dir,
    load_rgbd_pil,
    numpy_back_project,
    resolve_redwood_sample,
    rgbd_to_point_cloud,
    save_point_cloud,
    load_point_cloud,
    validate_intrinsics,
    validate_point_cloud_geometry,
)


class TestIntrinsics(unittest.TestCase):
    def test_primesense_default_valid(self) -> None:
        intr = get_default_primesense_intrinsics()
        info = validate_intrinsics(intr, expected_shape=(480, 640))
        self.assertEqual(info["width"], 640)
        self.assertEqual(info["height"], 480)
        self.assertAlmostEqual(info["fx"], 525.0)
        self.assertAlmostEqual(info["fy"], 525.0)
        self.assertAlmostEqual(info["cx"], 319.5)
        self.assertAlmostEqual(info["cy"], 239.5)

    def test_invalid_intrinsics_rejected(self) -> None:
        bad_fx = o3d.camera.PinholeCameraIntrinsic(640, 480, 0.0, 525.0, 319.5, 239.5)
        with self.assertRaises(ValueError):
            validate_intrinsics(bad_fx)

        bad_cx = o3d.camera.PinholeCameraIntrinsic(640, 480, 525.0, 525.0, 700.0, 239.5)
        with self.assertRaises(ValueError):
            validate_intrinsics(bad_cx)

        intr = get_default_primesense_intrinsics()
        with self.assertRaises(ValueError):
            validate_intrinsics(intr, expected_shape=(240, 320))

    def test_load_intrinsics_column_major_and_row_major(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            col_major = Path(tmp) / "col.json"
            col_major.write_text(
                json.dumps(
                    {
                        "width": 640,
                        "height": 480,
                        "intrinsic_matrix": [520.0, 0, 0, 0, 518.0, 0, 315.0, 242.0, 1],
                    }
                ),
                encoding="utf-8",
            )
            intr_c = load_intrinsics_json(col_major)
            info_c = validate_intrinsics(intr_c)
            self.assertAlmostEqual(info_c["fx"], 520.0)
            self.assertAlmostEqual(info_c["fy"], 518.0)
            self.assertAlmostEqual(info_c["cx"], 315.0)
            self.assertAlmostEqual(info_c["cy"], 242.0)

            row_major = Path(tmp) / "row.json"
            row_major.write_text(
                json.dumps(
                    {
                        "width": 640,
                        "height": 480,
                        "intrinsic_matrix": [[510.0, 0, 320.0], [0, 512.0, 240.0], [0, 0, 1]],
                    }
                ),
                encoding="utf-8",
            )
            intr_r = load_intrinsics_json(row_major)
            info_r = validate_intrinsics(intr_r)
            self.assertAlmostEqual(info_r["fx"], 510.0)
            self.assertAlmostEqual(info_r["cy"], 240.0)


class TestRGBDLoaderAndGeometry(unittest.TestCase):
    def test_load_rgbd_pil_roundtrip_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "color.png"
            d_path = Path(tmp) / "depth.png"
            d_bad = Path(tmp) / "depth_bad.png"

            color = np.zeros((24, 32, 3), dtype=np.uint8)
            color[:, :, 0] = 120
            color[:, :, 2] = 200
            depth = np.full((24, 32), 1500, dtype=np.uint16)

            Image.fromarray(color).save(c_path)
            Image.fromarray(depth).save(d_path)
            Image.fromarray(np.full((12, 16), 1500, dtype=np.uint16)).save(d_bad)

            c_loaded, d_loaded = load_rgbd_pil(c_path, d_path)
            self.assertEqual(c_loaded.shape, (24, 32, 3))
            self.assertEqual(d_loaded.shape, (24, 32))
            self.assertEqual(c_loaded.dtype, np.uint8)
            self.assertEqual(d_loaded.dtype, np.uint16)
            np.testing.assert_array_equal(c_loaded, color)
            np.testing.assert_array_equal(d_loaded, depth)

            with self.assertRaises(ValueError):
                load_rgbd_pil(c_path, d_bad)

    def test_synthetic_analytical_back_projection(self) -> None:
        # 40x60 flat plane at Z=2.0 m with known center pixel projection
        h, w = 40, 60
        fx, fy, cx, cy = 100.0, 100.0, 30.0, 20.0
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)

        color = np.full((h, w, 3), [64, 128, 255], dtype=np.uint8)
        depth = np.full((h, w), 2000, dtype=np.uint16)
        depth[0, 0] = 0        # invalid hole
        depth[0, 1] = 5000     # beyond depth_trunc=3.0 m

        res = compare_numpy_and_open3d(
            color, depth, intr, depth_scale=1000.0, depth_trunc=3.0
        )
        self.assertTrue(res["passed"])
        self.assertLess(res["max_coord_err_m"], 1e-4)
        self.assertLess(res["max_color_err"], 1e-5)

        pts, _ = numpy_back_project(color, depth, fx, fy, cx, cy, 1000.0, 3.0)
        self.assertEqual(pts.shape[0], h * w - 2)
        np.testing.assert_allclose(pts[:, 2], 2.0, atol=1e-6)
        # Pixel (u=40, v=25) -> X=(40-30)*2/100=0.2, Y=(25-20)*2/100=0.1, Z=2.0
        matches = np.all(np.isclose(pts, [0.2, 0.1, 2.0], atol=1e-6), axis=1)
        self.assertEqual(int(matches.sum()), 1)

    def test_validate_point_cloud_geometry_rejects_bad_data(self) -> None:
        empty = o3d.geometry.PointCloud()
        with self.assertRaises(ValueError):
            validate_point_cloud_geometry(empty)

        bad_z = o3d.geometry.PointCloud()
        bad_z.points = o3d.utility.Vector3dVector(np.array([[0.0, 0.0, -1.0]]))
        bad_z.colors = o3d.utility.Vector3dVector(np.array([[0.5, 0.5, 0.5]]))
        with self.assertRaises(ValueError):
            validate_point_cloud_geometry(bad_z)

        too_far = o3d.geometry.PointCloud()
        too_far.points = o3d.utility.Vector3dVector(np.array([[0.0, 0.0, 4.5]]))
        too_far.colors = o3d.utility.Vector3dVector(np.array([[0.5, 0.5, 0.5]]))
        with self.assertRaises(ValueError):
            validate_point_cloud_geometry(too_far, depth_trunc=3.0)

    def test_load_rgbd_pairs_from_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "color").mkdir()
            (root / "depth").mkdir()
            for i in range(3):
                Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(root / "color" / f"{i:05d}.png")
                Image.fromarray(np.full((8, 8), 1000, dtype=np.uint16)).save(root / "depth" / f"{i:05d}.png")
            pairs = load_rgbd_pairs_from_dir(root)
            self.assertEqual(len(pairs), 3)
            self.assertEqual(pairs[0].color_path.name, "00000.png")

    def test_ply_roundtrip(self) -> None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array([[0.1, 0.2, 1.5], [0.3, -0.1, 2.0]]))
        pcd.colors = o3d.utility.Vector3dVector(np.array([[0.2, 0.4, 0.6], [1.0, 0.0, 0.5]]))
        with tempfile.TemporaryDirectory() as tmp:
            out = save_point_cloud(pcd, Path(tmp) / "sub" / "test.ply")
            loaded = load_point_cloud(out)
            geom = validate_point_cloud_geometry(loaded, depth_trunc=3.0)
            self.assertEqual(geom["num_points"], 2)
            np.testing.assert_allclose(np.asarray(loaded.points), np.asarray(pcd.points), atol=1e-6)


class TestRedwoodBaselineIntegration(unittest.TestCase):
    def test_redwood_sample_baseline_and_geometry(self) -> None:
        frames, intr_path = resolve_redwood_sample()
        self.assertGreaterEqual(len(frames), 1)
        self.assertTrue(intr_path.is_file())

        intr = load_intrinsics_json(intr_path)
        color_rgb, depth_raw = load_rgbd_pil(frames[0].color_path, frames[0].depth_path)
        validate_intrinsics(intr, expected_shape=depth_raw.shape)

        res = compare_numpy_and_open3d(
            color_rgb, depth_raw, intr, depth_scale=1000.0, depth_trunc=3.0
        )
        self.assertTrue(res["passed"])
        self.assertLess(res["max_coord_err_m"], 1e-4)
        self.assertLess(res["max_color_err"], 1e-5)

        # Validate physical/geometric sanity rather than relying on a single magic count
        geom = res["geometry"]
        total_pixels = int(depth_raw.size)
        self.assertGreater(geom["num_points"], int(0.5 * total_pixels))
        self.assertLessEqual(geom["num_points"], total_pixels)
        self.assertGreater(geom["min_xyz"][2], 0.0)
        self.assertLessEqual(geom["max_xyz"][2], 3.0 + 1e-5)
        self.assertLess(geom["min_xyz"][0], geom["max_xyz"][0])
        self.assertLess(geom["min_xyz"][1], geom["max_xyz"][1])

        # Also verify build_rgbd_from_arrays + rgbd_to_point_cloud with float32 metric depth
        depth_m = depth_raw.astype(np.float32) / 1000.0
        rgbd_f = build_rgbd_from_arrays(color_rgb, depth_m, depth_trunc=3.0, depth_is_meters=True)
        pcd_f = rgbd_to_point_cloud(rgbd_f, intr)
        geom_f = validate_point_cloud_geometry(pcd_f, depth_trunc=3.0)
        self.assertEqual(geom_f["num_points"], geom["num_points"])


if __name__ == "__main__":
    unittest.main()

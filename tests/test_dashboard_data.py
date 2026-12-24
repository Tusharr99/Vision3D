"""Unit tests for Vision3D Image-to-3D Visualization dashboard service."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from PIL import Image

from app.pipeline_service import (
    build_intrinsics,
    build_object_table_rows,
    default_intrinsics_for_shape,
    downsample_xyz_rgb,
    export_point_cloud_ply_bytes,
    extract_camera_markers,
    format_file_size,
    parse_uploaded_depth,
    parse_uploaded_rgb,
    process_upload,
)
from src.object_detection import Detection2D, FrameDetectionResult


class _FakeDetector:
    def __init__(self, detections=None, device="cpu"):
        from src.object_detection import DetectorConfig

        self.config = DetectorConfig(device=device, warmup_runs=0)
        self._detections = detections if detections is not None else []
        self._device = device

    def detect(self, image_rgb: np.ndarray, frame_index: int = 0) -> FrameDetectionResult:
        h, w = image_rgb.shape[:2]
        return FrameDetectionResult(
            frame_index=frame_index,
            image_width=w,
            image_height=h,
            detections=list(self._detections),
            inference_ms=4.2,
            device_used=self._device,
            model_name="mock",
        )


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestUploadParsing(unittest.TestCase):
    def test_parse_rgb_valid_and_invalid(self) -> None:
        arr = np.full((32, 48, 3), [10, 120, 220], dtype=np.uint8)
        rgb, err = parse_uploaded_rgb(_encode_png(arr), "test.png")
        self.assertIsNone(err)
        self.assertEqual(rgb.shape, (32, 48, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        bad, err = parse_uploaded_rgb(b"not-an-image", "corrupt.png")
        self.assertIsNone(bad)
        self.assertIsNotNone(err)

        empty, err = parse_uploaded_rgb(b"", "empty.png")
        self.assertIsNone(empty)
        self.assertIsNotNone(err)

    def test_parse_depth_valid_and_rejects_rgb_depth(self) -> None:
        dep_arr = np.full((32, 48), 1800, dtype=np.uint16)
        dep, err = parse_uploaded_depth(_encode_png(dep_arr), "depth.png")
        self.assertIsNone(err)
        self.assertEqual(dep.shape, (32, 48))
        self.assertEqual(dep.dtype, np.uint16)

        color_as_depth = np.full((32, 48, 3), 100, dtype=np.uint8)
        bad, err = parse_uploaded_depth(_encode_png(color_as_depth), "color.png")
        self.assertIsNone(bad)
        self.assertIn("channels", err)

    def test_intrinsics_defaults_and_validation(self) -> None:
        d = default_intrinsics_for_shape(640, 480)
        intr, err = build_intrinsics(640, 480, d["fx"], d["fy"], d["cx"], d["cy"])
        self.assertIsNone(err)
        self.assertEqual(intr.width, 640)

        bad, err = build_intrinsics(640, 480, -10.0, 525.0, 320.0, 240.0)
        self.assertIsNone(bad)
        self.assertIsNotNone(err)


class TestImageTo3DService(unittest.TestCase):
    def test_rgb_only_mode_has_no_fake_depth_or_3d(self) -> None:
        rgb = np.full((120, 160, 3), 180, dtype=np.uint8)
        det = Detection2D(class_id=56, label="chair", confidence=0.82, bbox_xyxy=(40.0, 30.0, 120.0, 100.0))
        res = process_upload(rgb, depth_raw=None, detector=_FakeDetector([det]))

        self.assertEqual(res.mode, "rgb_only")
        self.assertIsNone(res.raw_depth_m)
        self.assertIsNone(res.processed_depth_m)
        self.assertIsNone(res.ply_bytes)
        self.assertEqual(res.point_count, 0)
        self.assertEqual(len(res.detections), 1)
        self.assertEqual(len(res.localized_objects), 0)
        self.assertTrue(any("no depth" in w.lower() for w in res.warnings))
        rows = build_object_table_rows(res)
        self.assertEqual(len(rows), 1)
        self.assertNotIn("X (m)", rows[0])

    def test_rgbd_mode_generates_point_cloud_3d_coords_and_ply_bytes(self) -> None:
        rgb = np.full((120, 160, 3), [80, 160, 240], dtype=np.uint8)
        depth = np.full((120, 160), 2000, dtype=np.uint16)  # 2.0 m at scale 1000
        det = Detection2D(class_id=56, label="chair", confidence=0.91, bbox_xyxy=(50.0, 30.0, 110.0, 90.0))
        res = process_upload(
            rgb,
            depth_raw=depth,
            depth_scale=1000.0,
            depth_trunc=3.5,
            fx=200.0,
            fy=200.0,
            cx=80.0,
            cy=60.0,
            detector=_FakeDetector([det]),
        )

        self.assertEqual(res.mode, "rgbd")
        self.assertGreater(res.point_count, 0)
        self.assertIsNotNone(res.ply_bytes)
        self.assertTrue(res.ply_bytes.startswith(b"ply"))

        # Verify downloadable PLY bytes round-trip cleanly via Open3D
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.ply"
            p.write_bytes(res.ply_bytes)
            loaded = o3d.io.read_point_cloud(str(p))
            self.assertEqual(len(loaded.points), res.point_count)

        self.assertEqual(len(res.localized_objects), 1)
        obj = res.localized_objects[0]
        self.assertIsNotNone(obj.camera_surface_xyz_m)
        # Bbox center (80, 60) matches (cx, cy) -> X=0, Y=0, Z=2.0 m
        np.testing.assert_allclose(obj.camera_surface_xyz_m, (0.0, 0.0, 2.0), atol=1e-2)

        markers = extract_camera_markers(res.localized_objects)
        self.assertEqual(len(markers), 1)
        rows = build_object_table_rows(res)
        self.assertIn("X (m)", rows[0])
        self.assertEqual(rows[0]["Status"], "Localized (est. surface)")

    def test_dimension_mismatch_and_all_zero_depth_handled_gracefully(self) -> None:
        rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
        wrong_depth = np.full((60, 80), 1500, dtype=np.uint16)
        with self.assertRaises(ValueError):
            process_upload(rgb, depth_raw=wrong_depth, detector=_FakeDetector([]))

        zero_depth = np.zeros((120, 160), dtype=np.uint16)
        res = process_upload(rgb, depth_raw=zero_depth, depth_scale=1000.0, detector=_FakeDetector([]))
        self.assertEqual(res.mode, "rgbd")
        self.assertEqual(res.point_count, 0)
        self.assertIsNone(res.ply_bytes)
        self.assertTrue(len(res.warnings) > 0)

    def test_downsample_xyz_rgb(self) -> None:
        pts = np.zeros((1000, 3))
        cols = np.zeros((1000, 3))
        dp, dc = downsample_xyz_rgb(pts, cols, max_points=200)
        self.assertEqual(len(dp), 200)
        self.assertEqual(len(dc), 200)

    def test_format_file_size_imgsz_and_progress(self) -> None:
        self.assertEqual(format_file_size(512), "512 B")
        self.assertEqual(format_file_size(2048), "2.0 KB")
        self.assertEqual(format_file_size(2 * 1024 * 1024), "2.00 MB")

        rgb = np.full((120, 160, 3), 100, dtype=np.uint8)
        depth = np.full((120, 160), 1500, dtype=np.uint16)
        det = _FakeDetector([])
        stages = []
        res = process_upload(
            rgb,
            depth_raw=depth,
            imgsz=320,
            conf_threshold=0.4,
            detector=det,
            on_progress=lambda msg, frac: stages.append((msg, frac)),
        )
        self.assertEqual(res.mode, "rgbd")
        self.assertEqual(det.config.imgsz, 320)
        self.assertAlmostEqual(det.config.conf_threshold, 0.4)
        self.assertGreaterEqual(len(stages), 4)
        self.assertAlmostEqual(stages[-1][1], 1.0)


if __name__ == "__main__":
    unittest.main()

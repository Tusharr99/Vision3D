"""Unit tests for Phase 3 RGB-D 3D object localization."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from src.localization_3d import (
    COORDINATE_SEMANTICS,
    LocalizationConfig,
    export_localization_results,
    load_phase2_global_transforms,
    localize_detection_3d,
    summarize_cross_frame_consistency,
)
from src.object_detection import Detection2D


def _make_intrinsic() -> o3d.camera.PinholeCameraIntrinsic:
    return o3d.camera.PinholeCameraIntrinsic(640, 480, 500.0, 500.0, 320.0, 240.0)


def _make_yaw_transform(yaw_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    a = np.radians(yaw_deg)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]]
    T[:3, 3] = [tx, ty, tz]
    return T


class TestLocalization3D(unittest.TestCase):
    def test_analytical_pinhole_projection_and_global_transform(self) -> None:
        intr = _make_intrinsic()
        depth = np.full((480, 640), 2.0, dtype=np.float32)
        # Bbox centered at (u=420, v=290) -> X=(420-320)*2/500=0.4, Y=(290-240)*2/500=0.2, Z=2.0
        det = Detection2D(class_id=56, label="chair", confidence=0.90, bbox_xyxy=(370.0, 240.0, 470.0, 340.0))
        T = _make_yaw_transform(0.0, 0.1, -0.2, 0.3)

        obj = localize_detection_3d(
            det, depth, intr, frame_index=1, detection_index=0, global_transform=T
        )
        self.assertEqual(obj.status, "localized")
        self.assertEqual(obj.coordinate_semantics, COORDINATE_SEMANTICS)
        self.assertTrue(obj.pose_available)
        np.testing.assert_allclose(obj.camera_surface_xyz_m, (0.4, 0.2, 2.0), atol=1e-4)
        np.testing.assert_allclose(obj.global_surface_xyz_m, (0.5, 0.0, 2.3), atol=1e-4)

    def test_background_outlier_rejection_with_median_iqr(self) -> None:
        intr = _make_intrinsic()
        rng = np.random.default_rng(123)
        # Foreground object surface around 1.5 m with slight realistic sensor noise (±5 mm)
        depth = (1.5 + rng.normal(0.0, 0.005, size=(480, 640))).astype(np.float32)
        # Add ~16% far background wall bleed inside the inner crop [250:350, 190:290]
        depth[200:240, 250:290] = 2.95
        det = Detection2D(class_id=56, label="chair", confidence=0.85, bbox_xyxy=(200.0, 140.0, 400.0, 340.0))

        cfg = LocalizationConfig(inner_crop_ratio=0.5, use_iqr_filter=True, iqr_factor=1.5)
        obj = localize_detection_3d(
            det, depth, intr, frame_index=0, detection_index=0, config=cfg, global_transform=np.eye(4)
        )
        self.assertEqual(obj.status, "localized")
        self.assertAlmostEqual(obj.depth_m, 1.5, delta=0.01)
        self.assertLess(obj.inlier_pixel_count, obj.valid_pixel_count)

    def test_invalid_and_sparse_depth_handling(self) -> None:
        intr = _make_intrinsic()
        det = Detection2D(class_id=56, label="chair", confidence=0.80, bbox_xyxy=(100.0, 100.0, 200.0, 200.0))

        # All invalid (0, NaN, inf)
        bad_depth = np.zeros((480, 640), dtype=np.float32)
        bad_depth[120:140, 120:140] = np.nan
        bad_depth[140:160, 120:140] = np.inf
        obj_bad = localize_detection_3d(det, bad_depth, intr, 0, 0, global_transform=np.eye(4))
        self.assertEqual(obj_bad.status, "invalid_depth")
        self.assertIsNone(obj_bad.camera_surface_xyz_m)
        self.assertIsNone(obj_bad.global_surface_xyz_m)

        # Very sparse valid depth (only 5 pixels valid)
        sparse = np.zeros((480, 640), dtype=np.float32)
        sparse[150, 150:155] = 1.6
        obj_sp = localize_detection_3d(det, sparse, intr, 0, 0, global_transform=np.eye(4))
        self.assertEqual(obj_sp.status, "low_valid_depth")
        self.assertIsNone(obj_sp.global_surface_xyz_m)

    def test_full_box_fallback_when_inner_crop_empty(self) -> None:
        intr = _make_intrinsic()
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        # Clear inner 50% crop [125:175, 125:175] completely (e.g., hollow frame)
        depth[125:175, 125:175] = 0.0
        det = Detection2D(class_id=56, label="chair", confidence=0.80, bbox_xyxy=(100.0, 100.0, 200.0, 200.0))

        obj = localize_detection_3d(det, depth, intr, 0, 0, global_transform=np.eye(4))
        self.assertEqual(obj.status, "localized")
        self.assertEqual(obj.roi_used, "full_bbox_fallback")
        self.assertAlmostEqual(obj.depth_m, 1.8, places=3)

    def test_missing_pose_never_uses_identity(self) -> None:
        intr = _make_intrinsic()
        depth = np.full((480, 640), 2.0, dtype=np.float32)
        det = Detection2D(class_id=56, label="chair", confidence=0.85, bbox_xyxy=(250.0, 200.0, 350.0, 300.0))

        obj = localize_detection_3d(det, depth, intr, frame_index=2, detection_index=0, global_transform=None)
        self.assertEqual(obj.status, "missing_pose")
        self.assertFalse(obj.pose_available)
        self.assertIsNotNone(obj.camera_surface_xyz_m)
        self.assertIsNone(obj.global_surface_xyz_m)
        self.assertIsNone(obj.global_inlier_median_xyz_m)

    def test_load_phase2_transforms_excludes_rejected_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "registration_metrics.json"
            payload = {
                "accepted_frame_indices": [0, 1],
                "global_transforms": {
                    "0": np.eye(4).tolist(),
                    "1": _make_yaw_transform(2.0, 0.05, 0.0, 0.0).tolist(),
                    "2": np.eye(4).tolist(),  # rejected frame must NOT be loaded
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            transforms = load_phase2_global_transforms(p)
            self.assertEqual(sorted(transforms.keys()), [0, 1])
            self.assertNotIn(2, transforms)

    def test_consistency_summary_and_exports(self) -> None:
        intr = _make_intrinsic()
        depth = np.full((480, 640), 2.0, dtype=np.float32)
        det = Detection2D(class_id=56, label="chair", confidence=0.85, bbox_xyxy=(270.0, 190.0, 370.0, 290.0))
        o0 = localize_detection_3d(det, depth, intr, 0, 0, global_transform=np.eye(4))
        o1 = localize_detection_3d(det, depth, intr, 1, 0, global_transform=_make_yaw_transform(0.0, 0.02, 0.0, 0.0))

        cons = summarize_cross_frame_consistency([o0, o1])
        self.assertIn("chair", cons)
        self.assertEqual(cons["chair"]["count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            jp, cp = export_localization_results([o0, o1], tmp, metadata={"test": True})
            self.assertTrue(jp.is_file())
            self.assertTrue(cp.is_file())
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["coordinate_semantics"], COORDINATE_SEMANTICS)
            self.assertEqual(data["total_detections"], 2)
            with cp.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["coordinate_semantics"], COORDINATE_SEMANTICS)


if __name__ == "__main__":
    unittest.main()

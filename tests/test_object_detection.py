"""Unit tests for Phase 3 YOLO11n 2D object detection module."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from src.object_detection import (
    Detection2D,
    DetectorConfig,
    ObjectDetector,
    resolve_device,
)


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeModel:
    def __init__(self, results_fn=None, fail_on_cuda: bool = False):
        self.results_fn = results_fn
        self.fail_on_cuda = fail_on_cuda
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on_cuda and str(kwargs.get("device", "")).startswith("cuda"):
            raise RuntimeError("Simulated CUDA OOM")
        if self.results_fn is not None:
            return self.results_fn(kwargs)
        return []


class TestDetectionSchemaAndDevice(unittest.TestCase):
    def test_detection2d_validation_and_properties(self) -> None:
        d = Detection2D(class_id=56, label="chair", confidence=0.88, bbox_xyxy=(10.0, 20.0, 110.0, 220.0))
        self.assertAlmostEqual(d.width_px, 100.0)
        self.assertAlmostEqual(d.height_px, 200.0)
        self.assertAlmostEqual(d.area_px, 20000.0)
        as_dict = d.to_dict()
        self.assertEqual(as_dict["label"], "chair")
        self.assertEqual(as_dict["class_id"], 56)

        with self.assertRaises(ValueError):
            Detection2D(class_id=0, label="bad", confidence=0.5, bbox_xyxy=(50.0, 10.0, 40.0, 20.0))
        with self.assertRaises(ValueError):
            Detection2D(class_id=0, label="bad", confidence=1.5, bbox_xyxy=(10.0, 10.0, 40.0, 20.0))
        with self.assertRaises(ValueError):
            Detection2D(class_id=0, label="bad", confidence=0.5, bbox_xyxy=(np.nan, 10.0, 40.0, 20.0))

    def test_detector_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            DetectorConfig(conf_threshold=0.0).validate()
        with self.assertRaises(ValueError):
            DetectorConfig(imgsz=600).validate()  # not multiple of 32
        with self.assertRaises(ValueError):
            DetectorConfig(model_name="").validate()

    def test_resolve_device_fallback(self) -> None:
        self.assertEqual(resolve_device("auto", cuda_available=True), "cuda:0")
        self.assertEqual(resolve_device("auto", cuda_available=False), "cpu")
        self.assertEqual(resolve_device("cuda:0", cuda_available=False), "cpu")
        self.assertEqual(resolve_device("cpu", cuda_available=True), "cpu")
        with self.assertRaises(ValueError):
            resolve_device("tpu:0", cuda_available=False)


class TestObjectDetectorMocked(unittest.TestCase):
    def test_rgb_to_bgr_conversion_and_filtering(self) -> None:
        def _fake_fn(_kwargs):
            boxes = _FakeBoxes(
                xyxy=[
                    [10.0, 10.0, 60.0, 80.0],     # valid chair
                    [-5.0, 0.0, 40.0, 30.0],      # clipped valid person
                    [20.0, 20.0, 50.0, 50.0],     # low confidence -> dropped
                    [200.0, 10.0, 250.0, 50.0],   # out of image -> degenerate after clip -> dropped
                ],
                conf=[0.91, 0.72, 0.10, 0.85],
                cls=[56, 0, 56, 56],
            )
            return [SimpleNamespace(boxes=boxes, names={0: "person", 56: "chair"})]

        fake_model = _FakeModel(results_fn=_fake_fn)
        cfg = DetectorConfig(conf_threshold=0.25, classes=(56,), warmup_runs=0)
        det = ObjectDetector(config=cfg, model_backend=fake_model, cuda_available=False)

        rgb = np.zeros((100, 120, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255  # pure red in RGB -> must arrive as (0, 0, 255) BGR
        res = det.detect(rgb, frame_index=3)

        sent = fake_model.calls[0]["source"]
        self.assertEqual(int(sent[0, 0, 0]), 0)
        self.assertEqual(int(sent[0, 0, 2]), 255)
        self.assertEqual(res.frame_index, 3)
        self.assertEqual(res.device_used, "cpu")
        self.assertEqual(len(res.detections), 1)
        self.assertEqual(res.detections[0].label, "chair")
        self.assertAlmostEqual(res.detections[0].confidence, 0.91, places=4)

    def test_zero_detections_and_invalid_image(self) -> None:
        fake_model = _FakeModel(results_fn=lambda _kw: [])
        det = ObjectDetector(config=DetectorConfig(warmup_runs=0), model_backend=fake_model, cuda_available=False)

        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        res = det.detect(rgb, frame_index=0)
        self.assertEqual(res.detections, [])
        self.assertGreaterEqual(res.inference_ms, 0.0)

        with self.assertRaises(ValueError):
            det.detect(np.zeros((64, 64), dtype=np.uint8))
        with self.assertRaises(ValueError):
            det.detect(np.zeros((64, 64, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            det.detect(np.zeros((0, 64, 3), dtype=np.uint8))

    def test_cuda_runtime_error_falls_back_to_cpu(self) -> None:
        fake_model = _FakeModel(results_fn=lambda _kw: [], fail_on_cuda=True)
        cfg = DetectorConfig(device="cuda:0", half=True, allow_cpu_fallback=True, warmup_runs=0)
        det = ObjectDetector(config=cfg, model_backend=fake_model, cuda_available=True)

        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        res = det.detect(rgb, frame_index=0)
        self.assertEqual(res.device_used, "cpu")
        self.assertTrue(res.used_cpu_fallback)
        self.assertFalse(det.half)


if __name__ == "__main__":
    unittest.main()

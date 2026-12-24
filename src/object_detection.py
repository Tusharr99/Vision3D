"""Phase 3 YOLO11n 2D object detection module (separate from 3D localization)."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectorConfig:
    """Configuration for lightweight YOLO11n object detection."""

    model_name: str = "weights/yolo11n.pt"
    device: str = "auto"
    half: bool = True
    allow_cpu_fallback: bool = True
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    classes: Optional[Tuple[int, ...]] = None
    warmup_runs: int = 2

    def validate(self) -> None:
        if not self.model_name or not str(self.model_name).strip():
            raise ValueError("model_name must be a non-empty string")
        if not (0.0 < self.conf_threshold <= 1.0):
            raise ValueError(f"conf_threshold must be in (0, 1], got {self.conf_threshold}")
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be in (0, 1], got {self.iou_threshold}")
        if self.imgsz <= 0 or self.imgsz % 32 != 0:
            raise ValueError(f"imgsz must be a positive multiple of 32, got {self.imgsz}")
        if self.warmup_runs < 0:
            raise ValueError(f"warmup_runs must be >= 0, got {self.warmup_runs}")
        if self.classes is not None and any(int(c) < 0 for c in self.classes):
            raise ValueError("class IDs must be non-negative integers")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "DetectorConfig":
        allowed = set(cls.__dataclass_fields__.keys())
        kwargs = {k: v for k, v in mapping.items() if k in allowed}
        if kwargs.get("classes") is not None:
            kwargs["classes"] = tuple(int(c) for c in kwargs["classes"])
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class Detection2D:
    """Validated 2D object detection in image pixel coordinates."""

    class_id: int
    label: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox_xyxy
        if not all(np.isfinite([x1, y1, x2, y2])):
            raise ValueError(f"Non-finite bounding box coordinates: {self.bbox_xyxy}")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate bounding box (require x2>x1, y2>y1): {self.bbox_xyxy}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.class_id < 0:
            raise ValueError(f"class_id must be >= 0, got {self.class_id}")

    @property
    def width_px(self) -> float:
        return float(self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height_px(self) -> float:
        return float(self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area_px(self) -> float:
        return self.width_px * self.height_px

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "label": str(self.label),
            "confidence": round(float(self.confidence), 5),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "width_px": round(self.width_px, 2),
            "height_px": round(self.height_px, 2),
            "area_px": round(self.area_px, 2),
        }


@dataclass
class FrameDetectionResult:
    """Detection outputs and timing for a single RGB image."""

    frame_index: int
    image_width: int
    image_height: int
    detections: List[Detection2D]
    inference_ms: float
    device_used: str
    model_name: str
    used_cpu_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "num_detections": len(self.detections),
            "inference_ms": round(float(self.inference_ms), 3),
            "device_used": self.device_used,
            "model_name": self.model_name,
            "used_cpu_fallback": bool(self.used_cpu_fallback),
            "detections": [d.to_dict() for d in self.detections],
        }


def _import_torch() -> Any:
    import torch

    return torch


def resolve_device(requested: str = "auto", cuda_available: Optional[bool] = None) -> str:
    """Resolve PyTorch device string with graceful CPU fallback when CUDA is unavailable."""
    req = str(requested).strip().lower()
    if cuda_available is None:
        try:
            torch = _import_torch()
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    if req == "cpu":
        return "cpu"
    if req == "auto":
        return "cuda:0" if cuda_available else "cpu"
    if req.startswith("cuda"):
        if cuda_available:
            return req
        logger.warning("Requested device '%s' is unavailable; falling back to CPU.", requested)
        return "cpu"
    raise ValueError(f"Unsupported device specification: '{requested}'")


def _sync_cuda_if_needed(device: str) -> None:
    if device.startswith("cuda"):
        torch = _import_torch()
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _to_numpy_1d(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _validate_rgb_image(image_rgb: np.ndarray) -> Tuple[int, int]:
    if not isinstance(image_rgb, np.ndarray):
        raise ValueError(f"Expected numpy ndarray, got {type(image_rgb).__name__}")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image shape (H, W, 3), got {image_rgb.shape}")
    if image_rgb.shape[0] == 0 or image_rgb.shape[1] == 0:
        raise ValueError(f"Image must be non-empty, got shape {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got dtype {image_rgb.dtype}")
    return int(image_rgb.shape[0]), int(image_rgb.shape[1])


class ObjectDetector:
    """Wrapper around Ultralytics YOLO11n with device management and latency timing."""

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        model_backend: Optional[Any] = None,
        cuda_available: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else DetectorConfig()
        self.config.validate()
        self.device = resolve_device(self.config.device, cuda_available=cuda_available)
        self.half = bool(self.config.half and self.device.startswith("cuda"))
        self.used_cpu_fallback = (
            self.config.device.lower().startswith("cuda") and self.device == "cpu"
        )
        self._model = model_backend
        self._warmed_up = False

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        model_path = Path(self.config.model_name)
        if model_path.parent != Path("."):
            model_path.parent.mkdir(parents=True, exist_ok=True)

        from ultralytics import YOLO

        self._model = YOLO(str(self.config.model_name))
        return self._model

    def _predict_raw(self, image_bgr: np.ndarray, device: str, half: bool) -> Any:
        model = self._ensure_model()
        kwargs: Dict[str, Any] = {
            "source": image_bgr,
            "conf": float(self.config.conf_threshold),
            "iou": float(self.config.iou_threshold),
            "imgsz": int(self.config.imgsz),
            "device": device,
            "half": bool(half),
            "verbose": False,
        }
        if self.config.classes is not None:
            kwargs["classes"] = list(self.config.classes)
        return model.predict(**kwargs)

    def warmup(self, sample_rgb: np.ndarray) -> float:
        """Run warmup forward passes to stabilize CUDA latency measurements."""
        _validate_rgb_image(sample_rgb)
        if self.config.warmup_runs <= 0:
            self._warmed_up = True
            return 0.0

        image_bgr = cv2.cvtColor(sample_rgb, cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        for _ in range(self.config.warmup_runs):
            try:
                _sync_cuda_if_needed(self.device)
                self._predict_raw(image_bgr, device=self.device, half=self.half)
                _sync_cuda_if_needed(self.device)
            except RuntimeError as exc:
                if self.device.startswith("cuda") and self.config.allow_cpu_fallback:
                    logger.warning("CUDA warmup failed (%s); falling back to CPU.", exc)
                    self.device = "cpu"
                    self.half = False
                    self.used_cpu_fallback = True
                    self._predict_raw(image_bgr, device="cpu", half=False)
                else:
                    raise
        self._warmed_up = True
        return (time.perf_counter() - t0) * 1000.0

    def _parse_results(
        self,
        raw_results: Sequence[Any],
        width: int,
        height: int,
    ) -> List[Detection2D]:
        if not raw_results:
            return []

        result = raw_results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(result, "names", {}) or {}
        xyxy_arr = _to_numpy_1d(boxes.xyxy)
        conf_arr = _to_numpy_1d(boxes.conf)
        cls_arr = _to_numpy_1d(boxes.cls)

        detections: List[Detection2D] = []
        allowed_classes = set(self.config.classes) if self.config.classes is not None else None

        for i in range(len(xyxy_arr)):
            conf = float(conf_arr[i])
            if not np.isfinite(conf) or conf < self.config.conf_threshold:
                continue
            conf = float(np.clip(conf, 0.0, 1.0))

            cls_id = int(cls_arr[i])
            if allowed_classes is not None and cls_id not in allowed_classes:
                continue

            x1, y1, x2, y2 = [float(v) for v in xyxy_arr[i][:4]]
            if not all(np.isfinite([x1, y1, x2, y2])):
                continue

            # Clip to image bounds and skip degenerate boxes
            x1 = float(np.clip(x1, 0.0, float(width)))
            x2 = float(np.clip(x2, 0.0, float(width)))
            y1 = float(np.clip(y1, 0.0, float(height)))
            y2 = float(np.clip(y2, 0.0, float(height)))
            if x2 <= x1 or y2 <= y1:
                continue

            label = str(names.get(cls_id, f"class_{cls_id}")) if isinstance(names, dict) else (
                str(names[cls_id]) if cls_id < len(names) else f"class_{cls_id}"
            )
            detections.append(
                Detection2D(
                    class_id=cls_id,
                    label=label,
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )

        # Sort highest confidence first for deterministic ordering
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect(self, image_rgb: np.ndarray, frame_index: int = 0) -> FrameDetectionResult:
        """Detect objects in an RGB uint8 image and return validated 2D boxes + timing."""
        height, width = _validate_rgb_image(image_rgb)
        # Ultralytics expects BGR channel order for NumPy array inputs.
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        _sync_cuda_if_needed(self.device)
        t0 = time.perf_counter()
        try:
            raw_results = self._predict_raw(image_bgr, device=self.device, half=self.half)
            _sync_cuda_if_needed(self.device)
        except RuntimeError as exc:
            if self.device.startswith("cuda") and self.config.allow_cpu_fallback:
                logger.warning("CUDA inference failed (%s); falling back to CPU.", exc)
                self.device = "cpu"
                self.half = False
                self.used_cpu_fallback = True
                t0 = time.perf_counter()
                raw_results = self._predict_raw(image_bgr, device="cpu", half=False)
            else:
                raise
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections = self._parse_results(raw_results, width=width, height=height)
        return FrameDetectionResult(
            frame_index=int(frame_index),
            image_width=width,
            image_height=height,
            detections=detections,
            inference_ms=float(inference_ms),
            device_used=self.device,
            model_name=self.config.model_name,
            used_cpu_fallback=self.used_cpu_fallback,
        )

    def get_runtime_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "config": asdict(self.config),
            "device": self.device,
            "half": self.half,
            "used_cpu_fallback": self.used_cpu_fallback,
        }
        try:
            torch = _import_torch()
            info["torch_version"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available() and self.device.startswith("cuda"):
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["cuda_memory_allocated_mb"] = round(
                    torch.cuda.memory_allocated(0) / (1024**2), 2
                )
        except Exception:
            pass
        return info

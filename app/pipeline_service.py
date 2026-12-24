"""Image-to-3D processing service for the Vision3D Streamlit dashboard.

Reuses existing Phase 0–3 modules (``src.io_utils``, ``src.depth_preprocess``,
``src.object_detection``, ``src.localization_3d``) without modifying them and
without writing anything into ``outputs/``.
"""

from __future__ import annotations

import io
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, UnidentifiedImageError

from src.depth_preprocess import DepthPreprocessConfig, depth_to_meters, preprocess_depth
from src.io_utils import (
    build_rgbd_from_arrays,
    rgbd_to_point_cloud,
    validate_intrinsics,
    validate_point_cloud_geometry,
)
from src.localization_3d import (
    COORDINATE_SEMANTICS,
    LocalizationConfig,
    LocalizedObject3D,
    localize_frame_detections,
)
from src.object_detection import Detection2D, DetectorConfig, ObjectDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RGB_EXTENSIONS = ("png", "jpg", "jpeg", "bmp", "webp")
DEPTH_EXTENSIONS = ("png", "tif", "tiff", "bmp")

_CLASS_COLORS_RGB: Tuple[Tuple[int, int, int], ...] = (
    (46, 204, 113),
    (52, 152, 219),
    (241, 196, 15),
    (231, 76, 60),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
)


@dataclass
class UploadProcessResult:
    """Self-contained result of processing one uploaded RGB or RGB-D input."""

    mode: str                                  # "rgb_only" | "rgbd"
    image_width: int
    image_height: int
    original_rgb: np.ndarray
    annotated_rgb: np.ndarray
    detections: List[Detection2D]
    localized_objects: List[LocalizedObject3D] = field(default_factory=list)
    raw_depth_m: Optional[np.ndarray] = None
    processed_depth_m: Optional[np.ndarray] = None
    depth_report: Optional[Dict[str, Any]] = None
    point_count: int = 0
    full_points_xyz: Optional[np.ndarray] = None
    full_colors_01: Optional[np.ndarray] = None
    ply_bytes: Optional[bytes] = None
    intrinsics_summary: Optional[Dict[str, Any]] = None
    device_used: str = ""
    timings_ms: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def parse_uploaded_rgb(file_bytes: bytes, filename: str = "image.png") -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode uploaded bytes into a contiguous ``(H, W, 3)`` uint8 RGB NumPy array."""
    if not file_bytes:
        return None, f"Uploaded RGB file '{filename}' is empty."
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Could not decode RGB image '{filename}': {exc}"

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        return None, f"Invalid RGB image dimensions for '{filename}': {rgb.shape}"
    return rgb, None


def parse_uploaded_depth(file_bytes: bytes, filename: str = "depth.png") -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode uploaded depth image bytes into a 2D ``uint16`` or ``float32`` array.

    Rejects multi-channel RGB images mistakenly uploaded as depth maps.
    """
    if not file_bytes:
        return None, f"Uploaded depth file '{filename}' is empty."
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            arr = np.asarray(img).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Could not decode depth image '{filename}': {exc}"

    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            return (
                None,
                f"Depth file '{filename}' has {arr.shape[2]} channels (shape {arr.shape}). "
                "Please upload a single-channel 16-bit PNG/TIFF depth map (not a colorized RGB image).",
            )
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None, f"Depth file '{filename}' must be a non-empty 2D image, got shape {arr.shape}."

    if np.issubdtype(arr.dtype, np.floating):
        depth = arr.astype(np.float32, copy=False)
    else:
        depth = arr.astype(np.uint16, copy=False)
    return depth, None


def default_intrinsics_for_shape(width: int, height: int) -> Dict[str, float]:
    """Return sensible PrimeSense-scaled default pinhole intrinsics for ``(width, height)``."""
    scale_x = float(width) / 640.0
    scale_y = float(height) / 480.0
    return {
        "fx": round(525.0 * scale_x, 2),
        "fy": round(525.0 * scale_y, 2),
        "cx": round((width - 1) * 0.5, 2),
        "cy": round((height - 1) * 0.5, 2),
    }


def build_intrinsics(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[Optional[o3d.camera.PinholeCameraIntrinsic], Optional[str]]:
    """Create and validate an Open3D ``PinholeCameraIntrinsic``."""
    try:
        intr = o3d.camera.PinholeCameraIntrinsic(int(width), int(height), float(fx), float(fy), float(cx), float(cy))
        validate_intrinsics(intr, expected_shape=(int(height), int(width)))
        return intr, None
    except ValueError as exc:
        return None, f"Invalid camera intrinsics: {exc}"


def downsample_xyz_rgb(
    pts: np.ndarray,
    cols_01: np.ndarray,
    max_points: int = 35_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly cap point count so browser WebGL rendering stays smooth."""
    n = len(pts)
    if max_points <= 0 or n <= max_points:
        return pts, cols_01
    idx = np.linspace(0, n - 1, num=int(max_points), dtype=np.int64)
    return pts[idx], cols_01[idx]


def export_point_cloud_ply_bytes(pcd: o3d.geometry.PointCloud) -> bytes:
    """Serialize an Open3D point cloud to binary PLY bytes via a temporary directory."""
    if len(pcd.points) == 0:
        raise ValueError("Cannot export an empty point cloud to PLY.")
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "vision3d_point_cloud.ply"
        ok = o3d.io.write_point_cloud(str(out_path), pcd)
        if not ok or not out_path.is_file():
            raise IOError("Open3D failed to serialize point cloud to PLY.")
        return out_path.read_bytes()


def draw_detections_rgb(
    color_rgb: np.ndarray,
    detections: Sequence[Detection2D],
    localized_objects: Optional[Sequence[LocalizedObject3D]] = None,
) -> np.ndarray:
    """Return an annotated RGB uint8 copy with boxes, confidence, and optional Z distance."""
    canvas_bgr = cv2.cvtColor(color_rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = canvas_bgr.shape[:2]
    loc_by_idx = {obj.detection_index: obj for obj in (localized_objects or [])}

    for idx, det in enumerate(detections):
        rgb = _CLASS_COLORS_RGB[int(det.class_id) % len(_CLASS_COLORS_RGB)]
        bgr = (rgb[2], rgb[1], rgb[0])
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), bgr, 2)

        loc = loc_by_idx.get(idx)
        line1 = f"{det.label} {det.confidence:.2f}"
        line2 = None
        if loc is not None:
            if loc.camera_surface_xyz_m is not None and loc.depth_m is not None:
                cx, cy, cz = loc.camera_surface_xyz_m
                line1 += f" | Z={loc.depth_m:.2f}m"
                line2 = f"Cam surf: ({cx:+.2f}, {cy:+.2f}, {cz:+.2f})m"
            else:
                line2 = f"Depth: {loc.status}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.50
        thick = 1
        (tw1, th1), _ = cv2.getTextSize(line1, font, scale, thick)
        tw2, th2 = cv2.getTextSize(line2, font, scale, thick)[0] if line2 else (0, 0)
        pad_h = th1 + (th2 + 12 if line2 else 8)
        pad_w = max(tw1, tw2) + 10

        tx = max(0, min(w - pad_w, x1))
        ty = y1 - pad_h - 2
        if ty < 0:
            ty = min(h - pad_h, y1 + 2)

        cv2.rectangle(canvas_bgr, (tx, ty), (tx + pad_w, ty + pad_h), (18, 22, 32), -1)
        cv2.rectangle(canvas_bgr, (tx, ty), (tx + pad_w, ty + pad_h), bgr, 1)
        cv2.putText(canvas_bgr, line1, (tx + 5, ty + th1 + 4), font, scale, (245, 248, 255), thick, cv2.LINE_AA)
        if line2:
            cv2.putText(canvas_bgr, line2, (tx + 5, ty + th1 + th2 + 8), font, scale, (200, 225, 255), thick, cv2.LINE_AA)

    return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a compact human-readable label."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024**2):.2f} MB"


def load_default_detector(
    device: str = "auto",
    conf_threshold: float = 0.25,
    imgsz: int = 640,
) -> ObjectDetector:
    """Create a YOLO11n ``ObjectDetector`` using the existing local weights path."""
    weights = PROJECT_ROOT / "weights" / "yolo11n.pt"
    model_name = str(weights) if weights.is_file() else "weights/yolo11n.pt"
    cfg = DetectorConfig(
        model_name=model_name,
        device=device,
        half=True,
        allow_cpu_fallback=True,
        conf_threshold=float(conf_threshold),
        iou_threshold=0.45,
        imgsz=int(imgsz),
        warmup_runs=1,
    )
    return ObjectDetector(config=cfg)


def extract_camera_markers(localized_objects: Sequence[LocalizedObject3D]) -> List[Dict[str, Any]]:
    """Build Plotly 3D marker dicts from valid camera-frame visible-surface estimates."""
    markers: List[Dict[str, Any]] = []
    for obj in localized_objects:
        xyz = obj.camera_surface_xyz_m
        if xyz is None or not np.all(np.isfinite(xyz)):
            continue
        markers.append(
            {
                "label": obj.label,
                "confidence": obj.confidence,
                "frame_index": 0,
                "status": "estimated_surface",
                "depth_m": obj.depth_m,
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2]),
            }
        )
    return markers


def build_object_table_rows(result: UploadProcessResult) -> List[Dict[str, Any]]:
    """Format detection / 3D visible-surface results cleanly for display tables."""
    rows: List[Dict[str, Any]] = []
    if result.mode == "rgbd" and result.localized_objects:
        for obj in result.localized_objects:
            cam = obj.camera_surface_xyz_m
            if cam is not None:
                status_label = "Localized (est. surface)"
                x_s, y_s, z_s = f"{cam[0]:+.3f}", f"{cam[1]:+.3f}", f"{cam[2]:+.3f}"
                d_s = f"{obj.depth_m:.3f}" if obj.depth_m is not None else "—"
            else:
                status_label = obj.status
                x_s = y_s = z_s = d_s = "—"
            rows.append(
                {
                    "Class": obj.label,
                    "Confidence": f"{obj.confidence:.2f}",
                    "Status": status_label,
                    "Depth Z (m)": d_s,
                    "X (m)": x_s,
                    "Y (m)": y_s,
                    "Z (m)": z_s,
                    "ROI": obj.roi_used,
                    "Valid px": obj.valid_pixel_count,
                }
            )
    else:
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            rows.append(
                {
                    "Class": det.label,
                    "Confidence": f"{det.confidence:.2f}",
                    "BBox [x1, y1, x2, y2]": f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]",
                    "Width × Height (px)": f"{det.width_px:.0f} × {det.height_px:.0f}",
                }
            )
    return rows


def process_upload(
    color_rgb: np.ndarray,
    depth_raw: Optional[np.ndarray] = None,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.5,
    min_depth: float = 0.1,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    conf_threshold: float = 0.25,
    imgsz: int = 640,
    detector: Optional[ObjectDetector] = None,
    device: str = "auto",
    on_progress: Optional[Callable[[str, float], None]] = None,
) -> UploadProcessResult:
    """Process an uploaded RGB or RGB-D pair without touching existing ``outputs/``.

    - RGB-only: runs YOLO11n object detection only (no fabricated depth or 3D coordinates).
    - RGB-D: runs depth preprocessing, point-cloud generation, YOLO11n detection,
      3D visible-surface localization in the camera frame, and PLY byte export.
    """
    if color_rgb.ndim != 3 or color_rgb.shape[2] != 3 or color_rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image (H, W, 3), got {color_rgb.shape} {color_rgb.dtype}")

    height, width = int(color_rgb.shape[0]), int(color_rgb.shape[1])
    t_total = time.perf_counter()
    timings: Dict[str, float] = {}
    warnings: List[str] = []

    if depth_raw is not None:
        if depth_raw.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {depth_raw.shape}")
        if depth_raw.shape[:2] != (height, width):
            raise ValueError(
                f"RGB dimensions ({width}×{height}) and depth dimensions "
                f"({depth_raw.shape[1]}×{depth_raw.shape[0]}) must match for RGB-D reconstruction."
            )

    def _report(msg: str, frac: float) -> None:
        if on_progress is not None:
            on_progress(msg, frac)

    # 1. Object Detection (always performed)
    _report("Running YOLO11n object detection...", 0.20)
    det_obj = detector if detector is not None else load_default_detector(
        device=device, conf_threshold=conf_threshold, imgsz=imgsz
    )
    # Apply requested confidence threshold and image size safely without rebuilding weights
    if (
        abs(det_obj.config.conf_threshold - float(conf_threshold)) > 1e-6
        or int(det_obj.config.imgsz) != int(imgsz)
    ):
        det_obj.config = DetectorConfig(
            **{**det_obj.config.__dict__, "conf_threshold": float(conf_threshold), "imgsz": int(imgsz)}
        )
        det_obj.config.validate()

    det_res = det_obj.detect(color_rgb, frame_index=0)
    timings["detection_ms"] = float(det_res.inference_ms)

    # RGB-only branch
    if depth_raw is None:
        _report("Rendering detection overlay...", 0.90)
        annotated = draw_detections_rgb(color_rgb, det_res.detections)
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
        _report("Complete", 1.0)
        return UploadProcessResult(
            mode="rgb_only",
            image_width=width,
            image_height=height,
            original_rgb=color_rgb,
            annotated_rgb=annotated,
            detections=det_res.detections,
            device_used=det_res.device_used,
            timings_ms=timings,
            warnings=["RGB-only input: no depth map was uploaded, so measured depth and 3D coordinates are not computed."],
        )

    # 2. Intrinsics (defaults clearly flagged when caller omits them)
    defs = default_intrinsics_for_shape(width, height)
    eff_fx = defs["fx"] if fx is None else float(fx)
    eff_fy = defs["fy"] if fy is None else float(fy)
    eff_cx = defs["cx"] if cx is None else float(cx)
    eff_cy = defs["cy"] if cy is None else float(cy)
    intrinsic, intr_err = build_intrinsics(width, height, eff_fx, eff_fy, eff_cx, eff_cy)
    if intr_err or intrinsic is None:
        raise ValueError(intr_err or "Invalid camera intrinsics.")
    intr_summary = validate_intrinsics(intrinsic, expected_shape=(height, width))

    # 3. Depth Preprocessing (existing Phase 1 module)
    _report("Preprocessing depth map...", 0.42)
    prep_cfg = DepthPreprocessConfig(
        depth_scale=float(depth_scale),
        min_depth=float(min_depth),
        max_depth=float(depth_trunc),
        inpaint_missing=True,
        max_hole_area_px=150,
        median_ksize=5,
        bilateral_d=5,
        bilateral_sigma_color=0.05,
        bilateral_sigma_space=5.0,
    )
    raw_m = depth_to_meters(depth_raw, depth_scale=float(depth_scale))
    proc_m, valid_mask, prep_report = preprocess_depth(depth_raw, config=prep_cfg)
    timings["depth_preprocess_ms"] = float(prep_report["elapsed_ms"])

    if not np.any(valid_mask):
        annotated = draw_detections_rgb(color_rgb, det_res.detections)
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
        warnings.append(
            "Depth image contains no valid pixels in the configured range "
            f"[{min_depth:.2f}, {depth_trunc:.2f}] m. Check depth_scale ({depth_scale:g}) and image encoding."
        )
        return UploadProcessResult(
            mode="rgbd",
            image_width=width,
            image_height=height,
            original_rgb=color_rgb,
            annotated_rgb=annotated,
            detections=det_res.detections,
            raw_depth_m=raw_m,
            processed_depth_m=proc_m,
            depth_report=prep_report,
            intrinsics_summary=intr_summary,
            device_used=det_res.device_used,
            timings_ms=timings,
            warnings=warnings,
        )

    # 4. Point-Cloud Generation (existing Phase 0 module)
    _report("Generating 3D point cloud...", 0.65)
    t_pcd = time.perf_counter()
    rgbd = build_rgbd_from_arrays(
        color_rgb,
        proc_m,
        depth_scale=1.0,
        depth_trunc=float(depth_trunc),
        depth_is_meters=True,
    )
    pcd = rgbd_to_point_cloud(rgbd, intrinsic)
    validate_point_cloud_geometry(pcd, depth_trunc=float(depth_trunc), require_colors=True)
    timings["point_cloud_ms"] = (time.perf_counter() - t_pcd) * 1000.0

    pts_xyz = np.asarray(pcd.points, dtype=np.float64).copy()
    cols_01 = np.clip(np.asarray(pcd.colors, dtype=np.float64).copy(), 0.0, 1.0)
    ply_bytes = export_point_cloud_ply_bytes(pcd)

    # 5. Camera-frame 3D Visible-Surface Localization (existing Phase 3 module)
    _report("Estimating 3D visible-surface object coordinates...", 0.85)
    t_loc = time.perf_counter()
    loc_cfg = LocalizationConfig(
        inner_crop_ratio=0.5,
        use_iqr_filter=True,
        iqr_factor=1.5,
        min_valid_pixels=25,
        min_valid_depth_ratio=0.15,
        min_depth=float(min_depth),
        max_depth=float(depth_trunc),
        allow_full_box_fallback=True,
    )
    localized = localize_frame_detections(
        detections=det_res.detections,
        depth_m=proc_m,
        intrinsic=intrinsic,
        frame_index=0,
        config=loc_cfg,
        global_transform=None,  # Single-frame upload has no multi-frame world pose
    )
    timings["localization_ms"] = (time.perf_counter() - t_loc) * 1000.0

    annotated = draw_detections_rgb(color_rgb, det_res.detections, localized_objects=localized)
    timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
    _report("Complete", 1.0)

    return UploadProcessResult(
        mode="rgbd",
        image_width=width,
        image_height=height,
        original_rgb=color_rgb,
        annotated_rgb=annotated,
        detections=det_res.detections,
        localized_objects=localized,
        raw_depth_m=raw_m,
        processed_depth_m=proc_m,
        depth_report=prep_report,
        point_count=int(len(pts_xyz)),
        full_points_xyz=pts_xyz,
        full_colors_01=cols_01,
        ply_bytes=ply_bytes,
        intrinsics_summary=intr_summary,
        device_used=det_res.device_used,
        timings_ms=timings,
        warnings=warnings,
    )

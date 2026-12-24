"""Phase 3 RGB-D 3D object localization (separate from 2D detection).

Coordinate Semantics
--------------------
All 3D coordinates produced here represent **estimated visible-surface positions**
derived from the depth pixels inside each 2D bounding box — **not** the physical
volumetric center of the object.

- ``camera_surface_xyz_m``: bbox center ``(u_c, v_c)`` back-projected at the robust
  median inlier depth ``Z_med`` in camera frame ``i``.
- ``camera_inlier_median_xyz_m``: component-wise median of the back-projected valid
  depth-inlier pixels in camera frame ``i``.
- ``global_*_xyz_m``: transformed into Frame 0 via Phase 2 ``T_{0 <- i}`` **only**
  when the frame pose was accepted by Phase 2. Missing or rejected frame poses are
  flagged explicitly (``status="missing_pose"``, ``global_*=None``) — identity is
  never substituted.
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import open3d as o3d

from src.io_utils import validate_intrinsics
from src.object_detection import Detection2D
from src.reconstruction import validate_rigid_transform

PathLike = Union[str, os.PathLike]

COORDINATE_SEMANTICS = "estimated_visible_surface_position"


@dataclass(frozen=True)
class LocalizationConfig:
    """Parameters for robust depth-ROI association and outlier rejection."""

    inner_crop_ratio: float = 0.5
    use_iqr_filter: bool = True
    iqr_factor: float = 1.5
    min_valid_pixels: int = 25
    min_valid_depth_ratio: float = 0.15
    min_depth: float = 0.1
    max_depth: float = 3.0
    allow_full_box_fallback: bool = True

    def validate(self) -> None:
        if not (0.1 <= self.inner_crop_ratio <= 1.0):
            raise ValueError(f"inner_crop_ratio must be in [0.1, 1.0], got {self.inner_crop_ratio}")
        if self.iqr_factor <= 0.0:
            raise ValueError(f"iqr_factor must be > 0, got {self.iqr_factor}")
        if self.min_valid_pixels < 1:
            raise ValueError(f"min_valid_pixels must be >= 1, got {self.min_valid_pixels}")
        if not (0.0 < self.min_valid_depth_ratio <= 1.0):
            raise ValueError(
                f"min_valid_depth_ratio must be in (0, 1], got {self.min_valid_depth_ratio}"
            )
        if self.min_depth < 0.0 or self.max_depth <= self.min_depth:
            raise ValueError(f"Invalid depth bounds: [{self.min_depth}, {self.max_depth}]")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "LocalizationConfig":
        allowed = set(cls.__dataclass_fields__.keys())
        kwargs = {k: v for k, v in mapping.items() if k in allowed}
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg


@dataclass
class LocalizedObject3D:
    """2D detection paired with estimated visible-surface 3D coordinates."""

    frame_index: int
    detection_index: int
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    status: str
    coordinate_semantics: str
    roi_used: str
    roi_xyxy: Tuple[int, int, int, int]
    rep_pixel_uv: Tuple[float, float]
    roi_pixel_count: int
    valid_pixel_count: int
    valid_depth_ratio: float
    inlier_pixel_count: int
    depth_m: Optional[float]
    depth_std_m: Optional[float]
    depth_iqr_m: Optional[float]
    camera_surface_xyz_m: Optional[Tuple[float, float, float]]
    camera_inlier_median_xyz_m: Optional[Tuple[float, float, float]]
    global_surface_xyz_m: Optional[Tuple[float, float, float]]
    global_inlier_median_xyz_m: Optional[Tuple[float, float, float]]
    pose_available: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        def _r3(v: Optional[Tuple[float, float, float]]) -> Optional[List[float]]:
            return [round(float(c), 4) for c in v] if v is not None else None

        return {
            "frame_index": int(self.frame_index),
            "detection_index": int(self.detection_index),
            "class_id": int(self.class_id),
            "label": self.label,
            "confidence": round(float(self.confidence), 5),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "status": self.status,
            "coordinate_semantics": self.coordinate_semantics,
            "roi_used": self.roi_used,
            "roi_xyxy": [int(v) for v in self.roi_xyxy],
            "rep_pixel_uv": [round(float(v), 2) for v in self.rep_pixel_uv],
            "roi_pixel_count": int(self.roi_pixel_count),
            "valid_pixel_count": int(self.valid_pixel_count),
            "valid_depth_ratio": round(float(self.valid_depth_ratio), 4),
            "inlier_pixel_count": int(self.inlier_pixel_count),
            "depth_m": round(float(self.depth_m), 4) if self.depth_m is not None else None,
            "depth_std_m": round(float(self.depth_std_m), 4) if self.depth_std_m is not None else None,
            "depth_iqr_m": round(float(self.depth_iqr_m), 4) if self.depth_iqr_m is not None else None,
            "camera_surface_xyz_m": _r3(self.camera_surface_xyz_m),
            "camera_inlier_median_xyz_m": _r3(self.camera_inlier_median_xyz_m),
            "global_surface_xyz_m": _r3(self.global_surface_xyz_m),
            "global_inlier_median_xyz_m": _r3(self.global_inlier_median_xyz_m),
            "pose_available": bool(self.pose_available),
            "notes": self.notes,
        }

    def to_flat_dict(self) -> Dict[str, Any]:
        d = self.to_dict()

        def _unpack(prefix: str, vals: Optional[List[float]]) -> Dict[str, Optional[float]]:
            if vals is None:
                return {f"{prefix}_x_m": None, f"{prefix}_y_m": None, f"{prefix}_z_m": None}
            return {f"{prefix}_x_m": vals[0], f"{prefix}_y_m": vals[1], f"{prefix}_z_m": vals[2]}

        flat: Dict[str, Any] = {
            "frame_index": d["frame_index"],
            "detection_index": d["detection_index"],
            "class_id": d["class_id"],
            "label": d["label"],
            "confidence": d["confidence"],
            "x1": d["bbox_xyxy"][0],
            "y1": d["bbox_xyxy"][1],
            "x2": d["bbox_xyxy"][2],
            "y2": d["bbox_xyxy"][3],
            "status": d["status"],
            "coordinate_semantics": d["coordinate_semantics"],
            "roi_used": d["roi_used"],
            "roi_pixel_count": d["roi_pixel_count"],
            "valid_pixel_count": d["valid_pixel_count"],
            "valid_depth_ratio": d["valid_depth_ratio"],
            "inlier_pixel_count": d["inlier_pixel_count"],
            "depth_m": d["depth_m"],
            "depth_std_m": d["depth_std_m"],
            "depth_iqr_m": d["depth_iqr_m"],
            **_unpack("cam_surface", d["camera_surface_xyz_m"]),
            **_unpack("cam_inlier_med", d["camera_inlier_median_xyz_m"]),
            **_unpack("global_surface", d["global_surface_xyz_m"]),
            **_unpack("global_inlier_med", d["global_inlier_median_xyz_m"]),
            "pose_available": d["pose_available"],
            "notes": d["notes"],
        }
        return flat


def load_phase2_global_transforms(metrics_json_path: PathLike) -> Dict[int, np.ndarray]:
    """Load accepted ``T_{0 <- i}`` global transforms from Phase 2 registration metrics.

    Rejected or skipped frames are deliberately excluded so downstream localization
    flags them as ``missing_pose`` rather than substituting an identity matrix.
    """
    path = Path(metrics_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Phase 2 registration metrics not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    accepted = {int(i) for i in data.get("accepted_frame_indices", [])}
    raw_transforms = data.get("global_transforms", {})
    if not isinstance(raw_transforms, dict):
        raise ValueError("global_transforms must be a mapping in registration_metrics.json")

    transforms: Dict[int, np.ndarray] = {}
    for key, mat in raw_transforms.items():
        idx = int(key)
        if accepted and idx not in accepted:
            continue
        transforms[idx] = validate_rigid_transform(np.asarray(mat, dtype=np.float64))
    return transforms


def _clip_bbox_int(
    bbox_xyxy: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bbox_xyxy
    if not all(np.isfinite([x1, y1, x2, y2])):
        return None
    ix1 = int(np.clip(np.floor(x1), 0, width))
    iy1 = int(np.clip(np.floor(y1), 0, height))
    ix2 = int(np.clip(np.ceil(x2), 0, width))
    iy2 = int(np.clip(np.ceil(y2), 0, height))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return ix1, iy1, ix2, iy2


def _compute_inner_roi(
    box: Tuple[int, int, int, int],
    ratio: float,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    rw = max(1, int(round(w * ratio)))
    rh = max(1, int(round(h * ratio)))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    rx1 = max(x1, int(round(cx - rw * 0.5)))
    ry1 = max(y1, int(round(cy - rh * 0.5)))
    rx2 = min(x2, max(rx1 + 1, rx1 + rw))
    ry2 = min(y2, max(ry1 + 1, ry1 + rh))
    return rx1, ry1, rx2, ry2


def _extract_depth_inliers(
    depth_m: np.ndarray,
    roi: Tuple[int, int, int, int],
    config: LocalizationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float, float]:
    """Extract valid depth values, pixel coordinates, and optional IQR inliers inside ``roi``."""
    x1, y1, x2, y2 = roi
    patch = depth_m[y1:y2, x1:x2]
    roi_pixels = int(patch.size)

    valid_mask = (
        np.isfinite(patch)
        & (patch > 0.0)
        & (patch >= config.min_depth)
        & (patch <= config.max_depth)
    )
    valid_vals = patch[valid_mask].astype(np.float64)
    valid_count = int(valid_vals.size)
    valid_ratio = float(valid_count / roi_pixels) if roi_pixels > 0 else 0.0

    if valid_count == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, roi_pixels, 0, 0.0, 0.0

    yy, xx = np.nonzero(valid_mask)
    us = (xx + x1).astype(np.float64)
    vs = (yy + y1).astype(np.float64)

    q1, q3 = np.percentile(valid_vals, [25.0, 75.0])
    iqr = float(q3 - q1)
    if config.use_iqr_filter and iqr > 0.0 and valid_count >= 4:
        lo = q1 - config.iqr_factor * iqr
        hi = q3 + config.iqr_factor * iqr
        inlier_mask = (valid_vals >= lo) & (valid_vals <= hi)
        if np.any(inlier_mask):
            valid_vals = valid_vals[inlier_mask]
            us = us[inlier_mask]
            vs = vs[inlier_mask]

    return valid_vals, us, vs, roi_pixels, valid_count, valid_ratio, iqr


def _back_project_point(
    u: float,
    v: float,
    z_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[float, float, float]:
    x = (float(u) - cx) * float(z_m) / fx
    y = (float(v) - cy) * float(z_m) / fy
    return (float(x), float(y), float(z_m))


def _transform_point(
    T: np.ndarray,
    xyz: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    p_h = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    out = T @ p_h
    return (float(out[0]), float(out[1]), float(out[2]))


def _make_failed_record(
    detection: Detection2D,
    frame_index: int,
    detection_index: int,
    status: str,
    notes: str,
    roi_used: str = "none",
    roi_xyxy: Tuple[int, int, int, int] = (0, 0, 0, 0),
    roi_pixel_count: int = 0,
    valid_pixel_count: int = 0,
    valid_depth_ratio: float = 0.0,
) -> LocalizedObject3D:
    x1, y1, x2, y2 = detection.bbox_xyxy
    rep_uv = ((x1 + x2) * 0.5, (y1 + y2) * 0.5) if all(np.isfinite([x1, y1, x2, y2])) else (0.0, 0.0)
    return LocalizedObject3D(
        frame_index=int(frame_index),
        detection_index=int(detection_index),
        class_id=detection.class_id,
        label=detection.label,
        confidence=detection.confidence,
        bbox_xyxy=detection.bbox_xyxy,
        status=status,
        coordinate_semantics=COORDINATE_SEMANTICS,
        roi_used=roi_used,
        roi_xyxy=roi_xyxy,
        rep_pixel_uv=rep_uv,
        roi_pixel_count=roi_pixel_count,
        valid_pixel_count=valid_pixel_count,
        valid_depth_ratio=valid_depth_ratio,
        inlier_pixel_count=0,
        depth_m=None,
        depth_std_m=None,
        depth_iqr_m=None,
        camera_surface_xyz_m=None,
        camera_inlier_median_xyz_m=None,
        global_surface_xyz_m=None,
        global_inlier_median_xyz_m=None,
        pose_available=False,
        notes=notes,
    )


def localize_detection_3d(
    detection: Detection2D,
    depth_m: np.ndarray,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    frame_index: int,
    detection_index: int,
    config: Optional[LocalizationConfig] = None,
    global_transform: Optional[np.ndarray] = None,
) -> LocalizedObject3D:
    """Estimate visible-surface 3D position for one 2D detection using metric depth."""
    cfg = config if config is not None else LocalizationConfig()
    cfg.validate()

    if depth_m.ndim != 2:
        raise ValueError(f"Expected 2D metric depth map, got shape {depth_m.shape}")

    intr_info = validate_intrinsics(intrinsic, expected_shape=depth_m.shape)
    fx, fy, cx, cy = intr_info["fx"], intr_info["fy"], intr_info["cx"], intr_info["cy"]
    height, width = depth_m.shape

    full_box = _clip_bbox_int(detection.bbox_xyxy, width=width, height=height)
    if full_box is None:
        return _make_failed_record(
            detection,
            frame_index,
            detection_index,
            status="invalid_bbox",
            notes="Bounding box lies outside image bounds or has zero area.",
        )

    inner_roi = _compute_inner_roi(full_box, ratio=cfg.inner_crop_ratio)
    roi_used = "inner_crop"
    chosen_roi = inner_roi

    inliers, us, vs, roi_px, valid_px, valid_ratio, iqr = _extract_depth_inliers(
        depth_m, inner_roi, cfg
    )

    inner_ok = (valid_px >= cfg.min_valid_pixels) and (valid_ratio >= cfg.min_valid_depth_ratio)
    if not inner_ok and cfg.allow_full_box_fallback:
        fb_inliers, fb_us, fb_vs, fb_roi_px, fb_valid_px, fb_valid_ratio, fb_iqr = (
            _extract_depth_inliers(depth_m, full_box, cfg)
        )
        if fb_valid_px > valid_px:
            inliers, us, vs = fb_inliers, fb_us, fb_vs
            roi_px, valid_px, valid_ratio, iqr = fb_roi_px, fb_valid_px, fb_valid_ratio, fb_iqr
            roi_used = "full_bbox_fallback"
            chosen_roi = full_box

    if valid_px == 0 or len(inliers) == 0:
        return _make_failed_record(
            detection,
            frame_index,
            detection_index,
            status="invalid_depth",
            notes="No finite in-range depth pixels found inside detection ROI.",
            roi_used=roi_used,
            roi_xyxy=chosen_roi,
            roi_pixel_count=roi_px,
            valid_pixel_count=valid_px,
            valid_depth_ratio=valid_ratio,
        )

    if valid_px < cfg.min_valid_pixels or valid_ratio < cfg.min_valid_depth_ratio:
        return _make_failed_record(
            detection,
            frame_index,
            detection_index,
            status="low_valid_depth",
            notes=(
                f"Insufficient valid depth ({valid_px} px, ratio={valid_ratio:.2f}; "
                f"need >= {cfg.min_valid_pixels} px and >= {cfg.min_valid_depth_ratio:.2f})."
            ),
            roi_used=roi_used,
            roi_xyxy=chosen_roi,
            roi_pixel_count=roi_px,
            valid_pixel_count=valid_px,
            valid_depth_ratio=valid_ratio,
        )

    depth_med = float(np.median(inliers))
    depth_std = float(np.std(inliers))

    rep_u = (full_box[0] + full_box[2]) * 0.5
    rep_v = (full_box[1] + full_box[3]) * 0.5
    cam_surface = _back_project_point(rep_u, rep_v, depth_med, fx, fy, cx, cy)

    xs = (us - cx) * inliers / fx
    ys = (vs - cy) * inliers / fy
    cam_inlier_med = (float(np.median(xs)), float(np.median(ys)), float(np.median(inliers)))

    notes_parts = []
    if roi_used == "full_bbox_fallback":
        notes_parts.append("Used full-box fallback due to sparse inner-crop depth.")

    pose_available = False
    global_surface: Optional[Tuple[float, float, float]] = None
    global_inlier_med: Optional[Tuple[float, float, float]] = None
    status = "localized"

    if global_transform is not None:
        T = validate_rigid_transform(global_transform)
        global_surface = _transform_point(T, cam_surface)
        global_inlier_med = _transform_point(T, cam_inlier_med)
        pose_available = True
    else:
        status = "missing_pose"
        notes_parts.append("No accepted Phase 2 global pose available; identity NOT substituted.")

    return LocalizedObject3D(
        frame_index=int(frame_index),
        detection_index=int(detection_index),
        class_id=detection.class_id,
        label=detection.label,
        confidence=detection.confidence,
        bbox_xyxy=detection.bbox_xyxy,
        status=status,
        coordinate_semantics=COORDINATE_SEMANTICS,
        roi_used=roi_used,
        roi_xyxy=chosen_roi,
        rep_pixel_uv=(rep_u, rep_v),
        roi_pixel_count=roi_px,
        valid_pixel_count=valid_px,
        valid_depth_ratio=valid_ratio,
        inlier_pixel_count=int(len(inliers)),
        depth_m=depth_med,
        depth_std_m=depth_std,
        depth_iqr_m=iqr,
        camera_surface_xyz_m=cam_surface,
        camera_inlier_median_xyz_m=cam_inlier_med,
        global_surface_xyz_m=global_surface,
        global_inlier_median_xyz_m=global_inlier_med,
        pose_available=pose_available,
        notes=" ".join(notes_parts),
    )


def localize_frame_detections(
    detections: Sequence[Detection2D],
    depth_m: np.ndarray,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    frame_index: int,
    config: Optional[LocalizationConfig] = None,
    global_transform: Optional[np.ndarray] = None,
) -> List[LocalizedObject3D]:
    """Localize all 2D detections in one frame."""
    return [
        localize_detection_3d(
            detection=det,
            depth_m=depth_m,
            intrinsic=intrinsic,
            frame_index=frame_index,
            detection_index=i,
            config=config,
            global_transform=global_transform,
        )
        for i, det in enumerate(detections)
    ]


def summarize_cross_frame_consistency(
    localized_objects: Sequence[LocalizedObject3D],
) -> Dict[str, Any]:
    """Summarize Frame-0 coordinate spread per class across frames (consistency, NOT accuracy)."""
    groups: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    depths: Dict[str, List[float]] = defaultdict(list)
    confs: Dict[str, List[float]] = defaultdict(list)

    for obj in localized_objects:
        if obj.status == "localized" and obj.global_surface_xyz_m is not None:
            groups[obj.label].append(obj.global_surface_xyz_m)
            confs[obj.label].append(obj.confidence)
            if obj.depth_m is not None:
                depths[obj.label].append(obj.depth_m)

    summary: Dict[str, Any] = {}
    for label, coords in sorted(groups.items()):
        arr = np.asarray(coords, dtype=np.float64)
        summary[label] = {
            "count": int(len(arr)),
            "mean_confidence": round(float(np.mean(confs[label])), 4),
            "mean_depth_m": round(float(np.mean(depths[label])), 4) if depths[label] else None,
            "mean_global_surface_xyz_m": [round(float(v), 4) for v in arr.mean(axis=0)],
            "std_global_surface_xyz_m": [round(float(v), 4) for v in arr.std(axis=0)],
        }
    return summary


def export_localization_results(
    localized_objects: Sequence[LocalizedObject3D],
    output_dir: PathLike,
    metadata: Optional[Mapping[str, Any]] = None,
    prefix: str = "detections_3d",
) -> Tuple[Path, Path]:
    """Export 3D localization results and metadata to JSON and CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "coordinate_semantics": COORDINATE_SEMANTICS,
        "accuracy_disclaimer": (
            "No ground-truth 2D/3D object annotations were evaluated. "
            "Detection accuracy (mAP/Precision/Recall) and absolute 3D localization error "
            "are NOT reported. Coordinates represent estimated visible-surface positions."
        ),
        "total_detections": len(localized_objects),
        "localized_with_global_pose": sum(1 for o in localized_objects if o.status == "localized"),
        "missing_pose_count": sum(1 for o in localized_objects if o.status == "missing_pose"),
        "invalid_depth_count": sum(
            1 for o in localized_objects if o.status in {"invalid_depth", "low_valid_depth"}
        ),
        "invalid_bbox_count": sum(1 for o in localized_objects if o.status == "invalid_bbox"),
        "cross_frame_consistency_by_label": summarize_cross_frame_consistency(localized_objects),
        "metadata": dict(metadata) if metadata is not None else {},
        "objects": [o.to_dict() for o in localized_objects],
    }

    json_path = out / f"{prefix}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = out / f"{prefix}.csv"
    rows = [o.to_flat_dict() for o in localized_objects]
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        header = [
            "frame_index", "detection_index", "class_id", "label", "confidence",
            "x1", "y1", "x2", "y2", "status", "coordinate_semantics", "depth_m",
            "global_surface_x_m", "global_surface_y_m", "global_surface_z_m",
            "pose_available", "notes",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    return json_path, csv_path

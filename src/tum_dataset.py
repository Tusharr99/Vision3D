"""Phase 4 TUM RGB-D dataset loader, timestamp association, and pose adapter.

Coordinate-Frame Conventions
----------------------------
- TUM ``groundtruth.txt`` lines have format ``timestamp tx ty tz qx qy qz qw``
  (scalar part ``qw`` last) giving **camera-to-world** poses ``G_i = T_{world <- i}``.
- Phase 2 (``src/reconstruction.py``) expects Open3D ``PinholeCameraTrajectory``
  **world-to-camera** extrinsics ``E_i = T_{i <- world}``.
- Adapter conversion: ``E_i = inv(G_i)``.
- Depth images are 16-bit PNGs already registered to the RGB camera frame via OpenNI
  with ``depth_scale = 5000.0`` (``0`` = invalid/missing).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import open3d as o3d

from src.io_utils import RGBDFramePaths, validate_intrinsics
from src.reconstruction import validate_rigid_transform

PathLike = Union[str, os.PathLike]


@dataclass(frozen=True)
class TimestampedFile:
    timestamp: float
    rel_path: str
    abs_path: Path


@dataclass(frozen=True)
class TimestampedPose:
    timestamp: float
    pose_world_from_cam: np.ndarray  # G_i = T_{world <- i}


@dataclass(frozen=True)
class TUMFrameRecord:
    """Synchronized RGB-D frame with timestamps, offsets, and optional ground-truth pose."""

    seq_index: int                 # contiguous index 0..N-1 for Phase 2 compatibility
    original_rgb_index: int        # index in raw rgb.txt
    rgb_timestamp: float
    depth_timestamp: float
    rgbd_time_diff_s: float
    color_path: Path
    depth_path: Path
    gt_timestamp: Optional[float] = None
    gt_time_diff_s: Optional[float] = None
    gt_world_from_cam: Optional[np.ndarray] = None  # T_{world <- i}

    def to_rgbd_frame_paths(self) -> RGBDFramePaths:
        return RGBDFramePaths(
            index=self.seq_index,
            color_path=self.color_path,
            depth_path=self.depth_path,
        )

    def to_meta_dict(self) -> Dict[str, Any]:
        return {
            "seq_index": self.seq_index,
            "original_rgb_index": self.original_rgb_index,
            "rgb_timestamp": self.rgb_timestamp,
            "depth_timestamp": self.depth_timestamp,
            "rgbd_time_diff_ms": round(self.rgbd_time_diff_s * 1000.0, 4),
            "gt_timestamp": self.gt_timestamp,
            "gt_time_diff_ms": (
                round(self.gt_time_diff_s * 1000.0, 4) if self.gt_time_diff_s is not None else None
            ),
            "has_gt_pose": self.gt_world_from_cam is not None,
            "color_file": self.color_path.name,
            "depth_file": self.depth_path.name,
        }


def quaternion_to_rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion ``(qx, qy, qz, qw)`` (scalar last) to a 3x3 SO(3) matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    if not np.all(np.isfinite(q)):
        raise ValueError(f"Non-finite quaternion components: {q}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Cannot convert zero-norm quaternion to rotation matrix")
    x, y, z, w = q / norm

    R = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return R


def parse_tum_file_list(list_path: PathLike, dataset_root: PathLike) -> List[TimestampedFile]:
    """Parse TUM ``rgb.txt`` or ``depth.txt`` ignoring comment/blank lines."""
    path = Path(list_path)
    root = Path(dataset_root)
    if not path.is_file():
        raise FileNotFoundError(f"TUM file list not found: {path}")

    entries: List[TimestampedFile] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed line {line_no} in {path}: '{line}'")
            ts = float(parts[0])
            rel = parts[1]
            entries.append(TimestampedFile(timestamp=ts, rel_path=rel, abs_path=root / rel))

    entries.sort(key=lambda e: e.timestamp)
    return entries


def parse_tum_groundtruth(gt_path: PathLike) -> List[TimestampedPose]:
    """Parse TUM ``groundtruth.txt`` (``timestamp tx ty tz qx qy qz qw``)."""
    path = Path(gt_path)
    if not path.is_file():
        raise FileNotFoundError(f"TUM groundtruth file not found: {path}")

    poses: List[TimestampedPose] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(f"Malformed pose at line {line_no} in {path}: expected 8 fields")
            ts, tx, ty, tz, qx, qy, qz, qw = [float(v) for v in parts]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = quaternion_to_rotation_matrix(qx, qy, qz, qw)
            T[:3, 3] = [tx, ty, tz]
            T = validate_rigid_transform(T)
            poses.append(TimestampedPose(timestamp=ts, pose_world_from_cam=T))

    poses.sort(key=lambda p: p.timestamp)
    return poses


def _nearest_index(sorted_timestamps: np.ndarray, target_ts: float) -> Tuple[int, float]:
    """Return ``(nearest_idx, abs_time_diff)`` for a sorted 1D timestamp array."""
    pos = int(np.searchsorted(sorted_timestamps, target_ts))
    candidates: List[int] = []
    if pos < len(sorted_timestamps):
        candidates.append(pos)
    if pos > 0:
        candidates.append(pos - 1)
    best_idx = min(candidates, key=lambda idx: abs(float(sorted_timestamps[idx]) - target_ts))
    return best_idx, abs(float(sorted_timestamps[best_idx]) - target_ts)


def get_tum_fr1_intrinsics(
    camera_cfg: Optional[Mapping[str, Any]] = None,
) -> o3d.camera.PinholeCameraIntrinsic:
    """Return official TUM ``freiburg1`` intrinsics (or override from config mapping)."""
    cfg = camera_cfg or {}
    intr = o3d.camera.PinholeCameraIntrinsic(
        int(cfg.get("width", 640)),
        int(cfg.get("height", 480)),
        float(cfg.get("fx", 517.306408)),
        float(cfg.get("fy", 516.469215)),
        float(cfg.get("cx", 318.643040)),
        float(cfg.get("cy", 255.313989)),
    )
    validate_intrinsics(intr)
    return intr


def load_tum_sequence(
    dataset_dir: PathLike,
    max_rgbd_time_diff_s: float = 0.02,
    max_gt_time_diff_s: float = 0.02,
    start_index: int = 0,
    max_frames: Optional[int] = None,
    stride: int = 1,
    require_gt: bool = False,
    camera_cfg: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[TUMFrameRecord], o3d.camera.PinholeCameraIntrinsic, Dict[str, Any]]:
    """Associate synchronized RGB, depth, and optional ground-truth poses for a TUM sequence."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if start_index < 0:
        raise ValueError(f"start_index must be >= 0, got {start_index}")
    if max_rgbd_time_diff_s <= 0.0 or max_gt_time_diff_s <= 0.0:
        raise ValueError("Timestamp association tolerances must be > 0")

    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"TUM dataset directory not found: {root}")

    rgb_list = parse_tum_file_list(root / "rgb.txt", root)
    depth_list = parse_tum_file_list(root / "depth.txt", root)
    gt_file = root / "groundtruth.txt"
    gt_list = parse_tum_groundtruth(gt_file) if gt_file.is_file() else []

    if not rgb_list or not depth_list:
        raise ValueError(f"Empty rgb.txt ({len(rgb_list)}) or depth.txt ({len(depth_list)}) in {root}")

    depth_ts = np.array([e.timestamp for e in depth_list], dtype=np.float64)
    gt_ts = np.array([p.timestamp for p in gt_list], dtype=np.float64) if gt_list else np.empty((0,))

    matched_all: List[TUMFrameRecord] = []
    unmatched_depth = 0
    unmatched_gt = 0
    missing_files = 0
    used_depth_indices: set[int] = set()

    for orig_idx, rgb_entry in enumerate(rgb_list):
        d_idx, d_diff = _nearest_index(depth_ts, rgb_entry.timestamp)
        if d_diff > max_rgbd_time_diff_s or d_idx in used_depth_indices:
            unmatched_depth += 1
            continue
        depth_entry = depth_list[d_idx]

        if not rgb_entry.abs_path.is_file() or not depth_entry.abs_path.is_file():
            missing_files += 1
            continue

        gt_t: Optional[float] = None
        gt_d: Optional[float] = None
        gt_pose: Optional[np.ndarray] = None
        if len(gt_ts) > 0:
            g_idx, g_diff = _nearest_index(gt_ts, rgb_entry.timestamp)
            if g_diff <= max_gt_time_diff_s:
                gt_t = gt_list[g_idx].timestamp
                gt_d = g_diff
                gt_pose = gt_list[g_idx].pose_world_from_cam
            else:
                unmatched_gt += 1
                if require_gt:
                    continue
        elif require_gt:
            raise FileNotFoundError(f"require_gt=True but groundtruth.txt missing in {root}")

        used_depth_indices.add(d_idx)
        matched_all.append(
            TUMFrameRecord(
                seq_index=len(matched_all),
                original_rgb_index=orig_idx,
                rgb_timestamp=rgb_entry.timestamp,
                depth_timestamp=depth_entry.timestamp,
                rgbd_time_diff_s=d_diff,
                color_path=rgb_entry.abs_path,
                depth_path=depth_entry.abs_path,
                gt_timestamp=gt_t,
                gt_time_diff_s=gt_d,
                gt_world_from_cam=gt_pose,
            )
        )

    # Slice requested subsequence and re-index seq_index cleanly 0..N-1 for Phase 2
    sliced = matched_all[start_index::stride]
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames}")
        sliced = sliced[:max_frames]

    reindexed: List[TUMFrameRecord] = [
        TUMFrameRecord(
            seq_index=i,
            original_rgb_index=rec.original_rgb_index,
            rgb_timestamp=rec.rgb_timestamp,
            depth_timestamp=rec.depth_timestamp,
            rgbd_time_diff_s=rec.rgbd_time_diff_s,
            color_path=rec.color_path,
            depth_path=rec.depth_path,
            gt_timestamp=rec.gt_timestamp,
            gt_time_diff_s=rec.gt_time_diff_s,
            gt_world_from_cam=rec.gt_world_from_cam,
        )
        for i, rec in enumerate(sliced)
    ]

    intrinsic = get_tum_fr1_intrinsics(camera_cfg)
    rgbd_diffs_ms = [r.rgbd_time_diff_s * 1000.0 for r in reindexed]
    gt_diffs_ms = [r.gt_time_diff_s * 1000.0 for r in reindexed if r.gt_time_diff_s is not None]

    report: Dict[str, Any] = {
        "dataset_dir": str(root),
        "raw_rgb_count": len(rgb_list),
        "raw_depth_count": len(depth_list),
        "raw_gt_pose_count": len(gt_list),
        "total_associated_pairs": len(matched_all),
        "unmatched_rgb_to_depth": unmatched_depth,
        "unmatched_rgb_to_gt": unmatched_gt,
        "missing_image_files": missing_files,
        "selected_start_index": start_index,
        "selected_stride": stride,
        "selected_frame_count": len(reindexed),
        "selected_with_gt_pose": sum(1 for r in reindexed if r.gt_world_from_cam is not None),
        "selected_missing_gt_pose": sum(1 for r in reindexed if r.gt_world_from_cam is None),
        "rgbd_time_diff_ms": {
            "mean": round(float(np.mean(rgbd_diffs_ms)), 4) if rgbd_diffs_ms else None,
            "max": round(float(np.max(rgbd_diffs_ms)), 4) if rgbd_diffs_ms else None,
        },
        "gt_time_diff_ms": {
            "mean": round(float(np.mean(gt_diffs_ms)), 4) if gt_diffs_ms else None,
            "max": round(float(np.max(gt_diffs_ms)), 4) if gt_diffs_ms else None,
        },
        "max_rgbd_time_diff_s": max_rgbd_time_diff_s,
        "max_gt_time_diff_s": max_gt_time_diff_s,
        "intrinsics": validate_intrinsics(intrinsic),
        "coordinate_convention": (
            "TUM groundtruth.txt provides G_i = T_{world <- i}. "
            "Phase 2 reference extrinsics use E_i = inv(G_i) = T_{i <- world}."
        ),
    }
    return reindexed, intrinsic, report


def tum_poses_to_open3d_extrinsics(records: Sequence[TUMFrameRecord]) -> Optional[List[np.ndarray]]:
    """Convert TUM ``T_{world <- i}`` poses to Open3D ``T_{i <- world}`` extrinsics.

    Returns ``None`` if any record lacks a GT pose so callers handle partial GT explicitly.
    """
    if not records or any(r.gt_world_from_cam is None for r in records):
        return None
    return [validate_rigid_transform(np.linalg.inv(r.gt_world_from_cam)) for r in records]

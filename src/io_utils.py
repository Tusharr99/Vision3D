"""Phase 0 I/O, camera intrinsics, RGB-D conversion, and geometry validation utilities."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import open3d as o3d
import yaml
from PIL import Image

PathLike = Union[str, os.PathLike]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class RGBDFramePaths:
    """Pair of aligned color and depth file paths for a single frame."""

    index: int
    color_path: Path
    depth_path: Path


def load_yaml_config(config_path: PathLike) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return data


def get_default_primesense_intrinsics() -> o3d.camera.PinholeCameraIntrinsic:
    """Return Open3D's built-in PrimeSenseDefault pinhole intrinsics."""
    return o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault
    )


def validate_intrinsics(
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Validate pinhole camera intrinsics and optionally compare against image (H, W).

    Raises ValueError on invalid parameters and returns a summary dictionary.
    """
    width = int(intrinsic.width)
    height = int(intrinsic.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid intrinsics dimensions: width={width}, height={height}")

    K = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError(f"Intrinsic matrix must be finite 3x3, got shape={K.shape}")

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}")
    if not (0.0 <= cx < width and 0.0 <= cy < height):
        raise ValueError(
            f"Principal point (cx={cx}, cy={cy}) lies outside image bounds ({width}x{height})"
        )
    if not (np.isclose(K[2, 0], 0.0) and np.isclose(K[2, 1], 0.0) and np.isclose(K[2, 2], 1.0)):
        raise ValueError(f"Bottom row of K must be [0, 0, 1], got {K[2]}")

    if expected_shape is not None:
        exp_h, exp_w = int(expected_shape[0]), int(expected_shape[1])
        if (exp_w, exp_h) != (width, height):
            raise ValueError(
                f"Image dimensions ({exp_w}x{exp_h}) do not match intrinsics ({width}x{height})"
            )

    return {
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "matrix": K.tolist(),
    }


def load_intrinsics_json(json_path: PathLike) -> o3d.camera.PinholeCameraIntrinsic:
    """Load PinholeCameraIntrinsic from JSON.

    Supports both Open3D's flat column-major 9-element ``intrinsic_matrix`` format
    (as in ``camera_primesense.json``) and standard nested 3x3 row-major matrices.
    """
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Intrinsics file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "width" not in data or "height" not in data:
        raise ValueError(f"Intrinsics JSON missing 'width'/'height': {path}")

    width = int(data["width"])
    height = int(data["height"])

    if "intrinsic_matrix" in data:
        raw = np.asarray(data["intrinsic_matrix"], dtype=np.float64)
        if raw.ndim == 1 and raw.size == 9:
            # Open3D stores flattened intrinsic matrices in column-major (Fortran) order.
            K = raw.reshape((3, 3), order="F")
        elif raw.shape == (3, 3):
            K = raw
        else:
            raise ValueError(f"Unsupported intrinsic_matrix shape: {raw.shape}")
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    elif all(k in data for k in ("fx", "fy", "cx", "cy")):
        fx = float(data["fx"])
        fy = float(data["fy"])
        cx = float(data["cx"])
        cy = float(data["cy"])
    else:
        raise ValueError(
            f"Intrinsics JSON must contain 'intrinsic_matrix' or 'fx','fy','cx','cy': {path}"
        )

    intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)
    validate_intrinsics(intrinsic)
    return intrinsic


def resolve_redwood_sample() -> Tuple[List[RGBDFramePaths], Path]:
    """Resolve the Open3D SampleRedwoodRGBDImages dataset paths and intrinsics JSON.

    Checks the already-extracted local Open3D cache first so offline runs avoid
    touching the download archive; falls back to ``o3d.data.SampleRedwoodRGBDImages()``.
    """
    cached_dir = Path.home() / "open3d_data" / "extract" / "SampleRedwoodRGBDImages"
    if (cached_dir / "color").is_dir() and (cached_dir / "depth").is_dir():
        frames = load_rgbd_pairs_from_dir(cached_dir)
        intrinsics_path = cached_dir / "camera_primesense.json"
        return frames, intrinsics_path

    redwood = o3d.data.SampleRedwoodRGBDImages()
    color_paths = [Path(p) for p in sorted(redwood.color_paths)]
    depth_paths = [Path(p) for p in sorted(redwood.depth_paths)]
    if len(color_paths) != len(depth_paths) or not color_paths:
        raise ValueError(
            f"Mismatched or empty Redwood frames: {len(color_paths)} color vs {len(depth_paths)} depth"
        )
    frames = [
        RGBDFramePaths(index=i, color_path=c, depth_path=d)
        for i, (c, d) in enumerate(zip(color_paths, depth_paths))
    ]
    intrinsics_path = Path(redwood.extract_dir) / "camera_primesense.json"
    return frames, intrinsics_path


def load_rgbd_pairs_from_dir(
    dataset_dir: PathLike,
    color_subdir: str = "color",
    depth_subdir: str = "depth",
) -> List[RGBDFramePaths]:
    """Load sorted RGB-D frame pairs from ``<dataset_dir>/color`` and ``<dataset_dir>/depth``."""
    root = Path(dataset_dir)
    color_dir = root / color_subdir
    depth_dir = root / depth_subdir
    if not color_dir.is_dir() or not depth_dir.is_dir():
        raise FileNotFoundError(
            f"Expected subdirectories '{color_subdir}' and '{depth_subdir}' under {root}"
        )

    color_files = sorted(
        p for p in color_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    depth_files = sorted(
        p for p in depth_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not color_files or len(color_files) != len(depth_files):
        raise ValueError(
            f"Found {len(color_files)} color and {len(depth_files)} depth images in {root}"
        )

    return [
        RGBDFramePaths(index=i, color_path=c, depth_path=d)
        for i, (c, d) in enumerate(zip(color_files, depth_files))
    ]


def load_rgbd_pil(
    color_path: PathLike,
    depth_path: PathLike,
    require_same_size: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crash-safe RGB-D loader using PIL (avoids Open3D image reader ABI issues).

    Returns
    -------
    color_np : np.ndarray
        Shape ``(H, W, 3)``, dtype ``uint8``, RGB channel order.
    depth_np : np.ndarray
        Shape ``(H, W)``, preserving floating-point dtype when present or converting
        integer depth maps to ``uint16``.
    """
    c_path = Path(color_path)
    d_path = Path(depth_path)
    if not c_path.is_file():
        raise FileNotFoundError(f"Color image not found: {c_path}")
    if not d_path.is_file():
        raise FileNotFoundError(f"Depth image not found: {d_path}")

    with Image.open(c_path) as c_img:
        color_np = np.asarray(c_img.convert("RGB"), dtype=np.uint8).copy()

    with Image.open(d_path) as d_img:
        depth_raw = np.asarray(d_img).copy()

    if depth_raw.ndim == 3:
        if depth_raw.shape[2] == 1:
            depth_raw = depth_raw[:, :, 0]
        else:
            raise ValueError(
                f"Depth image must be single-channel, got shape {depth_raw.shape} ({d_path})"
            )
    if depth_raw.ndim != 2:
        raise ValueError(f"Depth image must be 2D, got shape {depth_raw.shape} ({d_path})")

    if np.issubdtype(depth_raw.dtype, np.floating):
        depth_np = depth_raw.astype(np.float32, copy=False)
    else:
        depth_np = depth_raw.astype(np.uint16, copy=False)

    if require_same_size and color_np.shape[:2] != depth_np.shape[:2]:
        raise ValueError(
            f"Color shape {color_np.shape[:2]} and depth shape {depth_np.shape[:2]} do not match"
        )

    return color_np, depth_np


def build_rgbd_from_arrays(
    color_rgb: np.ndarray,
    depth: np.ndarray,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
    depth_is_meters: bool = False,
) -> o3d.geometry.RGBDImage:
    """Create an Open3D RGBDImage from NumPy arrays.

    If ``depth_is_meters`` is True, ``depth`` is treated as metric ``float32`` values
    (using ``depth_scale=1.0`` internally). Otherwise integer depths are divided by
    ``depth_scale``.
    """
    if color_rgb.ndim != 3 or color_rgb.shape[2] != 3:
        raise ValueError(f"color_rgb must have shape (H, W, 3), got {color_rgb.shape}")
    if depth.ndim != 2:
        raise ValueError(f"depth must have shape (H, W), got {depth.shape}")
    if color_rgb.shape[:2] != depth.shape[:2]:
        raise ValueError(
            f"Color shape {color_rgb.shape[:2]} and depth shape {depth.shape[:2]} do not match"
        )
    if depth_trunc <= 0.0:
        raise ValueError(f"depth_trunc must be positive, got {depth_trunc}")

    color_u8 = np.ascontiguousarray(color_rgb, dtype=np.uint8)

    if depth_is_meters or np.issubdtype(depth.dtype, np.floating):
        depth_clean = np.asarray(depth, dtype=np.float32).copy()
        depth_clean[~np.isfinite(depth_clean)] = 0.0
        depth_clean[depth_clean < 0.0] = 0.0
        o3d_depth = o3d.geometry.Image(np.ascontiguousarray(depth_clean, dtype=np.float32))
        effective_scale = 1.0
    else:
        if depth_scale <= 0.0:
            raise ValueError(f"depth_scale must be positive, got {depth_scale}")
        o3d_depth = o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.uint16))
        effective_scale = float(depth_scale)

    o3d_color = o3d.geometry.Image(color_u8)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color=o3d_color,
        depth=o3d_depth,
        depth_scale=effective_scale,
        depth_trunc=float(depth_trunc),
        convert_rgb_to_intensity=False,
    )


def build_rgbd_from_paths(
    color_path: PathLike,
    depth_path: PathLike,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
) -> o3d.geometry.RGBDImage:
    """Load RGB-D images via PIL and build an Open3D RGBDImage."""
    color_np, depth_np = load_rgbd_pil(color_path, depth_path)
    return build_rgbd_from_arrays(
        color_np,
        depth_np,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        depth_is_meters=np.issubdtype(depth_np.dtype, np.floating),
    )


def rgbd_to_point_cloud(
    rgbd: o3d.geometry.RGBDImage,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
) -> o3d.geometry.PointCloud:
    """Project an Open3D RGBDImage to a colored 3D PointCloud."""
    depth_arr = np.asarray(rgbd.depth)
    validate_intrinsics(intrinsic, expected_shape=depth_arr.shape[:2])
    return o3d.geometry.PointCloud.create_from_rgbd_image(
        image=rgbd,
        intrinsic=intrinsic,
    )


def numpy_back_project(
    color_rgb: np.ndarray,
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
    depth_is_meters: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy pinhole back-projection matching Open3D's convention.

    Returns ``(points, colors)`` with shapes ``(N, 3)`` in meters and ``[0, 1]`` RGB.
    """
    if color_rgb.shape[:2] != depth.shape[:2]:
        raise ValueError(
            f"Color shape {color_rgb.shape[:2]} and depth shape {depth.shape[:2]} do not match"
        )
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}")

    height, width = depth.shape
    u, v = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )

    if depth_is_meters or np.issubdtype(depth.dtype, np.floating):
        Z = np.asarray(depth, dtype=np.float64)
    else:
        Z = np.asarray(depth, dtype=np.float64) / float(depth_scale)

    mask = np.isfinite(Z) & (Z > 0.0) & (Z <= float(depth_trunc))
    X = (u - float(cx)) * Z / float(fx)
    Y = (v - float(cy)) * Z / float(fy)

    points = np.stack([X[mask], Y[mask], Z[mask]], axis=-1)
    colors = np.asarray(color_rgb[mask], dtype=np.float64) / 255.0
    return points, colors


def validate_point_cloud_geometry(
    pcd: o3d.geometry.PointCloud,
    depth_trunc: Optional[float] = None,
    require_colors: bool = True,
) -> Dict[str, Any]:
    """Validate geometric and numerical integrity of a reconstructed point cloud."""
    pts = np.asarray(pcd.points)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"Point cloud must be non-empty (N, 3), got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Point cloud contains NaN or Inf coordinates")
    if np.any(pts[:, 2] <= 0.0):
        raise ValueError(f"Point cloud contains non-positive Z values (min={pts[:, 2].min():.4f})")
    if depth_trunc is not None and np.any(pts[:, 2] > float(depth_trunc) + 1e-5):
        raise ValueError(
            f"Point cloud Z exceeds depth_trunc={depth_trunc} (max={pts[:, 2].max():.4f})"
        )

    summary: Dict[str, Any] = {
        "num_points": int(pts.shape[0]),
        "min_xyz": np.round(pts.min(axis=0), 6).tolist(),
        "max_xyz": np.round(pts.max(axis=0), 6).tolist(),
        "centroid_xyz": np.round(pts.mean(axis=0), 6).tolist(),
        "has_colors": bool(pcd.has_colors()),
    }

    if require_colors:
        cols = np.asarray(pcd.colors)
        if cols.shape != pts.shape:
            raise ValueError(f"Color shape {cols.shape} does not match points shape {pts.shape}")
        if not np.all(np.isfinite(cols)):
            raise ValueError("Point cloud colors contain NaN or Inf values")
        if cols.min() < -1e-6 or cols.max() > 1.0 + 1e-6:
            raise ValueError(
                f"Point cloud colors must lie in [0, 1], got [{cols.min():.4f}, {cols.max():.4f}]"
            )

    return summary


def compare_numpy_and_open3d(
    color_rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
    depth_is_meters: bool = False,
    coord_tol: float = 1e-4,
    color_tol: float = 1e-5,
) -> Dict[str, Any]:
    """Cross-validate Open3D back-projection against pure-NumPy implementation."""
    intr_info = validate_intrinsics(intrinsic, expected_shape=depth.shape[:2])
    rgbd = build_rgbd_from_arrays(
        color_rgb,
        depth,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        depth_is_meters=depth_is_meters,
    )
    pcd = rgbd_to_point_cloud(rgbd, intrinsic)
    geom = validate_point_cloud_geometry(pcd, depth_trunc=depth_trunc, require_colors=True)

    pts_np, cols_np = numpy_back_project(
        color_rgb,
        depth,
        fx=intr_info["fx"],
        fy=intr_info["fy"],
        cx=intr_info["cx"],
        cy=intr_info["cy"],
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        depth_is_meters=depth_is_meters,
    )
    pts_o3d = np.asarray(pcd.points)
    cols_o3d = np.asarray(pcd.colors)

    if pts_np.shape != pts_o3d.shape:
        raise ValueError(f"Point count mismatch: NumPy={pts_np.shape}, Open3D={pts_o3d.shape}")

    max_coord_err = float(np.max(np.abs(pts_np - pts_o3d)))
    max_color_err = float(np.max(np.abs(cols_np - cols_o3d)))
    passed = (max_coord_err < coord_tol) and (max_color_err < color_tol)

    return {
        "passed": passed,
        "num_points": geom["num_points"],
        "max_coord_err_m": max_coord_err,
        "max_color_err": max_color_err,
        "geometry": geom,
        "intrinsics": intr_info,
    }


def save_point_cloud(pcd: o3d.geometry.PointCloud, output_path: PathLike) -> Path:
    """Write a point cloud to disk (creating parent directories as needed)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(str(out), pcd)
    if not ok:
        raise IOError(f"Failed to write point cloud to {out}")
    return out


def load_point_cloud(input_path: PathLike) -> o3d.geometry.PointCloud:
    """Read a point cloud from disk."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Point cloud file not found: {path}")
    return o3d.io.read_point_cloud(str(path))

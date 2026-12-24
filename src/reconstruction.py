"""Phase 2 multi-frame RGB-D point-cloud generation, ICP registration, and scene merging.

Coordinate-Frame & Transformation Conventions
---------------------------------------------
- Each frame point cloud ``P_i`` is reconstructed in **camera frame i**.
- Pairwise registration estimates ``T_{target <- source}`` mapping points from
  the source camera frame ``i`` into the target camera frame ``i-1``:
  ``p_{target} = T_{target <- source} @ p_{source}``.
- Accumulated global transforms ``T_{0 <- k}`` map points from camera frame ``k``
  into the **reference frame of frame 0**:
  ``T_{0 <- k} = T_{0 <- 1} @ T_{1 <- 2} @ ... @ T_{k-1 <- k}``.
- Open3D's ``PinholeCameraTrajectory`` logs (Redwood ``odometry.log`` and
  ``trajectory.log``) store **world-to-camera extrinsics** ``E_i = T_{i <- world}``.
  Accordingly, the relative transform mapping frame ``i`` into frame ``i-1`` is:
  ``T_{i-1 <- i} = E_{i-1} @ inv(E_i)``.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import open3d as o3d

from src.depth_preprocess import DepthPreprocessConfig, preprocess_depth
from src.io_utils import (
    RGBDFramePaths,
    build_rgbd_from_arrays,
    load_rgbd_pil,
    rgbd_to_point_cloud,
    save_point_cloud,
    validate_intrinsics,
    validate_point_cloud_geometry,
)

PathLike = Union[str, os.PathLike]

VALID_ICP_METHODS = {"point_to_point", "point_to_plane"}
VALID_INIT_MODES = {"odometry", "identity", "prev_motion"}


@dataclass(frozen=True)
class ICPConfig:
    """Configuration for downsampling, normal estimation, ICP, and merging."""

    method: str = "point_to_plane"
    init_mode: str = "odometry"
    voxel_size: float = 0.02
    normal_radius: float = 0.06
    normal_max_nn: int = 30
    max_correspondence_distance: float = 0.05
    max_iteration: int = 50
    relative_fitness: float = 1e-6
    relative_rmse: float = 1e-6
    coarse_to_fine: bool = True
    coarse_voxel_size: float = 0.05
    coarse_correspondence_distance: float = 0.12
    coarse_max_iteration: int = 40
    min_fitness: float = 0.50
    max_rmse: float = 0.04
    merge_voxel_size: float = 0.01
    depth_trunc: float = 3.0
    depth_scale: float = 1000.0
    save_frame_clouds: bool = True
    keep_full_clouds_in_memory: bool = False

    def validate(self) -> None:
        if self.method not in VALID_ICP_METHODS:
            raise ValueError(f"Unsupported ICP method '{self.method}'. Choose from {VALID_ICP_METHODS}")
        if self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"Unsupported init_mode '{self.init_mode}'. Choose from {VALID_INIT_MODES}")
        if self.voxel_size <= 0.0:
            raise ValueError(f"voxel_size must be > 0, got {self.voxel_size}")
        if self.normal_radius <= 0.0 or self.normal_max_nn < 3:
            raise ValueError("normal_radius must be > 0 and normal_max_nn >= 3")
        if self.max_correspondence_distance <= 0.0 or self.max_iteration <= 0:
            raise ValueError("max_correspondence_distance and max_iteration must be > 0")
        if self.coarse_to_fine:
            if self.coarse_voxel_size <= 0.0 or self.coarse_correspondence_distance <= 0.0:
                raise ValueError("coarse_voxel_size and coarse_correspondence_distance must be > 0")
            if self.coarse_max_iteration <= 0:
                raise ValueError("coarse_max_iteration must be > 0")
        if not (0.0 <= self.min_fitness <= 1.0):
            raise ValueError(f"min_fitness must be in [0, 1], got {self.min_fitness}")
        if self.max_rmse <= 0.0:
            raise ValueError(f"max_rmse must be > 0, got {self.max_rmse}")
        if self.merge_voxel_size < 0.0:
            raise ValueError(f"merge_voxel_size must be >= 0, got {self.merge_voxel_size}")

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        depth_scale: Optional[float] = None,
        depth_trunc: Optional[float] = None,
    ) -> "ICPConfig":
        allowed = set(cls.__dataclass_fields__.keys())
        kwargs = {k: v for k, v in mapping.items() if k in allowed}
        if depth_scale is not None:
            kwargs["depth_scale"] = float(depth_scale)
        if depth_trunc is not None:
            kwargs["depth_trunc"] = float(depth_trunc)
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg


@dataclass
class FrameCloud:
    """Generated point cloud and metadata for one RGB-D frame."""

    index: int
    color_path: str
    depth_path: str
    raw_point_count: int
    downsampled_point_count: int
    prep_elapsed_ms: float
    pcd_elapsed_ms: float
    downsample_normal_elapsed_ms: float
    downsampled_pcd: o3d.geometry.PointCloud
    saved_ply_path: Optional[str] = None
    full_pcd: Optional[o3d.geometry.PointCloud] = None


@dataclass
class PairwiseRegistrationResult:
    """Metrics and transforms for a single pairwise ICP alignment (source -> target)."""

    source_index: int
    target_index: int
    method: str
    init_source: str
    coarse_to_fine: bool
    accepted: bool
    rejection_reason: Optional[str]
    fitness: float
    inlier_rmse: float
    num_correspondences: int
    init_fitness: float
    init_inlier_rmse: float
    source_points_before_ds: int
    source_points_after_ds: int
    target_points_after_ds: int
    elapsed_ms: float
    transformation: np.ndarray
    init_transformation: np.ndarray
    stages: List[Dict[str, Any]] = field(default_factory=list)
    odometry_rot_err_deg: Optional[float] = None
    odometry_trans_err_m: Optional[float] = None
    trajectory_rot_err_deg: Optional[float] = None
    trajectory_trans_err_m: Optional[float] = None

    def to_flat_dict(self) -> Dict[str, Any]:
        """Serialize metrics (excluding nested arrays) for JSON/CSV reporting."""
        return {
            "source_index": self.source_index,
            "target_index": self.target_index,
            "method": self.method,
            "init_source": self.init_source,
            "coarse_to_fine": self.coarse_to_fine,
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason or "",
            "fitness": round(self.fitness, 6),
            "inlier_rmse_m": round(self.inlier_rmse, 6),
            "num_correspondences": self.num_correspondences,
            "init_fitness": round(self.init_fitness, 6),
            "init_inlier_rmse_m": round(self.init_inlier_rmse, 6),
            "source_points_before_ds": self.source_points_before_ds,
            "source_points_after_ds": self.source_points_after_ds,
            "target_points_after_ds": self.target_points_after_ds,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "odometry_rot_err_deg": (
                round(self.odometry_rot_err_deg, 5)
                if self.odometry_rot_err_deg is not None
                else None
            ),
            "odometry_trans_err_m": (
                round(self.odometry_trans_err_m, 6)
                if self.odometry_trans_err_m is not None
                else None
            ),
            "trajectory_rot_err_deg": (
                round(self.trajectory_rot_err_deg, 5)
                if self.trajectory_rot_err_deg is not None
                else None
            ),
            "trajectory_trans_err_m": (
                round(self.trajectory_trans_err_m, 6)
                if self.trajectory_trans_err_m is not None
                else None
            ),
        }


@dataclass
class ReconstructionResult:
    """Complete output of multi-frame ICP reconstruction."""

    frames: List[FrameCloud]
    skipped_frames: List[Dict[str, Any]]
    pairwise_results: List[PairwiseRegistrationResult]
    global_transforms: Dict[int, np.ndarray]
    accepted_frame_indices: List[int]
    rejected_frame_indices: List[int]
    merged_unregistered_pcd: o3d.geometry.PointCloud
    merged_aligned_pcd: o3d.geometry.PointCloud
    unregistered_frame_ids: np.ndarray
    aligned_frame_ids: np.ndarray
    summary: Dict[str, Any]


def validate_rigid_transform(matrix: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Validate that ``matrix`` is a finite 4x4 SE(3) rigid transformation matrix."""
    T = np.asarray(matrix, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transformation matrix, got shape {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError("Transformation matrix contains NaN or Inf")
    if not np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol):
        raise ValueError(f"Invalid homogeneous bottom row: {T[3, :]}")

    R = T[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    if ortho_err > tol:
        raise ValueError(f"Rotation block is not orthogonal (max err={ortho_err:.2e})")
    det = float(np.linalg.det(R))
    if not np.isclose(det, 1.0, atol=tol):
        raise ValueError(f"Rotation determinant must be +1, got {det:.6f}")
    return T.copy()


def compose_transforms(T_a_from_b: np.ndarray, T_b_from_c: np.ndarray) -> np.ndarray:
    """Compose two SE(3) transforms: ``T_{a <- c} = T_{a <- b} @ T_{b <- c}``."""
    A = validate_rigid_transform(T_a_from_b)
    B = validate_rigid_transform(T_b_from_c)
    return validate_rigid_transform(A @ B)


def relative_transform_from_extrinsics(
    E_target: np.ndarray,
    E_source: np.ndarray,
) -> np.ndarray:
    """Compute relative transform ``T_{target <- source}`` from world-to-camera extrinsics.

    Open3D's ``PinholeCameraTrajectory`` stores extrinsics ``E_i = T_{i <- world}``.
    Therefore a point in source frame ``p_s = E_s @ p_w`` maps to target frame via:
    ``p_t = E_t @ inv(E_s) @ p_s``.
    """
    Et = validate_rigid_transform(E_target)
    Es = validate_rigid_transform(E_source)
    return compose_transforms(Et, np.linalg.inv(Es))


def accumulate_global_transforms(
    pairwise_transforms: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """Accumulate consecutive transforms ``[T_{0<-1}, T_{1<-2}, ...]`` into frame 0.

    Returns ``[T_{0<-0}, T_{0<-1}, ..., T_{0<-N-1}]`` of length ``len(pairwise_transforms) + 1``.
    """
    globals_list: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    for T_prev_from_curr in pairwise_transforms:
        globals_list.append(compose_transforms(globals_list[-1], T_prev_from_curr))
    return globals_list


def compute_pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> Tuple[float, float]:
    """Return ``(rotation_error_deg, translation_error_m)`` between two SE(3) transforms."""
    A = validate_rigid_transform(T_est)
    B = validate_rigid_transform(T_ref)
    dR = A[:3, :3].T @ B[:3, :3]
    cos_angle = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    rot_err_deg = float(np.degrees(np.arccos(cos_angle)))
    trans_err_m = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    return rot_err_deg, trans_err_m


def load_redwood_pose_log(log_path: PathLike) -> List[np.ndarray]:
    """Load Open3D ``PinholeCameraTrajectory`` pose log (``odometry.log`` / ``trajectory.log``).

    Returns a list of 4x4 world-to-camera extrinsic matrices ``E_i = T_{i <- world}``.
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pose log not found: {path}")

    traj = o3d.io.read_pinhole_camera_trajectory(str(path))
    matrices = [validate_rigid_transform(p.extrinsic) for p in traj.parameters]
    if not matrices:
        raise ValueError(f"No camera poses found in {path}")
    return matrices


def _estimate_and_orient_normals(
    pcd: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int,
) -> None:
    """Estimate normals and orient them consistently toward the camera origin [0, 0, 0]."""
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=float(radius), max_nn=int(max_nn))
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))


def build_frame_point_cloud(
    frame_index: int,
    color_path: PathLike,
    depth_path: PathLike,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    prep_cfg: DepthPreprocessConfig,
    icp_cfg: ICPConfig,
) -> FrameCloud:
    """Load, preprocess, project, voxel-downsample, and estimate normals for one RGB-D frame."""
    color_rgb, depth_raw = load_rgbd_pil(color_path, depth_path)
    validate_intrinsics(intrinsic, expected_shape=depth_raw.shape[:2])

    proc_m, _valid_mask, prep_report = preprocess_depth(depth_raw, config=prep_cfg)

    t_pcd = time.perf_counter()
    rgbd = build_rgbd_from_arrays(
        color_rgb,
        proc_m,
        depth_scale=1.0,
        depth_trunc=prep_cfg.max_depth,
        depth_is_meters=True,
    )
    full_pcd = rgbd_to_point_cloud(rgbd, intrinsic)
    pcd_ms = (time.perf_counter() - t_pcd) * 1000.0
    validate_point_cloud_geometry(full_pcd, depth_trunc=prep_cfg.max_depth, require_colors=True)
    raw_count = len(full_pcd.points)

    t_ds = time.perf_counter()
    down_pcd = full_pcd.voxel_down_sample(voxel_size=float(icp_cfg.voxel_size))
    if len(down_pcd.points) < 10:
        raise ValueError(
            f"Frame {frame_index} has too few points after downsampling: {len(down_pcd.points)}"
        )
    _estimate_and_orient_normals(
        down_pcd,
        radius=icp_cfg.normal_radius,
        max_nn=icp_cfg.normal_max_nn,
    )
    ds_ms = (time.perf_counter() - t_ds) * 1000.0

    return FrameCloud(
        index=frame_index,
        color_path=str(color_path),
        depth_path=str(depth_path),
        raw_point_count=raw_count,
        downsampled_point_count=len(down_pcd.points),
        prep_elapsed_ms=float(prep_report["elapsed_ms"]),
        pcd_elapsed_ms=float(pcd_ms),
        downsample_normal_elapsed_ms=float(ds_ms),
        downsampled_pcd=down_pcd,
        full_pcd=full_pcd if icp_cfg.keep_full_clouds_in_memory else None,
    )


def _select_estimation_method(
    method: str,
) -> o3d.pipelines.registration.TransformationEstimation:
    if method == "point_to_point":
        return o3d.pipelines.registration.TransformationEstimationPointToPoint()
    if method == "point_to_plane":
        return o3d.pipelines.registration.TransformationEstimationPointToPlane()
    raise ValueError(f"Unsupported ICP method: {method}")


def register_pair_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    config: ICPConfig,
    init_transform: Optional[np.ndarray] = None,
    source_index: int = 1,
    target_index: int = 0,
    init_source_label: str = "identity",
    source_points_before_ds: Optional[int] = None,
) -> PairwiseRegistrationResult:
    """Register ``source`` onto ``target`` using point-to-point or point-to-plane ICP.

    Returns a ``PairwiseRegistrationResult`` whose ``transformation`` maps points from
    ``source`` frame into ``target`` frame (``T_{target <- source}``). Quality thresholds
    determine ``accepted``; poor alignments are flagged explicitly instead of silently
    treated as successful.
    """
    config.validate()

    if len(source.points) == 0 or len(target.points) == 0:
        raise ValueError(
            f"Cannot register empty point clouds (source={len(source.points)}, target={len(target.points)})"
        )

    init_T = (
        np.eye(4, dtype=np.float64)
        if init_transform is None
        else validate_rigid_transform(init_transform)
    )

    if config.method == "point_to_plane" and not target.has_normals():
        raise ValueError("Target point cloud must have normals for point_to_plane ICP")

    t0 = time.perf_counter()

    init_eval = o3d.pipelines.registration.evaluate_registration(
        source,
        target,
        float(config.max_correspondence_distance),
        init_T,
    )

    current_T = init_T.copy()
    stages: List[Dict[str, Any]] = []
    estimation = _select_estimation_method(config.method)

    # Optional coarse stage on coarser voxel grid
    if config.coarse_to_fine:
        src_c = source.voxel_down_sample(voxel_size=float(config.coarse_voxel_size))
        tgt_c = target.voxel_down_sample(voxel_size=float(config.coarse_voxel_size))
        if len(src_c.points) >= 10 and len(tgt_c.points) >= 10:
            if config.method == "point_to_plane":
                coarse_radius = max(config.normal_radius, config.coarse_voxel_size * 2.5)
                _estimate_and_orient_normals(src_c, coarse_radius, config.normal_max_nn)
                _estimate_and_orient_normals(tgt_c, coarse_radius, config.normal_max_nn)
            t_s = time.perf_counter()
            reg_c = o3d.pipelines.registration.registration_icp(
                src_c,
                tgt_c,
                max_correspondence_distance=float(config.coarse_correspondence_distance),
                init=current_T,
                estimation_method=estimation,
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=float(config.relative_fitness),
                    relative_rmse=float(config.relative_rmse),
                    max_iteration=int(config.coarse_max_iteration),
                ),
            )
            current_T = np.asarray(reg_c.transformation, dtype=np.float64)
            stages.append(
                {
                    "stage": "coarse",
                    "voxel_size": float(config.coarse_voxel_size),
                    "max_correspondence_distance": float(config.coarse_correspondence_distance),
                    "source_points": len(src_c.points),
                    "target_points": len(tgt_c.points),
                    "fitness": float(reg_c.fitness),
                    "inlier_rmse": float(reg_c.inlier_rmse),
                    "correspondences": int(len(reg_c.correspondence_set)),
                    "elapsed_ms": float((time.perf_counter() - t_s) * 1000.0),
                }
            )

    # Fine stage on input (already voxel-downsampled) clouds
    t_f = time.perf_counter()
    reg_f = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_distance=float(config.max_correspondence_distance),
        init=current_T,
        estimation_method=estimation,
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=float(config.relative_fitness),
            relative_rmse=float(config.relative_rmse),
            max_iteration=int(config.max_iteration),
        ),
    )
    final_T = np.asarray(reg_f.transformation, dtype=np.float64)
    stages.append(
        {
            "stage": "fine",
            "voxel_size": float(config.voxel_size),
            "max_correspondence_distance": float(config.max_correspondence_distance),
            "source_points": len(source.points),
            "target_points": len(target.points),
            "fitness": float(reg_f.fitness),
            "inlier_rmse": float(reg_f.inlier_rmse),
            "correspondences": int(len(reg_f.correspondence_set)),
            "elapsed_ms": float((time.perf_counter() - t_f) * 1000.0),
        }
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fitness = float(reg_f.fitness)
    rmse = float(reg_f.inlier_rmse)
    num_corr = int(len(reg_f.correspondence_set))

    # Explicit alignment acceptance checks
    accepted = True
    rejection_reason: Optional[str] = None
    try:
        validate_rigid_transform(final_T)
    except ValueError as exc:
        accepted = False
        rejection_reason = f"invalid_transform: {exc}"

    if accepted and (not np.isfinite(fitness) or not np.isfinite(rmse)):
        accepted = False
        rejection_reason = "non_finite_metrics"
    elif accepted and num_corr == 0:
        accepted = False
        rejection_reason = "zero_correspondences"
    elif accepted and fitness < config.min_fitness:
        accepted = False
        rejection_reason = f"low_fitness ({fitness:.4f} < {config.min_fitness:.4f})"
    elif accepted and rmse > config.max_rmse:
        accepted = False
        rejection_reason = f"high_rmse ({rmse:.4f} > {config.max_rmse:.4f})"

    return PairwiseRegistrationResult(
        source_index=source_index,
        target_index=target_index,
        method=config.method,
        init_source=init_source_label,
        coarse_to_fine=config.coarse_to_fine,
        accepted=accepted,
        rejection_reason=rejection_reason,
        fitness=fitness,
        inlier_rmse=rmse,
        num_correspondences=num_corr,
        init_fitness=float(init_eval.fitness),
        init_inlier_rmse=float(init_eval.inlier_rmse),
        source_points_before_ds=(
            int(source_points_before_ds)
            if source_points_before_ds is not None
            else len(source.points)
        ),
        source_points_after_ds=len(source.points),
        target_points_after_ds=len(target.points),
        elapsed_ms=float(elapsed_ms),
        transformation=final_T,
        init_transformation=init_T,
        stages=stages,
    )


def _merge_clouds_with_frame_ids(
    clouds: Sequence[Tuple[int, o3d.geometry.PointCloud, np.ndarray]],
    merge_voxel_size: float = 0.0,
) -> Tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Transform and merge ``(frame_index, pcd, T_0_from_i)`` tuples, tracking frame IDs."""
    merged = o3d.geometry.PointCloud()
    all_pts: List[np.ndarray] = []
    all_cols: List[np.ndarray] = []
    all_ids: List[np.ndarray] = []

    for frame_idx, pcd, T in clouds:
        transformed = copy.deepcopy(pcd)
        transformed.transform(T)
        pts = np.asarray(transformed.points)
        cols = np.asarray(transformed.colors)
        all_pts.append(pts)
        all_cols.append(cols)
        all_ids.append(np.full(len(pts), frame_idx, dtype=np.int32))

    if not all_pts:
        return merged, np.empty((0,), dtype=np.int32)

    pts_cat = np.vstack(all_pts)
    cols_cat = np.vstack(all_cols)
    ids_cat = np.concatenate(all_ids)

    merged.points = o3d.utility.Vector3dVector(pts_cat)
    merged.colors = o3d.utility.Vector3dVector(cols_cat)

    if merge_voxel_size > 0.0:
        # Preserve per-point frame IDs using voxel_down_sample_and_trace
        min_bound = merged.get_min_bound() - merge_voxel_size
        max_bound = merged.get_max_bound() + merge_voxel_size
        ds_cloud, _, idx_lists = merged.voxel_down_sample_and_trace(
            voxel_size=float(merge_voxel_size),
            min_bound=min_bound,
            max_bound=max_bound,
        )
        ds_ids = np.array([ids_cat[int(indices[0])] for indices in idx_lists], dtype=np.int32)
        return ds_cloud, ds_ids

    return merged, ids_cat


def reconstruct_sequence(
    frames: Sequence[RGBDFramePaths],
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    prep_cfg: DepthPreprocessConfig,
    icp_cfg: ICPConfig,
    odometry_extrinsics: Optional[Sequence[np.ndarray]] = None,
    trajectory_extrinsics: Optional[Sequence[np.ndarray]] = None,
    frame_ply_dir: Optional[PathLike] = None,
) -> ReconstructionResult:
    """Build per-frame clouds, register consecutively with ICP, and merge aligned clouds.

    Handles missing/corrupted frames gracefully (logs them in ``skipped_frames``) and
    refuses to merge frames whose registration failed acceptance thresholds.
    """
    icp_cfg.validate()
    validate_intrinsics(intrinsic)

    if frame_ply_dir is not None and icp_cfg.save_frame_clouds:
        Path(frame_ply_dir).mkdir(parents=True, exist_ok=True)

    valid_frames: List[FrameCloud] = []
    skipped_frames: List[Dict[str, Any]] = []

    for frame in frames:
        try:
            fc = build_frame_point_cloud(
                frame_index=frame.index,
                color_path=frame.color_path,
                depth_path=frame.depth_path,
                intrinsic=intrinsic,
                prep_cfg=prep_cfg,
                icp_cfg=icp_cfg,
            )
            if frame_ply_dir is not None and icp_cfg.save_frame_clouds:
                out_ply = Path(frame_ply_dir) / f"frame_{frame.index:05d}.ply"
                saved = save_point_cloud(fc.downsampled_pcd, out_ply)
                fc.saved_ply_path = str(saved)
            valid_frames.append(fc)
        except Exception as exc:
            skipped_frames.append(
                {
                    "frame_index": frame.index,
                    "color_path": str(frame.color_path),
                    "depth_path": str(frame.depth_path),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    if len(valid_frames) < 2:
        raise RuntimeError(
            f"Need at least 2 valid frames for multi-frame ICP reconstruction; "
            f"got {len(valid_frames)} (skipped {len(skipped_frames)})"
        )

    # Frame 0 anchors the reconstructed scene coordinate frame
    anchor = valid_frames[0]
    global_transforms: Dict[int, np.ndarray] = {anchor.index: np.eye(4, dtype=np.float64)}
    accepted_indices: List[int] = [anchor.index]
    rejected_indices: List[int] = []
    pairwise_results: List[PairwiseRegistrationResult] = []
    last_accepted_frame = anchor
    last_rel_T = np.eye(4, dtype=np.float64)

    for curr in valid_frames[1:]:
        tgt = last_accepted_frame

        # Determine initial alignment transform T_{tgt <- curr}
        init_T = np.eye(4, dtype=np.float64)
        init_label = "identity"

        if icp_cfg.init_mode == "odometry":
            if (
                odometry_extrinsics is not None
                and curr.index < len(odometry_extrinsics)
                and tgt.index < len(odometry_extrinsics)
            ):
                init_T = relative_transform_from_extrinsics(
                    odometry_extrinsics[tgt.index],
                    odometry_extrinsics[curr.index],
                )
                init_label = "odometry"
            else:
                init_label = "identity_fallback_no_odom"
        elif icp_cfg.init_mode == "prev_motion":
            init_T = last_rel_T.copy()
            init_label = "prev_motion" if curr.index > valid_frames[1].index else "identity"

        reg = register_pair_icp(
            source=curr.downsampled_pcd,
            target=tgt.downsampled_pcd,
            config=icp_cfg,
            init_transform=init_T,
            source_index=curr.index,
            target_index=tgt.index,
            init_source_label=init_label,
            source_points_before_ds=curr.raw_point_count,
        )

        # Reference comparison against available Redwood pose logs
        if (
            odometry_extrinsics is not None
            and curr.index < len(odometry_extrinsics)
            and tgt.index < len(odometry_extrinsics)
        ):
            T_odom = relative_transform_from_extrinsics(
                odometry_extrinsics[tgt.index],
                odometry_extrinsics[curr.index],
            )
            rot_e, trans_e = compute_pose_error(reg.transformation, T_odom)
            reg.odometry_rot_err_deg = rot_e
            reg.odometry_trans_err_m = trans_e

        if (
            trajectory_extrinsics is not None
            and curr.index < len(trajectory_extrinsics)
            and tgt.index < len(trajectory_extrinsics)
        ):
            T_traj = relative_transform_from_extrinsics(
                trajectory_extrinsics[tgt.index],
                trajectory_extrinsics[curr.index],
            )
            rot_e, trans_e = compute_pose_error(reg.transformation, T_traj)
            reg.trajectory_rot_err_deg = rot_e
            reg.trajectory_trans_err_m = trans_e

        pairwise_results.append(reg)

        if reg.accepted:
            global_T = compose_transforms(global_transforms[tgt.index], reg.transformation)
            global_transforms[curr.index] = global_T
            accepted_indices.append(curr.index)
            last_accepted_frame = curr
            last_rel_T = reg.transformation.copy()
        else:
            rejected_indices.append(curr.index)

    # Build unregistered baseline overlay (all valid frames at identity) for visual comparison
    unreg_input = [(fc.index, fc.downsampled_pcd, np.eye(4, dtype=np.float64)) for fc in valid_frames]
    merged_unreg, unreg_ids = _merge_clouds_with_frame_ids(
        unreg_input, merge_voxel_size=icp_cfg.merge_voxel_size
    )

    # Merge ONLY accepted, ICP-aligned clouds
    aligned_input = [
        (fc.index, fc.downsampled_pcd, global_transforms[fc.index])
        for fc in valid_frames
        if fc.index in global_transforms
    ]
    merged_aligned, aligned_ids = _merge_clouds_with_frame_ids(
        aligned_input, merge_voxel_size=icp_cfg.merge_voxel_size
    )

    # Cumulative drift vs reference pose log (from anchor frame 0 to last accepted frame)
    last_idx = accepted_indices[-1]
    cum_odom_err = None
    cum_traj_err = None
    if last_idx != anchor.index:
        if (
            odometry_extrinsics is not None
            and last_idx < len(odometry_extrinsics)
            and anchor.index < len(odometry_extrinsics)
        ):
            T_ref = relative_transform_from_extrinsics(
                odometry_extrinsics[anchor.index], odometry_extrinsics[last_idx]
            )
            r_e, t_e = compute_pose_error(global_transforms[last_idx], T_ref)
            cum_odom_err = {"rot_err_deg": round(r_e, 5), "trans_err_m": round(t_e, 6)}
        if (
            trajectory_extrinsics is not None
            and last_idx < len(trajectory_extrinsics)
            and anchor.index < len(trajectory_extrinsics)
        ):
            T_ref = relative_transform_from_extrinsics(
                trajectory_extrinsics[anchor.index], trajectory_extrinsics[last_idx]
            )
            r_e, t_e = compute_pose_error(global_transforms[last_idx], T_ref)
            cum_traj_err = {"rot_err_deg": round(r_e, 5), "trans_err_m": round(t_e, 6)}

    accepted_regs = [r for r in pairwise_results if r.accepted]
    mean_fitness = float(np.mean([r.fitness for r in accepted_regs])) if accepted_regs else 0.0
    mean_rmse = float(np.mean([r.inlier_rmse for r in accepted_regs])) if accepted_regs else 0.0
    total_reg_ms = float(sum(r.elapsed_ms for r in pairwise_results))

    summary: Dict[str, Any] = {
        "conventions": {
            "point_frame": "camera frame i",
            "pairwise_transform": "T_{target <- source} (p_target = T @ p_source)",
            "global_transform": "T_{0 <- i} = T_{0<-1} @ T_{1<-2} @ ... @ T_{i-1<-i}",
            "open3d_pose_log": "world-to-camera extrinsics E_i = T_{i<-world}; rel T_{t<-s} = E_t @ inv(E_s)",
        },
        "icp_config": asdict(icp_cfg),
        "total_input_frames": len(frames),
        "valid_loaded_frames": len(valid_frames),
        "skipped_frames": skipped_frames,
        "accepted_frame_indices": accepted_indices,
        "rejected_frame_indices": rejected_indices,
        "mean_accepted_fitness": round(mean_fitness, 6),
        "mean_accepted_inlier_rmse_m": round(mean_rmse, 6),
        "total_registration_ms": round(total_reg_ms, 3),
        "merged_unregistered_points": len(merged_unreg.points),
        "merged_aligned_points": len(merged_aligned.points),
        "cumulative_error_frame0_to_last": {
            "last_accepted_frame": last_idx,
            "vs_odometry_log": cum_odom_err,
            "vs_trajectory_log": cum_traj_err,
        },
        "frame_point_counts": [
            {
                "frame_index": fc.index,
                "raw_points": fc.raw_point_count,
                "downsampled_points": fc.downsampled_point_count,
                "prep_ms": round(fc.prep_elapsed_ms, 3),
                "pcd_ms": round(fc.pcd_elapsed_ms, 3),
                "downsample_normal_ms": round(fc.downsample_normal_elapsed_ms, 3),
                "saved_ply": fc.saved_ply_path,
            }
            for fc in valid_frames
        ],
        "global_transforms": {
            str(idx): T.tolist() for idx, T in sorted(global_transforms.items())
        },
        "pairwise_registrations": [r.to_flat_dict() for r in pairwise_results],
    }

    return ReconstructionResult(
        frames=valid_frames,
        skipped_frames=skipped_frames,
        pairwise_results=pairwise_results,
        global_transforms=global_transforms,
        accepted_frame_indices=accepted_indices,
        rejected_frame_indices=rejected_indices,
        merged_unregistered_pcd=merged_unreg,
        merged_aligned_pcd=merged_aligned,
        unregistered_frame_ids=unreg_ids,
        aligned_frame_ids=aligned_ids,
        summary=summary,
    )


def export_reconstruction_metrics(
    result: ReconstructionResult,
    output_dir: PathLike,
    prefix: str = "registration_metrics",
) -> Tuple[Path, Path]:
    """Write registration metrics and reconstruction summary to JSON and CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{prefix}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)

    csv_path = out / f"{prefix}.csv"
    rows = [r.to_flat_dict() for r in result.pairwise_results]
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    return json_path, csv_path

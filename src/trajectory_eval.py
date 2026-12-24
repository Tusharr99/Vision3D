"""Phase 4 camera trajectory evaluation: Frame-0 anchored & SE(3)-aligned ATE and RPE.

Notes
-----
- Evaluates **camera pose trajectory accuracy** against motion-capture ground truth.
  Does **not** measure dense point-cloud surface accuracy (which requires a reference mesh).
- Uses strictly rigid **SE(3)** alignment (Kabsch/Umeyama, **no Sim(3) scaling**) because
  RGB-D depth provides metric scale directly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.reconstruction import compute_pose_error, validate_rigid_transform

PathLike = Union[str, os.PathLike]


def align_se3_kabsch(source_pts: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
    """Compute optimal rigid SE(3) transform ``T`` mapping ``source_pts -> target_pts``.

    Solves ``min_{R in SO(3), t in R^3} sum ||R p_i + t - q_i||^2`` with **no scaling**.
    """
    src = np.asarray(source_pts, dtype=np.float64)
    tgt = np.asarray(target_pts, dtype=np.float64)
    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) point arrays, got {src.shape} and {tgt.shape}")
    if len(src) < 3:
        raise ValueError(f"Need at least 3 corresponding poses for SE(3) alignment, got {len(src)}")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(tgt))):
        raise ValueError("Trajectory positions contain NaN or Inf")

    mu_src = src.mean(axis=0)
    mu_tgt = tgt.mean(axis=0)
    src_c = src - mu_src
    tgt_c = tgt - mu_tgt

    H = src_c.T @ tgt_c
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_tgt - R @ mu_src

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return validate_rigid_transform(T)


def _stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "rmse": None, "mean": None, "median": None, "max": None, "std": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "rmse": round(float(np.sqrt(np.mean(arr**2))), 6),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "std": round(float(np.std(arr)), 6),
    }


def evaluate_trajectory(
    est_global_transforms: Mapping[int, np.ndarray],
    gt_world_from_cam: Mapping[int, np.ndarray],
    timestamps: Optional[Mapping[int, float]] = None,
    rpe_deltas: Sequence[int] = (1, 10),
) -> Dict[str, Any]:
    """Compute Frame-0 anchored ATE, SE(3)-aligned ATE, and RPE against ground truth.

    ``est_global_transforms[i]`` is ``T_{0 <- i}`` (camera frame ``i`` to frame ``0``).
    ``gt_world_from_cam[i]`` is ``G_i = T_{world <- i}``, converted to anchor frame via
    ``G_{anchor <- i} = inv(G_anchor) @ G_i``.
    """
    common_indices = sorted(set(est_global_transforms.keys()) & set(gt_world_from_cam.keys()))
    if len(common_indices) < 2:
        raise ValueError(
            f"Need at least 2 common poses with both estimate and GT, got {len(common_indices)}"
        )

    anchor = common_indices[0]
    G_anchor_inv = np.linalg.inv(validate_rigid_transform(gt_world_from_cam[anchor]))
    T_est_anchor_inv = np.linalg.inv(validate_rigid_transform(est_global_transforms[anchor]))

    est_poses: Dict[int, np.ndarray] = {}
    gt_poses: Dict[int, np.ndarray] = {}
    for idx in common_indices:
        est_poses[idx] = T_est_anchor_inv @ validate_rigid_transform(est_global_transforms[idx])
        gt_poses[idx] = G_anchor_inv @ validate_rigid_transform(gt_world_from_cam[idx])

    est_xyz = np.array([est_poses[i][:3, 3] for i in common_indices], dtype=np.float64)
    gt_xyz = np.array([gt_poses[i][:3, 3] for i in common_indices], dtype=np.float64)

    # 1. Frame-0 anchored ATE (no post-hoc alignment)
    anchored_errs = np.linalg.norm(est_xyz - gt_xyz, axis=1)

    # 2. Rigid SE(3)-aligned ATE (Kabsch/Umeyama, NO Sim(3) scaling)
    se3_align_T: Optional[np.ndarray] = None
    aligned_xyz: Optional[np.ndarray] = None
    aligned_errs: Optional[np.ndarray] = None
    if len(common_indices) >= 3:
        se3_align_T = align_se3_kabsch(est_xyz, gt_xyz)
        aligned_xyz = (se3_align_T[:3, :3] @ est_xyz.T).T + se3_align_T[:3, 3]
        aligned_errs = np.linalg.norm(aligned_xyz - gt_xyz, axis=1)

    # 3. Relative Pose Error (RPE) over index deltas
    rpe_results: Dict[str, Any] = {}
    for delta in rpe_deltas:
        d = int(delta)
        if d <= 0:
            continue
        trans_errs: List[float] = []
        rot_errs: List[float] = []
        for i in common_indices:
            j = i + d
            if j in est_poses and j in gt_poses:
                T_est_rel = np.linalg.inv(est_poses[i]) @ est_poses[j]
                T_gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[j]
                r_deg, t_m = compute_pose_error(T_est_rel, T_gt_rel)
                rot_errs.append(r_deg)
                trans_errs.append(t_m)
        rpe_results[f"delta_{d}"] = {
            "delta_frames": d,
            "trans_err_m": _stats(trans_errs),
            "rot_err_deg": _stats(rot_errs),
        }

    # Path length summary
    gt_path_len = float(np.sum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1)))
    est_path_len = float(np.sum(np.linalg.norm(np.diff(est_xyz, axis=0), axis=1)))

    rel_times = None
    if timestamps is not None and all(i in timestamps for i in common_indices):
        t0 = timestamps[anchor]
        rel_times = [round(float(timestamps[i] - t0), 4) for i in common_indices]

    return {
        "evaluation_scope": "camera_trajectory_only (not dense point-cloud surface accuracy)",
        "alignment_method": "rigid_se3_no_scale (Sim(3) NOT used)",
        "anchor_frame_index": anchor,
        "evaluated_pose_indices": common_indices,
        "num_evaluated_poses": len(common_indices),
        "gt_path_length_m": round(gt_path_len, 4),
        "est_path_length_m": round(est_path_len, 4),
        "ate_frame0_anchored_m": _stats(anchored_errs.tolist()),
        "ate_se3_aligned_m": (
            _stats(aligned_errs.tolist()) if aligned_errs is not None else None
        ),
        "se3_alignment_transform": se3_align_T.tolist() if se3_align_T is not None else None,
        "rpe": rpe_results,
        "series": {
            "frame_indices": common_indices,
            "rel_timestamps_s": rel_times,
            "gt_xyz_m": gt_xyz.tolist(),
            "est_anchored_xyz_m": est_xyz.tolist(),
            "est_se3_aligned_xyz_m": aligned_xyz.tolist() if aligned_xyz is not None else None,
            "ate_anchored_err_m": anchored_errs.tolist(),
            "ate_aligned_err_m": aligned_errs.tolist() if aligned_errs is not None else None,
        },
    }


def save_trajectory_plots(
    eval_result: Mapping[str, Any],
    output_dir: PathLike,
    title_prefix: str = "TUM fr1/desk",
) -> Tuple[Path, Path]:
    """Save GT vs ICP trajectory comparison plots and ATE-over-frame error chart."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    s = eval_result["series"]
    gt = np.asarray(s["gt_xyz_m"], dtype=np.float64)
    est_a = np.asarray(s["est_anchored_xyz_m"], dtype=np.float64)
    est_s = (
        np.asarray(s["est_se3_aligned_xyz_m"], dtype=np.float64)
        if s["est_se3_aligned_xyz_m"] is not None
        else None
    )
    idxs = np.asarray(s["frame_indices"], dtype=np.int64)
    err_a = np.asarray(s["ate_anchored_err_m"], dtype=np.float64)
    err_s = (
        np.asarray(s["ate_aligned_err_m"], dtype=np.float64)
        if s["ate_aligned_err_m"] is not None
        else None
    )

    bg = "#0f111a"
    traj_png = out / "trajectory_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor=bg, constrained_layout=True)
    fig.suptitle(
        f"{title_prefix} — Camera Trajectory vs Ground Truth (SE(3), no Sim(3) scaling)",
        fontsize=12.5,
        fontweight="bold",
        color="white",
    )
    for ax, (ix, iy), xl, yl, sub in [
        (axes[0], (0, 2), "X (m)", "Z (m)", "Top-Down View (X–Z)"),
        (axes[1], (0, 1), "X (m)", "Y (m)", "Front View (X–Y)"),
    ]:
        ax.set_facecolor(bg)
        ax.plot(gt[:, ix], gt[:, iy], color="#2ecc71", lw=2.2, label="Ground Truth")
        ax.plot(est_a[:, ix], est_a[:, iy], color="#e74c3c", lw=1.6, ls="--", label="ICP (Frame-0 anchored)")
        if est_s is not None:
            ax.plot(est_s[:, ix], est_s[:, iy], color="#3498db", lw=1.8, label="ICP (SE(3) aligned)")
        ax.scatter([gt[0, ix]], [gt[0, iy]], color="white", s=45, zorder=5, label="Start")
        ax.set_title(sub, color="white", fontsize=11)
        ax.set_xlabel(xl, color="white")
        ax.set_ylabel(yl, color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444a63")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(facecolor="#1c2030", edgecolor="#444a63", labelcolor="white", loc="best")

    fig.savefig(str(traj_png), dpi=140, facecolor=bg)
    plt.close(fig)

    err_png = out / "ate_error_over_time.png"
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.4), facecolor=bg, constrained_layout=True)
    ax.set_facecolor(bg)
    rmse_a = eval_result["ate_frame0_anchored_m"]["rmse"] * 1000.0
    ax.plot(idxs, err_a * 1000.0, color="#e74c3c", lw=1.8, label=f"Frame-0 anchored ATE (RMSE={rmse_a:.1f} mm)")
    if err_s is not None and eval_result["ate_se3_aligned_m"] is not None:
        rmse_s = eval_result["ate_se3_aligned_m"]["rmse"] * 1000.0
        ax.plot(idxs, err_s * 1000.0, color="#3498db", lw=1.8, label=f"SE(3)-aligned ATE (RMSE={rmse_s:.1f} mm)")
    ax.set_title(f"{title_prefix} — Translational ATE Over Accepted Frames", color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Frame Index", color="white")
    ax.set_ylabel("Translational Error (mm)", color="white")
    ax.tick_params(colors="white")
    ax.grid(color="white", alpha=0.12)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444a63")
    ax.legend(facecolor="#1c2030", edgecolor="#444a63", labelcolor="white", loc="best")
    fig.savefig(str(err_png), dpi=140, facecolor=bg)
    plt.close(fig)

    return traj_png, err_png

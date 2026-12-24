"""Run Phase 2: Multi-frame RGB-D 3D reconstruction using ICP registration.

Examples (Windows PowerShell):
    .\\venv\\Scripts\\python.exe scripts\\run_phase2_reconstruction.py
    .\\venv\\Scripts\\python.exe scripts\\run_phase2_reconstruction.py --method point_to_point --init_mode identity
    .\\venv\\Scripts\\python.exe scripts\\run_phase2_reconstruction.py --compare_methods
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.depth_preprocess import DepthPreprocessConfig
from src.io_utils import (
    RGBDFramePaths,
    get_default_primesense_intrinsics,
    load_intrinsics_json,
    load_rgbd_pairs_from_dir,
    load_yaml_config,
    resolve_redwood_sample,
    save_point_cloud,
    validate_intrinsics,
)
from src.reconstruction import (
    ICPConfig,
    export_reconstruction_metrics,
    load_redwood_pose_log,
    reconstruct_sequence,
)
from src.visualization import (
    save_interactive_plotly_html,
    save_registration_comparison_views,
    save_single_cloud_view,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vision3D Phase 2: Multi-Frame ICP 3D Reconstruction"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "phase2.yaml",
        help="Path to Phase 2 YAML configuration.",
    )
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Optional RGB-D dataset folder.")
    parser.add_argument("--intrinsics", type=Path, default=None, help="Optional camera intrinsics JSON.")
    parser.add_argument("--odometry", type=Path, default=None, help="Optional odometry.log path.")
    parser.add_argument("--trajectory", type=Path, default=None, help="Optional trajectory.log path.")
    parser.add_argument(
        "--method",
        choices=["point_to_plane", "point_to_point"],
        default=None,
        help="Override ICP method.",
    )
    parser.add_argument(
        "--init_mode",
        choices=["odometry", "identity", "prev_motion"],
        default=None,
        help="Override initial alignment mode.",
    )
    parser.add_argument("--voxel_size", type=float, default=None, help="Override fine voxel size (m).")
    parser.add_argument(
        "--max_corr_dist",
        type=float,
        default=None,
        help="Override fine max correspondence distance (m).",
    )
    parser.add_argument("--no_coarse_to_fine", action="store_true", help="Disable coarse-to-fine ICP.")
    parser.add_argument("--max_frames", type=int, default=None, help="Process at most N frames.")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument(
        "--compare_methods",
        action="store_true",
        help="Also run the alternate ICP method (point_to_point vs point_to_plane) for comparison.",
    )
    return parser.parse_args()


def _resolve_dataset(
    args: argparse.Namespace,
    cfg: dict,
) -> tuple[
    List[RGBDFramePaths],
    o3d.camera.PinholeCameraIntrinsic,
    Optional[List[np.ndarray]],
    Optional[List[np.ndarray]],
    str,
]:
    ds_cfg = cfg.get("dataset", {})
    cam_cfg = cfg.get("camera", {})

    intr_path: Optional[Path] = args.intrinsics or (
        Path(ds_cfg["intrinsics_path"]) if ds_cfg.get("intrinsics_path") else None
    )
    odom_path: Optional[Path] = args.odometry or (
        Path(ds_cfg["odometry_path"]) if ds_cfg.get("odometry_path") else None
    )
    traj_path: Optional[Path] = args.trajectory or (
        Path(ds_cfg["trajectory_path"]) if ds_cfg.get("trajectory_path") else None
    )

    if args.dataset_dir is not None or ds_cfg.get("dataset_dir"):
        ds_dir = args.dataset_dir or Path(ds_cfg["dataset_dir"])
        frames = load_rgbd_pairs_from_dir(ds_dir)
        dataset_root = ds_dir
        source_name = f"dir:{ds_dir}"
    else:
        frames, redwood_intr = resolve_redwood_sample()
        dataset_root = redwood_intr.parent
        if intr_path is None and redwood_intr.is_file():
            intr_path = redwood_intr
        source_name = "o3d:SampleRedwoodRGBDImages"

    if odom_path is None and (dataset_root / "odometry.log").is_file():
        odom_path = dataset_root / "odometry.log"
    if traj_path is None and (dataset_root / "trajectory.log").is_file():
        traj_path = dataset_root / "trajectory.log"

    if intr_path is not None:
        intrinsic = load_intrinsics_json(intr_path)
    elif cam_cfg:
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            int(cam_cfg["width"]),
            int(cam_cfg["height"]),
            float(cam_cfg["fx"]),
            float(cam_cfg["fy"]),
            float(cam_cfg["cx"]),
            float(cam_cfg["cy"]),
        )
        validate_intrinsics(intrinsic)
    else:
        intrinsic = get_default_primesense_intrinsics()

    odom = load_redwood_pose_log(odom_path) if odom_path and odom_path.is_file() else None
    traj = load_redwood_pose_log(traj_path) if traj_path and traj_path.is_file() else None

    if args.max_frames is not None:
        if args.max_frames < 2:
            raise ValueError("--max_frames must be >= 2 for multi-frame reconstruction")
        frames = frames[: args.max_frames]

    return frames, intrinsic, odom, traj, source_name


def _print_result_summary(result) -> None:
    s = result.summary
    print(
        f"\nMethod={s['icp_config']['method']} | init={s['icp_config']['init_mode']} | "
        f"coarse_to_fine={s['icp_config']['coarse_to_fine']}"
    )
    print(
        f"Frames loaded={s['valid_loaded_frames']}/{s['total_input_frames']} | "
        f"accepted={s['accepted_frame_indices']} | rejected={s['rejected_frame_indices']} | "
        f"skipped={len(s['skipped_frames'])}"
    )
    for r in result.pairwise_results:
        status = "OK" if r.accepted else f"REJECT ({r.rejection_reason})"
        odom_str = (
            f" | vs_odom: {r.odometry_rot_err_deg:.3f} deg, {r.odometry_trans_err_m*1000:.2f} mm"
            if r.odometry_rot_err_deg is not None
            else ""
        )
        print(
            f"  [{r.source_index} -> {r.target_index}] {status} | "
            f"fitness={r.fitness:.4f} (init {r.init_fitness:.4f}) | "
            f"rmse={r.inlier_rmse*1000:.2f} mm (init {r.init_inlier_rmse*1000:.2f} mm) | "
            f"corr={r.num_correspondences:,} | t={r.elapsed_ms:.1f} ms{odom_str}"
        )
    print(
        f"Mean accepted: fitness={s['mean_accepted_fitness']:.4f}, "
        f"rmse={s['mean_accepted_inlier_rmse_m']*1000:.2f} mm | "
        f"total ICP time={s['total_registration_ms']:.1f} ms"
    )
    print(
        f"Merged points: unregistered={s['merged_unregistered_points']:,} | "
        f"aligned={s['merged_aligned_points']:,}"
    )
    cum = s["cumulative_error_frame0_to_last"]
    if cum.get("vs_odometry_log"):
        e = cum["vs_odometry_log"]
        print(
            f"Cumulative [0 -> {cum['last_accepted_frame']}] vs odometry.log: "
            f"rot={e['rot_err_deg']:.4f} deg, trans={e['trans_err_m']*1000:.2f} mm"
        )
    if cum.get("vs_trajectory_log"):
        e = cum["vs_trajectory_log"]
        print(
            f"Cumulative [0 -> {cum['last_accepted_frame']}] vs trajectory.log: "
            f"rot={e['rot_err_deg']:.4f} deg, trans={e['trans_err_m']*1000:.2f} mm"
        )


def _run_once(
    frames,
    intrinsic,
    prep_cfg,
    icp_cfg: ICPConfig,
    odom,
    traj,
    out_dir: Path,
    max_plot_points: int,
    save_html: bool,
) -> None:
    frame_ply_dir = out_dir / "frames"
    result = reconstruct_sequence(
        frames=frames,
        intrinsic=intrinsic,
        prep_cfg=prep_cfg,
        icp_cfg=icp_cfg,
        odometry_extrinsics=odom,
        trajectory_extrinsics=traj,
        frame_ply_dir=frame_ply_dir,
    )
    _print_result_summary(result)

    merged_ply = save_point_cloud(result.merged_aligned_pcd, out_dir / "merged_aligned_scene.ply")
    unreg_ply = save_point_cloud(
        result.merged_unregistered_pcd, out_dir / "merged_unregistered_overlay.ply"
    )
    json_path, csv_path = export_reconstruction_metrics(result, out_dir)

    before_png = save_single_cloud_view(
        result.merged_unregistered_pcd,
        out_dir / "before_registration.png",
        frame_ids=result.unregistered_frame_ids,
        max_points=max_plot_points,
        title="Before ICP Registration (Unregistered Overlay)",
    )
    after_png = save_single_cloud_view(
        result.merged_aligned_pcd,
        out_dir / "after_registration.png",
        frame_ids=result.aligned_frame_ids,
        max_points=max_plot_points,
        title="After ICP Registration (Aligned Scene)",
    )
    cmp_png = save_registration_comparison_views(
        result.merged_unregistered_pcd,
        result.merged_aligned_pcd,
        out_dir / "registration_before_vs_after.png",
        unregistered_frame_ids=result.unregistered_frame_ids,
        aligned_frame_ids=result.aligned_frame_ids,
        max_points=max_plot_points,
        title=f"ICP Reconstruction ({icp_cfg.method}, init={icp_cfg.init_mode})",
    )
    html_path = None
    if save_html and len(result.merged_aligned_pcd.points) > 0:
        html_path = save_interactive_plotly_html(
            result.merged_aligned_pcd,
            out_dir / "reconstructed_scene.html",
            max_points=min(max_plot_points, 30_000),
            title=f"Vision3D Aligned Scene ({icp_cfg.method})",
        )

    print("\nGenerated outputs:")
    for p in [merged_ply, unreg_ply, before_png, after_png, cmp_png, json_path, csv_path, html_path]:
        if p is not None:
            print(f"  - {p}")


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    out_cfg = cfg.get("output", {})

    depth_scale = float(ds_cfg.get("depth_scale", 1000.0))
    depth_trunc = float(ds_cfg.get("depth_trunc", 3.0))

    prep_cfg = DepthPreprocessConfig.from_mapping(
        cfg.get("depth_preprocessing", {}), depth_scale=depth_scale
    )
    icp_dict = dict(cfg.get("icp", {}))
    if args.method is not None:
        icp_dict["method"] = args.method
    if args.init_mode is not None:
        icp_dict["init_mode"] = args.init_mode
    if args.voxel_size is not None:
        icp_dict["voxel_size"] = args.voxel_size
    if args.max_corr_dist is not None:
        icp_dict["max_correspondence_distance"] = args.max_corr_dist
    if args.no_coarse_to_fine:
        icp_dict["coarse_to_fine"] = False

    icp_cfg = ICPConfig.from_mapping(icp_dict, depth_scale=depth_scale, depth_trunc=depth_trunc)
    frames, intrinsic, odom, traj, source_name = _resolve_dataset(args, cfg)

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / out_cfg.get("dir", "outputs/phase2")
    )
    max_plot_points = int(out_cfg.get("max_plot_points", 35_000))
    save_html = bool(out_cfg.get("save_interactive_html", True))

    print(f"Source     : {source_name} ({len(frames)} frame(s))")
    print(f"Odometry   : {'loaded (' + str(len(odom)) + ' poses)' if odom else 'not available'}")
    print(f"Trajectory : {'loaded (' + str(len(traj)) + ' poses)' if traj else 'not available'}")

    _run_once(frames, intrinsic, prep_cfg, icp_cfg, odom, traj, out_dir, max_plot_points, save_html)

    if args.compare_methods:
        alt_method = "point_to_point" if icp_cfg.method == "point_to_plane" else "point_to_plane"
        alt_cfg = ICPConfig(**{**icp_cfg.__dict__, "method": alt_method})
        alt_cfg.validate()
        print(f"\n--- Comparison run: {alt_method} ---")
        _run_once(
            frames,
            intrinsic,
            prep_cfg,
            alt_cfg,
            odom,
            traj,
            out_dir / f"compare_{alt_method}",
            max_plot_points,
            save_html,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

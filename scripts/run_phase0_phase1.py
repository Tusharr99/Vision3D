"""Run Phase 0 (baseline & geometry validation) and Phase 1 (depth preprocessing).

Example (Windows PowerShell):
    .\\venv\\Scripts\\python.exe scripts\\run_phase0_phase1.py
    .\\venv\\Scripts\\python.exe scripts\\run_phase0_phase1.py --max_frames 2 --no_inpaint
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import open3d as o3d

# Ensure project root is importable when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.depth_preprocess import (
    DepthPreprocessConfig,
    depth_to_meters,
    preprocess_depth,
    save_depth_comparison_figure,
)
from src.io_utils import (
    RGBDFramePaths,
    build_rgbd_from_arrays,
    compare_numpy_and_open3d,
    get_default_primesense_intrinsics,
    load_intrinsics_json,
    load_rgbd_pairs_from_dir,
    load_rgbd_pil,
    load_yaml_config,
    resolve_redwood_sample,
    rgbd_to_point_cloud,
    save_point_cloud,
    validate_intrinsics,
    validate_point_cloud_geometry,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vision3D Phase 0 & Phase 1: Baseline Validation and Depth Preprocessing"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Optional RGB-D directory.")
    parser.add_argument("--color", type=Path, default=None, help="Optional single RGB image.")
    parser.add_argument("--depth", type=Path, default=None, help="Optional single depth map.")
    parser.add_argument(
        "--intrinsics", type=Path, default=None, help="Optional camera intrinsics JSON path."
    )
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument(
        "--max_frames", type=int, default=None, help="Process at most N frames (default: all)."
    )
    parser.add_argument(
        "--no_inpaint", action="store_true", help="Disable small-hole Telea inpainting."
    )
    parser.add_argument("--no_plots", action="store_true", help="Skip saving comparison PNGs.")
    return parser.parse_args()


def _resolve_inputs(
    args: argparse.Namespace,
    cfg: dict,
) -> tuple[List[RGBDFramePaths], o3d.camera.PinholeCameraIntrinsic, str]:
    ds_cfg = cfg.get("dataset", {})
    cam_cfg = cfg.get("camera", {})

    if (args.color is None) ^ (args.depth is None):
        raise ValueError("Specify both --color and --depth together for single-frame mode.")

    intrinsics_path: Optional[Path] = args.intrinsics or (
        Path(ds_cfg["intrinsics_path"]) if ds_cfg.get("intrinsics_path") else None
    )

    if args.color is not None and args.depth is not None:
        frames = [RGBDFramePaths(index=0, color_path=args.color, depth_path=args.depth)]
        source_name = f"single:{args.color.name}"
    elif args.dataset_dir is not None or ds_cfg.get("dataset_dir"):
        ds_dir = args.dataset_dir or Path(ds_cfg["dataset_dir"])
        frames = load_rgbd_pairs_from_dir(ds_dir)
        source_name = f"dir:{ds_dir}"
    else:
        frames, redwood_intr = resolve_redwood_sample()
        if intrinsics_path is None and redwood_intr.is_file():
            intrinsics_path = redwood_intr
        source_name = "o3d:SampleRedwoodRGBDImages"

    if intrinsics_path is not None:
        intrinsic = load_intrinsics_json(intrinsics_path)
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

    if args.max_frames is not None:
        if args.max_frames <= 0:
            raise ValueError("--max_frames must be positive")
        frames = frames[: args.max_frames]

    return frames, intrinsic, source_name


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    out_cfg = cfg.get("output", {})

    depth_scale = float(ds_cfg.get("depth_scale", 1000.0))
    depth_trunc = float(ds_cfg.get("depth_trunc", 3.0))

    prep_cfg = DepthPreprocessConfig.from_mapping(
        cfg.get("depth_preprocessing", {}),
        depth_scale=depth_scale,
    )
    if args.no_inpaint:
        prep_cfg = DepthPreprocessConfig(
            **{**prep_cfg.__dict__, "inpaint_missing": False}
        )
        prep_cfg.validate()

    frames, intrinsic, source_name = _resolve_inputs(args, cfg)
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / out_cfg.get("dir", "outputs/phase1")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source     : {source_name} ({len(frames)} frame(s))")
    print(f"Output dir : {output_dir}")
    print(
        f"Intrinsics : {intrinsic.width}x{intrinsic.height}, "
        f"fx={intrinsic.get_focal_length()[0]:.2f}, fy={intrinsic.get_focal_length()[1]:.2f}, "
        f"cx={intrinsic.get_principal_point()[0]:.2f}, cy={intrinsic.get_principal_point()[1]:.2f}"
    )

    frame_reports = []
    baseline_validation = None

    for i, frame in enumerate(frames):
        color_rgb, depth_raw = load_rgbd_pil(frame.color_path, frame.depth_path)

        # Phase 0 baseline check on first frame (Open3D vs. pure-NumPy + geometry + intrinsics)
        if i == 0:
            baseline_validation = compare_numpy_and_open3d(
                color_rgb,
                depth_raw,
                intrinsic,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc,
            )
            status = "PASS" if baseline_validation["passed"] else "FAIL"
            print(
                f"\n[Phase 0 Baseline] {status} | pts={baseline_validation['num_points']:,} | "
                f"max_coord_err={baseline_validation['max_coord_err_m']:.2e} m | "
                f"max_color_err={baseline_validation['max_color_err']:.2e}"
            )
            if not baseline_validation["passed"]:
                print("ERROR: Baseline Open3D vs NumPy check failed!", file=sys.stderr)
                return 1

        # Phase 1 depth preprocessing
        raw_m = depth_to_meters(depth_raw, depth_scale=depth_scale)
        proc_m, _valid_mask, prep_report = preprocess_depth(depth_raw, config=prep_cfg)

        # Measure point-cloud generation time for preprocessed depth
        t0 = time.perf_counter()
        rgbd_proc = build_rgbd_from_arrays(
            color_rgb,
            proc_m,
            depth_scale=1.0,
            depth_trunc=prep_cfg.max_depth,
            depth_is_meters=True,
        )
        pcd_proc = rgbd_to_point_cloud(rgbd_proc, intrinsic)
        pcd_ms = (time.perf_counter() - t0) * 1000.0
        pcd_geom = validate_point_cloud_geometry(
            pcd_proc, depth_trunc=prep_cfg.max_depth, require_colors=True
        )

        cmp_m = prep_report["comparison"]
        print(
            f"[Frame {frame.index:02d}] valid: {prep_report['raw_stats']['valid_ratio']*100:5.1f}% -> "
            f"{prep_report['processed_stats']['valid_ratio']*100:5.1f}% "
            f"(filled={prep_report['filled_hole_pixels']:4d} px) | "
            f"rough: {cmp_m['roughness_raw_m']*1000:5.2f} -> {cmp_m['roughness_processed_m']*1000:5.2f} mm "
            f"({cmp_m['roughness_reduction_pct']:+5.1f}%) | "
            f"prep={prep_report['elapsed_ms']:5.1f} ms | pcd={pcd_ms:5.1f} ms | pts={pcd_geom['num_points']:,}"
        )

        plot_path = None
        if not args.no_plots and out_cfg.get("save_comparison_plots", True):
            plot_path = save_depth_comparison_figure(
                raw_m,
                proc_m,
                cmp_m,
                output_dir / f"depth_compare_frame_{frame.index:05d}.png",
                color_rgb=color_rgb,
                max_depth=prep_cfg.max_depth,
                title=f"Frame {frame.index:05d} — Raw vs Preprocessed Depth",
            )

        ply_path = None
        if i == 0 and out_cfg.get("save_preprocessed_ply", True):
            ply_path = save_point_cloud(
                pcd_proc, output_dir / f"frame_{frame.index:05d}_preprocessed.ply"
            )

        frame_reports.append(
            {
                "frame_index": frame.index,
                "color_path": str(frame.color_path),
                "depth_path": str(frame.depth_path),
                "preprocessed_pcd_ms": float(pcd_ms),
                "preprocessed_geometry": pcd_geom,
                "comparison_plot": str(plot_path) if plot_path else None,
                "preprocessed_ply": str(ply_path) if ply_path else None,
                **prep_report,
            }
        )

    summary = {
        "source": source_name,
        "num_frames": len(frames),
        "baseline_validation": baseline_validation,
        "frames": frame_reports,
    }
    if out_cfg.get("save_json_report", True):
        json_path = output_dir / "phase0_phase1_summary.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved summary report: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

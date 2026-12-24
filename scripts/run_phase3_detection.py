"""Run Phase 3: YOLO11n object detection and RGB-D 3D visible-surface localization.

Examples (Windows PowerShell):
    .\\venv\\Scripts\\python.exe scripts\\run_phase3_detection.py
    .\\venv\\Scripts\\python.exe scripts\\run_phase3_detection.py --device cpu
    .\\venv\\Scripts\\python.exe scripts\\run_phase3_detection.py --conf 0.30 --max_frames 3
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

from src.depth_preprocess import DepthPreprocessConfig, preprocess_depth
from src.io_utils import (
    RGBDFramePaths,
    get_default_primesense_intrinsics,
    load_intrinsics_json,
    load_point_cloud,
    load_rgbd_pairs_from_dir,
    load_rgbd_pil,
    load_yaml_config,
    resolve_redwood_sample,
    validate_intrinsics,
)
from src.localization_3d import (
    COORDINATE_SEMANTICS,
    LocalizationConfig,
    LocalizedObject3D,
    export_localization_results,
    load_phase2_global_transforms,
    localize_frame_detections,
    summarize_cross_frame_consistency,
)
from src.object_detection import DetectorConfig, ObjectDetector
from src.object_visualization import (
    save_annotated_rgb_image,
    save_localized_scene_3d_plot,
    save_localized_scene_plotly_html,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vision3D Phase 3: YOLO11n Detection & 3D Visible-Surface Localization"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "phase3.yaml",
        help="Path to Phase 3 YAML configuration.",
    )
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Optional RGB-D dataset dir.")
    parser.add_argument("--intrinsics", type=Path, default=None, help="Optional intrinsics JSON path.")
    parser.add_argument(
        "--phase2_metrics",
        type=Path,
        default=None,
        help="Path to Phase 2 registration_metrics.json.",
    )
    parser.add_argument(
        "--scene_ply",
        type=Path,
        default=None,
        help="Path to Phase 2 merged_aligned_scene.ply.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override YOLO model path/name.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device: auto | cuda:0 | cpu.",
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size.")
    parser.add_argument("--no_half", action="store_true", help="Disable FP16 CUDA inference.")
    parser.add_argument("--max_frames", type=int, default=None, help="Process at most N frames.")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--no_html", action="store_true", help="Skip interactive Plotly HTML export.")
    return parser.parse_args()


def _resolve_inputs(
    args: argparse.Namespace,
    cfg: dict,
) -> tuple[List[RGBDFramePaths], o3d.camera.PinholeCameraIntrinsic, str]:
    ds_cfg = cfg.get("dataset", {})
    intr_path: Optional[Path] = args.intrinsics or (
        Path(ds_cfg["intrinsics_path"]) if ds_cfg.get("intrinsics_path") else None
    )

    if args.dataset_dir is not None or ds_cfg.get("dataset_dir"):
        ds_dir = args.dataset_dir or Path(ds_cfg["dataset_dir"])
        frames = load_rgbd_pairs_from_dir(ds_dir)
        source_name = f"dir:{ds_dir}"
    else:
        frames, redwood_intr = resolve_redwood_sample()
        if intr_path is None and redwood_intr.is_file():
            intr_path = redwood_intr
        source_name = "o3d:SampleRedwoodRGBDImages"

    if intr_path is not None:
        intrinsic = load_intrinsics_json(intr_path)
    else:
        intrinsic = get_default_primesense_intrinsics()
    validate_intrinsics(intrinsic)

    if args.max_frames is not None:
        if args.max_frames <= 0:
            raise ValueError("--max_frames must be positive")
        frames = frames[: args.max_frames]

    return frames, intrinsic, source_name


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    p2_cfg = cfg.get("phase2_inputs", {})
    out_cfg = cfg.get("output", {})

    depth_scale = float(ds_cfg.get("depth_scale", 1000.0))
    prep_cfg = DepthPreprocessConfig.from_mapping(
        cfg.get("depth_preprocessing", {}), depth_scale=depth_scale
    )

    det_dict = dict(cfg.get("detector", {}))
    if args.model is not None:
        det_dict["model_name"] = args.model
    if args.device is not None:
        det_dict["device"] = args.device
    if args.conf is not None:
        det_dict["conf_threshold"] = args.conf
    if args.imgsz is not None:
        det_dict["imgsz"] = args.imgsz
    if args.no_half:
        det_dict["half"] = False
    det_cfg = DetectorConfig.from_mapping(det_dict)

    loc_cfg = LocalizationConfig.from_mapping(cfg.get("localization", {}))

    frames, intrinsic, source_name = _resolve_inputs(args, cfg)

    metrics_path = (
        args.phase2_metrics
        if args.phase2_metrics
        else PROJECT_ROOT / p2_cfg.get("registration_metrics_json", "outputs/phase2/registration_metrics.json")
    )
    scene_ply_path = (
        args.scene_ply
        if args.scene_ply
        else PROJECT_ROOT / p2_cfg.get("merged_scene_ply", "outputs/phase2/merged_aligned_scene.ply")
    )
    out_dir = (
        args.output_dir
        if args.output_dir
        else PROJECT_ROOT / out_cfg.get("dir", "outputs/phase3")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    global_transforms = load_phase2_global_transforms(metrics_path)
    scene_pcd = load_point_cloud(scene_ply_path) if scene_ply_path.is_file() else o3d.geometry.PointCloud()

    detector = ObjectDetector(config=det_cfg)

    print(f"Source       : {source_name} ({len(frames)} frame(s))")
    print(f"Model        : {det_cfg.model_name} | device={detector.device} | half={detector.half}")
    print(f"Phase 2 poses: {len(global_transforms)} accepted frame(s) from {metrics_path.name}")
    print(f"Scene cloud  : {len(scene_pcd.points):,} pts ({scene_ply_path.name})")
    print(f"Semantics    : {COORDINATE_SEMANTICS} (NOT physical object centers)")

    # Warmup on first frame so steady-state latency isn't skewed by CUDA initialization
    first_rgb, _ = load_rgbd_pil(frames[0].color_path, frames[0].depth_path)
    warmup_ms = detector.warmup(first_rgb)
    print(f"Warmup       : {warmup_ms:.1f} ms ({det_cfg.warmup_runs} run(s))\n")

    all_localized: List[LocalizedObject3D] = []
    frame_latencies_ms: List[float] = []
    annotated_paths: List[Path] = []

    for frame in frames:
        color_rgb, depth_raw = load_rgbd_pil(frame.color_path, frame.depth_path)
        proc_m, _valid_mask, _prep_report = preprocess_depth(depth_raw, config=prep_cfg)

        det_res = detector.detect(color_rgb, frame_index=frame.index)
        frame_latencies_ms.append(det_res.inference_ms)

        T_global = global_transforms.get(frame.index)
        localized = localize_frame_detections(
            detections=det_res.detections,
            depth_m=proc_m,
            intrinsic=intrinsic,
            frame_index=frame.index,
            config=loc_cfg,
            global_transform=T_global,
        )
        all_localized.extend(localized)

        print(
            f"[Frame {frame.index:02d}] dets={len(localized)} | "
            f"infer={det_res.inference_ms:.2f} ms ({det_res.device_used})"
        )
        for obj in localized:
            if obj.status == "localized" and obj.global_surface_xyz_m is not None:
                gx, gy, gz = obj.global_surface_xyz_m
                cx, cy, cz = obj.camera_surface_xyz_m
                print(
                    f"  - {obj.label} (conf={obj.confidence:.3f}) | roi={obj.roi_used} "
                    f"valid={obj.valid_pixel_count}/{obj.roi_pixel_count} ({obj.valid_depth_ratio*100:.1f}%) "
                    f"inliers={obj.inlier_pixel_count} | Z={obj.depth_m:.3f}m (std={obj.depth_std_m*1000:.1f}mm) | "
                    f"cam=({cx:+.3f},{cy:+.3f},{cz:+.3f})m | F0_surf=({gx:+.3f},{gy:+.3f},{gz:+.3f})m"
                )
            elif obj.status == "missing_pose" and obj.camera_surface_xyz_m is not None:
                cx, cy, cz = obj.camera_surface_xyz_m
                print(
                    f"  - {obj.label} (conf={obj.confidence:.3f}) | status=missing_pose | "
                    f"cam=({cx:+.3f},{cy:+.3f},{cz:+.3f})m | F0_surf=N/A"
                )
            else:
                print(
                    f"  - {obj.label} (conf={obj.confidence:.3f}) | status={obj.status} | {obj.notes}"
                )

        if out_cfg.get("save_annotated_images", True):
            ann_path = save_annotated_rgb_image(
                color_rgb,
                localized,
                out_dir / "annotated" / f"frame_{frame.index:05d}_detected.png",
                title=(
                    f"Frame {frame.index:05d} | YOLO11n ({det_res.device_used}, {det_res.inference_ms:.1f} ms) | "
                    f"Est. Visible-Surface Coords"
                ),
            )
            annotated_paths.append(ann_path)

    mean_lat = float(np.mean(frame_latencies_ms)) if frame_latencies_ms else 0.0
    fps = 1000.0 / mean_lat if mean_lat > 0.0 else 0.0
    print(f"\nSteady-state YOLO inference: mean={mean_lat:.2f} ms/frame ({fps:.1f} FPS) on {detector.device}")

    consistency = summarize_cross_frame_consistency(all_localized)
    if consistency:
        print("\nCross-frame Frame-0 surface consistency (NOT ground-truth accuracy):")
        for label, stats in consistency.items():
            m = stats["mean_global_surface_xyz_m"]
            s = stats["std_global_surface_xyz_m"]
            print(
                f"  - {label}: n={stats['count']}, mean_conf={stats['mean_confidence']:.3f}, "
                f"mean_XYZ=({m[0]:+.3f},{m[1]:+.3f},{m[2]:+.3f})m, "
                f"std_XYZ=({s[0]*1000:.1f},{s[1]*1000:.1f},{s[2]*1000:.1f})mm"
            )

    metadata = {
        "source": source_name,
        "num_frames": len(frames),
        "phase2_metrics_json": str(metrics_path),
        "scene_ply": str(scene_ply_path),
        "detector_runtime": detector.get_runtime_info(),
        "warmup_ms": round(warmup_ms, 3),
        "frame_latencies_ms": [round(v, 3) for v in frame_latencies_ms],
        "mean_inference_ms": round(mean_lat, 3),
        "mean_fps": round(fps, 2),
        "localization_config": loc_cfg.__dict__,
    }
    json_path, csv_path = export_localization_results(all_localized, out_dir, metadata=metadata)

    plot_path = None
    if out_cfg.get("save_3d_plot", True) and len(scene_pcd.points) > 0:
        plot_path = save_localized_scene_3d_plot(
            scene_pcd,
            all_localized,
            out_dir / "localized_scene_3d.png",
            max_points=int(out_cfg.get("max_plot_points", 30_000)),
        )

    html_path = None
    if not args.no_html and out_cfg.get("save_interactive_html", True) and len(scene_pcd.points) > 0:
        html_path = save_localized_scene_plotly_html(
            scene_pcd,
            all_localized,
            out_dir / "localized_scene_3d.html",
            max_points=int(out_cfg.get("max_plot_points", 30_000)),
        )

    print("\nGenerated Phase 3 outputs:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")
    if plot_path:
        print(f"  - {plot_path}")
    if html_path:
        print(f"  - {html_path}")
    print(f"  - {len(annotated_paths)} annotated image(s) in {out_dir / 'annotated'}")
    print(
        "\nNote: No ground-truth annotations are available for Redwood. "
        "Detection mAP/Precision/Recall and absolute 3D localization error are NOT reported."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

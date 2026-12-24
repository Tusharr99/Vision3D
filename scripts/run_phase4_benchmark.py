"""Run Phase 4: TUM RGB-D fr1/desk validation, ICP reconstruction, ATE/RPE, YOLO11n & perf benchmark.

Examples (Windows PowerShell):
    # Stage 1: 30-frame smoke test
    .\\venv\\Scripts\\python.exe scripts\\run_phase4_benchmark.py --max_frames 30 --skip_detection --output_dir outputs\\phase4\\smoke_30

    # Stage 2 & 3: 150-frame reconstruction + 20-frame YOLO11n CUDA vs CPU benchmark
    .\\venv\\Scripts\\python.exe scripts\\run_phase4_benchmark.py --max_frames 150 --num_det_frames 20 --output_dir outputs\\phase4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import (
    export_benchmark_results,
    get_process_memory_mb,
    save_latency_comparison_plot,
    summarize_latencies,
)
from src.depth_preprocess import DepthPreprocessConfig, preprocess_depth
from src.io_utils import load_rgbd_pil, load_yaml_config, save_point_cloud
from src.localization_3d import (
    LocalizedObject3D,
    export_localization_results,
    localize_frame_detections,
    summarize_cross_frame_consistency,
)
from src.object_detection import DetectorConfig, ObjectDetector
from src.object_visualization import (
    save_annotated_rgb_image,
    save_localized_scene_3d_plot,
    save_localized_scene_plotly_html,
)
from src.reconstruction import (
    ICPConfig,
    export_reconstruction_metrics,
    reconstruct_sequence,
)
from src.trajectory_eval import evaluate_trajectory, save_trajectory_plots
from src.tum_dataset import load_tum_sequence, tum_poses_to_open3d_extrinsics
from src.visualization import (
    save_interactive_plotly_html,
    save_registration_comparison_views,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vision3D Phase 4: TUM RGB-D fr1/desk Evaluation & Performance Benchmark"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "phase4.yaml",
        help="Path to Phase 4 YAML configuration.",
    )
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Override TUM dataset directory.")
    parser.add_argument("--start_index", type=int, default=0, help="First associated frame index.")
    parser.add_argument("--max_frames", type=int, default=150, help="Number of frames for reconstruction.")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (default: 1).")
    parser.add_argument("--num_det_frames", type=int, default=20, help="Evenly spaced frames for YOLO11n.")
    parser.add_argument("--skip_detection", action="store_true", help="Skip YOLO11n & CUDA/CPU benchmark.")
    parser.add_argument("--skip_cpu_bench", action="store_true", help="Skip CPU latency comparison.")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory.")
    return parser.parse_args()


def _run_detector_pass(
    device_req: str,
    use_half: bool,
    det_cfg_base: Dict[str, Any],
    selected_records,
    loaded_rgb_map: Dict[int, np.ndarray],
) -> Tuple[ObjectDetector, List[Any], float, List[float], Optional[float]]:
    cfg = DetectorConfig.from_mapping(
        {**det_cfg_base, "device": device_req, "half": use_half}
    )
    detector = ObjectDetector(config=cfg)

    is_cuda = detector.device.startswith("cuda")
    if is_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    first_rgb = loaded_rgb_map[selected_records[0].seq_index]
    warmup_ms = detector.warmup(first_rgb)

    det_results = []
    latencies_ms: List[float] = []
    for rec in selected_records:
        res = detector.detect(loaded_rgb_map[rec.seq_index], frame_index=rec.seq_index)
        det_results.append(res)
        latencies_ms.append(res.inference_ms)

    peak_vram_mb = None
    if is_cuda and torch.cuda.is_available():
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(0) / (1024**2)), 2)

    return detector, det_results, warmup_ms, latencies_ms, peak_vram_mb


def main() -> int:
    t_total_start = time.perf_counter()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    cam_cfg = cfg.get("camera", {})
    out_cfg = cfg.get("output", {})
    bench_cfg = cfg.get("benchmark", {})
    traj_cfg = cfg.get("trajectory_eval", {})

    dataset_dir = (
        args.dataset_dir
        if args.dataset_dir
        else PROJECT_ROOT / ds_cfg.get("dataset_dir", "data/tum/rgbd_dataset_freiburg1_desk")
    )
    out_dir = (
        args.output_dir
        if args.output_dir
        else PROJECT_ROOT / out_cfg.get("dir", "outputs/phase4")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    depth_scale = float(ds_cfg.get("depth_scale", 5000.0))
    depth_trunc = float(ds_cfg.get("depth_trunc", 3.5))
    max_plot_points = int(bench_cfg.get("max_plot_points", 35_000))

    prep_cfg = DepthPreprocessConfig.from_mapping(
        cfg.get("depth_preprocessing", {}), depth_scale=depth_scale
    )
    icp_cfg = ICPConfig.from_mapping(
        cfg.get("icp", {}), depth_scale=depth_scale, depth_trunc=depth_trunc
    )

    # 1. Load & validate TUM dataset slice
    records, intrinsic, ds_report = load_tum_sequence(
        dataset_dir=dataset_dir,
        max_rgbd_time_diff_s=float(ds_cfg.get("max_rgbd_time_diff_s", 0.02)),
        max_gt_time_diff_s=float(ds_cfg.get("max_gt_time_diff_s", 0.02)),
        start_index=args.start_index,
        max_frames=args.max_frames,
        stride=args.stride,
        require_gt=False,
        camera_cfg=cam_cfg,
    )
    if len(records) < 2:
        raise RuntimeError(f"Need at least 2 synchronized TUM frames, got {len(records)}")

    # Quick depth sanity check on frame 0
    _rgb0, d0 = load_rgbd_pil(records[0].color_path, records[0].depth_path)
    _proc0, _mask0, prep0 = preprocess_depth(d0, prep_cfg)
    ds_report["depth_scale"] = depth_scale
    ds_report["sample_frame0_depth_stats_raw"] = prep0["raw_stats"]
    ds_report["sample_frame0_depth_stats_processed"] = prep0["processed_stats"]
    ds_report["selected_frame_metadata_sample"] = [r.to_meta_dict() for r in records[:10]]

    ds_json = out_dir / "dataset_validation.json"
    ds_json.write_text(json.dumps(ds_report, indent=2), encoding="utf-8")

    print(
        f"TUM fr1/desk: selected={ds_report['selected_frame_count']} "
        f"(from {ds_report['total_associated_pairs']} associated pairs; "
        f"raw rgb={ds_report['raw_rgb_count']}, depth={ds_report['raw_depth_count']}, gt={ds_report['raw_gt_pose_count']})"
    )
    print(
        f"Offsets: RGB-D mean={ds_report['rgbd_time_diff_ms']['mean']:.2f} ms "
        f"(max {ds_report['rgbd_time_diff_ms']['max']:.2f} ms) | "
        f"GT mean={ds_report['gt_time_diff_ms']['mean']:.2f} ms "
        f"(max {ds_report['gt_time_diff_ms']['max']:.2f} ms)"
    )

    # 2. Phase 2 ICP reconstruction (init_mode='prev_motion', NO ground truth used!)
    frame_paths = [r.to_rgbd_frame_paths() for r in records]
    gt_extrinsics = tum_poses_to_open3d_extrinsics(records)

    recon_dir = out_dir / "reconstruction"
    recon_dir.mkdir(parents=True, exist_ok=True)
    t_recon_start = time.perf_counter()
    recon = reconstruct_sequence(
        frames=frame_paths,
        intrinsic=intrinsic,
        prep_cfg=prep_cfg,
        icp_cfg=icp_cfg,
        odometry_extrinsics=None,
        trajectory_extrinsics=gt_extrinsics,
        frame_ply_dir=None,
    )
    recon_total_ms = (time.perf_counter() - t_recon_start) * 1000.0
    rss_after_recon_mb = get_process_memory_mb()

    s = recon.summary
    print(
        f"\n[Reconstruction] method={icp_cfg.method} | init={icp_cfg.init_mode} | "
        f"loaded={s['valid_loaded_frames']}/{s['total_input_frames']} | "
        f"accepted={len(s['accepted_frame_indices'])} | rejected={len(s['rejected_frame_indices'])} | "
        f"skipped={len(s['skipped_frames'])}"
    )
    print(
        f"  Mean accepted fitness={s['mean_accepted_fitness']:.4f} | "
        f"rmse={s['mean_accepted_inlier_rmse_m']*1000:.2f} mm | "
        f"total_icp={s['total_registration_ms']:.1f} ms | total_recon_pipeline={recon_total_ms:.1f} ms"
    )
    print(
        f"  Merged pts: unreg={s['merged_unregistered_points']:,} -> aligned={s['merged_aligned_points']:,} | "
        f"RSS={rss_after_recon_mb:.1f} MB"
    )
    if s["rejected_frame_indices"]:
        print(f"  Rejected frame indices (NOT merged): {s['rejected_frame_indices']}")

    save_point_cloud(recon.merged_aligned_pcd, recon_dir / "merged_aligned_scene.ply")
    save_point_cloud(recon.merged_unregistered_pcd, recon_dir / "merged_unregistered_overlay.ply")
    export_reconstruction_metrics(recon, recon_dir)
    save_registration_comparison_views(
        recon.merged_unregistered_pcd,
        recon.merged_aligned_pcd,
        recon_dir / "registration_before_vs_after.png",
        unregistered_frame_ids=recon.unregistered_frame_ids,
        aligned_frame_ids=recon.aligned_frame_ids,
        max_points=max_plot_points,
        title=f"TUM fr1/desk ICP ({len(s['accepted_frame_indices'])}/{len(records)} accepted, init={icp_cfg.init_mode})",
    )
    if len(recon.merged_aligned_pcd.points) > 0:
        save_interactive_plotly_html(
            recon.merged_aligned_pcd,
            recon_dir / "reconstructed_scene.html",
            max_points=min(max_plot_points, 30_000),
            title="TUM fr1/desk Aligned Scene",
        )

    # 3. Trajectory evaluation (ATE Frame-0 anchored & SE(3)-aligned; RPE; NO Sim(3)!)
    gt_map = {
        r.seq_index: r.gt_world_from_cam
        for r in records
        if r.gt_world_from_cam is not None
    }
    ts_map = {r.seq_index: r.rgb_timestamp for r in records}
    traj_eval: Optional[Dict[str, Any]] = None
    if len(recon.global_transforms) >= 2 and len(gt_map) >= 2:
        traj_dir = out_dir / "trajectory"
        traj_dir.mkdir(parents=True, exist_ok=True)
        rpe_deltas = tuple(int(d) for d in traj_cfg.get("rpe_deltas", [1, 10]))
        traj_eval = evaluate_trajectory(
            est_global_transforms=recon.global_transforms,
            gt_world_from_cam=gt_map,
            timestamps=ts_map,
            rpe_deltas=rpe_deltas,
        )
        (traj_dir / "ate_rpe_metrics.json").write_text(json.dumps(traj_eval, indent=2), encoding="utf-8")
        save_trajectory_plots(
            traj_eval,
            traj_dir,
            title_prefix=f"TUM fr1/desk ({traj_eval['num_evaluated_poses']} poses)",
        )
        print(
            f"\n[Trajectory vs GT] poses={traj_eval['num_evaluated_poses']} | "
            f"GT path={traj_eval['gt_path_length_m']:.3f} m | est path={traj_eval['est_path_length_m']:.3f} m"
        )
        print(
            f"  ATE Frame-0 anchored RMSE = {traj_eval['ate_frame0_anchored_m']['rmse']*1000:.2f} mm "
            f"(max {traj_eval['ate_frame0_anchored_m']['max']*1000:.2f} mm)"
        )
        if traj_eval["ate_se3_aligned_m"] is not None:
            print(
                f"  ATE SE(3)-aligned RMSE    = {traj_eval['ate_se3_aligned_m']['rmse']*1000:.2f} mm "
                f"(max {traj_eval['ate_se3_aligned_m']['max']*1000:.2f} mm)  [rigid, no Sim(3)]"
            )
        for k, v in traj_eval["rpe"].items():
            if v["trans_err_m"]["count"] > 0:
                print(
                    f"  RPE {k}: trans RMSE={v['trans_err_m']['rmse']*1000:.2f} mm | "
                    f"rot RMSE={v['rot_err_deg']['rmse']:.3f} deg (n={v['trans_err_m']['count']})"
                )

    # 4. Detection, 3D localization & CUDA vs CPU latency benchmark
    det_summary: Optional[Dict[str, Any]] = None
    perf_summary: Dict[str, Any] = {
        "reconstruction_total_pipeline_ms": round(recon_total_ms, 3),
        "reconstruction_per_frame_pipeline_ms": round(recon_total_ms / len(records), 3),
        "icp_total_ms": s["total_registration_ms"],
        "rss_after_reconstruction_mb": rss_after_recon_mb,
        "rss_final_mb": None,
        "cuda_inference": None,
        "cpu_inference": None,
        "total_script_ms": None,
    }

    if not args.skip_detection:
        det_dir = out_dir / "detection"
        perf_dir = out_dir / "performance"
        det_dir.mkdir(parents=True, exist_ok=True)
        perf_dir.mkdir(parents=True, exist_ok=True)

        # Pick N evenly spaced frames across the processed sequence
        n_det = min(int(args.num_det_frames), len(records))
        sel_pos = np.linspace(0, len(records) - 1, num=n_det, dtype=np.int64)
        selected_records = [records[int(p)] for p in sel_pos]

        # Preload identical RGB & preprocessed depth frames so CUDA vs CPU share identical inputs
        loaded_rgb: Dict[int, np.ndarray] = {}
        loaded_depth_m: Dict[int, np.ndarray] = {}
        prep_times_ms: List[float] = []
        for rec in selected_records:
            rgb_np, depth_raw = load_rgbd_pil(rec.color_path, rec.depth_path)
            proc_m, _mask, prep_rep = preprocess_depth(depth_raw, config=prep_cfg)
            loaded_rgb[rec.seq_index] = rgb_np
            loaded_depth_m[rec.seq_index] = proc_m
            prep_times_ms.append(float(prep_rep["elapsed_ms"]))

        det_cfg_base = dict(cfg.get("detector", {}))
        loc_cfg = None
        from src.localization_3d import LocalizationConfig

        loc_cfg = LocalizationConfig.from_mapping(cfg.get("localization", {}))

        # CUDA pass (or auto fallback)
        cuda_det, cuda_results, cuda_warmup_ms, cuda_lats, cuda_peak_vram = _run_detector_pass(
            device_req=det_cfg_base.get("device", "auto"),
            use_half=bool(det_cfg_base.get("half", True)),
            det_cfg_base=det_cfg_base,
            selected_records=selected_records,
            loaded_rgb_map=loaded_rgb,
        )
        cuda_stats = summarize_latencies(cuda_lats)
        cuda_stats.update(
            {
                "device": cuda_det.device,
                "half": cuda_det.half,
                "warmup_ms": round(cuda_warmup_ms, 3),
                "peak_gpu_memory_mb": cuda_peak_vram,
            }
        )
        perf_summary["cuda_inference"] = cuda_stats

        # Localize using CUDA detections + Phase 2 global transforms (no identity fallback!)
        t_loc_start = time.perf_counter()
        all_localized: List[LocalizedObject3D] = []
        for rec, det_res in zip(selected_records, cuda_results):
            T_glob = recon.global_transforms.get(rec.seq_index)
            loc_objs = localize_frame_detections(
                detections=det_res.detections,
                depth_m=loaded_depth_m[rec.seq_index],
                intrinsic=intrinsic,
                frame_index=rec.seq_index,
                config=loc_cfg,
                global_transform=T_glob,
            )
            all_localized.extend(loc_objs)
            save_annotated_rgb_image(
                loaded_rgb[rec.seq_index],
                loc_objs,
                det_dir / "annotated" / f"frame_{rec.seq_index:05d}_detected.png",
                title=(
                    f"TUM Frame {rec.seq_index:05d} | YOLO11n ({det_res.device_used}, "
                    f"{det_res.inference_ms:.1f} ms) | Est. Surface Coords"
                ),
            )
        loc_total_ms = (time.perf_counter() - t_loc_start) * 1000.0

        consistency = summarize_cross_frame_consistency(all_localized)
        det_meta = {
            "source": "TUM rgbd_dataset_freiburg1_desk",
            "selected_frame_indices": [r.seq_index for r in selected_records],
            "detector_runtime": cuda_det.get_runtime_info(),
            "inference_stats": cuda_stats,
            "localization_total_ms": round(loc_total_ms, 3),
            "localization_config": loc_cfg.__dict__,
            "note": (
                "TUM RGB-D has NO object detection or 3D object ground truth. "
                "mAP/Precision/Recall and absolute 3D localization error are NOT reported."
            ),
        }
        export_localization_results(all_localized, det_dir, metadata=det_meta)
        if len(recon.merged_aligned_pcd.points) > 0:
            save_localized_scene_3d_plot(
                recon.merged_aligned_pcd,
                all_localized,
                det_dir / "localized_scene_3d.png",
                max_points=min(max_plot_points, 30_000),
                title="TUM fr1/desk — Localized Visible-Surface 3D Positions",
            )
            save_localized_scene_plotly_html(
                recon.merged_aligned_pcd,
                all_localized,
                det_dir / "localized_scene_3d.html",
                max_points=min(max_plot_points, 30_000),
                title="TUM fr1/desk Scene + Localized Visible-Surface Positions",
            )

        det_summary = {
            "num_frames": len(selected_records),
            "total_detections": len(all_localized),
            "localized_with_pose": sum(1 for o in all_localized if o.status == "localized"),
            "missing_pose": sum(1 for o in all_localized if o.status == "missing_pose"),
            "invalid_depth": sum(1 for o in all_localized if o.status in {"invalid_depth", "low_valid_depth"}),
            "consistency_by_label": consistency,
        }

        print(
            f"\n[YOLO11n + 3D Loc] frames={det_summary['num_frames']} | dets={det_summary['total_detections']} | "
            f"localized={det_summary['localized_with_pose']} | missing_pose={det_summary['missing_pose']} | "
            f"invalid_depth={det_summary['invalid_depth']}"
        )
        print(
            f"  CUDA inference: mean={cuda_stats['mean_ms']} ms | median={cuda_stats['median_ms']} ms | "
            f"p95={cuda_stats['p95_ms']} ms | FPS={cuda_stats['fps_mean']} | peak_VRAM={cuda_peak_vram} MB"
        )
        for label, st in list(consistency.items())[:10]:
            print(
                f"  - {label:14s}: n={st['count']:2d}, mean_conf={st['mean_confidence']:.3f}, "
                f"mean_Z={st['mean_depth_m']:.2f} m, std_XYZ={st['std_global_surface_xyz_m']}"
            )

        # CPU comparison pass on IDENTICAL frames & model settings (FP32)
        device_rows: List[Dict[str, Any]] = [
            {
                "device": cuda_stats["device"],
                "half": cuda_stats["half"],
                "frames": cuda_stats["count"],
                "warmup_ms": cuda_stats["warmup_ms"],
                "mean_ms": cuda_stats["mean_ms"],
                "median_ms": cuda_stats["median_ms"],
                "p95_ms": cuda_stats["p95_ms"],
                "p99_ms": cuda_stats["p99_ms"],
                "fps_mean": cuda_stats["fps_mean"],
                "peak_gpu_memory_mb": cuda_stats["peak_gpu_memory_mb"],
            }
        ]
        cpu_stats: Optional[Dict[str, Any]] = None
        if not args.skip_cpu_bench:
            cpu_det, _cpu_res, cpu_warmup_ms, cpu_lats, _ = _run_detector_pass(
                device_req="cpu",
                use_half=False,
                det_cfg_base=det_cfg_base,
                selected_records=selected_records,
                loaded_rgb_map=loaded_rgb,
            )
            cpu_stats = summarize_latencies(cpu_lats)
            cpu_stats.update(
                {
                    "device": cpu_det.device,
                    "half": False,
                    "warmup_ms": round(cpu_warmup_ms, 3),
                    "peak_gpu_memory_mb": None,
                }
            )
            perf_summary["cpu_inference"] = cpu_stats
            device_rows.append(
                {
                    "device": cpu_stats["device"],
                    "half": False,
                    "frames": cpu_stats["count"],
                    "warmup_ms": cpu_stats["warmup_ms"],
                    "mean_ms": cpu_stats["mean_ms"],
                    "median_ms": cpu_stats["median_ms"],
                    "p95_ms": cpu_stats["p95_ms"],
                    "p99_ms": cpu_stats["p99_ms"],
                    "fps_mean": cpu_stats["fps_mean"],
                    "peak_gpu_memory_mb": None,
                }
            )
            speedup = cpu_stats["mean_ms"] / cuda_stats["mean_ms"] if cuda_stats["mean_ms"] else 0.0
            print(
                f"  CPU  inference: mean={cpu_stats['mean_ms']} ms | median={cpu_stats['median_ms']} ms | "
                f"p95={cpu_stats['p95_ms']} ms | FPS={cpu_stats['fps_mean']} | CUDA speedup={speedup:.2f}x"
            )

        perf_summary["depth_preprocess_stats_20_frames"] = summarize_latencies(prep_times_ms)
        perf_summary["localization_total_ms"] = round(loc_total_ms, 3)
        perf_summary["detection_summary"] = det_summary
        perf_summary["rss_final_mb"] = get_process_memory_mb()
        perf_summary["total_script_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 3)

        save_latency_comparison_plot(cuda_stats, cpu_stats, perf_dir / "latency_comparison.png")
        export_benchmark_results(perf_summary, device_rows, perf_dir)
    else:
        perf_summary["rss_final_mb"] = get_process_memory_mb()
        perf_summary["total_script_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 3)
        (out_dir / "performance_smoke.json").write_text(json.dumps(perf_summary, indent=2), encoding="utf-8")

    print(f"\nPhase 4 complete in {perf_summary['total_script_ms']/1000:.2f} s. Outputs under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

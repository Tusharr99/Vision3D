# Vision3D – RGB-D Based 3D Scene Reconstruction & Object Localization

An end-to-end computer vision system that cleans RGB-D depth maps, aligns multi-frame 3D point clouds with ICP, detects objects with YOLO11n, estimates 3D visible-surface positions, and provides an interactive Streamlit visualization app.

![TUM RGB-D fr1/desk 554-frame reconstruction before and after ICP](docs/images/icp_tum_554_comparison.png)

## Overview

Vision3D combines standard 2D color images (RGB) with aligned distance maps (depth) to build metric 3D point clouds of indoor scenes. Depth filtering removes sensor noise and small holes before Open3D projects each pixel into 3D space using pinhole camera intrinsics. Multiple frames are registered into a shared coordinate frame using coarse-to-fine Iterative Closest Point (ICP), while pretrained YOLO11n detects objects in RGB images so their depth pixels can be projected into approximate 3D visible-surface coordinates.

## Key Features

- RGB-D loading, camera intrinsics validation, and TUM timestamp synchronization.
- Depth preprocessing with invalid-value masking, small-hole Telea inpainting, mask-aware median filtering, and edge-preserving bilateral filtering.
- Colored 3D point-cloud generation, voxel downsampling, and normal estimation using Open3D.
- Multi-frame alignment with point-to-point and point-to-plane coarse-to-fine ICP plus alignment rejection thresholds.
- Pretrained YOLO11n object detection with CUDA FP16 inference and automatic CPU fallback.
- Depth-based 3D object localization using inner-box cropping, IQR outlier rejection, and median depth.
- Interactive Plotly 3D scene visualization and binary PLY export.
- Streamlit web dashboard for uploading images, running inference, inspecting results, and downloading PLY clouds.

## How It Works

```text
RGB-D Input -> Depth Processing -> Point Cloud Generation -> ICP Alignment -> YOLO11n Detection -> 3D Localization -> Visualization
```

- **RGB-only input:** Supports 2D YOLO11n object detection (bounding boxes, labels, confidence). No measured depth or 3D coordinates are generated.
- **RGB-D input (paired RGB + depth):** Runs depth preprocessing, colored 3D point-cloud reconstruction, object detection, 3D visible-surface localization, and PLY export. Multi-frame sequences additionally align frames into Frame 0 via ICP.

## Dashboard

The Streamlit app (`app/streamlit_app.py`) provides a single-page dark/light interface where users can:

- Upload an RGB image (`PNG`, `JPG`, `JPEG`, `BMP`, `WEBP`) and optionally an aligned single-channel depth image (`PNG`, `TIF`, `TIFF`, `BMP`).
- Validate file formats, encodings, and matching RGB/depth dimensions before running.
- Configure camera intrinsics, sensor depth scale (`1000` Redwood/mm, `5000` TUM, `1` float meters, or custom), max depth, confidence threshold, inference image size, and compute device.
- View the original image, YOLO11n bounding boxes, raw vs. processed depth heatmaps, interactive Plotly 3D point cloud with object markers, estimated visible-surface `(X, Y, Z)` table, and measured stage timings.
- Download the generated point cloud as a `.ply` file.

**Sample pipeline visualizations** (from benchmark runs under `docs/images/`):

| Object Detection (TUM `fr1/desk`) | 3D Visible-Surface Localization |
| :---: | :---: |
| ![YOLO11n detection on TUM fr1/desk Frame 70](docs/images/yolo_tum_detection.png) | ![3D localized visible-surface positions on TUM fr1/desk](docs/images/localization_3d_tum.png) |

## Technology Stack

Python, Open3D, OpenCV, YOLO11n (Ultralytics), PyTorch, NumPy, CUDA, Plotly, Streamlit.

## Performance & Evaluation

Evaluated on the official **TUM RGB-D `freiburg1_desk`** benchmark (no ground-truth poses used to initialize ICP; rigid **SE(3)** alignment with no Sim(3) scaling) on an NVIDIA RTX 3050 6 GB Laptop GPU (Python 3.12.10, PyTorch `2.14.1+cu126`, Open3D `0.20.0`, NumPy `1.26.4`):

- **Synchronized RGB-D pairs:** `554` (within `20 ms` timestamp tolerance; `554/554` accepted by ICP)
- **Aligned merged point cloud:** `544,495` points (`58.04 s` reconstruction pipeline time)
- **YOLO11n GPU mean inference (20 frames, FP16):** `12.536 ms` (`79.77 FPS`, `45.85 MB` peak VRAM)
- **YOLO11n CPU mean inference (20 frames, FP32):** `35.826 ms` (`27.91 FPS`)
- **Measured GPU speedup:** `2.86×` (`99` detections, `94` localized with valid depth, `5` invalid-depth)

| Metric | 30 frames | 150 frames | 554 frames |
|---|---:|---:|---:|
| Mean ICP fitness | 0.9713 | 0.9768 | 0.9836 |
| Mean ICP inlier RMSE | 13.47 mm | 13.31 mm | 12.47 mm |
| Frame-0 anchored ATE RMSE | 40.58 mm | 96.56 mm | 161.62 mm |
| SE(3)-aligned ATE RMSE | 22.56 mm | 60.72 mm | 88.36 mm |
| RPE Δ=1 translation / rotation | 6.67 mm / 0.602° | 11.21 mm / 1.046° | 8.78 mm / 0.889° |

*ATE (Absolute Trajectory Error) measures global camera-position drift against motion-capture ground truth, while RPE (Relative Pose Error) measures local frame-to-frame consistency. Neither Redwood nor TUM `fr1/desk` includes 2D/3D object ground truth or laser-scanned mesh ground truth, so object detection mAP, precision, recall, absolute 3D localization accuracy, and dense point-cloud surface accuracy are not claimed.*

| Camera Trajectory vs. Ground Truth | CUDA vs. CPU Inference Latency |
| :---: | :---: |
| ![TUM fr1/desk 554-frame camera trajectory comparison](docs/images/tum_554_trajectory_comparison.png) | ![YOLO11n CUDA vs CPU latency comparison](docs/images/cuda_vs_cpu_latency.png) |

## Installation & Usage (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Tusharr99/Vision3D.git
cd Vision3D

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install core dependencies (keep NumPy < 2.0.0 for Open3D 0.20.0)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Install CUDA PyTorch, Torchvision, Ultralytics, and Streamlit using locked constraints
.\venv\Scripts\python.exe -m pip install "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" "ultralytics==8.4.254" --extra-index-url https://download.pytorch.org/whl/cu126 -c requirements_phase2_backup.txt
.\venv\Scripts\python.exe -m pip install -r requirements_dashboard.txt -c requirements_phase2_backup.txt

# 5. Model weights: place yolo11n.pt at weights\yolo11n.pt (or let Ultralytics auto-download it on first run)

# 6. Launch the Streamlit dashboard
.\venv\Scripts\streamlit.exe run app\streamlit_app.py
```

Run the automated test suite (`58` tests) or CLI scripts:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe scripts\run_phase0_phase1.py
.\venv\Scripts\python.exe scripts\run_phase2_reconstruction.py --compare_methods
.\venv\Scripts\python.exe scripts\run_phase3_detection.py
.\venv\Scripts\python.exe scripts\run_phase4_benchmark.py --max_frames 150 --stride 1 --num_det_frames 20
```

## Project Structure

```text
Vision3D/
├── app/                   # Streamlit image-to-3D dashboard, Plotly views, and upload service
├── config/                # YAML configurations for preprocessing, ICP, detection, and benchmarks
├── docs/images/           # Representative screenshots used in this README
├── notebooks/             # End-to-end demo notebook (vision3d_demo.ipynb)
├── scripts/               # CLI runners for preprocessing, ICP, detection, and benchmarking
├── src/                   # Core RGB-D I/O, preprocessing, ICP, YOLO11n, localization, and eval modules
├── tests/                 # Unit and integration tests
├── requirements.txt       # Core Open3D/NumPy dependencies
└── requirements_dashboard.txt
```

## Limitations

- Sequential frame-to-frame ICP accumulates drift over long trajectories (`161.62 mm` anchored / `88.36 mm` SE(3)-aligned ATE RMSE across 554 frames).
- No loop closure or pose-graph optimization is implemented.
- Object 3D coordinates represent estimated visible-surface positions, not physical volumetric object centers.
- Absolute object-detection and 3D object-localization accuracy have not been established using ground truth.

## Future Improvements

- Add loop closure and pose-graph optimization for reduced long-range drift.
- Improve 3D object localization with segmentation masks and multi-view fusion.
- Evaluate on additional annotated RGB-D datasets (such as SUN RGB-D or ScanNet).
- Optimize inference and 3D rendering for real-time interactive workflows.

## Author

[Tusharr99](https://github.com/Tusharr99/Vision3D)

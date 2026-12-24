# Vision3D — RGB-D Based 3D Scene Reconstruction & Object Localization

A modular Computer Vision and 3D perception project extending an Open3D RGB-D tutorial into an end-to-end pipeline covering depth preprocessing, multi-frame ICP reconstruction, ground-truth camera trajectory evaluation, YOLO11n object detection, RGB-D 3D visible-surface localization, and CUDA vs. CPU benchmarking.

---

## 1. Project Overview

- **Problem Statement:** Single-frame RGB-D point clouds suffer from sensor noise, missing depth holes, limited viewpoint coverage, and lack semantic object understanding.
- **Objectives:**
  1. Sanitize and filter raw RGB-D depth maps while preserving sharp object boundaries.
  2. Align multiple RGB-D frames into a unified 3D scene using coarse-to-fine ICP registration.
  3. Quantitatively evaluate reconstructed camera trajectories against motion-capture ground truth (rigid SE(3), without Sim(3) scaling).
  4. Detect indoor objects with pretrained YOLO11n and estimate their visible-surface 3D coordinates in camera and global Frame-0 coordinates.
  5. Benchmark CUDA vs. CPU inference separately from full reconstruction pipeline latency.
- **Motivation:** Build a clean, reproducible, laptop-friendly 3D perception pipeline validated with automated unit/integration tests and real RGB-D benchmarks.

---

## 2. Key Features

- **RGB-D I/O & Validation:** Safe PIL image loading, column-major/row-major intrinsics JSON parsing, TUM RGB-D timestamp synchronization (`rgb.txt`, `depth.txt`, `groundtruth.txt`), and pure-NumPy vs. Open3D back-projection verification.
- **Depth Sanitization & Filtering:** Non-finite/out-of-range masking, `uint16`-scaled Telea inpainting restricted to small interior holes, mask-aware median spike removal, and sentinel-isolated edge-preserving bilateral filtering.
- **Point-Cloud Generation:** Pinhole back-projection with RGB color preservation, configurable voxel downsampling, camera-oriented normal estimation, and geometry sanity validation.
- **Multi-Frame ICP Reconstruction:** Point-to-point and point-to-plane ICP with optional coarse-to-fine pyramids, configurable correspondence distance/convergence criteria, explicit alignment rejection thresholds (never force-merging failed registrations), and pose accumulation into Frame 0.
- **Camera Trajectory Evaluation:** Frame-0 anchored and rigid SE(3)-aligned ATE RMSE (Kabsch/Umeyama, **no Sim(3) scaling**), plus Relative Pose Error (RPE) translation and rotation metrics.
- **YOLO11n Object Detection:** Dedicated detection module with RGB→BGR conversion, confidence/class filtering, GPU FP16 inference, automatic CPU fallback, CUDA-synchronized latency measurement, and graceful zero-detection handling.
- **RGB-D 3D Object Localization:** Separate localization module using inner-box cropping (with full-box fallback), IQR outlier rejection + median depth, pinhole projection, and Phase 2 global transforms (explicitly flagged as **estimated visible-surface positions**, never substituting identity for missing/rejected poses).
- **Performance Benchmarking:** Mean, median, P95, P99 latency, FPS, peak GPU VRAM, and process RSS memory tracking.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["RGB-D Sequence (Redwood / TUM)"] --> B["I/O & Sync (io_utils.py, tum_dataset.py)"]
    B --> C["Depth Preprocessing (depth_preprocess.py)"]
    C --> D["Point Clouds & Normals (reconstruction.py)"]
    D --> E["Coarse-to-Fine ICP (T_target<-source)"]
    E --> F["Aligned 3D Scene (Frame 0)"]
    E --> G["Trajectory Eval (ATE/RPE, SE(3))"]
    B --> H["YOLO11n Detection (object_detection.py)"]
    H --> I["3D Surface Localization (localization_3d.py)"]
    C --> I
    E --> I
    I --> J["Annotated RGB & 3D Scene Outputs"]
    H --> K["CUDA vs CPU Benchmark (benchmarking.py)"]
```

- **Coordinate-Frame Conventions:**
  - Each frame cloud is built in **camera frame `i`**.
  - Pairwise ICP estimates `T_{target <- source}` mapping frame `i` into frame `i-1`.
  - Global transforms map frame `k` into **Frame 0**: `T_{0 <- k} = T_{0<-1} @ ... @ T_{k-1<-k}`.
  - Open3D Redwood logs store world-to-camera extrinsics `E_i = T_{i <- world}`, so `T_{t<-s} = E_t @ inv(E_s)`.
  - TUM `groundtruth.txt` stores camera-to-world poses `G_i = T_{world <- i}`, adapted via `E_i = inv(G_i)` without modifying Phase 2 code.

---

## 4. Technology Stack

Verified in the local Windows virtual environment:

| Category | Packages & Versions |
|---|---|
| Runtime | Python `3.12.10` (Windows 11, RTX 3050 6 GB Laptop GPU, 16 GB RAM) |
| 3D & Computer Vision | `open3d==0.20.0`, `opencv-python==4.11.0.86`, `numpy==1.26.4`, `pillow==13.0.0` |
| Deep Learning & Detection | `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `ultralytics==8.4.254` (YOLO11n) |
| Visualization | `matplotlib==3.11.2`, `plotly==7.3.0` |
| Config, Utils & Testing | `PyYAML==6.0.5`, `psutil==7.2.2`, stdlib `unittest` |

> [!WARNING]
> **NumPy 2.x Compatibility:** Keep `numpy<2.0.0` (`1.26.4`) for Open3D `0.20.0` compatibility.

---

## 5. Repository Structure

```text
Vision3D/
├── .gitignore
├── README.md
├── requirements.txt                      # Core Phase 0–1 dependencies (NumPy < 2.0.0)
├── requirements_phase2_backup.txt        # Frozen pre-PyTorch venv snapshot
├── Depth_to_Point_Cloud_Tutorial.ipynb   # Preserved original tutorial notebook
├── point_cloud.ply                       # Preserved original root asset
├── redwood_frame0.ply                    # Preserved original Redwood Frame 0 export
├── config/
│   ├── default.yaml                      # Phase 0 & Phase 1 settings
│   ├── phase2.yaml                       # Phase 2 ICP reconstruction settings
│   ├── phase3.yaml                       # Phase 3 YOLO11n & 3D localization settings
│   └── phase4.yaml                       # Phase 4 TUM fr1/desk benchmark settings
├── src/
│   ├── __init__.py
│   ├── io_utils.py                       # Safe PIL loader, intrinsics JSON, geometry validation
│   ├── depth_preprocess.py               # Invalid masking, Telea inpainting, median & bilateral
│   ├── reconstruction.py                 # Normals, voxel downsampling, ICP, scene merging
│   ├── visualization.py                  # Before/after ICP plots & Plotly HTML export
│   ├── object_detection.py               # YOLO11n 2D detector (CUDA/CPU, synced timing)
│   ├── localization_3d.py                # Depth ROI association, IQR+median, Frame-0 projection
│   ├── object_visualization.py           # Annotated RGB overlays & 3D localized scene views
│   ├── tum_dataset.py                    # TUM RGB-D parser, timestamp sync, pose adapter
│   ├── trajectory_eval.py                # Rigid SE(3) Kabsch, ATE RMSE, RPE, trajectory plots
│   └── benchmarking.py                   # Latency percentiles, FPS, RSS memory, charts
├── scripts/
│   ├── run_phase0_phase1.py
│   ├── run_phase2_reconstruction.py
│   ├── run_phase3_detection.py
│   └── run_phase4_benchmark.py
├── tests/
│   ├── __init__.py
│   ├── test_io_utils.py
│   ├── test_depth_preprocess.py
│   ├── test_reconstruction.py
│   ├── test_object_detection.py
│   ├── test_localization_3d.py
│   ├── test_tum_dataset.py
│   ├── test_trajectory_eval.py
│   └── test_benchmarking.py
├── notebooks/
│   └── vision3d_demo.ipynb               # Lightweight end-to-end demo notebook
├── docs/
│   └── images/                           # Representative PNGs embedded in README
├── data/                                 # Ignored in Git (local TUM dataset)
├── weights/                              # Ignored in Git (downloaded yolo11n.pt)
└── outputs/                              # Ignored in Git (generated Phases 1–4 artifacts)
```

---

## 6. Installation & Setup (Windows PowerShell)

```powershell
# 1. Create a virtual environment (skip if venv/ already exists)
python -m venv venv

# 2. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# 3. Install core dependencies (Open3D + NumPy 1.26.4)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Install CUDA 12.6 PyTorch, torchvision, and Ultralytics while keeping core packages locked
.\venv\Scripts\python.exe -m pip install "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" "ultralytics==8.4.254" --extra-index-url https://download.pytorch.org/whl/cu126 -c requirements_phase2_backup.txt

# 5. Verify dependency health and CUDA availability
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -c "import torch, open3d, numpy; print('numpy:', numpy.__version__, 'open3d:', open3d.__version__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

# 6. Run the full test suite (50 tests)
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 7. Dataset Setup

Large datasets are excluded from Git via `.gitignore`.

| Dataset | Location | Resolution | Intrinsics | Depth Scale | Notes |
|---|---|---|---|---|---|
| **Redwood Sample** (`o3d.data.SampleRedwoodRGBDImages`) | Auto-cached under user's Open3D data folder | `640×480` | `fx=fy=525.0`, `cx=319.5`, `cy=239.5` | `1000.0` (mm → m) | 5 frames; includes `camera_primesense.json`, `odometry.log`, `trajectory.log`. No object GT. |
| **TUM RGB-D `freiburg1_desk`** | `data/tum/rgbd_dataset_freiburg1_desk/` | `640×480` | `fx=517.306408`, `fy=516.469215`, `cx=318.643040`, `cy=255.313989` | `5000.0` (`0` = invalid) | 613 RGB / 595 depth / 2,335 GT poses → **554** synchronized pairs (`max_diff=20 ms`). Depth pre-registered to RGB. Motion-capture GT trajectory only; **no object GT**. |

**Download TUM RGB-D `freiburg1_desk` (`~328 MB` `.tgz`):**

```powershell
New-Item -ItemType Directory -Force -Path data\tum | Out-Null
Invoke-WebRequest -Uri "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz" -OutFile "data\tum\rgbd_dataset_freiburg1_desk.tgz"
tar -xzf data\tum\rgbd_dataset_freiburg1_desk.tgz -C data\tum
```

---

## 8. Running the Project

All commands below match the verified CLI flags of each script:

```powershell
# Phase 0 & 1: Baseline geometry check + depth preprocessing (Redwood 5 frames)
.\venv\Scripts\python.exe scripts\run_phase0_phase1.py
.\venv\Scripts\python.exe scripts\run_phase0_phase1.py --max_frames 2 --no_inpaint

# Phase 2: Multi-frame ICP reconstruction (point-to-plane default, or compare both methods)
.\venv\Scripts\python.exe scripts\run_phase2_reconstruction.py
.\venv\Scripts\python.exe scripts\run_phase2_reconstruction.py --compare_methods
.\venv\Scripts\python.exe scripts\run_phase2_reconstruction.py --init_mode identity --output_dir outputs\phase2\identity_init_check

# Phase 3: YOLO11n detection & 3D visible-surface localization (Redwood)
.\venv\Scripts\python.exe scripts\run_phase3_detection.py
.\venv\Scripts\python.exe scripts\run_phase3_detection.py --conf 0.35
.\venv\Scripts\python.exe scripts\run_phase3_detection.py --device cpu --max_frames 1

# Phase 4: TUM RGB-D fr1/desk benchmark
.\venv\Scripts\python.exe scripts\run_phase4_benchmark.py --max_frames 30 --stride 1 --skip_detection --output_dir outputs\phase4\smoke_30
.\venv\Scripts\python.exe scripts\run_phase4_benchmark.py --max_frames 150 --stride 1 --num_det_frames 20 --output_dir outputs\phase4\eval_150
.\venv\Scripts\python.exe scripts\run_phase4_benchmark.py --max_frames 600 --stride 1 --skip_detection --output_dir outputs\phase4\full_554

# Launch the interactive demo notebook
.\venv\Scripts\jupyter.exe lab notebooks\vision3d_demo.ipynb

# Run all 50 unit & integration tests
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 9. Verified Results

### Phase 4 — TUM RGB-D `freiburg1_desk` Reconstruction & Trajectory (Measured)

Pure sequential frame-to-frame CPU point-to-plane ICP (`init_mode=prev_motion`, **no ground-truth initialization**, **no Sim(3) scaling**):

| Metric | 30 frames | 150 frames | 554 frames |
|---|---:|---:|---:|
| Accepted frames | 30 | 150 | 554 |
| Mean ICP fitness | 0.9713 | 0.9768 | 0.9836 |
| Mean ICP RMSE | 13.47 mm | 13.31 mm | 12.47 mm |
| Frame-0 anchored ATE | 40.58 mm | 96.56 mm | 161.62 mm |
| SE(3)-aligned ATE | 22.56 mm | 60.72 mm | 88.36 mm |
| RPE Δ=1 translation | 6.67 mm | 11.21 mm | 8.78 mm |
| RPE Δ=1 rotation | 0.602° | 1.046° | 0.889° |

Full-sequence reconstruction (`outputs/phase4/full_554/`):
- **554** synchronized RGB-D frames (`0` rejected, `0` skipped).
- **544,495** points in the aligned merged cloud.
- **58.04 seconds** reconstruction pipeline time.
- Approximately **996 MB** peak RSS.

### Phase 4 — YOLO11n Benchmark on 20 Selected Frames (Measured)

Identical 20 evenly spaced frames, `imgsz=640`, `conf=0.25`, warmup excluded, CUDA synchronized (`outputs/phase4/eval_150/performance/benchmark_summary.json`):
- **CUDA mean inference:** `12.536 ms` (**`79.77 FPS`**)
- **CPU mean inference:** `35.826 ms` (**`27.91 FPS`**)
- **Measured CUDA speedup:** **`2.86×`**
- **Peak GPU VRAM:** `45.85 MB`
- **Detection/localization counts:** **`99`** detections, **`94`** successful 3D visible-surface localizations, **`5`** invalid-depth detections (`0` missing poses).

### Measured Results vs. Qualitative Observations
- **Measured:** ICP fitness/RMSE, merged point counts, pipeline/inference latency, FPS, VRAM, RSS, and camera trajectory ATE/RPE against TUM motion-capture ground truth.
- **Qualitative only:** Visual sharpness of aligned desk/chair point clouds, 2D detection bounding boxes on Redwood (`chair`, plus a low-confidence false positive `bed` on the glass-door balcony reflection at `conf=0.25`) and TUM desk frames (`tv`, `keyboard`, `book`, `mouse`, `laptop`, `chair`, `cell phone`, `cup`).
- **Not claimed:** This project does **not** report `mAP`, precision, recall, absolute 3D object-localization accuracy, or dense point-cloud surface accuracy because neither dataset provides object bounding-box ground truth, 3D object-center ground truth, or laser-scanned mesh ground truth.

---

## 10. Visualizations

Representative screenshots are stored in `docs/images/` so they render directly on GitHub (original full outputs remain locally under the gitignored `outputs/` directory).

### Depth Preprocessing (Redwood Frame 0)
![Depth preprocessing comparison on Redwood Frame 0](docs/images/depth_preprocessing.png)

### Point-Cloud Visualization (Aligned Redwood Scene)
![Aligned Redwood 3D point cloud front and top-down views](docs/images/point_cloud_view.png)

### ICP Registration: Before vs. After
**Redwood (5 frames, point-to-plane ICP):**
![Before and after ICP registration on Redwood](docs/images/icp_redwood_comparison.png)

**TUM RGB-D `freiburg1_desk` (554 synchronized frames):**
![Before and after ICP registration on TUM fr1/desk 554 frames](docs/images/icp_tum_554_comparison.png)

### Camera Trajectory Evaluation (TUM `freiburg1_desk`, 554 Frames)
![TUM fr1/desk camera trajectory vs ground truth](docs/images/tum_554_trajectory_comparison.png)

![Translational ATE over time on TUM fr1/desk 554 frames](docs/images/tum_554_ate_error.png)

### YOLO11n Object Detection
**Redwood Frame 0:** *(shows true `chair` detection and low-confidence `bed` false positive on the balcony reflection at `conf=0.25`)*
![YOLO11n detection overlay on Redwood Frame 0](docs/images/yolo_redwood_detection.png)

**TUM `freiburg1_desk` Frame 70:**
![YOLO11n detection overlay on TUM fr1/desk Frame 70](docs/images/yolo_tum_detection.png)

### 3D Object Localization (Estimated Visible-Surface Positions)
**Redwood:**
![3D localized visible-surface positions in Redwood scene](docs/images/localization_3d_redwood.png)

**TUM `freiburg1_desk`:**
![3D localized visible-surface positions in TUM fr1/desk scene](docs/images/localization_3d_tum.png)

### CUDA vs. CPU Inference Latency (20 Identical Frames)
![YOLO11n CUDA vs CPU latency comparison](docs/images/cuda_vs_cpu_latency.png)

> **Interactive 3D HTML viewers** (generated locally under `outputs/`, excluded from Git):
> - `outputs/phase2/reconstructed_scene.html`
> - `outputs/phase3/localized_scene_3d.html`
> - `outputs/phase4/eval_150/detection/localized_scene_3d.html`
> - `outputs/phase4/full_554/reconstruction/reconstructed_scene.html`

---

## 11. Limitations

- **Sequential ICP drift:** Frame-to-frame registration accumulates drift across long trajectories (`161.62 mm` anchored / `88.36 mm` SE(3)-aligned ATE RMSE over 554 frames).
- **No loop closure or pose-graph optimization:** Drift is not corrected when revisiting previously mapped regions.
- **No lens undistortion in the TUM experiment:** Raw `freiburg1` PNGs were processed without radial-tangential distortion removal.
- **No object-detection ground-truth annotations:** Neither Redwood nor TUM `fr1/desk` provides 2D labels/boxes for computing mAP, precision, or recall.
- **No absolute 3D object-location ground truth:** Coordinates are estimated visible-surface positions, not volumetric physical object centers.
- **Class-level grouping rather than instance tracking:** Multiple distinct objects of the same class (e.g., several monitors/keyboards) are aggregated by label rather than tracked per instance.
- **Minor YOLO deprecation warnings:** Ultralytics `8.4.254` emits `WARNING 'half' is deprecated and will be removed in the future. Use 'quantize' instead.` during FP16 CUDA inference (inference completes normally).

---

## 12. Future Improvements

- Add **loop closure and pose-graph optimization** (e.g., Open3D `MultiwayRegistration` / `ScalableTSDFVolume`).
- Apply **lens distortion correction** (`cv2.undistort`) for calibrated TUM sequences.
- Integrate **instance-level 3D object tracking** across frames.
- Improve **depth-based object localization** using instance segmentation masks (e.g., YOLO11n-seg) instead of rectangular bounding boxes.
- Evaluate on **additional annotated RGB-D datasets** (e.g., SUN RGB-D, ScanNet) to enable legitimate detection and 3D localization accuracy metrics.
- Benchmark **ONNX Runtime / TensorRT** export for further inference acceleration.

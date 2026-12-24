"""Vision3D — Professional Image-to-3D Visualization & Object Localization App.

Launch (Windows PowerShell):
    .\\venv\\Scripts\\streamlit.exe run app\\streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline_service import (
    DEPTH_EXTENSIONS,
    RGB_EXTENSIONS,
    UploadProcessResult,
    build_object_table_rows,
    default_intrinsics_for_shape,
    downsample_xyz_rgb,
    extract_camera_markers,
    format_file_size,
    load_default_detector,
    parse_uploaded_depth,
    parse_uploaded_rgb,
    process_upload,
)
from app.plotly_views import make_depth_heatmap, make_point_cloud_3d_figure
from app.theme import build_css, get_theme
from app.ui_helpers import (
    logo_svg,
    render_file_meta,
    render_kpi,
    render_notice,
    render_section_heading,
    render_table,
    render_tag,
)

st.set_page_config(
    page_title="Vision3D",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if "rgb_uploader_key" not in st.session_state:
    st.session_state["rgb_uploader_key"] = 0
if "depth_uploader_key" not in st.session_state:
    st.session_state["depth_uploader_key"] = 0


@st.cache_resource(show_spinner=False)
def _get_cached_detector(device: str):
    """Cache YOLO11n model instance per device across reruns."""
    return load_default_detector(device=device, conf_threshold=0.25, imgsz=640)


# Apply active palette before rendering header
palette = get_theme(st.session_state["theme"])
st.markdown(build_css(palette), unsafe_allow_html=True)

# ── Compact Top Header ────────────────────────────────────────────────────────
h_brand, h_nav, h_theme = st.columns([3.2, 1.3, 1.0])
with h_brand:
    st.markdown(
        f'<div class="v3d-brand">'
        f'<div class="v3d-logo-box">{logo_svg(palette.accent)}</div>'
        f'<div>'
        f'<div class="v3d-brand-title">Vision3D</div>'
        f'<div class="v3d-brand-sub">RGB-D Based 3D Scene Reconstruction &amp; Object Localization</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
with h_nav:
    st.markdown(
        '<div class="v3d-nav-links">'
        '<a href="#workspace">Workspace</a>'
        '<a href="#how-to-use">How to Use</a>'
        '<a href="#about">About</a>'
        '</div>',
        unsafe_allow_html=True,
    )
with h_theme:
    selected_theme = st.radio(
        "Theme",
        options=["dark", "light"],
        format_func=lambda v: "Dark" if v == "dark" else "Light",
        index=0 if st.session_state["theme"] == "dark" else 1,
        horizontal=True,
        key="theme_selector",
        label_visibility="collapsed",
    )
    if selected_theme != st.session_state["theme"]:
        st.session_state["theme"] = selected_theme
        st.rerun()

st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)

# ── Workspace: Image Upload ───────────────────────────────────────────────────
render_section_heading(
    "Input Images",
    "Upload a color photograph for 2D detection, or pair it with an aligned depth map for 3D reconstruction and localization.",
    anchor_id="workspace",
)

u_left, u_right = st.columns(2, gap="medium")

rgb_array: Optional[np.ndarray] = None
rgb_err: Optional[str] = None
rgb_name = ""
rgb_size = 0

with u_left:
    st.markdown(
        f'<div class="v3d-panel">'
        f'<div class="v3d-panel-head">'
        f'<span class="v3d-panel-title">RGB Image</span>'
        f'{render_tag("Required", "accent")}'
        f'</div>'
        f'<p class="v3d-panel-desc">Drag and drop a color photograph or browse from disk. Supported: PNG, JPG, JPEG, BMP, WEBP.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
    rgb_file = st.file_uploader(
        "Drag and drop your RGB image here",
        type=list(RGB_EXTENSIONS),
        label_visibility="visible",
        key=f"rgb_file_{st.session_state['rgb_uploader_key']}",
    )
    if rgb_file is not None:
        raw_bytes = rgb_file.getvalue()
        rgb_name = rgb_file.name
        rgb_size = len(raw_bytes)
        rgb_array, rgb_err = parse_uploaded_rgb(raw_bytes, rgb_name)
        if rgb_err:
            st.error(rgb_err)
        elif rgb_array is not None:
            render_file_meta(
                rgb_name,
                f"{rgb_array.shape[1]} x {rgb_array.shape[0]} px",
                format_file_size(rgb_size),
                "RGB uint8",
            )
            st.image(rgb_array, width="stretch")
        rm_col, _ = st.columns([1.2, 2.8])
        with rm_col:
            if st.button("Remove / Replace RGB", key="clear_rgb_btn"):
                st.session_state["rgb_uploader_key"] += 1
                st.session_state.pop("last_result", None)
                st.rerun()

depth_array: Optional[np.ndarray] = None
depth_err: Optional[str] = None
depth_name = ""
depth_size = 0

with u_right:
    st.markdown(
        f'<div class="v3d-panel">'
        f'<div class="v3d-panel-head">'
        f'<span class="v3d-panel-title">Depth Image</span>'
        f'{render_tag("Optional — RGB-D", "default")}'
        f'</div>'
        f'<p class="v3d-panel-desc">Required for 3D reconstruction and depth-based localization. Single-channel 16-bit PNG, TIF, TIFF, or BMP.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
    depth_file = st.file_uploader(
        "Drag and drop your depth image here",
        type=list(DEPTH_EXTENSIONS),
        label_visibility="visible",
        key=f"depth_file_{st.session_state['depth_uploader_key']}",
    )
    if depth_file is not None:
        raw_d_bytes = depth_file.getvalue()
        depth_name = depth_file.name
        depth_size = len(raw_d_bytes)
        depth_array, depth_err = parse_uploaded_depth(raw_d_bytes, depth_name)
        if depth_err:
            st.error(depth_err)
        elif depth_array is not None:
            render_file_meta(
                depth_name,
                f"{depth_array.shape[1]} x {depth_array.shape[0]} px",
                format_file_size(depth_size),
                str(depth_array.dtype),
            )
            valid_px = depth_array[np.isfinite(depth_array) & (depth_array > 0)]
            if valid_px.size == 0:
                st.warning("No positive finite depth values detected in this file. Check encoding and depth scale.")
            else:
                preview = np.where(
                    np.isfinite(depth_array) & (depth_array > 0),
                    depth_array.astype(np.float32),
                    np.nan,
                )
                p_max = float(np.nanmax(preview))
                st.plotly_chart(
                    make_depth_heatmap(
                        preview,
                        palette,
                        "Depth preview (raw sensor units)",
                        zmin=0.0,
                        zmax=p_max,
                        unit="raw",
                    ),
                    width="stretch",
                    theme=None,
                )
        rm_d_col, _ = st.columns([1.4, 2.6])
        with rm_d_col:
            if st.button("Remove / Replace Depth", key="clear_depth_btn"):
                st.session_state["depth_uploader_key"] += 1
                st.session_state.pop("last_result", None)
                st.rerun()

# Dimension compatibility validation
dims_match = True
if rgb_array is not None and depth_array is not None:
    if rgb_array.shape[:2] != depth_array.shape[:2]:
        dims_match = False
        st.error(
            f"Incompatible dimensions: RGB is {rgb_array.shape[1]} x {rgb_array.shape[0]} px, "
            f"while Depth is {depth_array.shape[1]} x {depth_array.shape[0]} px. "
            "RGB-D reconstruction requires aligned images with identical resolution."
        )

# Minimal camera & inference settings
img_w = int(rgb_array.shape[1]) if rgb_array is not None else 640
img_h = int(rgb_array.shape[0]) if rgb_array is not None else 480
defs = default_intrinsics_for_shape(img_w, img_h)

with st.expander("Camera Intrinsics & Model Settings", expanded=False):
    st.caption(
        "Depth encoding varies by sensor (for example: 1000 units/m for Redwood/millimeter PNGs, "
        "5000 units/m for TUM RGB-D, or 1.0 for float meters). Default intrinsics scale "
        "PrimeSense calibration (fx=fy=525 at 640x480) to your image size."
    )
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        fx = st.number_input("fx (px)", min_value=1.0, value=float(defs["fx"]), step=1.0)
        fy = st.number_input("fy (px)", min_value=1.0, value=float(defs["fy"]), step=1.0)
    with sc2:
        cx = st.number_input("cx (px)", min_value=0.0, max_value=float(max(img_w - 1, 1)), value=float(defs["cx"]), step=0.5)
        cy = st.number_input("cy (px)", min_value=0.0, max_value=float(max(img_h - 1, 1)), value=float(defs["cy"]), step=0.5)
    with sc3:
        scale_preset = st.selectbox(
            "Depth scale (units / meter)",
            options=["Standard / Redwood (1000)", "TUM RGB-D (5000)", "Meters / float (1)", "Custom"],
        )
        if scale_preset == "Standard / Redwood (1000)":
            depth_scale = 1000.0
        elif scale_preset == "TUM RGB-D (5000)":
            depth_scale = 5000.0
        elif scale_preset == "Meters / float (1)":
            depth_scale = 1.0
        else:
            depth_scale = st.number_input("Custom depth scale", min_value=0.1, value=1000.0, step=100.0)
        depth_trunc = st.slider("Max depth (m)", min_value=1.0, max_value=10.0, value=3.5, step=0.5)
    with sc4:
        conf_threshold = st.slider("Detection confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
        imgsz = st.selectbox("Inference image size", options=[320, 416, 512, 640], index=3)
        device_choice = st.selectbox("Compute device", options=["auto", "cuda:0", "cpu"], index=0)

# ── Processing Action Bar ─────────────────────────────────────────────────────
can_process = (rgb_array is not None) and (rgb_err is None) and (depth_err is None) and dims_match

p_left, p_right = st.columns([3.4, 1.2])
with p_left:
    if rgb_array is not None and depth_array is not None and dims_match:
        st.markdown(
            f'<div style="padding-top:0.45rem;">{render_tag("RGB-D Mode", "ok")} '
            f'<span style="font-size:0.84rem;color:{palette.muted_text};margin-left:0.5rem;">'
            f'Object detection, depth preprocessing, point-cloud reconstruction, and 3D localization.'
            f'</span></div>',
            unsafe_allow_html=True,
        )
    elif rgb_array is not None and rgb_err is None:
        st.markdown(
            f'<div style="padding-top:0.45rem;">{render_tag("RGB-Only Mode", "warn")} '
            f'<span style="font-size:0.84rem;color:{palette.muted_text};margin-left:0.5rem;">'
            f'YOLO11n 2D detection only. Upload an aligned depth map to enable 3D reconstruction.'
            f'</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="padding-top:0.45rem;font-size:0.84rem;color:{palette.muted_text};">'
            f'Upload a valid RGB image above to enable processing.'
            f'</div>',
            unsafe_allow_html=True,
        )

with p_right:
    process_clicked = st.button("Process Image", type="primary", disabled=not can_process, width="stretch")

if process_clicked and rgb_array is not None:
    progress_bar = st.progress(0.05, text="Initializing YOLO11n model...")
    try:
        detector = _get_cached_detector(device_choice)

        def _on_progress(msg: str, frac: float) -> None:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg)

        result = process_upload(
            color_rgb=rgb_array,
            depth_raw=depth_array,
            depth_scale=float(depth_scale),
            depth_trunc=float(depth_trunc),
            min_depth=0.1,
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            conf_threshold=float(conf_threshold),
            imgsz=int(imgsz),
            detector=detector,
            device=device_choice,
            on_progress=_on_progress,
        )
        progress_bar.empty()
        st.session_state["last_result"] = result
    except ValueError as exc:
        progress_bar.empty()
        st.error(f"Input validation error: {exc}")
    except Exception as exc:
        progress_bar.empty()
        st.error(f"Processing failed: {type(exc).__name__}: {exc}")

# ── Results & Visualization ───────────────────────────────────────────────────
result: Optional[UploadProcessResult] = st.session_state.get("last_result")
if result is not None:
    st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
    render_section_heading(
        "Results & Visualization",
        "Inspect detections, depth output, interactive 3D reconstruction, and actual measured timings.",
        anchor_id="results",
    )

    for w in result.warnings:
        render_notice(f"<b>Note:</b> {w}", warning=True)

    # Processing Information KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Mode", "RGB-D" if result.mode == "rgbd" else "RGB-Only", f"Device: {result.device_used}")
    with k2:
        render_kpi("Total Time", f"{result.timings_ms.get('total_ms', 0.0):.1f} ms", f"Detection: {result.timings_ms.get('detection_ms', 0.0):.1f} ms")
    with k3:
        render_kpi("Detections", str(len(result.detections)), f"Confidence >= {conf_threshold:.2f}")
    with k4:
        if result.mode == "rgbd":
            render_kpi("Point Count", f"{result.point_count:,}", f"PCD build: {result.timings_ms.get('point_cloud_ms', 0.0):.1f} ms")
        else:
            render_kpi("Point Count", "N/A", "Depth map required")

    # A & B: Original RGB vs Object Detection
    c_a, c_b = st.columns(2, gap="medium")
    with c_a:
        st.markdown("**Original Image**")
        st.image(result.original_rgb, width="stretch")
    with c_b:
        st.markdown(f"**Object Detection ({len(result.detections)} found)**")
        st.image(result.annotated_rgb, width="stretch")

    # C: Depth Visualization (RGB-D only)
    if result.raw_depth_m is not None and result.processed_depth_m is not None:
        st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
        st.markdown("**Depth Visualization**")
        d1, d2 = st.columns(2, gap="medium")
        with d1:
            st.plotly_chart(
                make_depth_heatmap(result.raw_depth_m, palette, "Raw Depth (m)", zmin=0.0, zmax=float(depth_trunc)),
                width="stretch",
                theme=None,
            )
        with d2:
            rough_suffix = ""
            if result.depth_report and "comparison" in result.depth_report:
                red = result.depth_report["comparison"].get("roughness_reduction_pct", 0.0)
                rough_suffix = f" ({red:+.1f}% roughness)"
            st.plotly_chart(
                make_depth_heatmap(result.processed_depth_m, palette, f"Processed Depth (m){rough_suffix}", zmin=0.0, zmax=float(depth_trunc)),
                width="stretch",
                theme=None,
            )

    # D: Interactive 3D Point Cloud + PLY Download (RGB-D only)
    if result.full_points_xyz is not None and result.full_colors_01 is not None and result.point_count > 0:
        st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
        pc_head, pc_dl = st.columns([3.4, 1.2])
        with pc_head:
            st.markdown(f"**3D Point Cloud** · `{result.point_count:,}` reconstructed points")
        with pc_dl:
            if result.ply_bytes:
                st.download_button(
                    label="Download PLY",
                    data=result.ply_bytes,
                    file_name="vision3d_point_cloud.ply",
                    mime="application/octet-stream",
                    width="stretch",
                )

        ctrl1, ctrl2, _ = st.columns([1.6, 1.2, 1.8])
        with ctrl1:
            max_pts = st.slider("Displayed point limit", 5_000, 50_000, 30_000, 5_000)
        with ctrl2:
            show_markers = st.checkbox("Show object markers", value=True)

        pts_d, cols_d = downsample_xyz_rgb(result.full_points_xyz, result.full_colors_01, max_points=max_pts)
        markers = extract_camera_markers(result.localized_objects) if show_markers else None
        st.plotly_chart(
            make_point_cloud_3d_figure(
                pts_d,
                cols_d,
                palette,
                title=f"Interactive 3D Scene (displaying {len(pts_d):,} / {result.point_count:,} points)",
                localized_points=markers,
            ),
            width="stretch",
            theme=None,
        )
    elif result.mode == "rgb_only":
        render_notice(
            "<b>3D reconstruction unavailable:</b> A normal RGB photograph does not contain measured depth. "
            "Upload an aligned depth image alongside the RGB image to generate a 3D point cloud and estimate 3D object coordinates."
        )

    # E: Object Localization Table
    st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
    st.markdown("**Object Localization Results**" if result.mode == "rgbd" else "**Detected Objects**")
    if result.mode == "rgbd":
        render_notice(
            "Coordinates represent <b>estimated visible-surface positions in the camera coordinate frame</b> "
            "(computed from valid median depth inside each bounding box), not ground-truth measurements or physical object centers."
        )
    table_rows = build_object_table_rows(result)
    if table_rows:
        render_table(table_rows)
    else:
        st.info("No objects detected above the selected confidence threshold.")

    # F: Processing Information Breakdown
    timing_rows = [
        {"Stage": k.replace("_ms", "").replace("_", " ").title(), "Duration (ms)": f"{v:.2f}"}
        for k, v in result.timings_ms.items()
    ]
    with st.expander("Processing Information"):
        render_table(timing_rows)

# ── How to Use Vision3D ───────────────────────────────────────────────────────
st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
render_section_heading(
    "How to Use Vision3D",
    "Follow five steps to detect objects or reconstruct a 3D point cloud from RGB-D input.",
    anchor_id="how-to-use",
)

st.markdown(
    """
    <div class="v3d-steps-grid">
      <div class="v3d-step-card">
        <div class="v3d-step-num">1</div>
        <div class="v3d-step-title">Upload RGB Image</div>
        <p class="v3d-step-body">Upload a standard color photograph (PNG, JPG, JPEG, BMP, WEBP). Required for all processing modes.</p>
      </div>
      <div class="v3d-step-card">
        <div class="v3d-step-num">2</div>
        <div class="v3d-step-title">Upload Depth Image (Optional)</div>
        <p class="v3d-step-body">Add an aligned single-channel distance map (PNG, TIF, TIFF, BMP) with matching resolution for RGB-D reconstruction.</p>
      </div>
      <div class="v3d-step-card">
        <div class="v3d-step-num">3</div>
        <div class="v3d-step-title">Configure Settings</div>
        <p class="v3d-step-body">Adjust camera intrinsics, sensor depth scale, max depth, confidence threshold, inference image size, and device.</p>
      </div>
      <div class="v3d-step-card">
        <div class="v3d-step-num">4</div>
        <div class="v3d-step-title">Process Image</div>
        <p class="v3d-step-body">Click Process Image to run YOLO11n detection (and depth filtering, point-cloud generation, and 3D localization for RGB-D).</p>
      </div>
      <div class="v3d-step-card">
        <div class="v3d-step-num">5</div>
        <div class="v3d-step-title">Explore Results</div>
        <p class="v3d-step-body">Compare detections, inspect depth maps, orbit the 3D point cloud, review estimated coordinates, and download the PLY file.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
render_notice(
    "<b>RGB vs. RGB-D:</b> A normal RGB image supports 2D object detection only. "
    "RGB-D input (paired color and distance map) is required for depth-based 3D reconstruction and measured depth-based object localization."
)

# ── About Vision3D ────────────────────────────────────────────────────────────
st.markdown('<hr class="v3d-divider"/>', unsafe_allow_html=True)
render_section_heading("About Vision3D", anchor_id="about")

st.markdown(
    f"""
    <div class="v3d-panel">
      <p style="font-size:0.92rem; line-height:1.6; margin:0 0 0.7rem 0; color:{palette.text};">
        Vision3D is a computer vision system that transforms RGB-D images into 3D point clouds,
        detects objects using YOLO11n, and estimates their 3D positions using depth information.
        It combines image processing, 3D reconstruction, object detection, and spatial localization.
      </p>
      <div class="v3d-cap-grid">
        <div class="v3d-cap-item">RGB-D image processing</div>
        <div class="v3d-cap-item">Depth map preprocessing</div>
        <div class="v3d-cap-item">3D point cloud generation using Open3D</div>
        <div class="v3d-cap-item">Multi-frame alignment using ICP</div>
        <div class="v3d-cap-item">Object detection using YOLO11n</div>
        <div class="v3d-cap-item">Depth-based 3D object localization</div>
        <div class="v3d-cap-item">Interactive 3D visualization</div>
      </div>
      <div style="font-size:0.75rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:{palette.muted_text}; margin-top:0.5rem;">
        Technology Stack
      </div>
      <div class="v3d-tech-row">
        <span class="v3d-tech-chip">Python</span>
        <span class="v3d-tech-chip">Open3D</span>
        <span class="v3d-tech-chip">OpenCV</span>
        <span class="v3d-tech-chip">YOLO11n</span>
        <span class="v3d-tech-chip">PyTorch</span>
        <span class="v3d-tech-chip">NumPy</span>
        <span class="v3d-tech-chip">CUDA</span>
        <span class="v3d-tech-chip">Streamlit</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="v3d-footer">'
    '<span>Vision3D · RGB-D 3D Scene Reconstruction &amp; Object Localization</span>'
    '<span>Estimated 3D positions reflect visible surfaces in camera coordinates</span>'
    '</div>',
    unsafe_allow_html=True,
)

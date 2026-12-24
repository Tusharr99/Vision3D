"""Phase 3 2D annotated RGB overlays and 3D localized object scene visualizations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import plotly.graph_objects as go

from src.localization_3d import LocalizedObject3D

PathLike = Union[str, os.PathLike]

_CLASS_COLORS_RGB: Tuple[Tuple[int, int, int], ...] = (
    (46, 204, 113),
    (52, 152, 219),
    (241, 196, 15),
    (231, 76, 60),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
)


def _color_for_class(class_id: int) -> Tuple[int, int, int]:
    return _CLASS_COLORS_RGB[int(class_id) % len(_CLASS_COLORS_RGB)]


def _sample_cloud(
    pcd: o3d.geometry.PointCloud,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    if len(pts) <= max_points or max_points <= 0:
        return pts, cols
    idx = np.linspace(0, len(pts) - 1, num=max_points, dtype=np.int64)
    return pts[idx], cols[idx]


def save_annotated_rgb_image(
    color_rgb: np.ndarray,
    localized_objects: Sequence[LocalizedObject3D],
    output_path: PathLike,
    title: Optional[str] = None,
) -> Path:
    """Save RGB frame annotated with bounding boxes, confidence, and visible-surface 3D coords."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    canvas_bgr = cv2.cvtColor(color_rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = canvas_bgr.shape[:2]

    for obj in localized_objects:
        rgb = _color_for_class(obj.class_id)
        bgr = (rgb[2], rgb[1], rgb[0])
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox_xyxy]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), bgr, 2)

        # Draw ROI inner crop subtly for transparency
        if obj.roi_used in {"inner_crop", "full_bbox_fallback"}:
            rx1, ry1, rx2, ry2 = obj.roi_xyxy
            cv2.rectangle(canvas_bgr, (rx1, ry1), (rx2, ry2), (255, 255, 255), 1)

        if obj.status == "localized" and obj.global_surface_xyz_m is not None:
            gx, gy, gz = obj.global_surface_xyz_m
            line1 = f"{obj.label} {obj.confidence:.2f} | Z={obj.depth_m:.2f}m"
            line2 = f"F0 surf: ({gx:+.2f}, {gy:+.2f}, {gz:+.2f})m"
        elif obj.status == "missing_pose" and obj.camera_surface_xyz_m is not None:
            cx, cy, cz = obj.camera_surface_xyz_m
            line1 = f"{obj.label} {obj.confidence:.2f} | NO POSE"
            line2 = f"Cam surf: ({cx:+.2f}, {cy:+.2f}, {cz:+.2f})m"
        else:
            line1 = f"{obj.label} {obj.confidence:.2f} | {obj.status}"
            line2 = "No valid 3D surface depth"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        thick = 1
        (tw1, th1), _ = cv2.getTextSize(line1, font, scale, thick)
        (tw2, th2), _ = cv2.getTextSize(line2, font, scale, thick)
        box_w = max(tw1, tw2) + 8
        box_h = th1 + th2 + 12

        tx = max(0, min(w - box_w, x1))
        ty = y1 - box_h - 2
        if ty < 0:
            ty = min(h - box_h, y1 + 2)

        cv2.rectangle(canvas_bgr, (tx, ty), (tx + box_w, ty + box_h), (18, 20, 28), -1)
        cv2.rectangle(canvas_bgr, (tx, ty), (tx + box_w, ty + box_h), bgr, 1)
        cv2.putText(canvas_bgr, line1, (tx + 4, ty + th1 + 4), font, scale, (245, 248, 255), thick, cv2.LINE_AA)
        cv2.putText(canvas_bgr, line2, (tx + 4, ty + th1 + th2 + 8), font, scale, (200, 225, 255), thick, cv2.LINE_AA)

        # Mark representative bbox-center pixel
        ru, rv = int(round(obj.rep_pixel_uv[0])), int(round(obj.rep_pixel_uv[1]))
        if 0 <= ru < w and 0 <= rv < h:
            cv2.circle(canvas_bgr, (ru, rv), 4, bgr, -1)
            cv2.circle(canvas_bgr, (ru, rv), 4, (255, 255, 255), 1)

    if title:
        cv2.rectangle(canvas_bgr, (0, 0), (w, 26), (15, 17, 26), -1)
        cv2.putText(
            canvas_bgr, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 250), 1, cv2.LINE_AA
        )

    ok = cv2.imwrite(str(out), canvas_bgr)
    if not ok:
        raise IOError(f"Failed to write annotated RGB image: {out}")
    return out


def save_localized_scene_3d_plot(
    scene_pcd: o3d.geometry.PointCloud,
    localized_objects: Sequence[LocalizedObject3D],
    output_path: PathLike,
    max_points: int = 30_000,
    title: str = "Localized Visible-Surface 3D Positions in Frame-0 Scene",
) -> Path:
    """Save 1x2 Matplotlib diagnostic overlaying localized object markers on the Phase 2 scene."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pts, cols = _sample_cloud(scene_pcd, max_points=max_points)
    loc = [o for o in localized_objects if o.status == "localized" and o.global_surface_xyz_m is not None]

    bg = "#0f111a"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor=bg, constrained_layout=True)
    fig.suptitle(f"{title}\n(Surface estimates — not physical object centers)", fontsize=12.5, fontweight="bold", color="white")

    # Group by class for legend and mean marker
    by_label: Dict[str, list[LocalizedObject3D]] = {}
    for obj in loc:
        by_label.setdefault(obj.label, []).append(obj)

    for ax, (ix, iy), xl, yl, sub in [
        (axes[0], (0, 2), "X (m)", "Z (m)", "Top-Down View (X–Z)"),
        (axes[1], (0, 1), "X (m)", "Y (m)", "Front View (X–Y)"),
    ]:
        ax.set_facecolor(bg)
        if len(pts) > 0:
            ax.scatter(pts[:, ix], pts[:, iy], c=cols, s=0.5, alpha=0.65, linewidths=0)

        for label, objs in sorted(by_label.items()):
            c_norm = np.array(_color_for_class(objs[0].class_id), dtype=np.float32) / 255.0
            arr = np.array([o.global_surface_xyz_m for o in objs], dtype=np.float64)
            ax.scatter(
                arr[:, ix],
                arr[:, iy],
                color=c_norm,
                s=75,
                marker="o",
                edgecolors="white",
                linewidths=1.0,
                label=f"{label} (n={len(arr)})",
                zorder=5,
            )
            mean_pt = arr.mean(axis=0)
            ax.scatter(
                [mean_pt[ix]],
                [mean_pt[iy]],
                color=c_norm,
                s=180,
                marker="X",
                edgecolors="white",
                linewidths=1.4,
                zorder=6,
            )
            ax.annotate(
                f"{label}\n({mean_pt[0]:+.2f},{mean_pt[1]:+.2f},{mean_pt[2]:+.2f})m",
                xy=(mean_pt[ix], mean_pt[iy]),
                xytext=(8, 8),
                textcoords="offset points",
                color="white",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="#1c2030", ec=c_norm, alpha=0.9),
                zorder=7,
            )

        ax.set_title(sub, color="white", fontsize=11)
        ax.set_xlabel(xl, color="white")
        ax.set_ylabel(yl, color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444a63")
        ax.set_aspect("equal", adjustable="datalim")
        if by_label:
            ax.legend(facecolor="#1c2030", edgecolor="#444a63", labelcolor="white", loc="best")

    fig.savefig(str(out), dpi=140, facecolor=bg)
    plt.close(fig)
    return out


def save_localized_scene_plotly_html(
    scene_pcd: o3d.geometry.PointCloud,
    localized_objects: Sequence[LocalizedObject3D],
    output_path: PathLike,
    max_points: int = 30_000,
    title: str = "Vision3D Reconstructed Scene + Localized Visible-Surface Positions",
) -> Path:
    """Export interactive Plotly WebGL HTML showing the aligned scene cloud and labeled 3D markers."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pts, cols = _sample_cloud(scene_pcd, max_points=max_points)
    rgb = [f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})" for c in cols]

    traces = [
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            name="Scene Point Cloud",
            marker=dict(size=1.5, color=rgb, opacity=0.80),
            hoverinfo="skip",
        )
    ]

    loc = [o for o in localized_objects if o.status == "localized" and o.global_surface_xyz_m is not None]
    by_label: Dict[str, list[LocalizedObject3D]] = {}
    for obj in loc:
        by_label.setdefault(obj.label, []).append(obj)

    for label, objs in sorted(by_label.items()):
        r, g, b = _color_for_class(objs[0].class_id)
        arr = np.array([o.global_surface_xyz_m for o in objs], dtype=np.float64)
        hover_texts = [
            (
                f"{o.label} (conf={o.confidence:.2f}, frame={o.frame_index})<br>"
                f"Est. visible surface (Frame 0): "
                f"({o.global_surface_xyz_m[0]:+.3f}, {o.global_surface_xyz_m[1]:+.3f}, {o.global_surface_xyz_m[2]:+.3f}) m<br>"
                f"Median depth Z: {o.depth_m:.3f} m | valid_px={o.valid_pixel_count}"
            )
            for o in objs
        ]
        traces.append(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
                mode="markers+text",
                name=f"{label} (est. surface)",
                text=[f"{o.label} F{o.frame_index}" for o in objs],
                textposition="top center",
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=7,
                    color=f"rgb({r},{g},{b})",
                    line=dict(color="white", width=1.5),
                    symbol="diamond",
                ),
            )
        )

    ax_style = dict(
        backgroundcolor="rgb(12,12,20)",
        gridcolor="rgba(255,255,255,0.1)",
        showbackground=True,
        zerolinecolor="rgba(255,255,255,0.15)",
    )
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        template="plotly_dark",
        margin=dict(l=0, r=0, b=0, t=55),
        scene=dict(
            xaxis={**ax_style, "title": "X (m)"},
            yaxis={**ax_style, "title": "Y (m)"},
            zaxis={**ax_style, "title": "Z (m)"},
            aspectmode="data",
        ),
    )
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out

"""Visualization helpers for Phase 2 before/after ICP registration comparison."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import plotly.graph_objects as go

PathLike = Union[str, os.PathLike]

_FRAME_PALETTE = np.array(
    [
        [0.95, 0.35, 0.30],
        [0.25, 0.80, 0.45],
        [0.30, 0.60, 0.98],
        [0.98, 0.78, 0.22],
        [0.78, 0.40, 0.95],
        [0.20, 0.85, 0.85],
        [0.98, 0.55, 0.18],
    ],
    dtype=np.float32,
)


def _sample_points(
    pts: np.ndarray,
    cols: np.ndarray,
    frame_ids: Optional[np.ndarray],
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    n = len(pts)
    if n <= max_points or max_points <= 0:
        return pts, cols, frame_ids
    idx = np.linspace(0, n - 1, num=max_points, dtype=np.int64)
    return pts[idx], cols[idx], (frame_ids[idx] if frame_ids is not None else None)


def _ids_to_colors(frame_ids: np.ndarray) -> np.ndarray:
    return _FRAME_PALETTE[frame_ids % len(_FRAME_PALETTE)]


def save_registration_comparison_views(
    unregistered_pcd: o3d.geometry.PointCloud,
    aligned_pcd: o3d.geometry.PointCloud,
    output_path: PathLike,
    unregistered_frame_ids: Optional[np.ndarray] = None,
    aligned_frame_ids: Optional[np.ndarray] = None,
    max_points: int = 35_000,
    title: str = "Multi-Frame Reconstruction: Before vs After ICP",
) -> Path:
    """Save a 2x2 diagnostic figure comparing unregistered overlay vs ICP-aligned scene.

    Top row: Top-down (X-Z) and front (X-Y) views with RGB colors.
    Bottom row: Same views colored by source frame ID so ghosting/misalignment stands out.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    u_pts, u_cols, u_ids = _sample_points(
        np.asarray(unregistered_pcd.points),
        np.asarray(unregistered_pcd.colors),
        unregistered_frame_ids,
        max_points,
    )
    a_pts, a_cols, a_ids = _sample_points(
        np.asarray(aligned_pcd.points),
        np.asarray(aligned_pcd.colors),
        aligned_frame_ids,
        max_points,
    )

    bg = "#0f111a"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), facecolor=bg, constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold", color="white")

    panels = [
        (axes[0, 0], u_pts, u_cols, "BEFORE ICP (Unregistered Overlay) — X–Z Top View", "X (m)", "Z (m)", (0, 2)),
        (axes[0, 1], a_pts, a_cols, "AFTER ICP (Aligned Scene) — X–Z Top View", "X (m)", "Z (m)", (0, 2)),
        (
            axes[1, 0],
            u_pts,
            _ids_to_colors(u_ids) if u_ids is not None else u_cols,
            "BEFORE ICP — Frame-ID Colors (X–Y Front View)",
            "X (m)",
            "Y (m)",
            (0, 1),
        ),
        (
            axes[1, 1],
            a_pts,
            _ids_to_colors(a_ids) if a_ids is not None else a_cols,
            "AFTER ICP — Frame-ID Colors (X–Y Front View)",
            "X (m)",
            "Y (m)",
            (0, 1),
        ),
    ]

    for ax, pts, cols, label, xl, yl, (ix, iy) in panels:
        ax.set_facecolor(bg)
        if len(pts) > 0:
            ax.scatter(pts[:, ix], pts[:, iy], c=cols, s=0.6, alpha=0.85, linewidths=0)
        ax.set_title(label, color="white", fontsize=11)
        ax.set_xlabel(xl, color="white")
        ax.set_ylabel(yl, color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444a63")
        ax.set_aspect("equal", adjustable="datalim")

    fig.savefig(str(out), dpi=140, facecolor=bg)
    plt.close(fig)
    return out


def save_single_cloud_view(
    pcd: o3d.geometry.PointCloud,
    output_path: PathLike,
    frame_ids: Optional[np.ndarray] = None,
    max_points: int = 35_000,
    title: str = "Point Cloud View",
    color_by_frame: bool = False,
) -> Path:
    """Save a clean 1x2 (front X-Y and top-down X-Z) PNG snapshot of one point cloud."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pts, cols, fids = _sample_points(
        np.asarray(pcd.points),
        np.asarray(pcd.colors),
        frame_ids,
        max_points,
    )
    if color_by_frame and fids is not None:
        cols = _ids_to_colors(fids)

    bg = "#0f111a"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=bg, constrained_layout=True)
    fig.suptitle(f"{title} ({len(pcd.points):,} pts)", fontsize=13, fontweight="bold", color="white")

    for ax, (ix, iy), xl, yl, sub in [
        (axes[0], (0, 1), "X (m)", "Y (m)", "Front View (X–Y)"),
        (axes[1], (0, 2), "X (m)", "Z (m)", "Top-Down View (X–Z)"),
    ]:
        ax.set_facecolor(bg)
        if len(pts) > 0:
            ax.scatter(pts[:, ix], pts[:, iy], c=cols, s=0.6, alpha=0.85, linewidths=0)
        ax.set_title(sub, color="white", fontsize=11)
        ax.set_xlabel(xl, color="white")
        ax.set_ylabel(yl, color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444a63")
        ax.set_aspect("equal", adjustable="datalim")

    fig.savefig(str(out), dpi=140, facecolor=bg)
    plt.close(fig)
    return out


def save_interactive_plotly_html(
    pcd: o3d.geometry.PointCloud,
    output_path: PathLike,
    max_points: int = 30_000,
    title: str = "Vision3D Reconstructed Scene",
) -> Path:
    """Export an interactive WebGL Plotly HTML viewer for a colored point cloud."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pts, cols, _ = _sample_points(
        np.asarray(pcd.points),
        np.asarray(pcd.colors),
        None,
        max_points,
    )
    rgb = [f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})" for c in cols]

    ax_style = dict(
        backgroundcolor="rgb(12,12,20)",
        gridcolor="rgba(255,255,255,0.1)",
        showbackground=True,
        zerolinecolor="rgba(255,255,255,0.15)",
    )
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(size=1.6, color=rgb, opacity=0.88),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=f"{title} (showing {len(pts):,} / {len(pcd.points):,} pts)", font=dict(size=15)),
        template="plotly_dark",
        margin=dict(l=0, r=0, b=0, t=50),
        scene=dict(
            xaxis={**ax_style, "title": "X (m)"},
            yaxis={**ax_style, "title": "Y (m)"},
            zaxis={**ax_style, "title": "Z (m)"},
            aspectmode="data",
        ),
    )
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out

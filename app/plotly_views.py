"""Theme-aware Plotly depth heatmap and 3D point-cloud builders for Vision3D."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from app.theme import ThemePalette

_CLASS_COLORS = [
    "#2ecc71", "#3498db", "#f1c40f", "#e74c3c",
    "#9b59b6", "#1abc9c", "#e67e22", "#e84393",
]


def make_depth_heatmap(
    depth_m: np.ndarray,
    palette: ThemePalette,
    title: str,
    colorscale: str = "Plasma",
    zmin: float = 0.0,
    zmax: Optional[float] = None,
    unit: str = "m",
) -> go.Figure:
    disp = np.where(np.isfinite(depth_m) & (depth_m > 0.0), depth_m, np.nan)
    if zmax is None:
        zmax = float(np.nanmax(disp)) if np.any(np.isfinite(disp)) else 3.5
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=disp,
                colorscale=colorscale,
                zmin=zmin,
                zmax=max(zmax, zmin + 1e-3),
                colorbar=dict(title=unit),
                hovertemplate=f"u=%{{x}}, v=%{{y}}<br>value=%{{z:.3f}} {unit}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=palette.text)),
        template=palette.plotly_template,
        paper_bgcolor=palette.surface,
        plot_bgcolor=palette.scene_bg,
        font=dict(color=palette.text),
        margin=dict(l=14, r=14, t=42, b=14),
    )
    return fig


def make_point_cloud_3d_figure(
    pts: np.ndarray,
    cols_01: np.ndarray,
    palette: ThemePalette,
    title: str = "Interactive 3D Point Cloud",
    point_size: float = 1.6,
    localized_points: Optional[Sequence[Mapping[str, Any]]] = None,
    height: int = 560,
) -> go.Figure:
    """Build interactive Plotly Scatter3d point cloud with optional surface object markers."""
    rgb_int = np.clip(np.round(cols_01 * 255.0), 0, 255).astype(np.uint8)
    colors_rgb = [f"rgb({r},{g},{b})" for r, g, b in rgb_int]

    traces: List[go.BaseTraceType] = [
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            name="Point Cloud",
            marker=dict(size=float(point_size), color=colors_rgb, opacity=0.88),
            hoverinfo="skip",
        )
    ]

    if localized_points:
        by_label: Dict[str, List[Mapping[str, Any]]] = {}
        for item in localized_points:
            by_label.setdefault(str(item["label"]), []).append(item)

        for idx, (label, items) in enumerate(sorted(by_label.items())):
            color = _CLASS_COLORS[idx % len(_CLASS_COLORS)]
            hover = [
                (
                    f"<b>{it['label']}</b> (conf={it['confidence']:.2f})<br>"
                    f"Est. visible surface: ({it['x']:+.3f}, {it['y']:+.3f}, {it['z']:+.3f}) m"
                    + (f"<br>Median Z: {it['depth_m']:.3f} m" if it.get("depth_m") is not None else "")
                )
                for it in items
            ]
            traces.append(
                go.Scatter3d(
                    x=[it["x"] for it in items],
                    y=[it["y"] for it in items],
                    z=[it["z"] for it in items],
                    mode="markers+text",
                    name=f"{label} (est. surface)",
                    text=[label for _ in items],
                    textposition="top center",
                    hovertext=hover,
                    hoverinfo="text",
                    marker=dict(
                        size=7,
                        color=color,
                        symbol="diamond",
                        line=dict(color="white" if palette.name == "dark" else "#172033", width=1.4),
                    ),
                )
            )

    axis_cfg = dict(
        backgroundcolor=palette.scene_bg,
        gridcolor=palette.grid,
        showbackground=True,
        zerolinecolor=palette.grid,
    )
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=palette.text)),
        template=palette.plotly_template,
        paper_bgcolor=palette.surface,
        font=dict(color=palette.text),
        height=height,
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0)"),
        scene=dict(
            xaxis={**axis_cfg, "title": "X (m)"},
            yaxis={**axis_cfg, "title": "Y (m)"},
            zaxis={**axis_cfg, "title": "Z (m)"},
            aspectmode="data",
        ),
    )
    return fig

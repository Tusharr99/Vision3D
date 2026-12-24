"""Phase 4 performance benchmarking helpers (latency percentiles, FPS, memory, charts)."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

PathLike = Union[str, os.PathLike]


def summarize_latencies(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, median, p95, p99, min, max (ms) and mean FPS from per-frame latencies."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
            "std_ms": None,
            "fps_mean": None,
            "fps_median": None,
        }
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Latencies must be finite and non-negative")

    mean_ms = float(np.mean(arr))
    med_ms = float(np.median(arr))
    return {
        "count": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(med_ms, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "fps_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else None,
        "fps_median": round(1000.0 / med_ms, 2) if med_ms > 0.0 else None,
    }


def get_process_memory_mb() -> float:
    """Return current process RSS memory in MiB."""
    proc = psutil.Process(os.getpid())
    return round(float(proc.memory_info().rss / (1024**2)), 2)


def export_benchmark_results(
    summary: Mapping[str, Any],
    device_rows: Sequence[Mapping[str, Any]],
    output_dir: PathLike,
    prefix: str = "benchmark_summary",
) -> Tuple[Path, Path]:
    """Write benchmark summary JSON and device-comparison CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{prefix}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = out / f"{prefix}.csv"
    if device_rows:
        fieldnames = list(device_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(device_rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    return json_path, csv_path


def save_latency_comparison_plot(
    cuda_stats: Optional[Mapping[str, Any]],
    cpu_stats: Optional[Mapping[str, Any]],
    output_path: PathLike,
    title: str = "YOLO11n Inference Latency Comparison (Identical Frames)",
) -> Path:
    """Save bar chart comparing CUDA vs CPU mean, median, and p95 inference latency."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    metrics = [("mean_ms", "Mean"), ("median_ms", "Median"), ("p95_ms", "P95")]
    labels = [m[1] for m in metrics]
    x = np.arange(len(labels))
    width = 0.34

    bg = "#0f111a"
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 4.8), facecolor=bg, constrained_layout=True)
    ax.set_facecolor(bg)

    if cuda_stats and cuda_stats.get("count", 0) > 0:
        vals = [float(cuda_stats[k]) for k, _ in metrics]
        bars = ax.bar(x - width * 0.5, vals, width, color="#2ecc71", label=f"CUDA ({cuda_stats.get('fps_mean')} FPS)")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", color="white", fontsize=9)

    if cpu_stats and cpu_stats.get("count", 0) > 0:
        vals = [float(cpu_stats[k]) for k, _ in metrics]
        bars = ax.bar(x + width * 0.5, vals, width, color="#3498db", label=f"CPU ({cpu_stats.get('fps_mean')} FPS)")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", color="white", fontsize=9)

    ax.set_title(title, color="white", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white")
    ax.set_ylabel("Model Inference Latency (ms/frame)", color="white")
    ax.tick_params(colors="white")
    ax.grid(axis="y", color="white", alpha=0.12)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444a63")
    ax.legend(facecolor="#1c2030", edgecolor="#444a63", labelcolor="white", loc="best")

    fig.savefig(str(out), dpi=140, facecolor=bg)
    plt.close(fig)
    return out

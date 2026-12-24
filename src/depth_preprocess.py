"""Phase 1 depth map preprocessing, invalid-value handling, filtering, and comparison."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PathLike = Union[str, os.PathLike]


@dataclass(frozen=True)
class DepthPreprocessConfig:
    """Configuration for metric depth map cleaning and filtering."""

    depth_scale: float = 1000.0
    min_depth: float = 0.1
    max_depth: float = 3.0
    inpaint_missing: bool = True
    max_hole_area_px: int = 150
    inpaint_radius: float = 3.0
    median_ksize: int = 5
    median_min_valid_neighbors: float = 0.5
    bilateral_d: int = 5
    bilateral_sigma_color: float = 0.05
    bilateral_sigma_space: float = 5.0

    def validate(self) -> None:
        if self.depth_scale <= 0.0:
            raise ValueError(f"depth_scale must be > 0, got {self.depth_scale}")
        if self.min_depth < 0.0 or self.max_depth <= self.min_depth:
            raise ValueError(
                f"Expected 0 <= min_depth < max_depth, got [{self.min_depth}, {self.max_depth}]"
            )
        if self.max_hole_area_px < 0:
            raise ValueError(f"max_hole_area_px must be >= 0, got {self.max_hole_area_px}")
        if self.inpaint_radius <= 0.0:
            raise ValueError(f"inpaint_radius must be > 0, got {self.inpaint_radius}")
        if self.median_ksize != 0 and (self.median_ksize < 3 or self.median_ksize % 2 == 0):
            raise ValueError(
                f"median_ksize must be 0 (disabled) or an odd integer >= 3, got {self.median_ksize}"
            )
        if not (0.0 < self.median_min_valid_neighbors <= 1.0):
            raise ValueError(
                f"median_min_valid_neighbors must be in (0, 1], got {self.median_min_valid_neighbors}"
            )
        if self.bilateral_d < 0:
            raise ValueError(f"bilateral_d must be >= 0, got {self.bilateral_d}")
        if self.bilateral_sigma_color <= 0.0 or self.bilateral_sigma_space <= 0.0:
            raise ValueError("bilateral_sigma_color and bilateral_sigma_space must be > 0")

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        depth_scale: Optional[float] = None,
    ) -> "DepthPreprocessConfig":
        """Build a config from a YAML dictionary section."""
        allowed = set(cls.__dataclass_fields__.keys())
        kwargs = {k: v for k, v in mapping.items() if k in allowed}
        if depth_scale is not None:
            kwargs["depth_scale"] = float(depth_scale)
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg


def depth_to_meters(depth_raw: np.ndarray, depth_scale: float = 1000.0) -> np.ndarray:
    """Convert raw integer or floating-point depth array to finite ``float32`` meters.

    Non-finite (``NaN``, ``±inf``) and negative values are mapped to ``0.0``.
    """
    if depth_raw.ndim != 2:
        raise ValueError(f"Expected 2D depth map, got shape {depth_raw.shape}")
    if depth_scale <= 0.0:
        raise ValueError(f"depth_scale must be > 0, got {depth_scale}")

    if np.issubdtype(depth_raw.dtype, np.floating):
        depth_m = depth_raw.astype(np.float32, copy=True)
    else:
        depth_m = depth_raw.astype(np.float32) / float(depth_scale)

    bad = ~np.isfinite(depth_m) | (depth_m < 0.0)
    depth_m[bad] = 0.0
    return depth_m


def compute_valid_mask(
    depth_m: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 3.0,
) -> np.ndarray:
    """Return boolean mask of finite depth values strictly > 0 and within [min_depth, max_depth]."""
    return np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m >= min_depth) & (depth_m <= max_depth)


def _compute_local_roughness(depth_m: np.ndarray, valid_mask: np.ndarray) -> float:
    """Compute mean absolute first-difference magnitude over adjacent interior valid pixels."""
    if valid_mask.sum() < 16:
        return 0.0

    # Horizontal and vertical neighbors that are both valid
    pair_x = valid_mask[:, 1:] & valid_mask[:, :-1]
    pair_y = valid_mask[1:, :] & valid_mask[:-1, :]

    diffs = []
    if np.any(pair_x):
        dx = np.abs(depth_m[:, 1:][pair_x] - depth_m[:, :-1][pair_x])
        diffs.append(dx)
    if np.any(pair_y):
        dy = np.abs(depth_m[1:, :][pair_y] - depth_m[:-1, :][pair_y])
        diffs.append(dy)

    if not diffs:
        return 0.0
    return float(np.mean(np.concatenate(diffs)))


def compute_depth_stats(
    depth_m: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 3.0,
) -> Dict[str, Any]:
    """Compute validity, range, distribution, and local roughness statistics for a metric depth map."""
    total = int(depth_m.size)
    nan_count = int(np.isnan(depth_m).sum())
    inf_count = int(np.isinf(depth_m).sum())
    finite = np.isfinite(depth_m)
    zero_or_neg = int((finite & (depth_m <= 0.0)).sum())
    out_of_range = int((finite & (depth_m > 0.0) & ((depth_m < min_depth) | (depth_m > max_depth))).sum())

    valid_mask = compute_valid_mask(depth_m, min_depth=min_depth, max_depth=max_depth)
    valid_vals = depth_m[valid_mask]
    valid_count = int(valid_vals.size)

    if valid_count > 0:
        d_min = float(valid_vals.min())
        d_max = float(valid_vals.max())
        d_mean = float(valid_vals.mean())
        d_std = float(valid_vals.std())
        d_med = float(np.median(valid_vals))
    else:
        d_min = d_max = d_mean = d_std = d_med = 0.0

    return {
        "height": int(depth_m.shape[0]),
        "width": int(depth_m.shape[1]),
        "total_pixels": total,
        "valid_pixels": valid_count,
        "invalid_pixels": total - valid_count,
        "valid_ratio": float(valid_count / total) if total > 0 else 0.0,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_or_neg_count": zero_or_neg,
        "out_of_range_count": out_of_range,
        "min_depth_m": d_min,
        "max_depth_m": d_max,
        "mean_depth_m": d_mean,
        "std_depth_m": d_std,
        "median_depth_m": d_med,
        "roughness_m": _compute_local_roughness(depth_m, valid_mask),
    }


def _inpaint_small_holes(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    max_depth: float,
    max_hole_area_px: int,
    inpaint_radius: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Inpaint only small connected invalid holes using uint16-scaled Telea inpainting.

    Scaling to ``uint16`` avoids OpenCV's ``CV_32F`` Telea overshoot artifacts while
    preserving sub-millimeter precision. Large invalid regions are left untouched (0.0).
    """
    if max_hole_area_px <= 0 or valid_mask.all() or not valid_mask.any():
        return depth_m, valid_mask, 0

    invalid_u8 = (~valid_mask).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(invalid_u8, connectivity=8)
    if num_labels <= 1:
        return depth_m, valid_mask, 0

    height, width = depth_m.shape
    small_hole_mask = np.zeros((height, width), dtype=bool)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 0 < area <= max_hole_area_px:
            # Avoid filling image-border voids that aren't enclosed by valid depth
            left = int(stats[label, cv2.CC_STAT_LEFT])
            top = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            touches_border = (left == 0) or (top == 0) or (left + w >= width) or (top + h >= height)
            if not touches_border:
                small_hole_mask |= labels == label

    filled_count = int(small_hole_mask.sum())
    if filled_count == 0:
        return depth_m, valid_mask, 0

    # Quantize [0, max_depth] -> [0, 65000] in uint16 for accurate cv2.inpaint
    scale = 65000.0 / float(max_depth)
    depth_u16 = np.clip(np.round(depth_m * scale), 0, 65000).astype(np.uint16)
    inpaint_mask_u8 = (small_hole_mask.astype(np.uint8)) * 255

    inpainted_u16 = cv2.inpaint(depth_u16, inpaint_mask_u8, float(inpaint_radius), cv2.INPAINT_TELEA)
    out = depth_m.copy()
    out[small_hole_mask] = inpainted_u16[small_hole_mask].astype(np.float32) / float(scale)

    new_valid = valid_mask | small_hole_mask
    return out, new_valid, filled_count


def _masked_median_filter(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    ksize: int,
    min_valid_fraction: float,
) -> np.ndarray:
    """Apply median filtering without letting invalid zero pixels pull valid borders down."""
    if ksize < 3 or not valid_mask.any():
        return depth_m

    median_vals = cv2.medianBlur(depth_m, ksize)
    # Count fraction of valid pixels inside each ksize x ksize window
    valid_frac = cv2.boxFilter(
        valid_mask.astype(np.float32),
        ddepth=-1,
        ksize=(ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )
    # Only accept median where pixel is valid, median is non-zero, and neighborhood is mostly valid.
    # For pixels right next to holes, avoid zero-skew by checking full window validity.
    accept = valid_mask & (median_vals > 0.0) & (valid_frac >= min_valid_fraction)
    # Stronger guard: if any pixel in the window is invalid, only accept if median didn't collapse
    # to zero or get pulled below the local valid range unnecessarily — when all neighbors are valid,
    # cv2.medianBlur is exact.
    full_valid = valid_mask & (valid_frac >= 0.999)
    partial_ok = accept & ~full_valid

    out = depth_m.copy()
    out[full_valid] = median_vals[full_valid]
    if np.any(partial_ok):
        # Replace invalid pixels with +inf equivalent before median? Faster: only update partial pixels
        # via a conservative valid-only fallback when median is strictly positive AND close to valid set.
        out[partial_ok] = np.where(
            median_vals[partial_ok] >= np.maximum(depth_m[partial_ok] * 0.5, 1e-4),
            median_vals[partial_ok],
            depth_m[partial_ok],
        )
    return out


def _masked_bilateral_filter(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    d: int,
    sigma_color: float,
    sigma_space: float,
) -> np.ndarray:
    """Edge-preserving bilateral filter using a distant sentinel so invalid pixels get ~0 weight."""
    if d <= 0 or not valid_mask.any():
        return depth_m

    # Push invalid pixels far outside valid depth relative to sigma_color so their range weight is 0.
    sentinel = -max(10.0, 200.0 * float(sigma_color))
    work = np.where(valid_mask, depth_m, sentinel).astype(np.float32)
    filtered = cv2.bilateralFilter(
        work,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
    # Keep invalid pixels strictly zero and guard against any numerical edge contamination
    out = np.where(valid_mask & np.isfinite(filtered) & (filtered > 0.0), filtered, 0.0).astype(
        np.float32
    )
    return out


def preprocess_depth(
    depth_raw: np.ndarray,
    config: Optional[DepthPreprocessConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Clean and filter a raw depth map into metric ``float32`` meters.

    Pipeline
    --------
    1. Convert raw depth to finite ``float32`` meters (``NaN``/``±inf``/negative -> ``0.0``).
    2. Mask pixels outside ``[min_depth, max_depth]`` to ``0.0``.
    3. Optionally inpaint small interior holes (leaving large voids invalid).
    4. Optionally apply mask-aware median filtering to remove isolated spikes.
    5. Optionally apply sentinel-isolated bilateral filtering for edge-preserving smoothing.
    6. Re-enforce valid range bounds and return ``(processed_depth_m, valid_mask, report)``.
    """
    cfg = config if config is not None else DepthPreprocessConfig()
    cfg.validate()

    t0 = time.perf_counter()

    # Preserve raw NaN/inf counts before sanitization for accurate reporting
    raw_stats = compute_depth_stats(
        depth_raw.astype(np.float32)
        if np.issubdtype(depth_raw.dtype, np.floating)
        else depth_raw.astype(np.float32) / float(cfg.depth_scale),
        min_depth=cfg.min_depth,
        max_depth=cfg.max_depth,
    )

    depth_m = depth_to_meters(depth_raw, depth_scale=cfg.depth_scale)
    valid_mask = compute_valid_mask(depth_m, min_depth=cfg.min_depth, max_depth=cfg.max_depth)
    depth_m = np.where(valid_mask, depth_m, 0.0).astype(np.float32)

    filled_pixels = 0
    if cfg.inpaint_missing:
        depth_m, valid_mask, filled_pixels = _inpaint_small_holes(
            depth_m,
            valid_mask,
            max_depth=cfg.max_depth,
            max_hole_area_px=cfg.max_hole_area_px,
            inpaint_radius=cfg.inpaint_radius,
        )

    if cfg.median_ksize >= 3:
        depth_m = _masked_median_filter(
            depth_m,
            valid_mask,
            ksize=cfg.median_ksize,
            min_valid_fraction=cfg.median_min_valid_neighbors,
        )

    if cfg.bilateral_d > 0:
        depth_m = _masked_bilateral_filter(
            depth_m,
            valid_mask,
            d=cfg.bilateral_d,
            sigma_color=cfg.bilateral_sigma_color,
            sigma_space=cfg.bilateral_sigma_space,
        )

    # Final range & finiteness enforcement
    final_valid = compute_valid_mask(depth_m, min_depth=cfg.min_depth, max_depth=cfg.max_depth)
    processed_m = np.where(final_valid, depth_m, 0.0).astype(np.float32)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    processed_stats = compute_depth_stats(
        processed_m, min_depth=cfg.min_depth, max_depth=cfg.max_depth
    )

    raw_metric_for_cmp = depth_to_meters(depth_raw, depth_scale=cfg.depth_scale)
    comparison = compare_depth_maps(raw_metric_for_cmp, processed_m, cfg)

    report: Dict[str, Any] = {
        "config": asdict(cfg),
        "elapsed_ms": float(elapsed_ms),
        "filled_hole_pixels": int(filled_pixels),
        "raw_stats": raw_stats,
        "processed_stats": processed_stats,
        "comparison": comparison,
    }
    return processed_m, final_valid, report


def compare_depth_maps(
    raw_m: np.ndarray,
    processed_m: np.ndarray,
    config: Optional[DepthPreprocessConfig] = None,
) -> Dict[str, Any]:
    """Quantify differences between a raw metric depth map and a processed depth map."""
    if raw_m.shape != processed_m.shape:
        raise ValueError(f"Shape mismatch: raw={raw_m.shape}, processed={processed_m.shape}")

    cfg = config if config is not None else DepthPreprocessConfig()
    raw_valid = compute_valid_mask(raw_m, min_depth=cfg.min_depth, max_depth=cfg.max_depth)
    proc_valid = compute_valid_mask(processed_m, min_depth=cfg.min_depth, max_depth=cfg.max_depth)
    common = raw_valid & proc_valid

    if np.any(common):
        diff = processed_m[common].astype(np.float64) - raw_m[common].astype(np.float64)
        mean_abs_diff = float(np.mean(np.abs(diff)))
        rmse_diff = float(np.sqrt(np.mean(diff**2)))
        max_abs_diff = float(np.max(np.abs(diff)))
    else:
        mean_abs_diff = rmse_diff = max_abs_diff = 0.0

    rough_raw = _compute_local_roughness(raw_m, raw_valid)
    rough_proc = _compute_local_roughness(processed_m, proc_valid)
    if rough_raw > 0.0:
        rough_reduction_pct = float(100.0 * (rough_raw - rough_proc) / rough_raw)
    else:
        rough_reduction_pct = 0.0

    total = int(raw_m.size)
    valid_delta = int(proc_valid.sum()) - int(raw_valid.sum())

    return {
        "common_valid_pixels": int(common.sum()),
        "newly_valid_pixels": int((proc_valid & ~raw_valid).sum()),
        "newly_invalid_pixels": int((raw_valid & ~proc_valid).sum()),
        "valid_pixel_delta": valid_delta,
        "valid_ratio_delta": float(valid_delta / total) if total > 0 else 0.0,
        "mean_abs_diff_m": mean_abs_diff,
        "rmse_diff_m": rmse_diff,
        "max_abs_diff_m": max_abs_diff,
        "roughness_raw_m": rough_raw,
        "roughness_processed_m": rough_proc,
        "roughness_reduction_pct": rough_reduction_pct,
    }


def save_depth_comparison_figure(
    raw_m: np.ndarray,
    processed_m: np.ndarray,
    comparison: Mapping[str, Any],
    output_path: PathLike,
    color_rgb: Optional[np.ndarray] = None,
    max_depth: float = 3.0,
    title: str = "Depth Map Preprocessing Comparison",
) -> Path:
    """Save a side-by-side PNG comparing raw depth, processed depth, and |difference|."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    raw_disp = np.where((raw_m > 0.0) & np.isfinite(raw_m), raw_m, np.nan)
    proc_disp = np.where((processed_m > 0.0) & np.isfinite(processed_m), processed_m, np.nan)
    common = np.isfinite(raw_disp) & np.isfinite(proc_disp)
    abs_diff = np.where(common, np.abs(proc_disp - raw_disp) * 1000.0, np.nan)  # mm

    ncols = 4 if color_rgb is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.8 * ncols, 4.4), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    idx = 0
    if color_rgb is not None:
        axes[idx].imshow(color_rgb)
        axes[idx].set_title("RGB Input")
        axes[idx].axis("off")
        idx += 1

    cmap_depth = plt.get_cmap("plasma").with_extremes(bad="#1a1a24")

    im_raw = axes[idx].imshow(raw_disp, cmap=cmap_depth, vmin=0.0, vmax=max_depth)
    axes[idx].set_title(f"Raw Depth (m)\nrough={comparison['roughness_raw_m']*1000:.2f} mm")
    axes[idx].axis("off")
    fig.colorbar(im_raw, ax=axes[idx], fraction=0.046, pad=0.03)
    idx += 1

    im_proc = axes[idx].imshow(proc_disp, cmap=cmap_depth, vmin=0.0, vmax=max_depth)
    axes[idx].set_title(
        f"Processed Depth (m)\nrough={comparison['roughness_processed_m']*1000:.2f} mm "
        f"({comparison['roughness_reduction_pct']:+.1f}%)"
    )
    axes[idx].axis("off")
    fig.colorbar(im_proc, ax=axes[idx], fraction=0.046, pad=0.03)
    idx += 1

    cmap_diff = plt.get_cmap("inferno").with_extremes(bad="#1a1a24")
    vmax_diff = float(np.nanpercentile(abs_diff, 99)) if np.any(np.isfinite(abs_diff)) else 20.0
    vmax_diff = max(vmax_diff, 5.0)
    im_diff = axes[idx].imshow(abs_diff, cmap=cmap_diff, vmin=0.0, vmax=vmax_diff)
    axes[idx].set_title(
        f"|Processed - Raw| (mm)\nMAE={comparison['mean_abs_diff_m']*1000:.2f} mm, "
        f"Δvalid={comparison['valid_pixel_delta']:+d} px"
    )
    axes[idx].axis("off")
    fig.colorbar(im_diff, ax=axes[idx], fraction=0.046, pad=0.03)

    fig.savefig(str(out), dpi=140)
    plt.close(fig)
    return out

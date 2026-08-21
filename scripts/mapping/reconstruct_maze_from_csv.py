#!/usr/bin/env python3
"""
Make maps from pose + ultrasonic CSV:
(A) hits-only
(B) path + downsampled rays + hits (+ optional yaw arrows)
Optional:
(C) 2D hit-density heatmap
(D) Canny/Sobel edges on the density grid
(E) Hough line fit on the edges (straight walls)
(F) Combined density + Hough overlay
Also exports filtered hit endpoints to CSV.

Usage
-----
# From the project root, using the default capture location
python scripts/mapping/reconstruct_maze_from_csv.py

# Or specify a capture explicitly
python scripts/mapping/reconstruct_maze_from_csv.py data/teleop/labels_cam128_final2.csv
"""

import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


try:
    from skimage.feature import canny as sk_canny
    from skimage.transform import probabilistic_hough_line
    from skimage.morphology import binary_closing, disk
    HAVE_SKIMAGE = True
except Exception:
    HAVE_SKIMAGE = False
    probabilistic_hough_line = None
    binary_closing = None
    disk = None


def _conv2(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Tiny 2D convolution (same size, 'edge' padding)."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    out = np.empty_like(img, dtype=float)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i + kh, j:j + kw]
            out[i, j] = float(np.sum(region * kernel))
    return out


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Simple Gaussian blur using separable 2D kernel."""
    if sigma is None or sigma <= 0:
        return img
    radius = max(1, int(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    k1d = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k1d /= np.sum(k1d)
    k2d = np.outer(k1d, k1d)
    return _conv2(img, k2d)


def _edges_from_density(H: np.ndarray,
                        sigma: float = 1.0,
                        low: float | None = None,
                        high: float | None = None) -> np.ndarray:
    """
    Compute edges from a density grid H (counts). Returns boolean array of edges.
    Uses scikit-image Canny if available; otherwise a Sobel + threshold fallback.
    """
    D = H.astype(float)
    maxv = D.max()
    if maxv > 0:
        D /= maxv

    if HAVE_SKIMAGE:
        
        if low is None or high is None:
            nz = D[D > 0]
            if nz.size > 0:
                auto_low = float(np.percentile(nz, 50)) * 0.66
                auto_high = float(np.percentile(nz, 90))
                low = auto_low if low is None else low
                high = auto_high if high is None else high
            else:
                low = 0.1 if low is None else low
                high = 0.3 if high is None else high
        edges = sk_canny(D, sigma=sigma, low_threshold=low, high_threshold=high)
    else:
        
        D_s = _gaussian_blur(D, sigma)
        Kx = np.array([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=float)
        Ky = Kx.T
        Gx = _conv2(D_s, Kx)
        Gy = _conv2(D_s, Ky)
        mag = np.hypot(Gx, Gy)
        valid = mag > 0
        if np.any(valid):
            thr = float(np.percentile(mag[valid], 85))
        else:
            thr = 0.0
        edges = (mag > thr)
    return edges


def _forward_mask(df: pd.DataFrame):
    """
    Try to build a boolean mask for 'forward' motion only, based on common
    action/label columns. Returns None if no suitable column is found.
    """
    cand_cols = ["action", "label", "cmd"]
    for col in cand_cols:
        if col in df.columns:
            vals = df[col].astype(str).str.lower()
            
            return (vals.str.startswith("f")) | (vals == "0")
    return None


def plot_maze_from_csv(
    csv_path: str,
    ray_stride: int = 25,          
    enable_quiver: bool = True,    
    quiver_stride: int = 150,     
    make_density: bool = True,     
    density_cell_size: float = 0.05,
    export_hits_csv: bool = True,  
    make_edges: bool = True,       
    canny_sigma: float = 1.0,      
    canny_low: float | None = None,   
    canny_high: float | None = None, 
    make_lines: bool = True,       
    hough_length: int = 15,        
    hough_gap: int = 3,            
    forward_only: bool = False,    
    morph_close: bool = True,      
    morph_radius: int = 1,         
):
    
    csv_path = Path(csv_path).resolve()
    out_dir = csv_path.parent
    base = csv_path.stem

    
    df = pd.read_csv(
        csv_path,
        engine="python",    
        on_bad_lines="skip" 
    )

    
    if forward_only:
        mask_forward = _forward_mask(df)
        if mask_forward is not None:
            n_before = len(df)
            df = df[mask_forward].reset_index(drop=True)
            n_after = len(df)
            print(f"[INFO] forward_only: kept {n_after}/{n_before} rows with forward-like action.")
        else:
            print("[INFO] forward_only requested but no action/label/cmd column found; using all rows.")

    
    required_cols = ["x", "y", "theta",
                     "r_front_kf", "r_fl_kf", "r_fr_kf", "r_left_kf", "r_right_kf"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in CSV: {missing}")

    
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    yaw = df["theta"].to_numpy(dtype=float)

    sensor_cols = {
        "front": "r_front_kf",
        "front_left": "r_fl_kf",
        "front_right": "r_fr_kf",
        "left": "r_left_kf",
        "right": "r_right_kf",
    }
    
    angles = {
        "front": 0.0,
        "front_left": math.pi / 4,
        "front_right": -math.pi / 4,
        "left": math.pi / 2,
        "right": -math.pi / 2,
    }

    
    max_cap = 2.8  
    clipped_ranges: dict[str, np.ndarray] = {}
    clip_table: list[tuple[str, float, float, int]] = []
    for name, col in sensor_cols.items():
        r = df[col].to_numpy(dtype=float)
        r[~np.isfinite(r) | (r <= 0)] = np.nan
        mask = np.isfinite(r) & (r < 2.95)  
        if np.any(mask):
            q95 = float(np.nanpercentile(r[mask], 95))
            clip_level = min(q95, max_cap)
        else:
            q95 = float("nan")
            clip_level = max_cap
        r[(~np.isfinite(r)) | (r > clip_level)] = np.nan
        clipped_ranges[name] = r
        clip_table.append((name, q95, clip_level, int(np.sum(np.isfinite(r)))))

    
    hits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, r in clipped_ranges.items():
        alpha = angles[name]
        xe = x + r * np.cos(yaw + alpha)
        ye = y + r * np.sin(yaw + alpha)
        valid = np.isfinite(r)
        xe[~valid] = np.nan
        ye[~valid] = np.nan
        hits[name] = (xe, ye)

    
    all_xe = np.concatenate([v[0] for v in hits.values()])
    all_ye = np.concatenate([v[1] for v in hits.values()])
    valid_all = np.isfinite(all_xe) & np.isfinite(all_ye)
    if np.any(valid_all):
        pad = 0.15
        xlims = (float(np.nanmin(all_xe[valid_all]) - pad),
                 float(np.nanmax(all_xe[valid_all]) + pad))
        ylims = (float(np.nanmin(all_ye[valid_all]) - pad),
                 float(np.nanmax(all_ye[valid_all]) + pad))
    else:
        pad = 0.15
        xlims = (float(np.nanmin(x) - pad), float(np.nanmax(x) + pad))
        ylims = (float(np.nanmin(y) - pad), float(np.nanmax(y) + pad))

    
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True)
    for name, (xe, ye) in hits.items():
        ax1.scatter(xe, ye, s=2, label=f"{name.replace('_', ' ').title()} hits")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("Maze reconstruction (hits only)")
    ax1.set_xlim(xlims)
    ax1.set_ylim(ylims)
    ax1.legend(loc="best", markerscale=4, frameon=True)
    png_hits = out_dir / f"{base}_maze_hits.png"
    fig1.savefig(png_hits, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    
    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111)
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True)
    ax2.plot(x, y, "-", linewidth=1.0, label="Path")

    
    xe_front, ye_front = hits["front"]
    first_ray = True
    for i in range(0, len(x), ray_stride):
        if np.isfinite(clipped_ranges["front"][i]):
            if first_ray:
                ax2.plot(
                    [x[i], xe_front[i]], [y[i], ye_front[i]],
                    "-", linewidth=0.4, label="Rays"
                )
                first_ray = False
            else:
                ax2.plot(
                    [x[i], xe_front[i]], [y[i], ye_front[i]],
                    "-", linewidth=0.4
                )

    
    for name, (xe, ye) in hits.items():
        ax2.plot(
            xe, ye, ".", markersize=2, linestyle="None",
            label=f"{name.replace('_', ' ').title()} hits"
        )

    if enable_quiver:
        idx = np.arange(0, len(x), quiver_stride)
        u = np.cos(yaw[idx])
        v = np.sin(yaw[idx])
        ax2.quiver(
            x[idx], y[idx], u, v,
            angles="xy", scale_units="xy",
            scale=10, width=0.0025
        )

    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("y [m]")
    ax2.set_title("Maze reconstruction (path + rays + hits)")
    ax2.set_xlim(xlims)
    ax2.set_ylim(ylims)
    ax2.legend(loc="best", markerscale=4, frameon=True)
    png_full = out_dir / f"{base}_maze_full.png"
    fig2.savefig(png_full, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    
    png_density = None
    png_edges = None
    png_lines = None
    png_overlay = None

    need_density_array = (make_density or make_edges or make_lines) and np.any(valid_all)
    if need_density_array:
        x_bins = int(max(10, math.ceil((xlims[1] - xlims[0]) / density_cell_size)))
        y_bins = int(max(10, math.ceil((ylims[1] - ylims[0]) / density_cell_size)))
        H, xedges, yedges = np.histogram2d(
            all_xe[valid_all], all_ye[valid_all],
            bins=[x_bins, y_bins],
            range=[[xlims[0], xlims[1]], [ylims[0], ylims[1]]],
        )

        
        if make_density:
            fig3 = plt.figure()
            ax3 = fig3.add_subplot(111)
            ax3.set_aspect("equal", adjustable="box")
            ax3.imshow(
                H.T,
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                origin="lower",
                interpolation="nearest",
            )
            ax3.set_xlabel("x [m]")
            ax3.set_ylabel("y [m]")
            ax3.set_title("Hit density heatmap (2D histogram)")
            ax3.grid(True)
            ax3.set_xlim(xlims)
            ax3.set_ylim(ylims)
            png_density = out_dir / f"{base}_maze_density.png"
            fig3.savefig(png_density, dpi=300, bbox_inches="tight")
            plt.close(fig3)

        
        edges = None
        if make_edges or make_lines:
            if not HAVE_SKIMAGE:
                print("[INFO] scikit-image not found; using Sobel fallback for edges. "
                      "Install with `pip install scikit-image` for full Canny + Hough.")
            edges = _edges_from_density(
                H, sigma=canny_sigma, low=canny_low, high=canny_high
            )

            
            if morph_close and HAVE_SKIMAGE and binary_closing is not None and disk is not None:
                r = max(1, int(morph_radius))
                se = disk(r)
                edges = binary_closing(edges, se)
            elif morph_close and not HAVE_SKIMAGE:
                print("[INFO] morph_close requested but scikit-image morphology not available; skipping closing.")

        
        if make_edges and edges is not None:
            fig4 = plt.figure()
            ax4 = fig4.add_subplot(111)
            ax4.set_aspect("equal", adjustable="box")
            ax4.imshow(
                edges.T.astype(float),
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                origin="lower",
                interpolation="nearest",
            )
            ax4.set_xlabel("x [m]")
            ax4.set_ylabel("y [m]")
            title = "Canny edges on density" if HAVE_SKIMAGE else "Sobel edges on density"
            ax4.set_title(title)
            ax4.grid(True)
            ax4.set_xlim(xlims)
            ax4.set_ylim(ylims)
            png_edges = out_dir / f"{base}_maze_edges.png"
            fig4.savefig(png_edges, dpi=300, bbox_inches="tight")
            plt.close(fig4)

        
        if make_lines and edges is not None and HAVE_SKIMAGE and probabilistic_hough_line is not None:
            
            edges_img = edges.T  
            ny, nx = edges_img.shape
            x_centers = 0.5 * (xedges[:-1] + xedges[1:])
            y_centers = 0.5 * (yedges[:-1] + yedges[1:])

            lines = probabilistic_hough_line(
                edges_img,
                threshold=10,
                line_length=hough_length,
                line_gap=hough_gap,
            )

            
            fig5 = plt.figure()
            ax5 = fig5.add_subplot(111)
            ax5.set_aspect("equal", adjustable="box")
            ax5.grid(True)
            for (x0, y0), (x1, y1) in lines:
                ax5.plot(
                    [x_centers[x0], x_centers[x1]],
                    [y_centers[y0], y_centers[y1]],
                    "-", linewidth=2.0,
                )
            ax5.set_xlabel("x [m]")
            ax5.set_ylabel("y [m]")
            ax5.set_title("Hough line fit to walls")
            ax5.set_xlim(xlims)
            ax5.set_ylim(ylims)
            png_lines = out_dir / f"{base}_maze_lines.png"
            fig5.savefig(png_lines, dpi=300, bbox_inches="tight")
            plt.close(fig5)

            
            fig6 = plt.figure()
            ax6 = fig6.add_subplot(111)
            ax6.set_aspect("equal", adjustable="box")
            ax6.grid(True)

            
            ax6.imshow(
                H.T,
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                origin="lower",
                interpolation="nearest",
            )

            
            for (x0, y0), (x1, y1) in lines:
                ax6.plot(
                    [x_centers[x0], x_centers[x1]],
                    [y_centers[y0], y_centers[y1]],
                    "-", linewidth=2.0,
                )

            ax6.set_xlabel("x [m]")
            ax6.set_ylabel("y [m]")
            ax6.set_title("Hough lines over density")
            ax6.set_xlim(xlims)
            ax6.set_ylim(ylims)
            png_overlay = out_dir / f"{base}_maze_edges_lines.png"
            fig6.savefig(png_overlay, dpi=300, bbox_inches="tight")
            plt.close(fig6)

        elif make_lines and not HAVE_SKIMAGE:
            print("[INFO] Cannot compute Hough lines: scikit-image not installed.")

    
    csv_hits = None
    if export_hits_csv:
        rows = []
        for name, (xe, ye) in hits.items():
            m = np.isfinite(xe) & np.isfinite(ye)
            rows.append(pd.DataFrame({"sensor": name, "xe": xe[m], "ye": ye[m]}))
        out_df = pd.concat(rows, ignore_index=True)
        csv_hits = out_dir / f"{base}_maze_hits_points.csv"
        out_df.to_csv(csv_hits, index=False)

    
    print("Per-sensor robust clipping (95th percentile of non-saturated):")
    for name, q95, clip, n_valid in clip_table:
        print(f"  {name:12s} q95={q95:6.3f} m, clip={clip:6.3f} m, kept={n_valid} hits")
    print("\nSaved:")
    print("  hits-only map      :", png_hits)
    print("  path+rays+hits     :", png_full)
    if png_density:
        print("  density heatmap    :", png_density)
    if png_edges:
        print("  edges (Canny/Sobel):", png_edges)
    if png_lines:
        print("  Hough lines        :", png_lines)
    if png_overlay:
        print("  Hough over density :", png_overlay)
    if csv_hits:
        print("  hit endpoints CSV  :", csv_hits)

    return (
        str(png_hits),
        str(png_full),
        (str(png_density) if png_density else None),
        (str(csv_hits) if csv_hits else None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot maze maps from pose + ultrasonic CSV."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        help="Path to CSV (default: data/teleop/labels_cam128_final2.csv)",
    )
    parser.add_argument("--no-density", action="store_true", help="Disable density heatmap")
    parser.add_argument("--no-edges", action="store_true", help="Disable edges on density (enabled by default)")
    parser.add_argument("--no-lines", action="store_true", help="Disable Hough line extraction")
    parser.add_argument(
        "--canny-sigma",
        type=float,
        default=1.0,
        help="Gaussian/Canny sigma (in density-grid pixels)",
    )
    parser.add_argument(
        "--canny-low",
        type=float,
        default=None,
        help="Canny low threshold in [0,1] (auto if omitted)",
    )
    parser.add_argument(
        "--canny-high",
        type=float,
        default=None,
        help="Canny high threshold in [0,1] (auto if omitted)",
    )
    parser.add_argument(
        "--hough-length",
        type=int,
        default=15,
        help="Min Hough line length in pixels",
    )
    parser.add_argument(
        "--hough-gap",
        type=int,
        default=3,
        help="Max allowed gap between segments in pixels",
    )
    parser.add_argument(
        "--forward-only",
        action="store_true",
        help="Use only rows where action/label looks like 'forward' (if such a column exists)",
    )
    parser.add_argument(
        "--no-morph",
        action="store_true",
        help="Disable morphological closing on edges before Hough",
    )
    parser.add_argument(
        "--morph-radius",
        type=int,
        default=1,
        help="Radius (in pixels) for binary closing of edges (if enabled)",
    )

    args = parser.parse_args()

    
    if args.csv:
        csv_path = Path(args.csv).resolve()
    else:
        
        repository = Path(__file__).resolve().parents[2]
        csv_path = repository / "data" / "teleop" / "labels_cam128_final2.csv"

    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        print("  python scripts/mapping/reconstruct_maze_from_csv.py data/teleop/labels_cam128_final2.csv")
        raise SystemExit(2)

    plot_maze_from_csv(
        csv_path=str(csv_path),
        ray_stride=25,
        enable_quiver=True,
        quiver_stride=150,
        make_density=(not args.no_density),
        density_cell_size=0.05,
        export_hits_csv=True,
        make_edges=(not args.no_edges),
        canny_sigma=args.canny_sigma,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        make_lines=(not args.no_lines),
        hough_length=args.hough_length,
        hough_gap=args.hough_gap,
        forward_only=args.forward_only,
        morph_close=(not args.no_morph),
        morph_radius=args.morph_radius,
    )




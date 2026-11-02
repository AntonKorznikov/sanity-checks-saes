"""
Plotting script for feature density histograms from core evaluations.

This script reads core evaluation JSON files and generates histograms showing
the distribution of feature densities (activation frequencies) across SAE features.

Feature density is the fraction of tokens on which each feature is active.
Analyzing the density distribution helps understand:
- Dead features (never or rarely active)
- Highly active features (potentially polysemantic)
- Overall feature utilization

Usage:
    python plot_core_feature_density_hists.py \\
        --core-dir eval_results/core \\
        --out-dir eval_results/core_feature_density_hists
"""

import argparse
import glob
import os
import re
from typing import List

import numpy as np
import matplotlib.pyplot as plt


def fast_extract_feature_densities(core_json_path: str) -> List[float]:
    """
    Extract all `feature_density` values from a (potentially huge) SAEBench core JSON.

    We avoid json.load() to keep memory usage low; core outputs can be extremely large.
    """
    densities: List[float] = []
    pat = re.compile(r'"feature_density"\s*:\s*([-0-9.eE+]+)')
    with open(core_json_path, "r") as f:
        for line in f:
            if "feature_density" not in line:
                continue
            for m in pat.finditer(line):
                try:
                    densities.append(float(m.group(1)))
                except ValueError:
                    continue
    return densities


def plot_log10_hist(
    densities: List[float],
    out_path: str,
    *,
    title: str,
    min_freq: float = 1e-7,
    bins: int = 40,
    x_min: float | None = None,
    x_max: float | None = None,
    color: str = "#4c78a8",
    dead_pct: float | None = None,
) -> None:
    arr = np.asarray(densities, dtype=float)
    arr = arr[np.isfinite(arr)]

    # Feature densities are proportions in [0, 1]. Clamp to a minimum to make log10 defined.
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.maximum(arr, float(min_freq))
    log10_vals = np.log10(arr)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(log10_vals, bins=bins, color=color, alpha=0.9)
    ax.set_xlabel("log10(feature_density)")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(alpha=0.3, linestyle="--")

    if dead_pct is not None:
        ax.text(
            0.02,
            0.98,
            f"% of dead features: {dead_pct:.2f}%",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )

    if x_min is not None or x_max is not None:
        ax.set_xlim(
            x_min if x_min is not None else ax.get_xlim()[0],
            x_max if x_max is not None else ax.get_xlim()[1],
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-SAE histograms of feature activation frequency (feature_density) "
            "from SAEBench core eval JSONs (no recomputation)."
        )
    )
    parser.add_argument(
        "--core-dir",
        type=str,
        default="eval_results/core",
        help="Directory containing *_custom_sae_eval_results.json core outputs.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="*_custom_sae_eval_results.json",
        help="Glob to select which core JSONs to plot within --core-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="eval_results/core_feature_density_hists",
        help="Directory to save histogram PNGs.",
    )
    parser.add_argument(
        "--min-freq",
        type=float,
        default=1e-7,
        help="Clamp feature_density to at least this value before taking log10.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=40,
        help="Number of histogram bins.",
    )
    parser.add_argument(
        "--dead-threshold",
        type=float,
        default=1e-6,
        help="A feature is considered dead if feature_density <= this threshold.",
    )
    parser.add_argument(
        "--x-min",
        type=float,
        default=-7,
        help="Optional x-axis minimum (log10 space).",
    )
    parser.add_argument(
        "--x-max",
        type=float,
        default=0,
        help="Optional x-axis maximum (log10 space).",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.core_dir, args.glob)))
    print(f"Found {len(paths)} core JSONs under {args.core_dir} matching {args.glob!r}")

    for p in paths:
        run_id = os.path.basename(p).replace("_custom_sae_eval_results.json", "")
        densities = fast_extract_feature_densities(p)
        if not densities:
            print(f"[skip] {run_id}: no feature_density values found")
            continue

        # Compute dead-feature percentage from raw densities (before clamping to min_freq)
        raw = np.asarray(densities, dtype=float)
        raw = raw[np.isfinite(raw)]
        raw = np.clip(raw, 0.0, 1.0)
        dead_pct = float(np.mean(raw <= float(args.dead_threshold)) * 100.0) if raw.size else float("nan")

        # Match toy_sae palette conventions:
        # - BTK: light blue (#5EA1FF)
        # - JPR: light red/orange (#FF765E)
        # - ReLU: green (#2ca02c)
        # - TopK: blue (fallback to a distinct blue)
        if "_btk_" in run_id:
            color = "#5EA1FF"
        elif "_jpr_" in run_id:
            color = "#FF765E"
        elif "_tk_" in run_id:
            color = "#5EA1FF"
        elif "relu" in run_id:
            color = "#2ca02c"
        else:
            color = "#4c78a8"

        out_path = os.path.join(args.out_dir, f"{run_id}_feature_density_log10_hist.png")
        title = f"{run_id}\nfeature_density histogram (log10)"
        plot_log10_hist(
            densities,
            out_path,
            title=title,
            min_freq=args.min_freq,
            bins=args.bins,
            x_min=args.x_min,
            x_max=args.x_max,
            color=color,
            dead_pct=dead_pct,
        )
        print(f"[ok] {run_id}: n={len(densities)} -> {out_path}")


if __name__ == "__main__":
    main()



import os
import json
import argparse
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt


def load_stats(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Plot histograms and scatter plots from feature_stats.json")
    parser.add_argument("--stats", type=str, required=True, help="Path to feature_stats.json")
    parser.add_argument("--out_dir", type=str, default=None, help="Directory for PNG outputs")
    parser.add_argument("--bins", type=int, default=50)
    args = parser.parse_args()

    data = load_stats(args.stats)
    results = data["results"]

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.stats), "feature_plots")
    os.makedirs(out_dir, exist_ok=True)

    # Determine a common x-range for histograms if needed
    # Cosine sim is naturally in [-1,1]

    # For each metric, make a 1xN panel (N = number of SAEs)
    metrics = [
        ("cos_sim", "Cosine similarity (init vs final)", (-1.0, 1.0), False),
        ("activation_frequency", "Activation frequency (log10)", None, True),
        ("avg_active_magnitude", "Avg magnitude when active", None, False),
    ]

    labels = [f"{r.get('label', '')}\n(k={r.get('k', 'NA')})" for r in results]

    # Histograms
    for key, title, rng, log10_transform in metrics:
        n = len(results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
        axes = axes[0]
        for ax, r, label in zip(axes, results, labels):
            vals = np.asarray(r.get(key, []), dtype=float)
            if log10_transform:
                vals = np.log10(np.clip(vals, 1e-8, None))
            ax.hist(vals, bins=args.bins, range=rng, color="#1f77b4", alpha=0.85)
            ax.set_title(label)
            ax.set_xlabel(title)
            ax.set_ylabel("count")
        fig.suptitle(f"{title} — histograms")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig.savefig(os.path.join(out_dir, f"{key}_hist.png"), dpi=150)
        plt.close(fig)

    # Scatter plots: x = cos_sim, y = frequency / avg magnitude
    scatter_pairs = [
        ("activation_frequency", "Activation frequency (log10)", True),
        ("avg_active_magnitude", "Avg magnitude when active", False),
    ]
    for key, ytitle, log10_y in scatter_pairs:
        n = len(results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
        axes = axes[0]
        for ax, r, label in zip(axes, results, labels):
            x = np.asarray(r.get("cos_sim", []), dtype=float)
            y = np.asarray(r.get(key, []), dtype=float)
            if log10_y:
                y = np.log10(np.clip(y, 1e-8, None))
            m = min(len(x), len(y))
            x = x[:m]
            y = y[:m]
            ax.scatter(x, y, s=6, alpha=0.6)
            ax.set_title(label)
            ax.set_xlabel("Cosine similarity (init vs final)")
            ax.set_ylabel(ytitle)
        fig.suptitle(f"Scatter: cosine vs {ytitle}")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig.savefig(os.path.join(out_dir, f"cos_vs_{key}_scatter.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()



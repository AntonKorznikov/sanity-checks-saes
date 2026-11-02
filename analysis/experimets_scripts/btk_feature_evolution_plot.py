import argparse
import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch as t


def _maybe_set_style(style: str) -> None:
    """Set plotting style to match toy_sae conventions."""
    if style == "mpl":
        return
    if style != "seaborn":
        raise ValueError(f"Unsupported style: {style!r} (expected 'mpl' or 'seaborn')")
    try:
        import seaborn as sns  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            "Requested --style seaborn but seaborn is not available. "
            "Install it (e.g. `pip install seaborn`) or use --style mpl."
        ) from e

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        },
    )


def load_feature_metrics(path: str) -> Dict[str, t.Tensor]:
    data = t.load(path, map_location="cpu")
    required = ["activation_freq_a", "cos_to_B", "cos_init_to_ckpt"]
    for key in required:
        if key not in data:
            raise ValueError(f"Missing key '{key}' in metrics file {path}")
    return data


def _hist_1d(
    values: np.ndarray,
    xlabel: str,
    title: str,
    path: str,
    bins: int = 50,
    style: str = "mpl",
    color: str = "#5EA1FF",
):
    _maybe_set_style(style)
    mask = np.isfinite(values)
    vals = values[mask]
    if vals.size == 0:
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if style == "seaborn":
        import seaborn as sns  # type: ignore
        sns.histplot(
            vals,
            bins=bins,
            stat="count",
            ax=ax,
            color=color,
            alpha=1.0,
        )
    else:
        ax.hist(vals, bins=bins, color=color, alpha=1.0)
    
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Count of features", fontsize=14)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")
    
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _scatter_pair(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    path: str,
    log10_x: bool = False,
    log10_y: bool = False,
    style: str = "mpl",
    color: str = "#5EA1FF",
):
    _maybe_set_style(style)
    mask = np.isfinite(x) & np.isfinite(y)
    x_f = x[mask]
    y_f = y[mask]
    if log10_x:
        mask_x = x_f > 0
        x_f = x_f[mask_x]
        y_f = y_f[mask_x]
        x_f = np.log10(x_f)
    if log10_y:
        mask_y = y_f > 0
        x_f = x_f[mask_y]
        y_f = y_f[mask_y]
        y_f = np.log10(y_f)
    if x_f.size == 0:
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if style == "seaborn":
        import seaborn as sns  # type: ignore
        sns.scatterplot(
            x=x_f,
            y=y_f,
            s=5,
            alpha=0.8,
            color=color,
            edgecolor=None,
            ax=ax,
            legend=False,
        )
    else:
        ax.scatter(x_f, y_f, s=5, alpha=0.8, color=color, edgecolors="none")
    
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")
    
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_feature_evolution(metrics_path: str, output_dir: str, style: str = "mpl", color: str = "#5EA1FF") -> None:
    os.makedirs(output_dir, exist_ok=True)
    data = load_feature_metrics(metrics_path)

    activation_freq = data["activation_freq_a"].cpu().numpy()
    cos_to_B = data["cos_to_B"].cpu().numpy()
    cos_init_to_ckpt = data["cos_init_to_ckpt"].cpu().numpy()

    # Histograms
    _hist_1d(
        np.log10(activation_freq[activation_freq > 0]),
        xlabel="log10(activation frequency of A)",
        title="Histogram of log10 activation frequency (A)",
        path=os.path.join(output_dir, "hist_activation_freq_A.png"),
        style=style,
        color=color,
    )
    _hist_1d(
        cos_to_B,
        xlabel="cos(A feature, closest B feature)",
        title="Histogram of cosine similarity to closest B feature",
        path=os.path.join(output_dir, "hist_cos_to_B.png"),
        style=style,
        color=color,
    )
    _hist_1d(
        cos_init_to_ckpt,
        xlabel="cos(init, first checkpoint)",
        title="Histogram of cosine(init, first checkpoint) per feature",
        path=os.path.join(output_dir, "hist_cos_init_to_ckpt.png"),
        style=style,
        color=color,
    )

    # Pairwise scatter plots
    _scatter_pair(
        activation_freq,
        cos_to_B,
        xlabel="log10(activation frequency of A)",
        ylabel="cos(A feature, closest B feature)",
        title="log10(freq_A) vs cos to closest B feature",
        path=os.path.join(output_dir, "scatter_logfreqA_vs_cos_to_B.png"),
        log10_x=True,
        style=style,
        color=color,
    )
    _scatter_pair(
        activation_freq,
        cos_init_to_ckpt,
        xlabel="log10(activation frequency of A)",
        ylabel="cos(init, first checkpoint)",
        title="log10(freq_A) vs cos(init, first checkpoint)",
        path=os.path.join(output_dir, "scatter_logfreqA_vs_cos_init_to_ckpt.png"),
        log10_x=True,
        style=style,
        color=color,
    )
    _scatter_pair(
        cos_to_B,
        cos_init_to_ckpt,
        xlabel="cos(A feature, closest B feature)",
        ylabel="cos(init, first checkpoint)",
        title="cos to B vs cos(init, first checkpoint)",
        path=os.path.join(output_dir, "scatter_cos_to_B_vs_cos_init_to_ckpt.png"),
        style=style,
        color=color,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot feature evolution metrics for k=160 SAE."
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="btk_feature_evolution_metrics.pt",
        help="Path to the feature evolution metrics .pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="feature_evolution",
        help="Directory to save plots. Defaults to metrics directory.",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="mpl",
        choices=["mpl", "seaborn"],
        help="Plotting backend/style: 'mpl' (matplotlib) or 'seaborn' (seaborn theme + seaborn plotting).",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="#5EA1FF",
        help="Color for plots (default: BatchTopK blue #5EA1FF).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir is None:
        output_dir = os.path.dirname(args.metrics_path) or "."
    else:
        output_dir = args.output_dir

    plot_feature_evolution(
        metrics_path=args.metrics_path,
        output_dir=output_dir,
        style=args.style,
        color=args.color,
    )


if __name__ == "__main__":
    main()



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


def load_metrics(metrics_path: str) -> Dict[str, t.Tensor]:
    data = t.load(metrics_path, map_location="cpu")
    required_keys = [
        "activation_freq",
        "mean_activation",
        "p_top1_count",
        "p_top3_count",
        "p_top5_count",
        "p_top10_count",
        "mass_top1",
        "mass_top3",
        "mass_top5",
        "mass_top10",
    ]
    for key in required_keys:
        if key not in data:
            raise ValueError(f"Missing required key '{key}' in metrics file.")
    return data


def _scatter_metric_vs_prob(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    path: str,
    log10_x: bool = True,
    style: str = "mpl",
    color: str = "#5EA1FF",
) -> None:
    _maybe_set_style(style)
    mask = np.isfinite(y_raw)
    if log10_x:
        mask &= x_raw > 0
    x_f = x_raw[mask]
    y_f = y_raw[mask]
    if x_f.size == 0:
        return
    if log10_x:
        x_f = np.log10(x_f)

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
    
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")
    
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _hist_metric(
    y_raw: np.ndarray,
    xlabel: str,
    title: str,
    path: str,
    bins: int = 50,
    value_range=None,
    style: str = "mpl",
    color: str = "#5EA1FF",
) -> None:
    _maybe_set_style(style)
    mask = np.isfinite(y_raw)
    y_f = y_raw[mask]
    if y_f.size == 0:
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if style == "seaborn":
        import seaborn as sns  # type: ignore
        sns.histplot(
            y_f,
            bins=bins,
            binrange=value_range,
            stat="count",
            ax=ax,
            color=color,
            alpha=1.0,
        )
    else:
        ax.hist(y_f, bins=bins, range=value_range, color=color, alpha=1.0)
    
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Count of features", fontsize=14)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")
    
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_metrics(metrics_path: str, output_dir: str, style: str = "mpl", color: str = "#5EA1FF") -> None:
    os.makedirs(output_dir, exist_ok=True)
    data = load_metrics(metrics_path)

    activation_freq: t.Tensor = data["activation_freq"]
    mean_activation: t.Tensor = data["mean_activation"]

    # Convert to numpy
    freq_np = activation_freq.cpu().numpy()
    mean_np = mean_activation.cpu().numpy()

    # Common histograms of activation frequency and mean activation (log10)
    _hist_metric(
        np.log10(freq_np[freq_np > 0]),
        xlabel="log10(activation frequency)",
        title="Histogram of log10 activation frequency",
        path=os.path.join(output_dir, "hist_activation_freq.png"),
        style=style,
        color=color,
    )
    _hist_metric(
        np.log10(mean_np[mean_np > 0]),
        xlabel="log10(mean activation)",
        title="Histogram of log10 mean activation",
        path=os.path.join(output_dir, "hist_mean_activation.png"),
        style=style,
        color=color,
    )

    # Top-K metrics
    Ks = [1, 3, 5, 10]
    p_top_count_np = {
        1: data["p_top1_count"].cpu().numpy(),
        3: data["p_top3_count"].cpu().numpy(),
        5: data["p_top5_count"].cpu().numpy(),
        10: data["p_top10_count"].cpu().numpy(),
    }
    mass_top_np = {
        1: data["mass_top1"].cpu().numpy(),
        3: data["mass_top3"].cpu().numpy(),
        5: data["mass_top5"].cpu().numpy(),
        10: data["mass_top10"].cpu().numpy(),
    }

    for k in Ks:
        p_k = p_top_count_np[k]
        m_k = mass_top_np[k]

        # Histograms of probabilities / mass fractions
        _hist_metric(
            p_k,
            xlabel=f"P(top-{k} tokens | feature active) (count-based)",
            title=f"Histogram of top-{k} count-based selectivity",
            path=os.path.join(output_dir, f"hist_p_top{k}_count.png"),
            value_range=(0.0, 1.0),
            style=style,
            color=color,
        )
        _hist_metric(
            m_k,
            xlabel=f"Mass fraction on top-{k} tokens (activation-based)",
            title=f"Histogram of top-{k} mass selectivity",
            path=os.path.join(output_dir, f"hist_mass_top{k}.png"),
            value_range=(0.0, 1.0),
            style=style,
            color=color,
        )

        # Scatter plots vs activation frequency
        _scatter_metric_vs_prob(
            x_raw=freq_np,
            y_raw=p_k,
            x_label="log10(activation frequency)",
            y_label=f"P(top-{k} tokens | feature active) (count-based)",
            title=f"log10(freq) vs top-{k} count-based selectivity",
            path=os.path.join(output_dir, f"scatter_logfreq_vs_p_top{k}_count.png"),
            log10_x=True,
            style=style,
            color=color,
        )
        _scatter_metric_vs_prob(
            x_raw=freq_np,
            y_raw=m_k,
            x_label="log10(activation frequency)",
            y_label=f"Mass fraction on top-{k} tokens",
            title=f"log10(freq) vs top-{k} mass selectivity",
            path=os.path.join(output_dir, f"scatter_logfreq_vs_mass_top{k}.png"),
            log10_x=True,
            style=style,
            color=color,
        )

        # Scatter plots vs mean activation
        _scatter_metric_vs_prob(
            x_raw=mean_np,
            y_raw=p_k,
            x_label="log10(mean activation)",
            y_label=f"P(top-{k} tokens | feature active) (count-based)",
            title=f"log10(mean activation) vs top-{k} count-based selectivity",
            path=os.path.join(
                output_dir, f"scatter_logmean_vs_p_top{k}_count.png"
            ),
            log10_x=True,
            style=style,
            color=color,
        )
        _scatter_metric_vs_prob(
            x_raw=mean_np,
            y_raw=m_k,
            x_label="log10(mean activation)",
            y_label=f"Mass fraction on top-{k} tokens",
            title=f"log10(mean activation) vs top-{k} mass selectivity",
            path=os.path.join(output_dir, f"scatter_logmean_vs_mass_top{k}.png"),
            log10_x=True,
            style=style,
            color=color,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot OpenWebText metrics for JPR BatchTopK SAE."
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="btk_openwebtext_metrics/btk_openwebtext_metrics.pt",
        help="Path to the saved metrics .pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots. Defaults to the metrics directory.",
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
    metrics_path = args.metrics_path
    if args.output_dir is None:
        output_dir = os.path.dirname(metrics_path) or "."
    else:
        output_dir = args.output_dir

    plot_metrics(
        metrics_path=metrics_path,
        output_dir=output_dir,
        style=args.style,
        color=args.color,
    )


if __name__ == "__main__":
    main()



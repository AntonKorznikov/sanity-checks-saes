import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from statistics import NormalDist

# Allow running as a script: `python toy_sae/plot_all_alignment.py`
# while still supporting absolute imports like `from toy_sae...`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from toy_sae.data import ensure_dir
from toy_sae.plot_batch_topk_alignment import (
    load_gt_and_probs,
    find_checkpoint,
    load_decoder_weights,
    compute_max_cosine_per_gt,
    plot_histogram,
    plot_scatter,
)
from toy_sae.train import build_sae_config, build_sae_from_config


def compute_feature_recovery_stats(
    max_cos: torch.Tensor,
    threshold: float = 0.8,
) -> dict:
    """
    Compute statistics about feature recovery based on cosine similarity.
    
    Returns a dict with:
    - threshold: the cos-sim threshold used
    - n_features: total number of ground truth features
    - n_recovered: number of features with max cos-sim > threshold
    - proportion_recovered: fraction of features recovered
    - mean_cos_sim: mean max cosine similarity across all features
    - median_cos_sim: median max cosine similarity
    """
    max_cos_np = max_cos.detach().cpu().numpy()
    n_features = len(max_cos_np)
    n_recovered = int((max_cos_np > threshold).sum())
    proportion_recovered = n_recovered / n_features if n_features > 0 else 0.0
    
    return {
        "threshold": threshold,
        "n_features": n_features,
        "n_recovered": n_recovered,
        "proportion_recovered": proportion_recovered,
        "mean_cos_sim": float(np.mean(max_cos_np)),
        "median_cos_sim": float(np.median(max_cos_np)),
    }


def _maybe_set_style(style: str) -> None:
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
            "axes.labelsize": 18,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        },
    )


def _find_event_files(run_dir: str) -> list[str]:
    tb_dir = os.path.join(run_dir, "tb")
    if not os.path.isdir(tb_dir):
        return []
    out: list[str] = []
    for name in os.listdir(tb_dir):
        if name.startswith("events.out.tfevents"):
            out.append(os.path.join(tb_dir, name))
    return sorted(out)


def _read_tb_scalar_series(event_path: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("tensorboard is required to read scalar history") from e

    acc = EventAccumulator(event_path, size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags().get("scalars", []):
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float64)
    evs = acc.Scalars(tag)
    steps = np.asarray([e.step for e in evs], dtype=np.int64)
    vals = np.asarray([e.value for e in evs], dtype=np.float64)
    return steps, vals


def compute_mean_ci90_from_tb_history(
    run_dir: str,
    *,
    tag: str,
    last_n: int = 1000,
    confidence: float = 0.999,
    min_points: int = 5,
) -> Optional[tuple[float, float, float, int]]:
    """
    Compute mean and CI from the last N points of a TensorBoard scalar history.

    Returns (mean, ci_low, ci_high, n_points) or None if no scalar data found.
    CI is normal-approx: mean ± z * (std / sqrt(n)).
    """
    event_files = _find_event_files(run_dir)
    if not event_files:
        return None

    step_to_val: dict[int, float] = {}
    for ev_path in event_files:
        steps, vals = _read_tb_scalar_series(ev_path, tag)
        for s, v in zip(steps.tolist(), vals.tolist()):
            step_to_val[int(s)] = float(v)
    if not step_to_val:
        return None

    # Sort by step and take the last-N window.
    items = sorted(step_to_val.items(), key=lambda kv: kv[0])
    vals_arr = np.asarray([v for _s, v in items], dtype=np.float64)
    n_total = int(vals_arr.size)
    if n_total == 0:
        return None

    use_n = max(min_points, int(last_n))
    tail = vals_arr[-min(n_total, use_n) :]
    tail = tail[np.isfinite(tail)]
    n = int(tail.size)
    if n == 0:
        return None

    mean = float(np.mean(tail))
    if n < 2:
        return mean, mean, mean, n

    std = float(np.std(tail, ddof=1))
    conf = float(confidence)
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must be in (0,1), got {confidence!r}")
    alpha = 1.0 - conf
    z = float(NormalDist().inv_cdf(1.0 - alpha / 2.0))
    half = z * (std / np.sqrt(n))
    return mean, mean - half, mean + half, n


def get_default_run_dirs(
    base_run_dir: str,
    sae_types: List[str],
    data_variants: List[str],
    seed: int,
    unit_coef: bool,
) -> List[tuple[str, str, bool, str]]:
    combos = []
    for sae_type in sae_types:
        for data_variant in data_variants:
            run_dir = os.path.join(base_run_dir, sae_type, data_variant, f"unit_coef_{unit_coef}", f"seed_{seed}")
            combos.append((sae_type, data_variant, unit_coef, run_dir))
    return combos


def compute_random_init_baseline(
    run_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    gt_dict: torch.Tensor,
) -> Optional[float]:
    """
    Compute mean max cosine(gt_feature, random SAE latent) using a freshly
    initialized SAE with the same config as the trained run.

    This approximates the alignment you'd get from random latents ("init SAE").
    """
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path):
        return None

    with open(config_path, "r") as f:
        cfg_json = json.load(f)

    # Rebuild the SAE config used at training time
    sae_cfg = build_sae_config(
        act_size=int(cfg_json["act_size"]),
        dict_size=int(cfg_json["dict_size"]),
        top_k=int(cfg_json["k"]),
        device=cfg_json["device"],
        seed=int(cfg_json["seed"]),
        dtype=dtype,
        sae_type=cfg_json["sae_type"],
        bandwidth=float(cfg_json["bandwidth"]),
        target_l0=float(cfg_json["target_l0"]),
        l1_coeff=float(cfg_json["l1_coeff"]),
    )

    sae_init = build_sae_from_config(sae_cfg)
    sae_init.to(device=device, dtype=dtype)
    W_dec_init = sae_init.W_dec

    max_cos_init = compute_max_cosine_per_gt(gt_dict, W_dec_init)
    return float(max_cos_init.mean().item())


def _paired_out_dir(base_run_dir: str, data_variant: str, unit_coef: bool, seed: int) -> str:
    return os.path.join(
        base_run_dir,
        "paired_plots",
        data_variant,
        f"unit_coef_{unit_coef}",
        f"seed_{seed}",
    )


def plot_paired_histogram_btk_jpr(
    *,
    max_cos_btk: torch.Tensor,
    max_cos_jpr: torch.Tensor,
    out_path: str,
    btk_color: str,
    jpr_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_jpr: Optional[tuple[float, float, float, int]] = None,
) -> None:
    _maybe_set_style(style)
    # 3 panels: EVR bar chart (left) + BTK hist + JPR hist.
    # Slightly taller than wide-per-panel so bars + histograms don't look square.
    fig = plt.figure(figsize=(12, 5))
    # Use a nested GridSpec so we can have:
    # - a larger gap between EVR bars and the histogram group (no overlap)
    # - a much smaller gap between the two histograms (compact)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_btk = fig.add_subplot(inner[0, 0])
    ax_jpr = fig.add_subplot(inner[0, 1], sharey=ax_btk)

    # Left: explained variance bar chart (two bars) with 90% CI error bars.
    if evr_btk is not None and evr_jpr is not None:
        mean_btk, lo_btk, hi_btk, _n_btk = evr_btk
        mean_jpr, lo_jpr, hi_jpr, _n_jpr = evr_jpr
        y = np.asarray([mean_btk, mean_jpr], dtype=float)
        yerr = np.asarray([[mean_btk - lo_btk, mean_jpr - lo_jpr], [hi_btk - mean_btk, hi_jpr - mean_jpr]], dtype=float)
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[btk_color, jpr_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["BatchTopK", "JumpReLU"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        # Annotate metric values above the CI caps.
        hi = np.asarray([hi_btk, hi_jpr], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(
                x,
                y_text,
                f"{y[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
    else:
        # If no EVR data found, keep an empty panel for consistent layout.
        ax_bar.axis("off")

    for ax, values, color in [
        (ax_btk, max_cos_btk.detach().cpu().numpy(), btk_color),
        (ax_jpr, max_cos_jpr.detach().cpu().numpy(), jpr_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        # Tiny right padding so the "1.0" tick isn't jammed against the edge.
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        # We'll add shared axis labels for the histogram pair below.
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    # Shared labels for the two histogram panels only (not the EVR bar chart).
    # We'll place them after layout is finalized so positions are correct.

    # Legend on the far right (figure-level).
    handles = [
        Patch(facecolor=btk_color, edgecolor="none", label="BatchTopK SAE"),
        Patch(facecolor=jpr_color, edgecolor="none", label="JumpReLU SAE"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    # Legend in the top-right of the right (JPR) subplot.
    ax_jpr.legend(handles=handles, loc="upper right", fontsize=11)
    fig.tight_layout()
    # More bottom margin so the bottom captions don't crowd x-ticks.
    fig.subplots_adjust(bottom=0.32)

    # Make histogram y-ticks identical, but show them only once (on the left histogram).
    yticks = ax_btk.get_yticks()
    ax_jpr.set_yticks(yticks)
    ax_jpr.tick_params(axis="y", left=False, labelleft=False)

    # Add shared histogram labels using the final axes positions.
    pos_l = ax_btk.get_position()
    pos_r = ax_jpr.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    # Symmetry: add a matching bottom label under the EVR bar chart panel.
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    # Put the shared y-label on the left histogram axis to avoid it drifting into
    # the EVR bar panel.
    ax_btk.set_ylabel("count", fontsize=15, labelpad=2)
    # Save at higher DPI so the figure is physically larger / higher-resolution when embedded.
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_scatter_btk_jpr(
    *,
    max_cos_btk: torch.Tensor,
    probs_btk: torch.Tensor,
    max_cos_jpr: torch.Tensor,
    probs_jpr: torch.Tensor,
    out_path: str,
    btk_color: str,
    jpr_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_jpr: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    _maybe_set_style(style)
    # 3 panels: EVR bar chart (left) + BTK scatter + JPR scatter.
    fig = plt.figure(figsize=(12, 5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_btk = fig.add_subplot(inner[0, 0])
    ax_jpr = fig.add_subplot(inner[0, 1], sharey=ax_btk)

    # Left: explained variance bar chart (two bars) with 99.9% CI error bars.
    if evr_btk is not None and evr_jpr is not None:
        mean_btk, lo_btk, hi_btk, _n_btk = evr_btk
        mean_jpr, lo_jpr, hi_jpr, _n_jpr = evr_jpr
        y = np.asarray([mean_btk, mean_jpr], dtype=float)
        yerr = np.asarray(
            [[mean_btk - lo_btk, mean_jpr - lo_jpr], [hi_btk - mean_btk, hi_jpr - mean_jpr]],
            dtype=float,
        )
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[btk_color, jpr_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["BatchTopK", "JumpReLU"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        # Annotate metric values above the CI caps.
        hi = np.asarray([hi_btk, hi_jpr], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(
                x,
                y_text,
                f"{y[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
    else:
        ax_bar.axis("off")

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_btk, max_cos_btk, _prep_y_log10(probs_btk), btk_color),
        (ax_jpr, max_cos_jpr, _prep_y_log10(probs_jpr), jpr_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    # One y-label for both scatter panels.
    ax_btk.set_ylabel("Activation freq (log10)", fontsize=15, labelpad=2)
    ax_btk.set_ylim(-6, -1)

    # Match y-ticks, show them only once (on the left scatter).
    yticks = ax_btk.get_yticks()
    ax_jpr.set_yticks(yticks)
    ax_jpr.tick_params(axis="y", left=False, labelleft=False)

    handles = [
        Patch(facecolor=btk_color, edgecolor="none", label="BatchTopK SAE"),
        Patch(facecolor=jpr_color, edgecolor="none", label="JumpReLU SAE"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    ax_jpr.legend(handles=handles, loc="lower right", fontsize=11)
    fig.tight_layout()

    # Bottom captions (same style as paired histogram).
    fig.subplots_adjust(bottom=0.32)
    pos_l = ax_btk.get_position()
    pos_r = ax_jpr.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    # Save at higher DPI so the figure is physically larger / higher-resolution when embedded.
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_histogram_btk_jpr_no_bars(
    *,
    max_cos_btk: torch.Tensor,
    max_cos_jpr: torch.Tensor,
    out_path: str,
    btk_color: str,
    jpr_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_jpr: Optional[tuple[float, float, float, int]] = None,
) -> None:
    """
    Paired histogram plot with only 2 panels (BatchTopK vs JumpReLU), no EVR bars.
    """
    _maybe_set_style(style)
    # Two square panels side-by-side, with a very small gap (no-bar version).
    # NOTE: with square box_aspect(1), figsize height must be large enough;
    # otherwise matplotlib shrinks each axes to keep it square, creating a big
    # *apparent* gap. (10,6) makes each panel truly square with minimal padding.
    fig, (ax_btk, ax_jpr) = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax in (ax_btk, ax_jpr):
        try:
            ax.set_box_aspect(1)  # matplotlib>=3.3
        except Exception:
            pass

    for ax, values, color in [
        (ax_btk, max_cos_btk.detach().cpu().numpy(), btk_color),
        (ax_jpr, max_cos_jpr.detach().cpu().numpy(), jpr_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    ax_btk.set_ylabel("count", fontsize=14, labelpad=2)
    # Show y-ticks only once (on the left), to avoid wasting horizontal space.
    yticks = ax_btk.get_yticks()
    ax_jpr.set_yticks(yticks)
    ax_jpr.tick_params(axis="y", left=False, labelleft=False)

    btk_legend = "BatchTopK SAE"
    jpr_legend = "JumpReLU SAE"
    if evr_btk is not None:
        btk_legend = f"BatchTopK SAE (Exp. Var. = {evr_btk[0]:.3f})"
    if evr_jpr is not None:
        jpr_legend = f"JumpReLU SAE (Exp. Var. = {evr_jpr[0]:.3f})"

    handles = [
        Patch(facecolor=btk_color, edgecolor="none", label=btk_legend),
        Patch(facecolor=jpr_color, edgecolor="none", label=jpr_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_jpr.legend(handles=handles, loc="upper right", fontsize=12)

    # Manual layout: tight_layout tends to re-inflate spacing with square box_aspect.
    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_btk.get_position()
    pos_r = ax_jpr.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_scatter_btk_jpr_no_bars(
    *,
    max_cos_btk: torch.Tensor,
    probs_btk: torch.Tensor,
    max_cos_jpr: torch.Tensor,
    probs_jpr: torch.Tensor,
    out_path: str,
    btk_color: str,
    jpr_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_jpr: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    """
    Paired scatter plot with only 2 panels (BatchTopK vs JumpReLU), no EVR bars.
    """
    _maybe_set_style(style)
    # Two square panels side-by-side, with a very small gap (no-bar version).
    # See note above re: square panels and apparent gaps.
    fig, (ax_btk, ax_jpr) = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax in (ax_btk, ax_jpr):
        try:
            ax.set_box_aspect(1)  # matplotlib>=3.3
        except Exception:
            pass

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_btk, max_cos_btk, _prep_y_log10(probs_btk), btk_color),
        (ax_jpr, max_cos_jpr, _prep_y_log10(probs_jpr), jpr_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    # One y-label for both scatter panels.
    ax_btk.set_ylabel("Activation freq (log10)", fontsize=14, labelpad=2)
    ax_btk.set_ylim(-6, -1)

    yticks = ax_btk.get_yticks()
    ax_jpr.set_yticks(yticks)
    ax_jpr.tick_params(axis="y", left=False, labelleft=False)

    btk_legend = "BatchTopK SAE"
    jpr_legend = "JumpReLU SAE"
    if evr_btk is not None:
        btk_legend = f"BatchTopK SAE (Exp. Var. = {evr_btk[0]:.3f})"
    if evr_jpr is not None:
        jpr_legend = f"JumpReLU SAE (Exp. Var. = {evr_jpr[0]:.3f})"

    handles = [
        Patch(facecolor=btk_color, edgecolor="none", label=btk_legend),
        Patch(facecolor=jpr_color, edgecolor="none", label=jpr_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_jpr.legend(handles=handles, loc="lower right", fontsize=12)

    # Manual layout: tight_layout tends to re-inflate spacing with square box_aspect.
    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_btk.get_position()
    pos_r = ax_jpr.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_histogram_mat_ort(
    *,
    max_cos_mat: torch.Tensor,
    max_cos_ort: torch.Tensor,
    out_path: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
) -> None:
    _maybe_set_style(style)
    # 3 panels: EVR bar chart (left) + Matryoshka hist + ORT hist.
    fig = plt.figure(figsize=(12, 5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_mat = fig.add_subplot(inner[0, 0])
    ax_ort = fig.add_subplot(inner[0, 1], sharey=ax_mat)

    # Left: explained variance bar chart (two bars) with CI error bars.
    if evr_mat is not None and evr_ort is not None:
        mean_mat, lo_mat, hi_mat, _n_mat = evr_mat
        mean_ort, lo_ort, hi_ort, _n_ort = evr_ort
        y = np.asarray([mean_mat, mean_ort], dtype=float)
        yerr = np.asarray([[mean_mat - lo_mat, mean_ort - lo_ort], [hi_mat - mean_mat, hi_ort - mean_ort]], dtype=float)
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[mat_color, ort_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["Matryoshka", "ORT-SAE"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        # Annotate metric values above the CI caps.
        hi = np.asarray([hi_mat, hi_ort], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(
                x,
                y_text,
                f"{y[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
    else:
        ax_bar.axis("off")

    for ax, values, color in [
        (ax_mat, max_cos_mat.detach().cpu().numpy(), mat_color),
        (ax_ort, max_cos_ort.detach().cpu().numpy(), ort_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label="Matryoshka SAE"),
        Patch(facecolor=ort_color, edgecolor="none", label="ORT-SAE (0.01)"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    ax_ort.legend(handles=handles, loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.32)

    yticks = ax_mat.get_yticks()
    ax_ort.set_yticks(yticks)
    ax_ort.tick_params(axis="y", left=False, labelleft=False)

    pos_l = ax_mat.get_position()
    pos_r = ax_ort.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    ax_mat.set_ylabel("count", fontsize=15, labelpad=2)
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_histogram_mat_topk(
    *,
    max_cos_mat: torch.Tensor,
    max_cos_topk: torch.Tensor,
    out_path: str,
    mat_color: str,
    topk_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_topk: Optional[tuple[float, float, float, int]] = None,
) -> None:
    _maybe_set_style(style)
    # 3 panels: EVR bar chart (left) + Matryoshka hist + TopK hist.
    fig = plt.figure(figsize=(12, 5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_mat = fig.add_subplot(inner[0, 0])
    ax_topk = fig.add_subplot(inner[0, 1], sharey=ax_mat)

    # Left: explained variance bar chart (two bars) with CI error bars.
    if evr_mat is not None and evr_topk is not None:
        mean_mat, lo_mat, hi_mat, _n_mat = evr_mat
        mean_topk, lo_topk, hi_topk, _n_topk = evr_topk
        y = np.asarray([mean_mat, mean_topk], dtype=float)
        yerr = np.asarray(
            [[mean_mat - lo_mat, mean_topk - lo_topk], [hi_mat - mean_mat, hi_topk - mean_topk]],
            dtype=float,
        )
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[mat_color, topk_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["Matryoshka", "TopK"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        hi = np.asarray([hi_mat, hi_topk], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(x, y_text, f"{y[i]:.3f}", ha="center", va="bottom", fontsize=12)
    else:
        ax_bar.axis("off")

    for ax, values, color in [
        (ax_mat, max_cos_mat.detach().cpu().numpy(), mat_color),
        (ax_topk, max_cos_topk.detach().cpu().numpy(), topk_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label="Matryoshka SAE"),
        Patch(facecolor=topk_color, edgecolor="none", label="TopK SAE"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    ax_topk.legend(handles=handles, loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.32)

    yticks = ax_mat.get_yticks()
    ax_topk.set_yticks(yticks)
    ax_topk.tick_params(axis="y", left=False, labelleft=False)

    pos_l = ax_mat.get_position()
    pos_r = ax_topk.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    ax_mat.set_ylabel("count", fontsize=15, labelpad=2)
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_scatter_mat_ort(
    *,
    max_cos_mat: torch.Tensor,
    probs_mat: torch.Tensor,
    max_cos_ort: torch.Tensor,
    probs_ort: torch.Tensor,
    out_path: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    _maybe_set_style(style)
    fig = plt.figure(figsize=(12, 5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_mat = fig.add_subplot(inner[0, 0])
    ax_ort = fig.add_subplot(inner[0, 1], sharey=ax_mat)

    if evr_mat is not None and evr_ort is not None:
        mean_mat, lo_mat, hi_mat, _n_mat = evr_mat
        mean_ort, lo_ort, hi_ort, _n_ort = evr_ort
        y = np.asarray([mean_mat, mean_ort], dtype=float)
        yerr = np.asarray(
            [[mean_mat - lo_mat, mean_ort - lo_ort], [hi_mat - mean_mat, hi_ort - mean_ort]],
            dtype=float,
        )
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[mat_color, ort_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["Matryoshka", "ORT-SAE"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        hi = np.asarray([hi_mat, hi_ort], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(
                x,
                y_text,
                f"{y[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
    else:
        ax_bar.axis("off")

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_mat, max_cos_mat, _prep_y_log10(probs_mat), mat_color),
        (ax_ort, max_cos_ort, _prep_y_log10(probs_ort), ort_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    ax_mat.set_ylabel("Activation freq (log10)", fontsize=15, labelpad=2)
    ax_mat.set_ylim(-6, -1)

    yticks = ax_mat.get_yticks()
    ax_ort.set_yticks(yticks)
    ax_ort.tick_params(axis="y", left=False, labelleft=False)

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label="Matryoshka SAE"),
        Patch(facecolor=ort_color, edgecolor="none", label="ORT-SAE (0.01)"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    ax_ort.legend(handles=handles, loc="lower right", fontsize=11)
    fig.tight_layout()

    fig.subplots_adjust(bottom=0.32)
    pos_l = ax_mat.get_position()
    pos_r = ax_ort.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_scatter_mat_topk(
    *,
    max_cos_mat: torch.Tensor,
    probs_mat: torch.Tensor,
    max_cos_topk: torch.Tensor,
    probs_topk: torch.Tensor,
    out_path: str,
    mat_color: str,
    topk_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_topk: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    _maybe_set_style(style)
    fig = plt.figure(figsize=(12, 5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 3.2], wspace=0.24)
    inner = outer[0, 1].subgridspec(1, 2, wspace=0.04)
    ax_bar = fig.add_subplot(outer[0, 0])
    ax_mat = fig.add_subplot(inner[0, 0])
    ax_topk = fig.add_subplot(inner[0, 1], sharey=ax_mat)

    if evr_mat is not None and evr_topk is not None:
        mean_mat, lo_mat, hi_mat, _n_mat = evr_mat
        mean_topk, lo_topk, hi_topk, _n_topk = evr_topk
        y = np.asarray([mean_mat, mean_topk], dtype=float)
        yerr = np.asarray(
            [[mean_mat - lo_mat, mean_topk - lo_topk], [hi_mat - mean_mat, hi_topk - mean_topk]],
            dtype=float,
        )
        bars = ax_bar.bar(
            [0, 1],
            y,
            yerr=yerr,
            color=[mat_color, topk_color],
            alpha=1.0,
            capsize=4,
            width=0.9,
        )
        ax_bar.set_xticks([0, 1], ["Matryoshka", "TopK"], fontsize=11)
        ax_bar.set_ylabel("Explained Variance", fontsize=15)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.tick_params(axis="both", which="major", labelsize=12)
        ax_bar.grid(alpha=0.7, linestyle="--")

        hi = np.asarray([hi_mat, hi_topk], dtype=float)
        for i, rect in enumerate(bars):
            x = rect.get_x() + rect.get_width() / 2.0
            y_text = min(hi[i] + 0.015, 0.98)
            ax_bar.text(x, y_text, f"{y[i]:.3f}", ha="center", va="bottom", fontsize=12)
    else:
        ax_bar.axis("off")

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_mat, max_cos_mat, _prep_y_log10(probs_mat), mat_color),
        (ax_topk, max_cos_topk, _prep_y_log10(probs_topk), topk_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    ax_mat.set_ylabel("Activation freq (log10)", fontsize=15, labelpad=2)
    ax_mat.set_ylim(-6, -1)

    yticks = ax_mat.get_yticks()
    ax_topk.set_yticks(yticks)
    ax_topk.tick_params(axis="y", left=False, labelleft=False)

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label="Matryoshka SAE"),
        Patch(facecolor=topk_color, edgecolor="none", label="TopK SAE"),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))

    ax_topk.legend(handles=handles, loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.32)

    pos_l = ax_mat.get_position()
    pos_r = ax_topk.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.11,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=15,
    )
    pos_bar = ax_bar.get_position()
    x_center_bar = (pos_bar.x0 + pos_bar.x1) / 2.0
    fig.text(
        x_center_bar,
        y_bottom - 0.11,
        "SAE architectures",
        ha="center",
        va="top",
        fontsize=15,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=700)
    plt.close(fig)


def plot_paired_histogram_mat_ort_no_bars(
    *,
    max_cos_mat: torch.Tensor,
    max_cos_ort: torch.Tensor,
    out_path: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
) -> None:
    """
    Paired histogram plot with only 2 panels (Matryoshka vs ORT-SAE), no EVR bars.
    """
    _maybe_set_style(style)
    fig, (ax_mat, ax_ort) = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax in (ax_mat, ax_ort):
        try:
            ax.set_box_aspect(1)
        except Exception:
            pass

    for ax, values, color in [
        (ax_mat, max_cos_mat.detach().cpu().numpy(), mat_color),
        (ax_ort, max_cos_ort.detach().cpu().numpy(), ort_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    ax_mat.set_ylabel("count", fontsize=14, labelpad=2)
    yticks = ax_mat.get_yticks()
    ax_ort.set_yticks(yticks)
    ax_ort.tick_params(axis="y", left=False, labelleft=False)

    mat_legend = "Matryoshka SAE"
    ort_legend = "ORT-SAE (0.01)"
    if evr_mat is not None:
        mat_legend = f"Matryoshka SAE (Exp. Var. = {evr_mat[0]:.3f})"
    if evr_ort is not None:
        ort_legend = f"ORT-SAE (Exp. Var. = {evr_ort[0]:.3f})"

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label=mat_legend),
        Patch(facecolor=ort_color, edgecolor="none", label=ort_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_ort.legend(handles=handles, loc="upper right", fontsize=12)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_mat.get_position()
    pos_r = ax_ort.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_histogram_mat_topk_no_bars(
    *,
    max_cos_mat: torch.Tensor,
    max_cos_topk: torch.Tensor,
    out_path: str,
    mat_color: str,
    topk_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_topk: Optional[tuple[float, float, float, int]] = None,
) -> None:
    """
    Paired histogram plot with only 2 panels (Matryoshka vs TopK), no EVR bars.
    """
    _maybe_set_style(style)
    fig, (ax_mat, ax_topk) = plt.subplots(1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax in (ax_mat, ax_topk):
        try:
            ax.set_box_aspect(1)
        except Exception:
            pass

    for ax, values, color in [
        (ax_mat, max_cos_mat.detach().cpu().numpy(), mat_color),
        (ax_topk, max_cos_topk.detach().cpu().numpy(), topk_color),
    ]:
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.histplot(
                values,
                bins=25,
                binrange=(0.0, 1.0),
                stat="count",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(values, bins=25, range=(0.0, 1.0), density=False, color=color, alpha=1.0)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)

    ax_mat.set_ylabel("count", fontsize=14, labelpad=2)
    yticks = ax_mat.get_yticks()
    ax_topk.set_yticks(yticks)
    ax_topk.tick_params(axis="y", left=False, labelleft=False)

    mat_legend = "Matryoshka SAE"
    topk_legend = "TopK SAE"
    if evr_mat is not None:
        mat_legend = f"Matryoshka SAE (Exp. Var. = {evr_mat[0]:.3f})"
    if evr_topk is not None:
        topk_legend = f"TopK SAE (Exp. Var. = {evr_topk[0]:.3f})"

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label=mat_legend),
        Patch(facecolor=topk_color, edgecolor="none", label=topk_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_topk.legend(handles=handles, loc="upper right", fontsize=12)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_mat.get_position()
    pos_r = ax_topk.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_scatter_mat_ort_no_bars(
    *,
    max_cos_mat: torch.Tensor,
    probs_mat: torch.Tensor,
    max_cos_ort: torch.Tensor,
    probs_ort: torch.Tensor,
    out_path: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    """
    Paired scatter plot with only 2 panels (Matryoshka vs ORT-SAE), no EVR bars.
    """
    _maybe_set_style(style)
    fig, (ax_mat, ax_ort) = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax in (ax_mat, ax_ort):
        try:
            ax.set_box_aspect(1)
        except Exception:
            pass

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_mat, max_cos_mat, _prep_y_log10(probs_mat), mat_color),
        (ax_ort, max_cos_ort, _prep_y_log10(probs_ort), ort_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    ax_mat.set_ylabel("Activation freq (log10)", fontsize=14, labelpad=2)
    ax_mat.set_ylim(-6, -1)

    yticks = ax_mat.get_yticks()
    ax_ort.set_yticks(yticks)
    ax_ort.tick_params(axis="y", left=False, labelleft=False)

    mat_legend = "Matryoshka SAE"
    ort_legend = "ORT-SAE (0.01)"
    if evr_mat is not None:
        mat_legend = f"Matryoshka SAE (Exp. Var. = {evr_mat[0]:.3f})"
    if evr_ort is not None:
        ort_legend = f"ORT-SAE (Exp. Var. = {evr_ort[0]:.3f})"

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label=mat_legend),
        Patch(facecolor=ort_color, edgecolor="none", label=ort_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_ort.legend(handles=handles, loc="lower right", fontsize=12)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_mat.get_position()
    pos_r = ax_ort.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_scatter_mat_topk_no_bars(
    *,
    max_cos_mat: torch.Tensor,
    probs_mat: torch.Tensor,
    max_cos_topk: torch.Tensor,
    probs_topk: torch.Tensor,
    out_path: str,
    mat_color: str,
    topk_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_topk: Optional[tuple[float, float, float, int]] = None,
    highlight_box: Optional[tuple[float, float, float, float]] = None,
    highlight_label: Optional[str] = None,
    highlight_color: str = "0.6",
    highlight_label_color: str = "black",
    highlight_label_fontsize: int = 11,
) -> None:
    """
    Paired scatter plot with only 2 panels (Matryoshka vs TopK), no EVR bars.
    """
    _maybe_set_style(style)
    fig, (ax_mat, ax_topk) = plt.subplots(1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax in (ax_mat, ax_topk):
        try:
            ax.set_box_aspect(1)
        except Exception:
            pass

    def _prep_y_log10(probs: torch.Tensor) -> torch.Tensor:
        return torch.log10(torch.clamp(probs, min=1e-20))

    for ax, x_t, y_t, color in [
        (ax_mat, max_cos_mat, _prep_y_log10(probs_mat), mat_color),
        (ax_topk, max_cos_topk, _prep_y_log10(probs_topk), topk_color),
    ]:
        x = x_t.detach().cpu().numpy()
        y = y_t.detach().cpu().numpy()
        if style == "seaborn":
            import seaborn as sns  # type: ignore

            sns.scatterplot(
                x=x,
                y=y,
                s=5,
                alpha=0.9,
                color=color,
                edgecolor=None,
                ax=ax,
                legend=False,
            )
        else:
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        if highlight_box is not None:
            x0, y0, x1, y1 = highlight_box
            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=highlight_color,
                linestyle="--",
                linewidth=2.0,
                zorder=10,
            )
            ax.add_patch(rect)
            if highlight_label is not None:
                ax.text(
                    x1,
                    y0 - 0.07,
                    highlight_label,
                    color=highlight_label_color,
                    ha="right",
                    va="top",
                    fontsize=highlight_label_fontsize,
                    multialignment="right",
                )

    ax_mat.set_ylabel("Activation freq (log10)", fontsize=14, labelpad=2)
    ax_mat.set_ylim(-6, -1)

    yticks = ax_mat.get_yticks()
    ax_topk.set_yticks(yticks)
    ax_topk.tick_params(axis="y", left=False, labelleft=False)

    mat_legend = "Matryoshka SAE"
    topk_legend = "TopK SAE"
    if evr_mat is not None:
        mat_legend = f"Matryoshka SAE (Exp. Var. = {evr_mat[0]:.3f})"
    if evr_topk is not None:
        topk_legend = f"TopK SAE (Exp. Var. = {evr_topk[0]:.3f})"

    handles = [
        Patch(facecolor=mat_color, edgecolor="none", label=mat_legend),
        Patch(facecolor=topk_color, edgecolor="none", label=topk_legend),
    ]
    if baseline_mean is not None:
        handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=baseline_label))
    ax_topk.legend(handles=handles, loc="lower right", fontsize=12)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.20, wspace=0.02)
    pos_l = ax_mat.get_position()
    pos_r = ax_topk.get_position()
    x_center = (pos_l.x0 + pos_r.x1) / 2.0
    y_bottom = min(pos_l.y0, pos_r.y0)
    fig.text(
        x_center,
        y_bottom - 0.10,
        "Cos-Sim(true feature, closest SAE latent)",
        ha="center",
        va="top",
        fontsize=14,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_4way_evr_bars(
    *,
    evr_relu: Optional[tuple[float, float, float, int]],
    evr_btk: Optional[tuple[float, float, float, int]],
    evr_mat: Optional[tuple[float, float, float, int]],
    evr_ort: Optional[tuple[float, float, float, int]],
    out_path: str,
    relu_color: str,
    btk_color: str,
    mat_color: str,
    ort_color: str,
    style: str = "mpl",
) -> None:
    """
    Bar plot with explained variance for all 4 SAE types.
    """
    _maybe_set_style(style)
    fig, ax = plt.subplots(figsize=(8, 6))

    labels = ["ReLU", "BatchTopK", "Matryoshka", "ORT-SAE"]
    colors = [relu_color, btk_color, mat_color, ort_color]
    evrs = [evr_relu, evr_btk, evr_mat, evr_ort]

    means = []
    yerrs_low = []
    yerrs_high = []
    valid_labels = []
    valid_colors = []

    for label, color, evr in zip(labels, colors, evrs):
        if evr is not None:
            mean, lo, hi, _n = evr
            means.append(mean)
            yerrs_low.append(mean - lo)
            yerrs_high.append(hi - mean)
            valid_labels.append(label)
            valid_colors.append(color)

    if not means:
        plt.close(fig)
        return

    x = np.arange(len(means))
    yerr = np.array([yerrs_low, yerrs_high])

    bars = ax.bar(x, means, yerr=yerr, color=valid_colors, alpha=1.0, capsize=5, width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(valid_labels, fontsize=12)
    ax.set_ylabel("Explained Variance", fontsize=15)
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--", axis="y")

    # Annotate values above bars
    for i, rect in enumerate(bars):
        x_pos = rect.get_x() + rect.get_width() / 2.0
        y_text = min(means[i] + yerrs_high[i] + 0.02, 0.98)
        ax.text(x_pos, y_text, f"{means[i]:.3f}", ha="center", va="bottom", fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_4way_histogram(
    *,
    max_cos_relu: Optional[torch.Tensor],
    max_cos_btk: Optional[torch.Tensor],
    max_cos_mat: Optional[torch.Tensor],
    max_cos_ort: Optional[torch.Tensor],
    out_path: str,
    relu_color: str,
    btk_color: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
) -> None:
    """
    Overlaid histogram for all 4 SAE types.
    """
    _maybe_set_style(style)
    fig, ax = plt.subplots(figsize=(8, 6))
    bins = 25 * 3

    data_list = [
        (max_cos_relu, relu_color, "ReLU SAE"),
        (max_cos_btk, btk_color, "BatchTopK SAE"),
        (max_cos_mat, mat_color, "Matryoshka SAE"),
        (max_cos_ort, ort_color, "OrtSAE"),
    ]

    for max_cos, color, label in data_list:
        if max_cos is not None:
            values = max_cos.detach().cpu().numpy()
            # Match the "separate subplot" look: solid fills, no outlines.
            # Use a moderate alpha so overlaps remain visible.
            ax.hist(
                values,
                bins=bins,
                range=(0.0, 1.0),
                density=False,
                color=color,
                alpha=0.65,
                label=label,
            )

    ax.set_xlim(0.21, 1.02)
    ax.set_xlabel("Cos(true feature, closest SAE latent)", fontsize=18)
    ax.set_ylabel("Count", fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")

    if baseline_mean is not None:
        ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0, label=baseline_label)

    ax.legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_4way_scatter(
    *,
    max_cos_relu: Optional[torch.Tensor],
    probs_relu: Optional[torch.Tensor],
    max_cos_btk: Optional[torch.Tensor],
    probs_btk: Optional[torch.Tensor],
    max_cos_mat: Optional[torch.Tensor],
    probs_mat: Optional[torch.Tensor],
    max_cos_ort: Optional[torch.Tensor],
    probs_ort: Optional[torch.Tensor],
    out_path: str,
    relu_color: str,
    btk_color: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
) -> None:
    """
    Overlaid scatter plot for all 4 SAE types.
    """
    _maybe_set_style(style)
    fig, ax = plt.subplots(figsize=(8, 6))

    def _prep_y_log10(probs: torch.Tensor) -> np.ndarray:
        return torch.log10(torch.clamp(probs, min=1e-20)).detach().cpu().numpy()

    data_list = [
        (max_cos_relu, probs_relu, relu_color, "ReLU SAE"),
        (max_cos_btk, probs_btk, btk_color, "BatchTopK SAE"),
        (max_cos_mat, probs_mat, mat_color, "Matryoshka SAE"),
        (max_cos_ort, probs_ort, ort_color, "OrtSAE"),
    ]

    for max_cos, probs, color, label in data_list:
        if max_cos is not None and probs is not None:
            x = max_cos.detach().cpu().numpy()
            y = _prep_y_log10(probs)
            ax.scatter(x, y, s=5, alpha=0.6, color=color, edgecolors="none", label=label)

    ax.set_xlim(0.21, 1.02)
    ax.set_ylim(-6, -1)
    ax.set_xlabel("Cos(true feature, closest SAE latent)", fontsize=18)
    ax.set_ylabel("Activation freq (log10)", fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(alpha=0.7, linestyle="--")

    if baseline_mean is not None:
        ax.axvline(baseline_mean, color="black", linestyle="--", linewidth=2.0, label=baseline_label)

    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_4way_histogram_subplots(
    *,
    max_cos_relu: Optional[torch.Tensor],
    max_cos_btk: Optional[torch.Tensor],
    max_cos_mat: Optional[torch.Tensor],
    max_cos_ort: Optional[torch.Tensor],
    out_path: str,
    relu_color: str,
    btk_color: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_relu: Optional[tuple[float, float, float, int]] = None,
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
    layout: str = "1x4",
) -> None:
    """
    4-panel histogram with each SAE in its own subplot.
    """
    _maybe_set_style(style)
    if layout == "1x4":
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
        axes_flat = list(axes)
    elif layout == "2x2":
        # Keep "original" rectangular panels for the 2x2 layout.
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    else:
        raise ValueError(f"Unsupported layout: {layout!r} (expected '1x4' or '2x2')")
    bins = 50

    data_list = [
        (max_cos_relu, relu_color, "ReLU SAE", evr_relu),
        (max_cos_btk, btk_color, "BatchTopK SAE", evr_btk),
        (max_cos_mat, mat_color, "Matryoshka SAE", evr_mat),
        (max_cos_ort, ort_color, "OrtSAE", evr_ort),
    ]

    for i, (ax, (max_cos, color, label, evr)) in enumerate(zip(axes_flat, data_list)):
        if max_cos is not None:
            values = max_cos.detach().cpu().numpy()
            ax.hist(values, bins=bins, range=(0.0, 1.0), density=False, color=color, alpha=0.7)
        ax.set_xlim(0.21, 1.02)
        ax.tick_params(axis="both", which="major", labelsize=10)
        ax.grid(alpha=0.7, linestyle="--")

        # Per-panel legend:
        # - one row combining SAE name + explained variance
        # - baseline line shown (and labeled) in every panel
        handles = [Patch(facecolor=color, edgecolor="none", label=str(label))]

        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
            handles.append(
                Line2D([0], [0], color="red", linestyle="--", linewidth=2.0, label=str(baseline_label))
            )

        # Legend size: 1.4x the original 9pt -> 12.6pt
        ax.legend(handles=handles, loc="upper left", fontsize=12.6, frameon=True)
        ax.set_title("", fontsize=12)

    if layout == "1x4":
        axes_flat[0].set_ylabel("Count", fontsize=12)
        fig.text(0.5, 0.02, "Cos(true feature, closest SAE latent)", ha="center", fontsize=18)
    else:
        axes[0, 0].set_ylabel("Count", fontsize=12)
        axes[1, 0].set_ylabel("Count", fontsize=12)
        axes[1, 0].set_xlabel("Cos(true feature, closest SAE latent)", fontsize=14)
        axes[1, 1].set_xlabel("Cos(true feature, closest SAE latent)", fontsize=14)
    fig.tight_layout()
    if layout == "1x4":
        # Reduce spacing between subplots (roughly 4x tighter than matplotlib defaults)
        fig.subplots_adjust(bottom=0.18, wspace=0.05)
    else:
        # 2x tighter spacing than before
        fig.subplots_adjust(wspace=0.06, hspace=0.06)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_4way_scatter_subplots(
    *,
    max_cos_relu: Optional[torch.Tensor],
    probs_relu: Optional[torch.Tensor],
    max_cos_btk: Optional[torch.Tensor],
    probs_btk: Optional[torch.Tensor],
    max_cos_mat: Optional[torch.Tensor],
    probs_mat: Optional[torch.Tensor],
    max_cos_ort: Optional[torch.Tensor],
    probs_ort: Optional[torch.Tensor],
    out_path: str,
    relu_color: str,
    btk_color: str,
    mat_color: str,
    ort_color: str,
    baseline_mean: Optional[float],
    baseline_label: str,
    style: str = "mpl",
    evr_relu: Optional[tuple[float, float, float, int]] = None,
    evr_btk: Optional[tuple[float, float, float, int]] = None,
    evr_mat: Optional[tuple[float, float, float, int]] = None,
    evr_ort: Optional[tuple[float, float, float, int]] = None,
) -> None:
    """
    4-panel scatter plot with each SAE in its own subplot.
    """
    _maybe_set_style(style)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    def _prep_y_log10(probs: torch.Tensor) -> np.ndarray:
        return torch.log10(torch.clamp(probs, min=1e-20)).detach().cpu().numpy()

    data_list = [
        (max_cos_relu, probs_relu, relu_color, "ReLU SAE", evr_relu),
        (max_cos_btk, probs_btk, btk_color, "BatchTopK SAE", evr_btk),
        (max_cos_mat, probs_mat, mat_color, "Matryoshka SAE", evr_mat),
        (max_cos_ort, probs_ort, ort_color, "OrtSAE", evr_ort),
    ]

    for ax, (max_cos, probs, color, label, evr) in zip(axes, data_list):
        if max_cos is not None and probs is not None:
            x = max_cos.detach().cpu().numpy()
            y = _prep_y_log10(probs)
            ax.scatter(x, y, s=5, alpha=0.8, color=color, edgecolors="none")
        ax.set_xlim(0.21, 1.02)
        ax.set_ylim(-6, -1)
        ax.tick_params(axis="both", which="major", labelsize=10)
        ax.grid(alpha=0.7, linestyle="--")
        if baseline_mean is not None:
            ax.axvline(baseline_mean, color="red", linestyle="--", linewidth=2.0)
        title = label
        if evr is not None:
            title += f"\n(Explained Variance={evr[0]:.3f})"
        ax.set_title(title, fontsize=12)

    axes[0].set_ylabel("Activation freq (log10)", fontsize=12)
    fig.text(0.5, 0.02, "Cos(true feature, closest SAE latent)", ha="center", fontsize=18)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-run-dir",
        type=str,
        default="runs/toy_sae",
        help="Base directory under which per-model subdirectories were created",
    )
    parser.add_argument(
        "--sae-types",
        type=str,
        nargs="*",
        default=["batch_topk", "jumprelu", "relu"],
        help="Subset of SAE types to plot (default: all)",
    )
    parser.add_argument(
        "--data-variants",
        type=str,
        nargs="*",
        default=["varying", "uniform"],
        help="Subset of data variants to plot (default: both)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used in training (only used for default run_dir construction)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to put tensors on for cosine computation",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help="Floating point dtype for computations",
    )
    parser.add_argument(
        "--ckpt-step",
        type=int,
        default=None,
        help="Checkpoint step to load; if omitted, uses the latest batch_topk_step_*.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Base directory to save plots (default: each run_dir/plots)",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="mpl",
        choices=["mpl", "seaborn"],
        help="Plotting backend/style: 'mpl' (matplotlib) or 'seaborn' (seaborn theme + seaborn plotting).",
    )
    parser.add_argument(
        "--evr-tag",
        type=str,
        default="metrics/explained_variance_ratio",
        help="TensorBoard scalar tag for explained variance (used for paired EVR bar chart).",
    )
    parser.add_argument(
        "--evr-last-n",
        type=int,
        default=1000,
        help="Number of last TensorBoard scalar points used to compute mean + CI for EVR bars.",
    )
    parser.add_argument(
        "--evr-confidence",
        type=float,
        default=0.999,
        help="Two-sided confidence level for EVR CI (e.g. 0.999 for 99.9 percent).",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    combos = get_default_run_dirs(args.base_run_dir, args.sae_types, args.data_variants, args.seed, True)
    combos += get_default_run_dirs(args.base_run_dir, args.sae_types, args.data_variants, args.seed, False)
    print(f"Found {len(combos)} combinations to plot")

    # Colors matching SAEBench-style conventions, but with lighter custom hues
    btk_color = "#5EA1FF"   # lighter blue for BTK
    jpr_color = "#FF765E"   # lighter red/orange for JPR
    relu_color = "#2ca02c"  # same green used for ReLU in SAEBench

    # Also build groups for paired plots (btk vs jpr) per (data_variant, unit_coef).
    by_variant: Dict[Tuple[str, bool], Dict[str, str]] = {}
    for sae_type, data_variant, unit_coef, run_dir in combos:
        by_variant.setdefault((data_variant, unit_coef), {})[sae_type] = run_dir

    for sae_type, data_variant, unit_coef, run_dir in combos:
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        if not os.path.isdir(ckpt_dir):
            print(f"Skipping {sae_type} / {data_variant}: no checkpoint dir at {ckpt_dir}")
            continue

        try:
            ckpt_path = find_checkpoint(ckpt_dir, args.ckpt_step)
        except FileNotFoundError as e:
            print(f"Skipping {sae_type} / {data_variant}: {e}")
            continue

        try:
            gt_dict, probs = load_gt_and_probs(
                run_dir,
                device=device,
                dtype=dtype,
                gt_path=None,
                probs_path=None,
            )
        except FileNotFoundError as e:
            print(f"Skipping {sae_type} / {data_variant}: {e}")
            continue

        W_dec = load_decoder_weights(ckpt_path, device=device, dtype=dtype)
        max_cos = compute_max_cosine_per_gt(gt_dict, W_dec)

        # Random-init SAE baseline: mean max cosine between GT features and a
        # freshly initialized SAE's decoder weights (same config, same seed).
        baseline_mean: Optional[float] = None
        try:
            baseline_mean = compute_random_init_baseline(run_dir, device, dtype, gt_dict)
        except Exception as e:  # noqa: BLE001
            print(
                f"Warning: could not compute random-init baseline for "
                f"{sae_type} / {data_variant} at {run_dir}: {e}"
            )
            baseline_mean = None

        # Output directory: either per-run plots/ or user-specified base
        if args.output_dir is None:
            output_dir = os.path.join(run_dir, "plots")
        else:
            output_dir = os.path.join(
                args.output_dir,
                sae_type,
                data_variant,
                f"unit_coef_{unit_coef}",
                f"seed_{args.seed}",
            )
        ensure_dir(output_dir)

        hist_path = os.path.join(
            output_dir, f"{sae_type}_{data_variant}_gt_max_cosine_hist.png"
        )
        scatter_path = os.path.join(
            output_dir, f"{sae_type}_{data_variant}_gt_max_cosine_vs_log10_prob.png"
        )

        # Choose colors per SAE type to match SAEBench conventions
        if sae_type == "batch_topk":
            color = btk_color
        elif sae_type == "jumprelu":
            color = jpr_color
        elif sae_type == "relu":
            color = relu_color
        else:
            color = None

        baseline_label = "Random init mean"

        plot_histogram(
            max_cos,
            hist_path,
            color=color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
        )
        plot_scatter(
            max_cos,
            probs,
            scatter_path,
            color=color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
        )

        # Save feature recovery stats as JSON
        stats = compute_feature_recovery_stats(max_cos, threshold=0.8)
        stats["sae_type"] = sae_type
        stats["data_variant"] = data_variant
        stats["unit_coef"] = unit_coef
        stats["seed"] = args.seed
        stats_path = os.path.join(output_dir, f"{sae_type}_{data_variant}_feature_recovery_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        print(f"[{sae_type} / {data_variant}] Saved histogram to {hist_path}")
        print(f"[{sae_type} / {data_variant}] Saved scatter plot to {scatter_path}")
        print(f"[{sae_type} / {data_variant}] Saved feature recovery stats to {stats_path}")

    # Paired plots: BatchTopK (left) vs JumpReLU (right), shared axes, legend on far right.
    baseline_label = "Initialisation Mean"
    for (data_variant, unit_coef), run_dirs in sorted(by_variant.items(), key=lambda x: (x[0][0], x[0][1])):
        if "batch_topk" not in run_dirs or "jumprelu" not in run_dirs:
            continue

        run_dir_btk = run_dirs["batch_topk"]
        run_dir_jpr = run_dirs["jumprelu"]

        try:
            gt_dict, _probs_any = load_gt_and_probs(run_dir_btk, device=device, dtype=dtype)
        except FileNotFoundError as e:
            print(f"Skipping paired {data_variant} / unit_coef_{unit_coef}: {e}")
            continue

        # Use the btk run's config for the "random init mean" baseline, so the baseline is shared.
        baseline_mean: Optional[float] = None
        try:
            baseline_mean = compute_random_init_baseline(run_dir_btk, device, dtype, gt_dict)
        except Exception as e:  # noqa: BLE001
            print(
                f"Warning: could not compute random-init baseline for paired "
                f"{data_variant} / unit_coef_{unit_coef} at {run_dir_btk}: {e}"
            )
            baseline_mean = None

        def _load_one(run_dir: str) -> tuple[torch.Tensor, torch.Tensor]:
            ckpt_dir = os.path.join(run_dir, "checkpoints")
            ckpt_path = find_checkpoint(ckpt_dir, args.ckpt_step)
            _gt, probs = load_gt_and_probs(run_dir, device=device, dtype=dtype)
            W_dec = load_decoder_weights(ckpt_path, device=device, dtype=dtype)
            max_cos = compute_max_cosine_per_gt(_gt, W_dec)
            return max_cos, probs

        try:
            max_cos_btk, probs_btk = _load_one(run_dir_btk)
            max_cos_jpr, probs_jpr = _load_one(run_dir_jpr)
        except Exception as e:  # noqa: BLE001
            print(f"Skipping paired {data_variant} / unit_coef_{unit_coef}: {e}")
            continue

        if args.output_dir is None:
            paired_dir = _paired_out_dir(args.base_run_dir, data_variant, unit_coef, args.seed)
        else:
            paired_dir = os.path.join(args.output_dir, "paired", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}")
        ensure_dir(paired_dir)

        paired_hist_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_hist.png",
        )
        paired_scatter_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob.png",
        )
        paired_scatter_found_features_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_found_features.png",
        )
        paired_hist_no_bars_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_hist_no_bars.png",
        )
        paired_scatter_no_bars_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_no_bars.png",
        )
        paired_scatter_found_features_no_bars_path = os.path.join(
            paired_dir,
            f"paired_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_found_features_no_bars.png",
        )

        evr_btk = compute_mean_ci90_from_tb_history(
            run_dir_btk,
            tag=str(args.evr_tag),
            last_n=int(args.evr_last_n),
            confidence=float(args.evr_confidence),
        )
        evr_jpr = compute_mean_ci90_from_tb_history(
            run_dir_jpr,
            tag=str(args.evr_tag),
            last_n=int(args.evr_last_n),
            confidence=float(args.evr_confidence),
        )

        plot_paired_histogram_btk_jpr(
            max_cos_btk=max_cos_btk,
            max_cos_jpr=max_cos_jpr,
            out_path=paired_hist_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
        )
        plot_paired_histogram_btk_jpr_no_bars(
            max_cos_btk=max_cos_btk,
            max_cos_jpr=max_cos_jpr,
            out_path=paired_hist_no_bars_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
        )
        plot_paired_scatter_btk_jpr(
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk,
            max_cos_jpr=max_cos_jpr,
            probs_jpr=probs_jpr,
            out_path=paired_scatter_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
        )
        plot_paired_scatter_btk_jpr_no_bars(
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk,
            max_cos_jpr=max_cos_jpr,
            probs_jpr=probs_jpr,
            out_path=paired_scatter_no_bars_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
        )
        plot_paired_scatter_btk_jpr(
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk,
            max_cos_jpr=max_cos_jpr,
            probs_jpr=probs_jpr,
            out_path=paired_scatter_found_features_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
            highlight_box=(0.79, -2.35, 0.99, -1.01),
            highlight_label="features learned\nby SAE",
            highlight_color="0.6",
        )
        plot_paired_scatter_btk_jpr_no_bars(
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk,
            max_cos_jpr=max_cos_jpr,
            probs_jpr=probs_jpr,
            out_path=paired_scatter_found_features_no_bars_path,
            btk_color=btk_color,
            jpr_color=jpr_color,
            baseline_mean=baseline_mean,
            baseline_label=baseline_label,
            style=str(args.style),
            evr_btk=evr_btk,
            evr_jpr=evr_jpr,
            highlight_box=(0.79, -2.35, 0.99, -1.01),
            highlight_label="features learned\nby SAE",
            highlight_color="0.6",
        )

        # Save paired feature recovery stats as JSON
        stats_btk = compute_feature_recovery_stats(max_cos_btk, threshold=0.8)
        stats_btk["sae_type"] = "batch_topk"
        stats_btk["data_variant"] = data_variant
        stats_btk["unit_coef"] = unit_coef
        stats_btk["seed"] = args.seed
        if evr_btk is not None:
            stats_btk["explained_variance"] = evr_btk[0]

        stats_jpr = compute_feature_recovery_stats(max_cos_jpr, threshold=0.8)
        stats_jpr["sae_type"] = "jumprelu"
        stats_jpr["data_variant"] = data_variant
        stats_jpr["unit_coef"] = unit_coef
        stats_jpr["seed"] = args.seed
        if evr_jpr is not None:
            stats_jpr["explained_variance"] = evr_jpr[0]

        paired_stats = {
            "batch_topk": stats_btk,
            "jumprelu": stats_jpr,
        }
        paired_stats_path = os.path.join(paired_dir, f"paired_{data_variant}_unit_coef_{unit_coef}_feature_recovery_stats.json")
        with open(paired_stats_path, "w") as f:
            json.dump(paired_stats, f, indent=2)

        print(f"[paired {data_variant} / unit_coef_{unit_coef}] Saved histogram to {paired_hist_path}")
        print(f"[paired {data_variant} / unit_coef_{unit_coef}] Saved scatter plot to {paired_scatter_path}")
        print(
            f"[paired {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (found features) to "
            f"{paired_scatter_found_features_path}"
        )
        print(f"[paired {data_variant} / unit_coef_{unit_coef}] Saved histogram (no bars) to {paired_hist_no_bars_path}")
        print(f"[paired {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (no bars) to {paired_scatter_no_bars_path}")
        print(
            f"[paired {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (found features, no bars) to "
            f"{paired_scatter_found_features_no_bars_path}"
        )
        print(f"[paired {data_variant} / unit_coef_{unit_coef}] Saved feature recovery stats to {paired_stats_path}")

    # Paired plots: Matryoshka (left) vs TopK SAE (right)
    mat_color = "#9B59B6"    # purple for Matryoshka
    topk_color = "#34495E"   # dark gray/blue for TopK

    for data_variant in args.data_variants:
        for unit_coef in [True, False]:
            # Build paths for matryoshka and topk
            run_dir_mat = os.path.join(
                args.base_run_dir, "matryoshka", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}"
            )
            run_dir_topk = os.path.join(
                args.base_run_dir, "topk", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}"
            )

            # Check if both directories exist
            if not os.path.isdir(run_dir_mat) or not os.path.isdir(run_dir_topk):
                print(f"Skipping paired mat/topk {data_variant} / unit_coef_{unit_coef}: directory not found")
                continue

            # Load GT and probs from TopK run
            try:
                gt_dict, _probs_any = load_gt_and_probs(run_dir_topk, device=device, dtype=dtype)
            except FileNotFoundError as e:
                print(f"Skipping paired mat/topk {data_variant} / unit_coef_{unit_coef}: {e}")
                continue

            # Use the TopK run's config for the "random init mean" baseline
            baseline_mean_mat_topk: Optional[float] = None
            try:
                baseline_mean_mat_topk = compute_random_init_baseline(run_dir_topk, device, dtype, gt_dict)
            except Exception as e:  # noqa: BLE001
                print(
                    f"Warning: could not compute random-init baseline for paired mat/topk "
                    f"{data_variant} / unit_coef_{unit_coef} at {run_dir_topk}: {e}"
                )
                baseline_mean_mat_topk = None

            def _load_one_mat_topk(
                run_dir: str, gt_dict_ref: torch.Tensor, probs_ref: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                ckpt_dir = os.path.join(run_dir, "checkpoints")
                ckpt_path = find_checkpoint(ckpt_dir, args.ckpt_step)
                # Try to load local gt/probs, fallback to reference
                try:
                    _gt, probs = load_gt_and_probs(run_dir, device=device, dtype=dtype)
                except FileNotFoundError:
                    _gt, probs = gt_dict_ref, probs_ref
                W_dec = load_decoder_weights(ckpt_path, device=device, dtype=dtype)
                max_cos = compute_max_cosine_per_gt(_gt, W_dec)
                return max_cos, probs

            try:
                max_cos_mat, probs_mat = _load_one_mat_topk(run_dir_mat, gt_dict, _probs_any)
                max_cos_topk, probs_topk = _load_one_mat_topk(run_dir_topk, gt_dict, _probs_any)
            except Exception as e:  # noqa: BLE001
                print(f"Skipping paired mat/topk {data_variant} / unit_coef_{unit_coef}: {e}")
                continue

            if args.output_dir is None:
                paired_dir_mat_topk = os.path.join(
                    args.base_run_dir, "paired_plots_mat_topk", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}"
                )
            else:
                paired_dir_mat_topk = os.path.join(
                    args.output_dir, "paired_mat_topk", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}"
                )
            ensure_dir(paired_dir_mat_topk)

            paired_hist_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_hist.png",
            )
            paired_scatter_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob.png",
            )
            paired_scatter_found_features_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_found_features.png",
            )
            paired_hist_no_bars_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_hist_no_bars.png",
            )
            paired_scatter_no_bars_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_no_bars.png",
            )
            paired_scatter_found_features_no_bars_path_mat_topk = os.path.join(
                paired_dir_mat_topk,
                f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_gt_max_cosine_vs_log10_prob_found_features_no_bars.png",
            )

            evr_mat = compute_mean_ci90_from_tb_history(
                run_dir_mat,
                tag=str(args.evr_tag),
                last_n=int(args.evr_last_n),
                confidence=float(args.evr_confidence),
            )
            evr_topk = compute_mean_ci90_from_tb_history(
                run_dir_topk,
                tag=str(args.evr_tag),
                last_n=int(args.evr_last_n),
                confidence=float(args.evr_confidence),
            )

            plot_paired_histogram_mat_topk(
                max_cos_mat=max_cos_mat,
                max_cos_topk=max_cos_topk,
                out_path=paired_hist_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
            )
            plot_paired_histogram_mat_topk_no_bars(
                max_cos_mat=max_cos_mat,
                max_cos_topk=max_cos_topk,
                out_path=paired_hist_no_bars_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
            )
            plot_paired_scatter_mat_topk(
                max_cos_mat=max_cos_mat,
                probs_mat=probs_mat,
                max_cos_topk=max_cos_topk,
                probs_topk=probs_topk,
                out_path=paired_scatter_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
            )
            plot_paired_scatter_mat_topk_no_bars(
                max_cos_mat=max_cos_mat,
                probs_mat=probs_mat,
                max_cos_topk=max_cos_topk,
                probs_topk=probs_topk,
                out_path=paired_scatter_no_bars_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
            )
            plot_paired_scatter_mat_topk(
                max_cos_mat=max_cos_mat,
                probs_mat=probs_mat,
                max_cos_topk=max_cos_topk,
                probs_topk=probs_topk,
                out_path=paired_scatter_found_features_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
                highlight_box=(0.79, -3.5, 0.99, -1.01),
                highlight_label="features learned\nby SAE",
                highlight_color="0.6",
            )
            plot_paired_scatter_mat_topk_no_bars(
                max_cos_mat=max_cos_mat,
                probs_mat=probs_mat,
                max_cos_topk=max_cos_topk,
                probs_topk=probs_topk,
                out_path=paired_scatter_found_features_no_bars_path_mat_topk,
                mat_color=mat_color,
                topk_color=topk_color,
                baseline_mean=baseline_mean_mat_topk,
                baseline_label=baseline_label,
                style=str(args.style),
                evr_mat=evr_mat,
                evr_topk=evr_topk,
                highlight_box=(0.79, -3.5, 0.99, -1.01),
                highlight_label="features learned\nby SAE",
                highlight_color="0.6",
            )

            # Save paired mat/topk feature recovery stats as JSON
            stats_mat = compute_feature_recovery_stats(max_cos_mat, threshold=0.8)
            stats_mat["sae_type"] = "matryoshka"
            stats_mat["data_variant"] = data_variant
            stats_mat["unit_coef"] = unit_coef
            stats_mat["seed"] = args.seed
            if evr_mat is not None:
                stats_mat["explained_variance"] = evr_mat[0]

            stats_topk = compute_feature_recovery_stats(max_cos_topk, threshold=0.8)
            stats_topk["sae_type"] = "topk"
            stats_topk["data_variant"] = data_variant
            stats_topk["unit_coef"] = unit_coef
            stats_topk["seed"] = args.seed
            if evr_topk is not None:
                stats_topk["explained_variance"] = evr_topk[0]

            paired_stats_mat_topk = {
                "matryoshka": stats_mat,
                "topk": stats_topk,
            }
            paired_stats_path_mat_topk = os.path.join(
                paired_dir_mat_topk, f"paired_mat_topk_{data_variant}_unit_coef_{unit_coef}_feature_recovery_stats.json"
            )
            with open(paired_stats_path_mat_topk, "w") as f:
                json.dump(paired_stats_mat_topk, f, indent=2)

            print(f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved histogram to {paired_hist_path_mat_topk}")
            print(f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved scatter plot to {paired_scatter_path_mat_topk}")
            print(
                f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (found features) to "
                f"{paired_scatter_found_features_path_mat_topk}"
            )
            print(f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved histogram (no bars) to {paired_hist_no_bars_path_mat_topk}")
            print(f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (no bars) to {paired_scatter_no_bars_path_mat_topk}")
            print(
                f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved scatter plot (found features, no bars) to "
                f"{paired_scatter_found_features_no_bars_path_mat_topk}"
            )
            print(f"[paired mat/topk {data_variant} / unit_coef_{unit_coef}] Saved feature recovery stats to {paired_stats_path_mat_topk}")

    # 4-way comparison plots colors (match the "mark" palette requested)
    # NOTE: baseline mean is plotted as a red dashed line and labeled separately as "initialisation mean".
    fourway_btk_color = "green"
    fourway_relu_color = "blue"
    fourway_mat_color = "orange"
    fourway_ort_color = "red"

    for data_variant in args.data_variants:
        unit_coef = False  # Only unit_coef_False has data

        # Build paths for all 4 SAE types
        run_dir_relu = os.path.join(args.base_run_dir, "relu", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}")
        run_dir_btk = os.path.join(args.base_run_dir, "batch_topk", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}")
        run_dir_mat = os.path.join(args.base_run_dir, "matryoshka", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}")
        run_dir_ort = os.path.join(args.base_run_dir, "ort", "ort_coeff_0.01", data_variant, f"unit_coef_{unit_coef}", f"seed_{args.seed}")

        # Load GT and probs from a run that has them (e.g., relu or btk)
        gt_dict_4way = None
        probs_4way = None
        for try_dir in [run_dir_relu, run_dir_btk, run_dir_ort]:
            try:
                gt_dict_4way, probs_4way = load_gt_and_probs(try_dir, device=device, dtype=dtype)
                break
            except FileNotFoundError:
                continue

        if gt_dict_4way is None:
            print(f"Skipping 4-way {data_variant}: Could not find GT dictionary")
            continue

        # Compute baseline from relu run
        baseline_mean_4way: Optional[float] = None
        try:
            baseline_mean_4way = compute_random_init_baseline(run_dir_relu, device, dtype, gt_dict_4way)
        except Exception:
            pass

        def _load_sae_data(run_dir: str) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
            try:
                ckpt_dir = os.path.join(run_dir, "checkpoints")
                if not os.path.isdir(ckpt_dir):
                    return None, None
                ckpt_path = find_checkpoint(ckpt_dir, args.ckpt_step)
                try:
                    _gt, probs = load_gt_and_probs(run_dir, device=device, dtype=dtype)
                except FileNotFoundError:
                    _gt, probs = gt_dict_4way, probs_4way
                W_dec = load_decoder_weights(ckpt_path, device=device, dtype=dtype)
                max_cos = compute_max_cosine_per_gt(_gt, W_dec)
                return max_cos, probs
            except Exception:
                return None, None

        max_cos_relu, probs_relu_4way = _load_sae_data(run_dir_relu)
        max_cos_btk, probs_btk_4way = _load_sae_data(run_dir_btk)
        max_cos_mat, probs_mat_4way = _load_sae_data(run_dir_mat)
        max_cos_ort, probs_ort_4way = _load_sae_data(run_dir_ort)

        # Load EVR for all 4
        evr_relu_4way = compute_mean_ci90_from_tb_history(run_dir_relu, tag=str(args.evr_tag), last_n=int(args.evr_last_n), confidence=float(args.evr_confidence))
        evr_btk_4way = compute_mean_ci90_from_tb_history(run_dir_btk, tag=str(args.evr_tag), last_n=int(args.evr_last_n), confidence=float(args.evr_confidence))
        evr_mat_4way = compute_mean_ci90_from_tb_history(run_dir_mat, tag=str(args.evr_tag), last_n=int(args.evr_last_n), confidence=float(args.evr_confidence))
        evr_ort_4way = compute_mean_ci90_from_tb_history(run_dir_ort, tag=str(args.evr_tag), last_n=int(args.evr_last_n), confidence=float(args.evr_confidence))

        # Output directory
        fourway_dir = os.path.join(args.base_run_dir, "4way_comparison", data_variant, f"seed_{args.seed}")
        ensure_dir(fourway_dir)

        # a) Bar plot with explained variance
        evr_bar_path = os.path.join(fourway_dir, f"4way_{data_variant}_evr_bars.png")
        plot_4way_evr_bars(
            evr_relu=evr_relu_4way,
            evr_btk=evr_btk_4way,
            evr_mat=evr_mat_4way,
            evr_ort=evr_ort_4way,
            out_path=evr_bar_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            style=str(args.style),
        )
        print(f"[4way {data_variant}] Saved EVR bar plot to {evr_bar_path}")

        # b) Histogram - overlaid
        hist_overlay_path = os.path.join(fourway_dir, f"4way_{data_variant}_histogram_overlay.png")
        plot_4way_histogram(
            max_cos_relu=max_cos_relu,
            max_cos_btk=max_cos_btk,
            max_cos_mat=max_cos_mat,
            max_cos_ort=max_cos_ort,
            out_path=hist_overlay_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            baseline_mean=baseline_mean_4way,
            baseline_label="initialisation mean",
            style=str(args.style),
        )
        print(f"[4way {data_variant}] Saved histogram overlay to {hist_overlay_path}")

        # b) Histogram - subplots
        hist_subplots_path = os.path.join(fourway_dir, f"4way_{data_variant}_histogram_subplots.png")
        plot_4way_histogram_subplots(
            max_cos_relu=max_cos_relu,
            max_cos_btk=max_cos_btk,
            max_cos_mat=max_cos_mat,
            max_cos_ort=max_cos_ort,
            out_path=hist_subplots_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            baseline_mean=baseline_mean_4way,
            baseline_label="initialisation mean",
            style=str(args.style),
            evr_relu=evr_relu_4way,
            evr_btk=evr_btk_4way,
            evr_mat=evr_mat_4way,
            evr_ort=evr_ort_4way,
        )
        print(f"[4way {data_variant}] Saved histogram subplots to {hist_subplots_path}")

        # b2) Histogram - subplots (2x2 layout)
        hist_subplots_2x2_path = os.path.join(
            fourway_dir, f"4way_{data_variant}_histogram_subplots_2x2.png"
        )
        plot_4way_histogram_subplots(
            max_cos_relu=max_cos_relu,
            max_cos_btk=max_cos_btk,
            max_cos_mat=max_cos_mat,
            max_cos_ort=max_cos_ort,
            out_path=hist_subplots_2x2_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            baseline_mean=baseline_mean_4way,
            baseline_label="initialisation mean",
            style=str(args.style),
            evr_relu=evr_relu_4way,
            evr_btk=evr_btk_4way,
            evr_mat=evr_mat_4way,
            evr_ort=evr_ort_4way,
            layout="2x2",
        )
        print(f"[4way {data_variant}] Saved histogram subplots (2x2) to {hist_subplots_2x2_path}")

        # b) Scatter - overlaid
        scatter_overlay_path = os.path.join(fourway_dir, f"4way_{data_variant}_scatter_overlay.png")
        plot_4way_scatter(
            max_cos_relu=max_cos_relu,
            probs_relu=probs_relu_4way,
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk_4way,
            max_cos_mat=max_cos_mat,
            probs_mat=probs_mat_4way,
            max_cos_ort=max_cos_ort,
            probs_ort=probs_ort_4way,
            out_path=scatter_overlay_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            baseline_mean=baseline_mean_4way,
            baseline_label="initialisation mean",
            style=str(args.style),
        )
        print(f"[4way {data_variant}] Saved scatter overlay to {scatter_overlay_path}")

        # b) Scatter - subplots
        scatter_subplots_path = os.path.join(fourway_dir, f"4way_{data_variant}_scatter_subplots.png")
        plot_4way_scatter_subplots(
            max_cos_relu=max_cos_relu,
            probs_relu=probs_relu_4way,
            max_cos_btk=max_cos_btk,
            probs_btk=probs_btk_4way,
            max_cos_mat=max_cos_mat,
            probs_mat=probs_mat_4way,
            max_cos_ort=max_cos_ort,
            probs_ort=probs_ort_4way,
            out_path=scatter_subplots_path,
            relu_color=fourway_relu_color,
            btk_color=fourway_btk_color,
            mat_color=fourway_mat_color,
            ort_color=fourway_ort_color,
            baseline_mean=baseline_mean_4way,
            baseline_label="initialisation mean",
            style=str(args.style),
            evr_relu=evr_relu_4way,
            evr_btk=evr_btk_4way,
            evr_mat=evr_mat_4way,
            evr_ort=evr_ort_4way,
        )
        print(f"[4way {data_variant}] Saved scatter subplots to {scatter_subplots_path}")

        # Save 4-way feature recovery stats as JSON
        stats_4way = {}
        for name, max_cos_data, evr_data in [
            ("relu", max_cos_relu, evr_relu_4way),
            ("batch_topk", max_cos_btk, evr_btk_4way),
            ("matryoshka", max_cos_mat, evr_mat_4way),
            ("ort_coeff_0.01", max_cos_ort, evr_ort_4way),
        ]:
            if max_cos_data is not None:
                stats = compute_feature_recovery_stats(max_cos_data, threshold=0.8)
                stats["sae_type"] = name
                stats["data_variant"] = data_variant
                if evr_data is not None:
                    stats["explained_variance"] = evr_data[0]
                stats_4way[name] = stats

        stats_4way_path = os.path.join(fourway_dir, f"4way_{data_variant}_feature_recovery_stats.json")
        with open(stats_4way_path, "w") as f:
            json.dump(stats_4way, f, indent=2)
        print(f"[4way {data_variant}] Saved feature recovery stats to {stats_4way_path}")


if __name__ == "__main__":
    main()



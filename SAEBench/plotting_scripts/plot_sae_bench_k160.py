"""
Plotting script for k=160 SAE benchmark results.

This script generates comparison plots for SAEs with k=160 sparsity across multiple
trainer variants (fully trained, soft-frozen decoder, frozen decoder, frozen encoder).

The script:
1. Discovers k=160 SAE runs from core evaluation results
2. Matches them with results from other evaluation types (sparse probing, RAVEL, etc.)
3. Generates individual metric plots and summary comparison figures

Trainer Variants:
- trainer_0: Fully trained (original, no freezing)
- trainer_1: Soft-frozen decoder (cos_sim_threshold=0.8)
- trainer_3: Frozen decoder (cos_sim_threshold=1.0, covariance init)
- trainer_4: Frozen encoder (isotropic init)

Usage:
    python plot_sae_bench_k160.py --output-dir eval_results/figures_k160
"""

import os
import glob
import json
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm


# Match styling used in toy_sae/plot_all_alignment.py
plt.rcParams.update(
    {
        "axes.labelsize": 18,
        "axes.titlesize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    }
)

# Strictly-square output figures
FIGSIZE_SQUARE = (6, 6)

def pretty_metric_name(metric_name: str, with_arrow: bool = True) -> str:
    """Convert a snake_case metric name into a nicely formatted label.
    
    If with_arrow is True, appends an arrow indicating direction of improvement.
    Uses ⟶ for "higher is better" and ⟵ for "lower is better"
    because the y-axis label is rotated 90° CCW.
    """
    # Metrics where lower is better
    lower_is_better = {"ce_loss_with_sae", "kl_div_with_sae"}
    
    # Arrows: ⟶ becomes ↑ after 90° CCW rotation, ⟵ becomes ↓
    arrow_up = "⟶"    # visually points up after y-label rotation
    arrow_down = "⟵"  # visually points down after y-label rotation
    
    # Requested renames
    m = re.match(r"^sae_top_(\d+)_test_accuracy$", metric_name)
    if m:
        base = f"Sparse Probing Top {int(m.group(1))} Test Accuracy"
        return f"{base} {arrow_up}" if with_arrow else base
    if metric_name == "disentanglement_score":
        base = "Causal Editing (RAVEL)"
        return f"{base} {arrow_up}" if with_arrow else base

    # Fallback: simple title-case with common abbreviations
    parts = metric_name.split("_")
    special = {"ce": "CE", "kl": "KL", "sae": "SAE", "scr": "SCR", "tpp": "TPP", "l0": "L0"}
    pretty_parts = []
    for p in parts:
        if p.lower() in special:
            pretty_parts.append(special[p.lower()])
        else:
            pretty_parts.append(p.capitalize())
    base = " ".join(pretty_parts)
    
    if with_arrow:
        if metric_name in lower_is_better:
            return f"{base} {arrow_down}"
        else:
            return f"{base} {arrow_up}"
    return base

# Root directory for SAEBench eval results
# Default: assumes script is run from SAEBench/ directory
EVAL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval_results")
CORE_DIR = os.path.join(EVAL_ROOT, "core")
SPARSE_PROBING_DIR = os.path.join(EVAL_ROOT, "sparse_probing")
SCR_DIR = os.path.join(EVAL_ROOT, "scr")
RAVEL_DIR = os.path.join(EVAL_ROOT, "ravel")
TPP_DIR = os.path.join(EVAL_ROOT, "tpp")
AUTOINTERP_DIR = os.path.join(EVAL_ROOT, "autointerp")
AUTOINTERP_OUR_DIR = os.path.join(EVAL_ROOT, "autointerp_our")
ABSORPTION_DIR = os.path.join(EVAL_ROOT, "absorption")

# Only plot runs for this model (prevents mixing e.g. llama3_8b with gemma2_2b)
MODEL_SUBSTR = "gemma2_2b_layer12"  # Be specific to avoid mixing layer12 and layer19

def safe_get(d: Dict[str, Any], *keys: str, default: Any = np.nan) -> Any:
    """Safely index nested dictionaries, returning default if any key is missing."""
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def fast_read_l0_from_core(path: str) -> float:
    """Fast, line-based extraction of l0 from a huge core JSON file."""
    in_sparsity = False
    l0_val: float = np.nan
    with open(path, "r") as f:
        for line in f:
            if not in_sparsity:
                if '"sparsity"' in line:
                    in_sparsity = True
                continue
            if '"l0"' in line:
                m = re.search(r'"l0"\s*:\s*([-0-9.eE+]+)', line)
                if m:
                    try:
                        l0_val = float(m.group(1))
                    except ValueError:
                        l0_val = np.nan
                    break
            if "}" in line:
                break
    return l0_val


def discover_k160_runs() -> List[Dict[str, Any]]:
    """Discover k=160 BTK/JPR/TopK runs from core evals and attach common metadata."""
    pattern = re.compile(r".*_k160_.*_(btk|jpr|tk)_trainer_(\d+)_custom_sae_eval_results\.json$")
    core_paths = glob.glob(os.path.join(CORE_DIR, "*k160*custom_sae_eval_results.json"))

    runs: Dict[str, Dict[str, Any]] = {}
    for path in core_paths:
        fname = os.path.basename(path)
        if MODEL_SUBSTR and MODEL_SUBSTR not in fname:
            continue
        m = pattern.match(fname)
        if not m:
            continue
        method = m.group(1)  # "btk" | "jpr" | "tk"
        trainer_id = int(m.group(2))
        run_id = fname.replace("_custom_sae_eval_results.json", "")
        runs[run_id] = {
            "run_id": run_id,
            "method": method,
            "trainer_id": trainer_id,
            "core_path": path,
        }

    run_list = list(runs.values())
    return sorted(run_list, key=lambda x: (x["method"], x["trainer_id"]))


def select_relu_run_closest_to_k(target_k: float = 160.0) -> Dict[str, Any]:
    """Select the ReLU core eval whose l0 sparsity is closest to target_k."""
    relu_core_paths = glob.glob(os.path.join(CORE_DIR, "*april_relu*custom_sae_eval_results.json"))
    if not relu_core_paths:
        raise RuntimeError("No ReLU core evals found matching '*april_relu*'.")

    candidates: List[Dict[str, Any]] = []
    for path in relu_core_paths:
        l0 = fast_read_l0_from_core(path)
        fname = os.path.basename(path)
        run_id = fname.replace("_custom_sae_eval_results.json", "")
        m = re.search(r"_trainer_(\d+)", fname)
        trainer_id = int(m.group(1)) if m else -1
        candidates.append(
            {
                "run_id": run_id,
                "trainer_id": trainer_id,
                "core_path": path,
                "l0": float(l0),
            }
        )

    best = min(candidates, key=lambda r: abs(r["l0"] - target_k))
    best["method"] = "relu"
    return best


def attach_eval_paths(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach paths for other eval types (if they exist) to each run dict."""

    def maybe_path(base_dir: str, run_id: str) -> str:
        path = os.path.join(base_dir, run_id + "_custom_sae_eval_results.json")
        return path if os.path.exists(path) else ""

    def maybe_autointerp(run_id: str) -> str:
        path1 = maybe_path(AUTOINTERP_DIR, run_id)
        if path1:
            return path1
        return maybe_path(AUTOINTERP_OUR_DIR, run_id)

    for r in runs:
        run_id = r["run_id"]
        r["sparse_probing_path"] = maybe_path(SPARSE_PROBING_DIR, run_id)
        r["scr_path"] = maybe_path(SCR_DIR, run_id)
        r["ravel_path"] = maybe_path(RAVEL_DIR, run_id)
        r["tpp_path"] = maybe_path(TPP_DIR, run_id)
        r["autointerp_path"] = maybe_autointerp(run_id)
        # Used as "causal editing" proxy in our main k=160 summary plot.
        r["absorption_path"] = maybe_path(ABSORPTION_DIR, run_id)

    return runs


def build_metrics_df(run_registry: List[Dict[str, Any]]) -> pd.DataFrame:
    """Extract all requested metrics into a unified DataFrame."""
    rows: List[Dict[str, Any]] = []

    for r in run_registry:
        row: Dict[str, Any] = {
            "run_id": r["run_id"],
            "method": r["method"],
            "trainer_id": r["trainer_id"],
        }

        # Core metrics
        core_metrics: Dict[str, Any] = {}
        core_path = r.get("core_path")
        if core_path:
            with open(core_path) as f:
                core_data = json.load(f)
            core_metrics = safe_get(core_data, "eval_result_metrics", default={}) or {}

        row["explained_variance"] = safe_get(
            core_metrics, "reconstruction_quality", "explained_variance"
        )
        row["ce_loss_with_sae"] = safe_get(
            core_metrics, "model_performance_preservation", "ce_loss_with_sae"
        )
        row["kl_div_with_sae"] = safe_get(
            core_metrics, "model_behavior_preservation", "kl_div_with_sae"
        )

        # Sparse probing metrics
        sp_metrics: Dict[str, Any] = {}
        if r.get("sparse_probing_path"):
            with open(r["sparse_probing_path"]) as f:
                sp_data = json.load(f)
            sp_metrics = safe_get(sp_data, "eval_result_metrics", "sae", default={}) or {}

        row["sae_top_1_test_accuracy"] = sp_metrics.get("sae_top_1_test_accuracy", np.nan)
        row["sae_top_5_test_accuracy"] = sp_metrics.get("sae_top_5_test_accuracy", np.nan)

        # Autointerp
        autointerp_score = np.nan
        if r.get("autointerp_path"):
            with open(r["autointerp_path"]) as f:
                ai_data = json.load(f)
            autointerp_score = safe_get(
                ai_data, "eval_result_metrics", "autointerp", "autointerp_score"
            )
        row["autointerp_score"] = autointerp_score

        # "Causal editing" proxy from absorption evals (if present)
        causal_editing_score = np.nan
        if r.get("absorption_path"):
            with open(r["absorption_path"]) as f:
                ab_data = json.load(f)
            causal_editing_score = safe_get(
                ab_data,
                "eval_result_metrics",
                "mean",
                "mean_full_absorption_score",
                default=np.nan,
            )
        row["causal_editing_score"] = causal_editing_score

        # Ravel disentanglement
        disentanglement_score = np.nan
        if r.get("ravel_path"):
            with open(r["ravel_path"]) as f:
                rv_data = json.load(f)
            disentanglement_score = safe_get(
                rv_data, "eval_result_metrics", "ravel", "disentanglement_score"
            )
        row["disentanglement_score"] = disentanglement_score

        # SCR metrics
        scr_metrics: Dict[str, Any] = {}
        if r.get("scr_path"):
            with open(r["scr_path"]) as f:
                scr_data = json.load(f)
            scr_metrics = safe_get(
                scr_data, "eval_result_metrics", "scr_metrics", default={}
            ) or {}

        for n in (2, 5, 20):
            row[f"scr_{n}"] = scr_metrics.get(f"scr_metric_threshold_{n}", np.nan)

        # TPP metrics
        tpp_metrics: Dict[str, Any] = {}
        if r.get("tpp_path"):
            with open(r["tpp_path"]) as f:
                tpp_data = json.load(f)
            tpp_metrics = safe_get(
                tpp_data, "eval_result_metrics", "tpp_metrics", default={}
            ) or {}

        for n in (2, 5, 20):
            row[f"tpp_{n}"] = tpp_metrics.get(f"tpp_threshold_{n}_total_metric", np.nan)

        # Label
        if r["method"] in ("btk", "jpr"):
            label = f"{r['method'].upper()}_tr{r['trainer_id']}"
        else:
            label = f"ReLU_tr{r['trainer_id']}"
        row["label"] = label

        rows.append(row)

    df = (
        pd.DataFrame(rows)
        .set_index("label")
        .sort_values(["method", "trainer_id"])
        .copy()
    )
    return df


METRICS_TO_PLOT = [
    "explained_variance",
    "ce_loss_with_sae",
    "kl_div_with_sae",
    "autointerp_score",
    "causal_editing_score",
    "disentanglement_score",
    "sae_top_1_test_accuracy",
    "sae_top_5_test_accuracy",
    "scr_2",
    "scr_5",
    "scr_20",
    "tpp_2",
    "tpp_5",
    "tpp_20",
]

TRAINER_NAME_MAP = {
    # Display names used in legends / x-ticks (requested renames)
    0: "Original",
    1: "Soft-Frozen Decoder",
    2: "Frozen Decoder",
    3: "Frozen Decoder",
    4: "Frozen Encoder",
    5: "Frozen Encoder",
}

# Color gradients per trainer id: 0 darkest/most saturated, 5 lightest
BTK_TRAINER_COLORS = cm.Blues(np.linspace(1.0, 0.4, 6))  # deep blue → lighter
JPR_TRAINER_COLORS = cm.Reds(np.linspace(1.0, 0.4, 6))   # deep red  → lighter
TK_TRAINER_COLORS = cm.Greys(np.linspace(0.85, 0.35, 6))  # dark grey → lighter


def plot_metric(metric_name: str, df: pd.DataFrame, out_dir: str) -> None:
    """Plot one metric as a grouped bar chart and save as PNG."""
    if metric_name not in df.columns:
        print(f"Metric '{metric_name}' not found in DataFrame; skipping.")
        return

    # Requested order:
    # Original -> Frozen Decoder -> Soft-Frozen Decoder -> Frozen Encoder
    desired_order = [0, 3, 1, 4]
    present = sorted(df[df["method"].isin(["btk", "jpr", "tk"])]["trainer_id"].dropna().unique())
    trainer_ids = [t for t in desired_order if t in present]
    has_relu = (df["method"] == "relu").any()
    has_only_tk = set(df["method"].dropna().unique().tolist()) == {"tk"}
    # In TopK-only mode we do not include the ReLU baseline.
    n_groups = len(trainer_ids) + (0 if has_only_tk else (1 if has_relu else 0))

    x_groups = np.arange(n_groups)
    # Bar width per method within each trainer group
    bar_width = 0.22

    relu_color = "#2ca02c"

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    bar_rects = []
    bar_values = []

    # BTK / JPR / TopK bars
    methods = [("btk", BTK_TRAINER_COLORS), ("jpr", JPR_TRAINER_COLORS), ("tk", TK_TRAINER_COLORS)]
    if has_only_tk:
        methods = [("tk", TK_TRAINER_COLORS)]
    n_methods = len(methods)
    offsets = (np.arange(n_methods, dtype=float) - (n_methods - 1) / 2.0) * bar_width

    for j, (method, color_array) in enumerate(methods):
        sub = df[df["method"] == method]
        for _, row in sub.iterrows():
            t_id = int(row["trainer_id"])
            if t_id not in trainer_ids:
                continue
            group_idx = trainer_ids.index(t_id)
            x = x_groups[group_idx] + offsets[j]
            y = row[metric_name]
            if y is None or (isinstance(y, float) and np.isnan(y)):
                continue
            idx = max(0, min(int(t_id), len(color_array) - 1))
            color = color_array[idx]
            rect = ax.bar(x, y, bar_width, color=color)[0]
            bar_rects.append(rect)
            bar_values.append(float(y))

    # ReLU bar
    if has_relu and not has_only_tk:
        relu_rows = df[df["method"] == "relu"]
        if not relu_rows.empty:
            y = float(relu_rows.iloc[0][metric_name])
            if not np.isnan(y):
                x = x_groups[-1]
                rect = ax.bar(x, y, bar_width, color=relu_color)[0]
                bar_rects.append(rect)
                bar_values.append(float(y))
    if len(bar_rects) == 0:
        print(f"[skip] {metric_name}: no finite values for selected runs")
        plt.close(fig)
        return

    labels = [TRAINER_NAME_MAP.get(int(t), f"tr{int(t)}") for t in trainer_ids]
    if has_relu and not has_only_tk:
        labels.append("Fully Trained (ReLU)")

    ax.set_xticks(x_groups)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(pretty_metric_name(metric_name))
    ax.tick_params(axis="both", which="major", labelsize=17)

    # Fix y-axis to [0, 1] for bounded metrics
    if metric_name in (
        "explained_variance",
        "autointerp_score",
        "disentanglement_score",
        "sae_top_1_test_accuracy",
        "sae_top_5_test_accuracy",
    ):
        ax.set_ylim(0.0, 1.0)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=TK_TRAINER_COLORS[0], label="TopK SAE"),
    ]
    if not has_only_tk:
        legend_handles = [
            Patch(facecolor=BTK_TRAINER_COLORS[0], label="BatchTopK SAE (Original)"),
            Patch(facecolor=JPR_TRAINER_COLORS[0], label="Fully Trained (JumpReLU)"),
            Patch(facecolor=TK_TRAINER_COLORS[0], label="TopK SAE"),
            Patch(facecolor=relu_color, label="ReLU SAE"),
        ]
    ax.legend(handles=legend_handles)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    fname = f"{metric_name}.png"
    out_path = os.path.join(out_dir, fname)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {metric_name} to {out_path}")


def plot_main_k160_btk_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Main k=160 figure: ONE square plot with 4 metric groups on the x-axis,
    comparing BatchTopK trainer_0 (Fully Trained) vs trainer_1 (Soft-Frozen Decoder).

    Total bars: 4 metrics × 2 variants = 8 bars (4+4) in one row.

    Metrics:
      - Explained variance
      - AutoInterp
      - Sparse probing (Top-1 test accuracy)
      - Causal editing (RAVEL score)

    Legend (SAE variants) is placed outside on the right.
    Colors follow toy_sae convention: soft-frozen = blue, fully-trained = orange.
    """
    sub = df[(df["method"] == "btk") & (df["trainer_id"].isin([0, 1]))].copy()
    if sub.empty:
        print("[WARN] No BTK trainer_0/1 rows found; skipping main k160 comparison figure.")
        return

    # Map trainer -> value retrieval helper
    def _val(metric: str, trainer_id: int) -> float:
        rows = sub[sub["trainer_id"] == trainer_id]
        if rows.empty:
            return float("nan")
        v = rows.iloc[0].get(metric, np.nan)
        try:
            return float(v)
        except Exception:
            return float("nan")

    metrics = [
        ("Explained Variance", "explained_variance"),
        ("AutoInterp Score", "autointerp_score"),
        ("Sparse Probing", "sae_top_1_test_accuracy"),
        ("Causal Editing", "disentanglement_score"),  # RAVEL score
    ]

    # Colors (requested): soft-frozen = blue, fully-trained = grey
    color_soft = "#5EA1FF"
    color_full = "#B0B0B0"

    # Wider figure to accommodate the external legend, while keeping the bar chart
    # area itself square.
    # 1:1.5 horizontal canvas (height:width = 1:1.5).
    fig, ax = plt.subplots(figsize=(12, 8))
    # Make the bar chart itself ~1.27x wider than tall.
    try:
        ax.set_box_aspect(1.0 / 1.27)  # height/width
    except Exception:
        pass

    x = np.arange(len(metrics), dtype=float)
    width = 0.34

    y_full = np.asarray([_val(col, 0) for _name, col in metrics], dtype=float)
    y_soft = np.asarray([_val(col, 1) for _name, col in metrics], dtype=float)

    ax.bar(x - width / 2.0, y_full, width=width, color=color_full)
    ax.bar(x + width / 2.0, y_soft, width=width, color=color_soft)

    ax.set_xticks(x)
    # Put the two words on two rows (e.g. "Sparse\nProbing").
    xt = []
    for name, _col in metrics:
        if " " in name:
            a, b = name.split(" ", 1)
            xt.append(f"{a}\n{b}")
        else:
            xt.append(name)
    ax.set_xticklabels(xt, fontsize=22)
    ax.set_xlabel("")
    ax.set_ylabel("Score ⟶", fontsize=23)  # ⟶ appears as ↑ after rotation (higher is better)
    # Make metric names (x tick labels) larger; keep y ticks at the standard size.
    ax.tick_params(axis="x", which="major", labelsize=22)
    ax.tick_params(axis="y", which="major", labelsize=17)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_ylim(0.0, 1.0)

    # Legend on the right, anchored to the axes so it sits close to the chart.
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=color_full, edgecolor="none", label="Fully Trained"),
        Patch(facecolor=color_soft, edgecolor="none", label="Soft-Frozen Decoder"),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=18,
    )

    # Keep chart square; we can let it expand horizontally and rely on bbox_inches="tight"
    # at save time to include the external legend without clipping.
    # Use most of the 2:1 canvas for the axes (legend is inside the chart).
    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.14)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "main_k160_btk_comparison.png")
    # Crop whitespace aggressively.
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved main k160 comparison figure to {out_path}")


def plot_main_k160_btk_comparison_4variants(df: pd.DataFrame, out_dir: str) -> None:
    """
    Main k=160 figure (variant): ONE plot with 4 metric groups on the x-axis,
    comparing FOUR BatchTopK trainer variants:
      - trainer_0: Fully Trained
      - trainer_1: Soft-Frozen Decoder
      - trainer_3: Frozen Decoder
      - trainer_4: Frozen Encoder

    Total bars: 4 metrics × 4 variants = 16 bars.
    Chart area is square; figure can be wider to accommodate an external legend.
    """
    trainer_ids = [0, 1, 3, 4]
    sub = df[(df["method"] == "btk") & (df["trainer_id"].isin(trainer_ids))].copy()
    if sub.empty:
        print("[WARN] No BTK trainer_0/1/3/4 rows found; skipping 4-variant main k160 figure.")
        return

    def _val(metric: str, trainer_id: int) -> float:
        rows = sub[sub["trainer_id"] == trainer_id]
        if rows.empty:
            return float("nan")
        v = rows.iloc[0].get(metric, np.nan)
        try:
            return float(v)
        except Exception:
            return float("nan")

    metrics = [
        ("Explained Variance", "explained_variance"),
        ("AutoInterp Score", "autointerp_score"),
        ("Sparse Probing", "sae_top_1_test_accuracy"),
        ("Causal Editing", "disentanglement_score"),  # RAVEL score
    ]

    # Colors: Fully trained is grey; blues get progressively lighter for more "frozen".
    color_full = "#B0B0B0"   # fully trained (grey)
    color_soft = "#5EA1FF"   # soft-frozen (blue)
    color_fdec = "#7FB3FF"   # frozen decoder (lighter blue, still visible)
    color_fenc = "#A8CCFF"   # frozen encoder (lightest blue, but not washed out)

    labels_by_tr = {
        0: "Fully Trained",
        1: "Soft-Frozen Decoder",
        3: "Frozen Decoder",
        4: "Frozen Encoder",
    }
    colors_by_tr = {0: color_full, 1: color_soft, 3: color_fdec, 4: color_fenc}

    # Wider figure for external legend; keep chart itself square.
    # 1:1.5 horizontal canvas (height:width = 1:1.5).
    fig, ax = plt.subplots(figsize=(12, 8))
    # Make the bar chart itself ~1.27x wider than tall.
    try:
        ax.set_box_aspect(1.0 / 1.27)  # height/width
    except Exception:
        pass

    x = np.arange(len(metrics), dtype=float)
    n = len(trainer_ids)
    width = min(0.22, 0.85 / n)
    offsets = (np.arange(n, dtype=float) - (n - 1) / 2.0) * width

    for j, tr in enumerate(trainer_ids):
        ys = np.asarray([_val(col, tr) for _name, col in metrics], dtype=float)
        ax.bar(
            x + offsets[j],
            ys,
            width=width,
            color=colors_by_tr[tr],
            edgecolor="0.25",
            linewidth=0.6,
        )

    ax.set_xticks(x)
    xt = []
    for name, _col in metrics:
        if " " in name:
            a, b = name.split(" ", 1)
            xt.append(f"{a}\n{b}")
        else:
            xt.append(name)
    ax.set_xticklabels(xt, fontsize=22)
    ax.set_xlabel("")
    ax.set_ylabel("Score ⟶", fontsize=23)  # ⟶ appears as ↑ after rotation (higher is better)
    ax.tick_params(axis="x", which="major", labelsize=22)
    ax.tick_params(axis="y", which="major", labelsize=17)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_ylim(0.0, 1.0)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=colors_by_tr[tr], edgecolor="none", label=labels_by_tr[tr])
        for tr in trainer_ids
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=18,
    )

    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.14)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "main_k160_btk_comparison_4variants.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved main k160 4-variant comparison figure to {out_path}")


def plot_main_k160_tk_comparison_4variants(df: pd.DataFrame, out_dir: str) -> None:
    """
    TopK k=160 main figure: ONE plot with 4 metric groups on the x-axis,
    comparing FOUR TopK trainer variants (match BTK plot ordering):
      - trainer_0: Fully Trained / Original
      - trainer_3: Frozen Decoder
      - trainer_1: Soft-Frozen Decoder
      - trainer_4: Frozen Encoder

    Total bars: 4 metrics × 4 variants = 16 bars.
    """
    # Match `plot_main_k160_btk_comparison_4variants` ordering:
    # Fully Trained -> Soft-Frozen Decoder -> Frozen Decoder -> Frozen Encoder
    trainer_ids = [0, 1, 3, 4]
    sub = df[(df["method"] == "tk") & (df["trainer_id"].isin(trainer_ids))].copy()
    if sub.empty:
        print("[WARN] No TK trainer_0/1/3/4 rows found; skipping main k160 TK figure.")
        return

    def _val(metric: str, trainer_id: int) -> float:
        rows = sub[sub["trainer_id"] == trainer_id]
        if rows.empty:
            return float("nan")
        v = rows.iloc[0].get(metric, np.nan)
        try:
            return float(v)
        except Exception:
            return float("nan")

    metrics = [
        ("Explained\nVariance", "explained_variance"),
        ("Causal Editing\n(RAVEL)", "disentanglement_score"),
        ("Sparse Probing\nTop-1", "sae_top_1_test_accuracy"),
        ("Sparse Probing\nTop-5", "sae_top_5_test_accuracy"),
    ]

    # Match the BTK 4-variant palette conventions.
    color_full = "#B0B0B0"   # fully trained (grey)
    color_soft = "#5EA1FF"   # soft-frozen (blue)
    color_fdec = "#7FB3FF"   # frozen decoder (lighter blue)
    color_fenc = "#A8CCFF"   # frozen encoder (lightest blue)
    colors_by_tr = {0: color_full, 1: color_soft, 3: color_fdec, 4: color_fenc}
    labels_by_tr = {
        0: "Fully Trained",
        1: "Soft-Frozen Decoder",
        3: "Frozen Decoder",
        4: "Frozen Encoder",
    }

    fig, ax = plt.subplots(figsize=(14, 7))
    # Keep chart itself wide (single row of 4 groups) but not too tall.
    try:
        ax.set_box_aspect(1.0 / 2.1)  # height/width
    except Exception:
        pass

    x = np.arange(len(metrics), dtype=float)
    n = len(trainer_ids)
    width = min(0.16, 0.85 / n)
    offsets = (np.arange(n, dtype=float) - (n - 1) / 2.0) * width

    for j, tr in enumerate(trainer_ids):
        ys = np.asarray([_val(col, tr) for _name, col in metrics], dtype=float)
        ax.bar(
            x + offsets[j],
            ys,
            width=width,
            color=colors_by_tr.get(int(tr), "#808080"),
            edgecolor="0.25",
            linewidth=0.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _col in metrics], fontsize=20)
    ax.set_xlabel("")
    ax.set_ylabel("Score ⟶", fontsize=22)  # higher is better
    ax.tick_params(axis="y", which="major", labelsize=16)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_ylim(0.0, 1.0)

    from matplotlib.patches import Patch

    handles = []
    for tr in trainer_ids:
        handles.append(
            Patch(
                facecolor=colors_by_tr.get(int(tr), "#808080"),
                edgecolor="none",
                label=labels_by_tr.get(int(tr), f"trainer_{int(tr)}"),
            )
        )
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=13)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.18)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "main_k160_tk_comparison_4variants.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved main k160 TK 4-variant comparison figure to {out_path}")

def main(output_dir: str = None) -> None:
    p = None
    try:
        import argparse

        p = argparse.ArgumentParser()
        p.add_argument(
            "--output-dir",
            default=os.path.join(EVAL_ROOT, "figures_k160"),
            help="Where to write PNGs.",
        )
        p.add_argument(
            "--methods",
            default="btk,jpr,tk,relu",
            help="Comma-separated methods to include: btk,jpr,tk,relu. Use 'tk' for TopK-only plots.",
        )
        args = p.parse_args()
        output_dir = str(args.output_dir)
        methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    except SystemExit:
        raise
    except Exception:
        # Backwards compatibility: allow calling main() directly.
        methods = ["btk", "jpr", "tk", "relu"]
        if output_dir is None:
            output_dir = os.path.join(EVAL_ROOT, "figures_k160")

    k160_runs = discover_k160_runs()
    # Filter discovered runs by requested methods
    k160_runs = [r for r in k160_runs if r.get("method") in set(methods)]

    relu_run = None
    if "relu" in set(methods):
        relu_run = select_relu_run_closest_to_k(target_k=160.0)
    run_registry = attach_eval_paths(k160_runs + ([relu_run] if relu_run is not None else []))

    print("Runs:")
    for r in run_registry:
        print(
            f"  {r['method']} | trainer_{r['trainer_id']} | {r['run_id']}"
        )

    metrics_df = build_metrics_df(run_registry)
    print("\nMetrics columns:", list(metrics_df.columns))

    for metric in METRICS_TO_PLOT:
        plot_metric(metric, metrics_df, output_dir)

    # Main summary figures only make sense for BTK.
    if "btk" in set(methods):
        plot_main_k160_btk_comparison(metrics_df, output_dir)
        plot_main_k160_btk_comparison_4variants(metrics_df, output_dir)
    # TopK-only: emit a single-row 4-metric figure similar to BTK 4-variant plot.
    if set(methods) == {"tk"}:
        plot_main_k160_tk_comparison_4variants(metrics_df, output_dir)


if __name__ == "__main__":
    main()



"""
Plotting script for SAE benchmark results across different k values.

This script generates plots comparing SAE performance across different sparsity levels
(k values: 80, 115, 160, 225, 320) for BatchTopK and JumpReLU architectures.

The script:
1. Discovers SAE runs across all k values from core evaluation results
2. Matches them with results from other evaluation types
3. Generates plots showing how metrics vary with sparsity level

This helps analyze the trade-off between sparsity and performance metrics.

Usage:
    python plot_sae_bench_vs_k.py --output-dir eval_results/figures_vs_k
"""

import os
import glob
import json
import re
from typing import Any, Dict, List, Tuple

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
# Paired (BTK|JPR) comparison figures should be 2:1 horizontal
FIGSIZE_PAIRED = (12, 6)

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

# Only plot runs for this model (prevents mixing e.g. llama3_8b with gemma2_2b)
MODEL_SUBSTR = "gemma2_2b_layer12"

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


def discover_btk_jpr_runs_all_k() -> List[Dict[str, Any]]:
    """Discover BTK/JPR runs across all k values from core evals."""
    # Example filename:
    # random_sae_gemma2_2b_layer12_k160_dec_freeze_0.0_iso_btk_trainer_0_custom_sae_eval_results.json
    pattern = re.compile(
        r".*_k(?P<k>\d+)_.*_(?P<method>btk|jpr)_trainer_(?P<trainer>\d+)_custom_sae_eval_results\.json$"
    )
    core_paths = glob.glob(os.path.join(CORE_DIR, "*k*custom_sae_eval_results.json"))

    runs: List[Dict[str, Any]] = []
    for path in core_paths:
        fname = os.path.basename(path)
        if MODEL_SUBSTR and MODEL_SUBSTR not in fname:
            continue
        print(11111111111, fname)
        m = pattern.match(fname)
        if not m:
            continue
        k_val = int(m.group("k"))
        method = m.group("method")
        trainer_id = int(m.group("trainer"))
        run_id = fname.replace("_custom_sae_eval_results.json", "")
        runs.append(
            {
                "run_id": run_id,
                "k": k_val,
                "method": method,
                "trainer_id": trainer_id,
                "core_path": path,
            }
        )

    runs_sorted = sorted(runs, key=lambda r: (r["method"], r["trainer_id"], r["k"]))
    return runs_sorted


def discover_relu_runs_all() -> List[Dict[str, Any]]:
    """Discover all ReLU core evals and attach their l0 values."""
    relu_core_paths = glob.glob(os.path.join(CORE_DIR, "*april_relu*custom_sae_eval_results.json"))
    if not relu_core_paths:
        return []

    runs: List[Dict[str, Any]] = []
    for path in relu_core_paths:
        l0 = fast_read_l0_from_core(path)
        fname = os.path.basename(path)
        run_id = fname.replace("_custom_sae_eval_results.json", "")
        m = re.search(r"_trainer_(\d+)", fname)
        trainer_id = int(m.group(1)) if m else -1
        runs.append(
            {
                "run_id": run_id,
                "k": np.nan,  # not used; we will use l0 as x-axis
                "l0": float(l0),
                "method": "relu",
                "trainer_id": trainer_id,
                "core_path": path,
            }
        )

    runs_sorted = sorted(runs, key=lambda r: r["l0"])
    return runs_sorted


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

    return runs


def build_metrics_df(run_registry: List[Dict[str, Any]]) -> pd.DataFrame:
    """Extract all requested metrics into a unified DataFrame.

    Adds:
      - k (for BTK/JPR)
      - l0 (for ReLU runs; NaN otherwise)
      - x_val (k or l0 depending on method)
    """
    rows: List[Dict[str, Any]] = []

    def bootstrap_summary(
        values: List[float],
        n_boot: int = 2000,
        ci_main: float = 0.90,
        central_width: float = 0.50,
    ) -> Tuple[float, float, float, float, float]:
        """Compute bootstrap mean, main CI, and central interval for a list of values.

        Returns (mean, main_ci_low, main_ci_high, central_low, central_high), where:
          - main_ci_* correspond to the given ci_main (e.g. 0.90)
          - central_* correspond to a central interval of width `central_width`
            (e.g. 0.50 → 25th to 75th percentiles)
        """
        arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
        if arr.size == 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        if arr.size == 1:
            v = float(arr[0])
            return v, v, v, v, v
        rng = np.random.default_rng(0)
        boots = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
        alpha_main = (1.0 - ci_main) / 2.0
        main_low, main_high = np.quantile(boots, [alpha_main, 1.0 - alpha_main])
        alpha_central = (1.0 - central_width) / 2.0
        central_low, central_high = np.quantile(boots, [alpha_central, 1.0 - alpha_central])
        return float(arr.mean()), float(main_low), float(main_high), float(central_low), float(
            central_high
        )

    for r in run_registry:
        method = r["method"]

        # L0 handling:
        # - BTK: keep canonical k values as L0 (from filename / wand name)
        # - JPR/ReLU: read true L0 from core JSON
        core_path_for_l0 = r.get("core_path")
        if method == "btk":
            l0_val = r.get("k", np.nan)
        elif core_path_for_l0:
            l0_val = fast_read_l0_from_core(core_path_for_l0)
        else:
            l0_val = r.get("l0", np.nan)

        row: Dict[str, Any] = {
            "run_id": r["run_id"],
            "method": method,
            "trainer_id": r["trainer_id"],
            "k": r.get("k", np.nan),
            "l0": float(l0_val),
        }

        # x-axis value: k for BTK/JPR, l0 for ReLU
        if r["method"] in ("btk", "jpr"):
            row["x_val"] = float(r.get("k", np.nan))
        else:
            row["x_val"] = float(r.get("l0", np.nan))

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
        # Baseline CE loss of the original LLM (without SAE), used as a reference line
        row["ce_loss_without_sae"] = safe_get(
            core_metrics, "model_performance_preservation", "ce_loss_without_sae"
        )
        row["kl_div_with_sae"] = safe_get(
            core_metrics, "model_behavior_preservation", "kl_div_with_sae"
        )

        # Sparse probing metrics
        sp_metrics: Dict[str, Any] = {}
        sp_details: List[Dict[str, Any]] = []
        if r.get("sparse_probing_path"):
            with open(r["sparse_probing_path"]) as f:
                sp_data = json.load(f)
            sp_metrics = safe_get(sp_data, "eval_result_metrics", "sae", default={}) or {}
            sp_details = safe_get(sp_data, "eval_result_details", default=[]) or []

        row["sae_top_1_test_accuracy"] = sp_metrics.get("sae_top_1_test_accuracy", np.nan)
        row["sae_top_5_test_accuracy"] = sp_metrics.get("sae_top_5_test_accuracy", np.nan)

        # Bootstrap 90% CIs for sparse probing metrics from eval_result_details
        for top_k in (1, 5):
            key = f"sae_top_{top_k}_test_accuracy"
            vals: List[float] = []
            for d in sp_details:
                v = d.get(key, None)
                if v is not None:
                    vals.append(float(v))
            _, ci_low, ci_high, q25, q75 = (
                bootstrap_summary(vals) if vals else (np.nan, np.nan, np.nan, np.nan, np.nan)
            )
            row[f"{key}_ci_low"] = ci_low
            row[f"{key}_ci_high"] = ci_high
            row[f"{key}_q25"] = q25
            row[f"{key}_q75"] = q75

        # Autointerp
        autointerp_score = np.nan
        if r.get("autointerp_path"):
            with open(r["autointerp_path"]) as f:
                ai_data = json.load(f)
            autointerp_score = safe_get(
                ai_data, "eval_result_metrics", "autointerp", "autointerp_score"
            )
        row["autointerp_score"] = autointerp_score

        # Ravel disentanglement
        disentanglement_score = np.nan
        disentanglement_ci_low = np.nan
        disentanglement_ci_high = np.nan
        if r.get("ravel_path"):
            with open(r["ravel_path"]) as f:
                rv_data = json.load(f)
            disentanglement_score = safe_get(
                rv_data, "eval_result_metrics", "ravel", "disentanglement_score"
            )

            # Bootstrap from unstructured task-level disentangle_scores
            unstruct = safe_get(rv_data, "eval_result_unstructured", default={}) or {}
            disent_vals: List[float] = []
            for group in unstruct.values():
                if isinstance(group, dict):
                    for task_res in group.values():
                        if isinstance(task_res, dict) and "disentangle_score" in task_res:
                            v = task_res["disentangle_score"]
                            if v is not None:
                                disent_vals.append(float(v))
            (
                _,
                disentanglement_ci_low,
                disentanglement_ci_high,
                disentanglement_q25,
                disentanglement_q75,
            ) = (
                bootstrap_summary(disent_vals)
                if disent_vals
                else (np.nan, np.nan, np.nan, np.nan, np.nan)
            )

        row["disentanglement_score"] = disentanglement_score
        row["disentanglement_score_ci_low"] = disentanglement_ci_low
        row["disentanglement_score_ci_high"] = disentanglement_ci_high
        row["disentanglement_score_q25"] = disentanglement_q25
        row["disentanglement_score_q75"] = disentanglement_q75

        # SCR metrics
        scr_metrics: Dict[str, Any] = {}
        scr_details: List[Dict[str, Any]] = []
        if r.get("scr_path"):
            with open(r["scr_path"]) as f:
                scr_data = json.load(f)
            scr_metrics = safe_get(
                scr_data, "eval_result_metrics", "scr_metrics", default={}
            ) or {}
            scr_details = safe_get(scr_data, "eval_result_details", default=[]) or {}

        for n in (2, 5, 20):
            base_key = f"scr_metric_threshold_{n}"
            row[f"scr_{n}"] = scr_metrics.get(base_key, np.nan)

            # Bootstrap CI from eval_result_details
            vals: List[float] = []
            for d in scr_details:
                v = d.get(base_key, None)
                if v is not None:
                    vals.append(float(v))
            _, ci_low, ci_high, q25, q75 = (
                bootstrap_summary(vals) if vals else (np.nan, np.nan, np.nan, np.nan, np.nan)
            )
            row[f"scr_{n}_ci_low"] = ci_low
            row[f"scr_{n}_ci_high"] = ci_high
            row[f"scr_{n}_q25"] = q25
            row[f"scr_{n}_q75"] = q75

        # TPP metrics
        tpp_metrics: Dict[str, Any] = {}
        tpp_details: List[Dict[str, Any]] = []
        if r.get("tpp_path"):
            with open(r["tpp_path"]) as f:
                tpp_data = json.load(f)
            tpp_metrics = safe_get(
                tpp_data, "eval_result_metrics", "tpp_metrics", default={}
            ) or {}
            tpp_details = safe_get(tpp_data, "eval_result_details", default=[]) or []

        for n in (2, 5, 20):
            base_key = f"tpp_threshold_{n}_total_metric"
            row[f"tpp_{n}"] = tpp_metrics.get(base_key, np.nan)

            # Bootstrap CI from eval_result_details
            vals: List[float] = []
            for d in tpp_details:
                v = d.get(base_key, None)
                if v is not None:
                    vals.append(float(v))
            _, ci_low, ci_high, q25, q75 = (
                bootstrap_summary(vals) if vals else (np.nan, np.nan, np.nan, np.nan, np.nan)
            )
            row[f"tpp_{n}_ci_low"] = ci_low
            row[f"tpp_{n}_ci_high"] = ci_high
            row[f"tpp_{n}_q25"] = q25
            row[f"tpp_{n}_q75"] = q75

        rows.append(row)

    df = pd.DataFrame(rows).copy()
    return df


METRICS_TO_PLOT = [
    "explained_variance",
    "ce_loss_with_sae",
    "kl_div_with_sae",
    "autointerp_score",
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


def pretty_metric_name(metric_name: str, with_arrow: bool = True) -> str:
    """Convert a snake_case metric name into a nicely formatted label.
    
    If with_arrow is True, appends an arrow indicating direction of improvement.
    Uses → (right arrow) for "higher is better" and ← (left arrow) for "lower is better"
    because the y-axis label is rotated 90° CCW, so these appear as ↑ and ↓ visually.
    """
    # Metrics where lower is better
    lower_is_better = {"ce_loss_with_sae", "kl_div_with_sae"}
    
    # Arrows: → becomes ↑ after 90° CCW rotation, ← becomes ↓
    # Using triple arrows for 3x length
    arrow_up = "⟶"    # visually points up after y-label rotation
    arrow_down = "⟵"  # visually points down after y-label rotation
    
    # Requested renames
    m = re.match(r"^sae_top_(\d+)_test_accuracy$", metric_name)
    if m:
        base = f"Sparse Probing Top {int(m.group(1))} Test Accuracy"
        return f"{base} {arrow_up}" if with_arrow else base
    if metric_name == "disentanglement_score":
        base = "RAVEL Score"
        return f"{base} {arrow_up}" if with_arrow else base

    # Special-casing common abbreviations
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


TRAINER_NAME_MAP = {
    # Display names used in legends (requested renames)
    0: "Fully Trained",
    1: "Soft-Frozen Decoder",
    2: "Frozen Decoder",
    3: "Frozen Decoder",
    4: "Frozen Encoder",
    5: "Frozen Encoder",
}

# Color gradients per trainer id: 0 darkest/most saturated, 5 lightest
BTK_TRAINER_COLORS = cm.Blues(np.linspace(1.0, 0.4, 6))  # deep blue → lighter
JPR_TRAINER_COLORS = cm.Reds(np.linspace(1.0, 0.4, 6))   # deep red  → lighter

# Markers per trainer id for plotting
TRAINER_MARKERS = {
    0: "^",
    1: "s",
    3: "o",
    4: "P",
}

# Global style constants
MARKER_SIZE = 8.0   # roughly 2x default
LINE_WIDTH = 1.5     # roughly 2x default


def compute_trainer_series(
    df: pd.DataFrame,
    method: str,
    metric_name: str,
    allowed_trainers: List[int] | None = None,
) -> Dict[
    str,
    Tuple[
        np.ndarray,                # x_vals (l0)
        np.ndarray,                # y mean
        np.ndarray | None,         # y_ci_low (90%)
        np.ndarray | None,         # y_ci_high (90%)
        np.ndarray | None,         # y_q25 (25th percentile)
        np.ndarray | None,         # y_q75 (75th percentile)
        int,                       # trainer_id
    ],
]:
    """Compute x/y (and optional CI) series per trainer for a given method+metric.

    Groups by (trainer_id, l0) and averages if multiple runs exist.
    Returns dict: trainer_label -> (l0_vals, y_vals, y_ci_low, y_ci_high, trainer_id)
    """
    sub = df[df["method"] == method].copy()
    if sub.empty:
        return {}

    grouped = (
        sub.groupby(["trainer_id", "l0"])[metric_name]
        .mean()
        .dropna()
        .sort_index()
    )
    if grouped.empty:
        return {}

    series: Dict[
        str,
        Tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            int,
        ],
    ] = {}
    trainer_ids = grouped.index.get_level_values("trainer_id").unique()

    ci_low_col = f"{metric_name}_ci_low"
    ci_high_col = f"{metric_name}_ci_high"
    q25_col = f"{metric_name}_q25"
    q75_col = f"{metric_name}_q75"

    grouped_low = (
        sub.groupby(["trainer_id", "l0"])[ci_low_col].mean().sort_index()
        if ci_low_col in sub.columns
        else None
    )
    grouped_high = (
        sub.groupby(["trainer_id", "l0"])[ci_high_col].mean().sort_index()
        if ci_high_col in sub.columns
        else None
    )
    grouped_q25 = (
        sub.groupby(["trainer_id", "l0"])[q25_col].mean().sort_index()
        if q25_col in sub.columns
        else None
    )
    grouped_q75 = (
        sub.groupby(["trainer_id", "l0"])[q75_col].mean().sort_index()
        if q75_col in sub.columns
        else None
    )
    if allowed_trainers is not None:
        trainer_ids = [tid for tid in trainer_ids if int(tid) in allowed_trainers]
    for trainer_id in sorted(trainer_ids):
        g_tr = grouped.xs(trainer_id, level="trainer_id")
        x_vals = g_tr.index.to_numpy(dtype=float)
        y_vals = g_tr.to_numpy(dtype=float)

        if grouped_low is not None and grouped_high is not None:
            g_low = grouped_low.xs(trainer_id, level="trainer_id")
            g_high = grouped_high.xs(trainer_id, level="trainer_id")
            y_ci_low = g_low.to_numpy(dtype=float)
            y_ci_high = g_high.to_numpy(dtype=float)
        else:
            y_ci_low = None
            y_ci_high = None

        if grouped_q25 is not None and grouped_q75 is not None:
            g_q25 = grouped_q25.xs(trainer_id, level="trainer_id")
            g_q75 = grouped_q75.xs(trainer_id, level="trainer_id")
            y_q25 = g_q25.to_numpy(dtype=float)
            y_q75 = g_q75.to_numpy(dtype=float)
        else:
            y_q25 = None
            y_q75 = None

        label = TRAINER_NAME_MAP.get(int(trainer_id), f"tr{int(trainer_id)}")
        series[label] = (x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75, int(trainer_id))

    return series


def compute_relu_series(df: pd.DataFrame, metric_name: str) -> Tuple[np.ndarray, np.ndarray] | None:
    """Compute a single ReLU series (averaged per l0), with optional CI/quantiles."""
    sub = df[df["method"] == "relu"].copy()
    if sub.empty:
        return None

    grouped = (
        sub.groupby("l0")[metric_name]
        .mean()
        .dropna()
        .sort_index()
    )
    if grouped.empty:
        return None

    x_vals = grouped.index.to_numpy(dtype=float)
    y_vals = grouped.to_numpy(dtype=float)

    ci_low_col = f"{metric_name}_ci_low"
    ci_high_col = f"{metric_name}_ci_high"
    q25_col = f"{metric_name}_q25"
    q75_col = f"{metric_name}_q75"

    def grouped_or_none(col_name: str) -> np.ndarray | None:
        if col_name not in sub.columns:
            return None
        g = (
            sub.groupby("l0")[col_name]
            .mean()
            .loc[grouped.index]
        )
        return g.to_numpy(dtype=float)

    y_ci_low = grouped_or_none(ci_low_col)
    y_ci_high = grouped_or_none(ci_high_col)
    y_q25 = grouped_or_none(q25_col)
    y_q75 = grouped_or_none(q75_col)

    return x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75


def plot_metric_vs_k_split(
    metric_name: str,
    df: pd.DataFrame,
    out_dir: str,
    with_ci: bool = True,
    suffix: str = "",
) -> None:
    """For a metric, produce two figures:

    1) BTK + all BTK trainer variants vs k, plus ReLU vs l0.
    2) JPR + all JPR trainer variants vs k, plus ReLU vs l0.
    """
    if metric_name not in df.columns:
        print(f"Metric '{metric_name}' not found in DataFrame; skipping.")
        return

    os.makedirs(out_dir, exist_ok=True)

    relu_series = compute_relu_series(df, metric_name)

    # Only plot these trainers in the per-method graphs
    # Requested order:
    # Original -> Frozen Decoder -> Soft-Frozen Decoder -> Frozen Encoder
    allowed_trainers = [0, 3, 1, 4]

    # Fixed L0 values (for tick labels) and equal-spaced positions on the x axis
    fixed_l0_vals = np.array([80, 115, 160, 225, 320], dtype=float)
    fixed_positions = np.arange(len(fixed_l0_vals), dtype=float)

    for method in ["btk", "jpr"]:
        trainer_series = compute_trainer_series(df, method, metric_name, allowed_trainers)
        if not trainer_series and relu_series is None:
            print(f"No data for metric '{metric_name}' and method '{method}'; skipping.")
            continue

        fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

        # Preserve requested order (avoid alphabetical sort)
        trainer_labels = [TRAINER_NAME_MAP[t] for t in allowed_trainers if TRAINER_NAME_MAP[t] in trainer_series]

        prefix_map = {"btk": "BatchTopK", "jpr": "JumpReLU"}

        # Base and reference L0 for log_sqrt(2) style positioning
        base = np.sqrt(2.0)
        x0 = fixed_l0_vals[0]

        box_half_width = 0.12  # half-width in log-index x-space for CI caps

        for label in trainer_labels:
            x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75, trainer_id = trainer_series[label]

            # Map true L0 values onto the same "log base sqrt(2)" index scale:
            # n = log_{sqrt(2)}(L0 / 80). This makes 80→0, ~115→1, ~160→2, etc.
            x_plot = np.log(x_vals / x0) / np.log(base)
            y_plot = y_vals

            # Choose color: gradient per trainer, ensuring orig is darkest/most saturated
            if method == "btk":
                color_idx = max(0, min(trainer_id, len(BTK_TRAINER_COLORS) - 1))
                color = BTK_TRAINER_COLORS[color_idx]
            else:
                color_idx = max(0, min(trainer_id, len(JPR_TRAINER_COLORS) - 1))
                color = JPR_TRAINER_COLORS[color_idx]

            # Marker: per trainer id
            marker = TRAINER_MARKERS.get(trainer_id, "o")
            # Reduce repetition in legends:
            # e.g. "BatchTopK SAE (Frozen Decoder)" -> "Frozen Decoder (BatchTopK)"
            legend_label = f"{label} ({prefix_map.get(method, method.upper())})"

            ax.plot(
                x_plot,
                y_plot,
                marker=marker,
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                color=color,
                label=legend_label,
            )

            # 5–95% confidence interval as a box-plot style error bar at each x
            if with_ci and y_ci_low is not None and y_ci_high is not None:
                for xp, low, high in zip(x_plot, y_ci_low, y_ci_high):
                    # Vertical line from low (5th) to high (95th)
                    ax.vlines(
                        xp,
                        low,
                        high,
                        colors=color,
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    # Horizontal caps at low and high
                    ax.hlines(
                        low,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors=color,
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    ax.hlines(
                        high,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors=color,
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )

        # ReLU line (if available)
        if relu_series is not None:
            (
                x_relu,
                y_relu,
                y_relu_ci_low,
                y_relu_ci_high,
                y_relu_q25,
                y_relu_q75,
            ) = relu_series

            # Map true ReLU L0 values onto the same "log base sqrt(2)" index scale
            x_relu_plot = np.log(x_relu / x0) / np.log(base)

            ax.plot(
                x_relu_plot,
                y_relu,
                marker="D",
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                linestyle="--",
                color="#2ca02c",
                label="Fully Trained (ReLU)",
            )

            # 5–95% confidence interval box-plot style error bars for ReLU
            if with_ci and y_relu_ci_low is not None and y_relu_ci_high is not None:
                for xp, low, high in zip(x_relu_plot, y_relu_ci_low, y_relu_ci_high):
                    ax.vlines(
                        xp,
                        low,
                        high,
                        colors="#2ca02c",
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    ax.hlines(
                        low,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors="#2ca02c",
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    ax.hlines(
                        high,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors="#2ca02c",
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )

        # Special handling for certain metrics (do this before creating the legend,
        # so any reference lines appear in the legend).
        if metric_name == "ce_loss_with_sae":
            # Log10 scale for CE loss
            ax.set_yscale("log", base=10)
            # Baseline CE loss of original LLM (without SAE)
            ce_baseline = (
                df["ce_loss_without_sae"]
                .dropna()
                .astype(float)
                .iloc[0]
                if "ce_loss_without_sae" in df.columns
                and df["ce_loss_without_sae"].notna().any()
                else None
            )
            if ce_baseline is not None and ce_baseline > 0:
                ax.axhline(
                    ce_baseline,
                    color="black",
                    linestyle="--",
                    linewidth=3,
                    alpha=0.9,
                    label="CE Loss of original LLM",
                )
        elif metric_name == "kl_div_with_sae":
            # Log10 scale for KL divergence
            ax.set_yscale("log", base=10)

        # Fix y-axis for bounded metrics
        if metric_name.startswith("sae_top_") and metric_name.endswith("_test_accuracy"):
            # Zoomed-in range for SAE top-k accuracy and random guessing baseline
            ax.set_ylim(0.45, 1.0)
            ax.axhline(
                0.5,
                color="black",
                linestyle="--",
                linewidth=3,
                alpha=0.9,
                label="Random Guessing Baseline",
            )
        elif metric_name in (
            "explained_variance",
            "autointerp_score",
            "disentanglement_score",
        ):
            ax.set_ylim(0.0, 1.0)

        # Equal spacing for the fixed L0 values, but label them with their true values
        ax.set_xticks(fixed_positions)
        ax.set_xticklabels([str(int(v)) for v in fixed_l0_vals])
        ax.set_xlabel("L0")
        ax.set_ylabel(pretty_metric_name(metric_name))
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(True, linestyle="--", alpha=0.7)
        # Legend placement by metric
        if metric_name == "sae_top_1_test_accuracy":
            legend_loc = "upper left"
        elif metric_name in ("ce_loss_with_sae", "kl_div_with_sae"):
            legend_loc = "upper right"
        else:
            legend_loc = "lower right"
        ax.legend(fontsize=12, loc=legend_loc)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{metric_name}_{method}_vs_k{suffix}.png")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved {metric_name} vs k ({method}) to {out_path}")


def plot_metric_vs_k_paired(
    metric_name: str,
    df: pd.DataFrame,
    out_dir: str,
    with_ci: bool = True,
    suffix: str = "",
) -> None:
    """
    Produce a paired 1x2 figure:
      - Left subplot: BTK trainers vs k (+ ReLU)
      - Right subplot: JPR trainers vs k (+ ReLU)

    The two subplots share the y-axis (single y-label + y-ticks), similar to the
    paired plots in toy_sae (shared y, right y labels hidden).
    """
    if metric_name not in df.columns:
        print(f"Metric '{metric_name}' not found in DataFrame; skipping.")
        return

    os.makedirs(out_dir, exist_ok=True)

    # Requested order: Original -> Frozen Decoder -> Soft-Frozen Decoder -> Frozen Encoder
    allowed_trainers = [0, 3, 1, 4]

    btk_series = compute_trainer_series(df, "btk", metric_name, allowed_trainers)
    jpr_series = compute_trainer_series(df, "jpr", metric_name, allowed_trainers)
    relu_series = compute_relu_series(df, metric_name)

    if not btk_series and not jpr_series and relu_series is None:
        print(f"No data for metric '{metric_name}' across BTK/JPR/ReLU; skipping.")
        return

    fig = plt.figure(figsize=FIGSIZE_PAIRED)
    gs = fig.add_gridspec(1, 2, wspace=0.06)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1], sharey=ax_l)

    # Fixed L0 values (for tick labels) and equal-spaced positions on the x axis
    fixed_l0_vals = np.array([80, 115, 160, 225, 320], dtype=float)
    fixed_positions = np.arange(len(fixed_l0_vals), dtype=float)

    prefix_map = {"btk": "BatchTopK", "jpr": "JumpReLU"}
    base = np.sqrt(2.0)
    x0 = fixed_l0_vals[0]
    box_half_width = 0.12

    def _plot_method(ax: plt.Axes, method: str, series: dict) -> None:
        # Preserve requested ordering (avoid alphabetical sort)
        trainer_labels = [TRAINER_NAME_MAP[t] for t in allowed_trainers if TRAINER_NAME_MAP[t] in series]
        for label in trainer_labels:
            x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75, trainer_id = series[label]

            x_plot = np.log(x_vals / x0) / np.log(base)
            y_plot = y_vals

            if method == "btk":
                color = BTK_TRAINER_COLORS[max(0, min(trainer_id, len(BTK_TRAINER_COLORS) - 1))]
            else:
                color = JPR_TRAINER_COLORS[max(0, min(trainer_id, len(JPR_TRAINER_COLORS) - 1))]

            marker = TRAINER_MARKERS.get(trainer_id, "o")
            legend_label = f"{label} ({prefix_map.get(method, method.upper())})"
            ax.plot(
                x_plot,
                y_plot,
                marker=marker,
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                color=color,
                label=legend_label,
            )

            if with_ci and y_ci_low is not None and y_ci_high is not None:
                for xp, low, high in zip(x_plot, y_ci_low, y_ci_high):
                    ax.vlines(xp, low, high, colors=color, alpha=0.25, linewidth=LINE_WIDTH)
                    ax.hlines(
                        low,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors=color,
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    ax.hlines(
                        high,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors=color,
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )

        # ReLU line (if available)
        if relu_series is not None:
            (
                x_relu,
                y_relu,
                y_relu_ci_low,
                y_relu_ci_high,
                _y_relu_q25,
                _y_relu_q75,
            ) = relu_series
            x_relu_plot = np.log(x_relu / x0) / np.log(base)
            ax.plot(
                x_relu_plot,
                y_relu,
                marker="D",
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                linestyle="--",
                color="#2ca02c",
                label="Fully Trained (ReLU)",
            )
            if with_ci and y_relu_ci_low is not None and y_relu_ci_high is not None:
                for xp, low, high in zip(x_relu_plot, y_relu_ci_low, y_relu_ci_high):
                    ax.vlines(xp, low, high, colors="#2ca02c", alpha=0.25, linewidth=LINE_WIDTH)
                    ax.hlines(
                        low,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors="#2ca02c",
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )
                    ax.hlines(
                        high,
                        xp - box_half_width / 2.0,
                        xp + box_half_width / 2.0,
                        colors="#2ca02c",
                        alpha=0.25,
                        linewidth=LINE_WIDTH,
                    )

        # Metric-specific y scale / reference lines
        if metric_name == "ce_loss_with_sae":
            ax.set_yscale("log", base=10)
            ce_baseline = (
                df["ce_loss_without_sae"].dropna().astype(float).iloc[0]
                if "ce_loss_without_sae" in df.columns and df["ce_loss_without_sae"].notna().any()
                else None
            )
            if ce_baseline is not None and ce_baseline > 0:
                ax.axhline(
                    ce_baseline,
                    color="black",
                    linestyle="--",
                    linewidth=3,
                    alpha=0.9,
                    label="CE Loss of original LLM",
                )
        elif metric_name == "kl_div_with_sae":
            ax.set_yscale("log", base=10)

        if metric_name.startswith("sae_top_") and metric_name.endswith("_test_accuracy"):
            ax.set_ylim(0.45, 1.0)
            ax.axhline(
                0.5,
                color="black",
                linestyle="--",
                linewidth=3,
                alpha=0.9,
                label="Random Guessing Baseline",
            )
        elif metric_name in ("explained_variance", "autointerp_score", "disentanglement_score"):
            ax.set_ylim(0.0, 1.0)

        ax.set_xticks(fixed_positions)
        ax.set_xticklabels([str(int(v)) for v in fixed_l0_vals])
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.tick_params(axis="both", which="major", labelsize=12)

    _plot_method(ax_l, "btk", btk_series)
    _plot_method(ax_r, "jpr", jpr_series)

    # Labels: one shared y label + completely hide y-axis on right panel
    ax_l.set_ylabel(pretty_metric_name(metric_name))
    ax_r.yaxis.set_visible(False)  # Completely hide y-axis on right panel

    # X labels (per-axis, like toy_sae paired plots)
    ax_l.set_xlabel("L0", fontsize=15)
    ax_r.set_xlabel("L0", fontsize=15)

    # Two legends: one per panel
    # Legend placement by metric
    handles_l, labels_l = ax_l.get_legend_handles_labels()
    if handles_l:
        if metric_name == "sae_top_1_test_accuracy":
            legend_loc = "upper left"
        elif metric_name in ("ce_loss_with_sae", "kl_div_with_sae"):
            legend_loc = "upper right"
        else:
            legend_loc = "lower right"
        ax_l.legend(handles_l, labels_l, loc=legend_loc, fontsize=12, frameon=False)
    handles_r, labels_r = ax_r.get_legend_handles_labels()
    if handles_r:
        if metric_name == "sae_top_1_test_accuracy":
            legend_loc = "upper left"
        elif metric_name in ("ce_loss_with_sae", "kl_div_with_sae"):
            legend_loc = "upper right"
        else:
            legend_loc = "lower right"
        ax_r.legend(handles_r, labels_r, loc=legend_loc, fontsize=12, frameon=False)

    plt.tight_layout(pad=0.3)
    out_path = os.path.join(out_dir, f"{metric_name}_paired_vs_k{suffix}.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {metric_name} paired vs k to {out_path}")


def plot_metric_vs_k_combined(metric_name: str, df: pd.DataFrame, out_dir: str) -> None:
    """For a metric, produce a single figure with:

    - BTK trainer variants (subset of trainers) vs k
    - JPR trainer variants (same subset) vs k
    - ReLU SAE vs l0
    """
    if metric_name not in df.columns:
        print(f"Metric '{metric_name}' not found in DataFrame; skipping.")
        return

    os.makedirs(out_dir, exist_ok=True)

    relu_series = compute_relu_series(df, metric_name)

    # Only plot these trainers
    allowed_trainers = [0, 3, 1, 4]

    btk_series = compute_trainer_series(df, "btk", metric_name, allowed_trainers)
    jpr_series = compute_trainer_series(df, "jpr", metric_name, allowed_trainers)

    if not btk_series and not jpr_series and relu_series is None:
        print(f"No data for metric '{metric_name}' across BTK/JPR/ReLU; skipping.")
        return

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    box_half_width_k = 1.0  # half-width in k-space for CI caps

    # Plot BTK series
    btk_items = sorted(btk_series.items(), key=lambda kv: allowed_trainers.index(kv[1][6]) if kv[1][6] in allowed_trainers else 999)
    for label, (x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75, trainer_id) in btk_items:
        color_idx = max(0, min(trainer_id, len(BTK_TRAINER_COLORS) - 1))
        color = BTK_TRAINER_COLORS[color_idx]
        marker = TRAINER_MARKERS.get(trainer_id, "o")
        legend_label = f"{label} (BatchTopK)"
        ax.plot(
            x_vals,
            y_vals,
            marker=marker,
            color=color,
            label=legend_label,
        )

        if y_ci_low is not None and y_ci_high is not None:
            for xp, low, high in zip(x_vals, y_ci_low, y_ci_high):
                ax.vlines(
                    xp,
                    low,
                    high,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )
                ax.hlines(
                    low,
                    xp - box_half_width_k / 2.0,
                    xp + box_half_width_k / 2.0,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )
                ax.hlines(
                    high,
                    xp - box_half_width_k / 2.0,
                    xp + box_half_width_k / 2.0,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )

        if y_ci_low is not None and y_ci_high is not None:
            ax.fill_between(
                x_vals,
                y_ci_low,
                y_ci_high,
                color=color,
                alpha=0.15,
                linewidth=0.0,
            )

    # Plot JPR series
    jpr_items = sorted(jpr_series.items(), key=lambda kv: allowed_trainers.index(kv[1][6]) if kv[1][6] in allowed_trainers else 999)
    for label, (x_vals, y_vals, y_ci_low, y_ci_high, y_q25, y_q75, trainer_id) in jpr_items:
        color_idx = max(0, min(trainer_id, len(JPR_TRAINER_COLORS) - 1))
        color = JPR_TRAINER_COLORS[color_idx]
        marker = TRAINER_MARKERS.get(trainer_id, "o")
        legend_label = f"{label} (JumpReLU)"
        ax.plot(
            x_vals,
            y_vals,
            marker=marker,
            color=color,
            label=legend_label,
        )

        if y_ci_low is not None and y_ci_high is not None:
            for xp, low, high in zip(x_vals, y_ci_low, y_ci_high):
                ax.vlines(
                    xp,
                    low,
                    high,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )
                ax.hlines(
                    low,
                    xp - box_half_width_k / 2.0,
                    xp + box_half_width_k / 2.0,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )
                ax.hlines(
                    high,
                    xp - box_half_width_k / 2.0,
                    xp + box_half_width_k / 2.0,
                    colors=color,
                    alpha=0.25,
                    linewidth=LINE_WIDTH,
                )

        if y_ci_low is not None and y_ci_high is not None:
            ax.fill_between(
                x_vals,
                y_ci_low,
                y_ci_high,
                color=color,
                alpha=0.15,
                linewidth=0.0,
            )

    # ReLU line (if available)
    if relu_series is not None:
        x_relu, y_relu = relu_series
        ax.plot(
            x_relu,
            y_relu,
            marker="D",
            linestyle="--",
            color="#2ca02c",
            label="Fully Trained (ReLU)",
        )

    # Special handling for certain metrics (kept for completeness; combined plots not used in main)
    if metric_name == "ce_loss_with_sae":
        ax.set_yscale("log", base=10)
        ce_baseline = (
            df["ce_loss_without_sae"]
            .dropna()
            .astype(float)
            .iloc[0]
            if "ce_loss_without_sae" in df.columns and df["ce_loss_without_sae"].notna().any()
            else None
        )
        if ce_baseline is not None and ce_baseline > 0:
            ax.axhline(
                ce_baseline,
                color="black",
                linestyle="--",
                linewidth=3,
                alpha=0.9,
                label="CE Loss of original LLM",
            )
    elif metric_name == "kl_div_with_sae":
        ax.set_yscale("log", base=10)

    # Fix y-axis for bounded metrics
    if metric_name.startswith("sae_top_") and metric_name.endswith("_test_accuracy"):
        ax.set_ylim(0.45, 1.0)
        ax.axhline(
            0.5,
            color="black",
            linestyle="--",
            linewidth=3,
            alpha=0.9,
            label="Random Guessing Baseline",
        )
    elif metric_name in (
        "explained_variance",
        "autointerp_score",
        "disentanglement_score",
    ):
        ax.set_ylim(0.0, 1.0)

    ax.set_xlabel("L0")
    ax.set_ylabel(pretty_metric_name(metric_name))
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(fontsize=12)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{metric_name}_combined_vs_k.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {metric_name} vs k (BTK + JPR + ReLU) to {out_path}")


def main(output_dir: str = None) -> None:
    try:
        import argparse

        p = argparse.ArgumentParser()
        p.add_argument(
            "--output-dir",
            default=os.path.join(EVAL_ROOT, "figures_vs_k"),
            help="Where to write PNGs.",
        )
        args = p.parse_args()
        output_dir = str(args.output_dir)
    except SystemExit:
        raise
    except Exception:
        if output_dir is None:
            output_dir = os.path.join(EVAL_ROOT, "figures_vs_k")

    btk_jpr_runs = discover_btk_jpr_runs_all_k()
    relu_runs = discover_relu_runs_all()
    run_registry = attach_eval_paths(btk_jpr_runs + relu_runs)

    print("Discovered runs (method, trainer, k/l0):")
    for r in run_registry:
        if r["method"] in ("btk", "jpr"):
            x_val = r.get("k", np.nan)
        else:
            x_val = r.get("l0", np.nan)
        print(f"  {r['method']} | trainer_{r['trainer_id']} | x={x_val} | {r['run_id']}")

    metrics_df = build_metrics_df(run_registry)
    print("\nMetrics columns:", list(metrics_df.columns))

    # Plot separately for BTK and JPR (each with ReLU),
    # both with confidence intervals and without.
    for metric in METRICS_TO_PLOT:
        # With confidence intervals (default filenames, for backward compatibility)
        plot_metric_vs_k_split(metric, metrics_df, output_dir, with_ci=True, suffix="")
        # Without confidence intervals (suffix "_no_ci")
        plot_metric_vs_k_split(metric, metrics_df, output_dir, with_ci=False, suffix="_no_ci")
        # Paired (BTK left, JPR right) with shared y-axis
        plot_metric_vs_k_paired(metric, metrics_df, output_dir, with_ci=True, suffix="")
        plot_metric_vs_k_paired(metric, metrics_df, output_dir, with_ci=False, suffix="_no_ci")


if __name__ == "__main__":
    main()



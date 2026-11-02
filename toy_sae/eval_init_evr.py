import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import torch

from toy_sae.data import (
    SyntheticConfig,
    SyntheticActivationSampler,
    default_uniform_prob,
    default_z_range,
)
from toy_sae.metrics import (
    explained_variance_ratio,
    explained_variance_ratio_mse,
    bootstrap_explained_variance_ratio_std,
    bootstrap_explained_variance_ratio_mse_std,
)
from toy_sae.train import (
    build_sae_config,
    build_sae_from_config,
    estimate_norm_factor,
)


@torch.no_grad()
def _maybe_load_sampler_assets(
    *,
    run_dir: str,
    gt_path: str,
    probs_path: str,
) -> Tuple[Optional[str], Optional[str]]:
    # Priority:
    # - explicit CLI paths
    # - run_dir-local assets
    if gt_path and probs_path:
        return gt_path, probs_path
    if run_dir:
        gt_local = os.path.join(run_dir, "gt_dictionary.pt")
        probs_local = os.path.join(run_dir, "feature_probs.pt")
        if os.path.exists(gt_local) and os.path.exists(probs_local):
            return gt_local, probs_local
    return None, None


@torch.no_grad()
def collect_dataset(
    *,
    sampler: SyntheticActivationSampler,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    normalize_activations: bool,
    norm_factor: float,
) -> torch.Tensor:
    n_samples = int(n_samples)
    batch_size = int(batch_size)
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    xs = []
    remaining = n_samples
    while remaining > 0:
        b = min(batch_size, remaining)
        x = sampler.sample(b).to(device=device, dtype=dtype)
        if normalize_activations and norm_factor != 0.0:
            x = x / float(norm_factor)
        xs.append(x.detach().cpu())
        remaining -= b
    return torch.cat(xs, dim=0)


@torch.no_grad()
def reconstruct_dataset(
    *,
    sae: torch.nn.Module,
    x_cpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    outs = []
    n = int(x_cpu.shape[0])
    for start in range(0, n, int(batch_size)):
        xb = x_cpu[start : start + int(batch_size)].to(device=device, dtype=dtype)
        out = sae(xb)
        x_hat = out["sae_out"]
        outs.append(x_hat.detach().cpu())
    return torch.cat(outs, dim=0)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compute toy_sae explained_variance_ratio for *initialized* SAEs (no training), with bootstrap std."
    )
    p.add_argument("--n-samples", type=int, default=500, help="Number of synthetic samples for evaluation.")
    p.add_argument("--batch-size", type=int, default=2048, help="Batch size for sampling/forward passes.")
    p.add_argument("--bootstrap", type=int, default=1000, help="Number of bootstrap resamples.")
    p.add_argument("--bootstrap-chunk", type=int, default=25, help="Bootstrap chunk size (memory/perf tradeoff).")
    p.add_argument("--seed", type=int, default=0, help="Seed used for both dataset RNG and SAE init (see also --data-seed).")
    p.add_argument("--data-seed", type=int, default=-1, help="Seed for sampling X (default: use --seed).")
    p.add_argument("--bootstrap-seed", type=int, default=-1, help="Seed for bootstrap resampling (default: use --seed).")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--act-size", type=int, default=100)
    p.add_argument("--dict-size", type=int, default=3200)
    p.add_argument("--k", type=int, default=20)
    p.add_argument(
        "--sae-types",
        type=str,
        default="batch_topk,jumprelu",
        help="Comma-separated list of SAE types to evaluate (e.g. 'batch_topk,jumprelu').",
    )
    p.add_argument(
        "--data-variant",
        type=str,
        default="varying",
        choices=["varying", "uniform"],
    )
    p.add_argument(
        "--data-variants",
        type=str,
        default="varying,uniform",
        help="Comma-separated list of data variants to evaluate (default: 'varying,uniform').",
    )
    p.add_argument(
        "--unit-coef",
        action="store_true",
        help="Use unit coefficients (otherwise LogNormal coefficients).",
    )
    p.add_argument(
        "--no-unit-coef",
        dest="unit_coef",
        action="store_false",
        help="Use LogNormal coefficients instead of unit coefficients.",
    )
    p.set_defaults(unit_coef=True)
    p.add_argument(
        "--unit-coefs",
        type=str,
        default="true,false",
        help="Comma-separated list of unit_coef modes to evaluate: 'true,false' (default: both).",
    )
    p.add_argument(
        "--normalize-activations",
        action="store_true",
        help="Normalize inputs to unit mean squared norm (dictionary_learning style).",
    )
    p.add_argument(
        "--norm-factor-steps",
        type=int,
        default=100,
        help="Batches used to estimate norm factor when --normalize-activations is set.",
    )
    p.add_argument("--bandwidth", type=float, default=1e-3)
    p.add_argument("--target-l0", type=float, default=20.0)
    p.add_argument("--l1-coeff", type=float, default=1.0)
    p.add_argument(
        "--sae-mode",
        type=str,
        default="train",
        choices=["train", "eval"],
        help="Whether to run SAE forward in train() mode (matches train.py EVR logging) or eval() mode.",
    )
    p.add_argument("--run-dir", type=str, default="", help="Optional run dir to reuse gt_dictionary.pt + feature_probs.pt.")
    p.add_argument("--gt-path", type=str, default="")
    p.add_argument("--probs-path", type=str, default="")
    p.add_argument(
        "--out-json",
        type=str,
        default="",
        help="Optional path to write a JSON with evr and bootstrap std.",
    )
    args = p.parse_args()

    seed = int(args.seed)
    data_seed = seed if int(args.data_seed) < 0 else int(args.data_seed)
    boot_seed = seed if int(args.bootstrap_seed) < 0 else int(args.bootstrap_seed)

    # Make dataset sampling reproducible.
    torch.manual_seed(data_seed)

    device = torch.device(args.device)
    dtype = torch.float32

    sae_types: List[str] = [s.strip() for s in str(args.sae_types).split(",") if s.strip()]
    allowed = {"batch_topk", "topk", "jumprelu", "relu", "ort", "ort_new"}
    bad = [s for s in sae_types if s not in allowed]
    if bad:
        raise SystemExit(f"Unknown --sae-types entries: {bad}. Allowed: {sorted(allowed)}")
    if not sae_types:
        raise SystemExit("No SAE types provided (empty --sae-types).")

    data_variants: List[str] = [s.strip() for s in str(args.data_variants).split(",") if s.strip()]
    allowed_dv = {"varying", "uniform"}
    bad_dv = [s for s in data_variants if s not in allowed_dv]
    if bad_dv:
        raise SystemExit(f"Unknown --data-variants entries: {bad_dv}. Allowed: {sorted(allowed_dv)}")
    if not data_variants:
        raise SystemExit("No data variants provided (empty --data-variants).")

    unit_coefs_raw = [s.strip().lower() for s in str(args.unit_coefs).split(",") if s.strip()]
    allowed_uc = {"true", "false"}
    bad_uc = [s for s in unit_coefs_raw if s not in allowed_uc]
    if bad_uc:
        raise SystemExit(f"Unknown --unit-coefs entries: {bad_uc}. Allowed: {sorted(allowed_uc)}")
    unit_coefs: List[bool] = [s == "true" for s in unit_coefs_raw]
    if not unit_coefs:
        raise SystemExit("No unit_coef modes provided (empty --unit-coefs).")

    # Optionally reuse assets from disk
    gt_use, probs_use = _maybe_load_sampler_assets(
        run_dir=str(args.run_dir), gt_path=str(args.gt_path), probs_path=str(args.probs_path)
    )
    gt_loaded = torch.load(gt_use, map_location="cpu") if gt_use else None
    probs_loaded = torch.load(probs_use, map_location="cpu") if probs_use else None

    per_setting: Dict[str, Dict[str, Dict[str, float]]] = {}

    for dv in data_variants:
        sampler_mode = "varying_probs" if dv == "varying" else "uniform_probs"
        for uc in unit_coefs:
            z_low, z_high = default_z_range(int(args.dict_size))
            synth_cfg = SyntheticConfig(
                act_size=int(args.act_size),
                dict_size=int(args.dict_size),
                z_low=float(z_low),
                z_high=float(z_high),
                seed=seed,
                device=str(args.device),
                dtype=dtype,
            )
            uniform_prob = default_uniform_prob(int(args.dict_size), expected_l0=float(args.target_l0))
            if gt_loaded is not None and probs_loaded is not None:
                sampler = SyntheticActivationSampler(
                    synth_cfg,
                    gt_dictionary=gt_loaded,
                    probs=probs_loaded,
                    mode=sampler_mode,
                    uniform_prob=float(uniform_prob),
                    unit_coef=bool(uc),
                )
            else:
                sampler = SyntheticActivationSampler(
                    synth_cfg, mode=sampler_mode, uniform_prob=float(uniform_prob), unit_coef=bool(uc)
                )

            norm_factor = 1.0
            if bool(args.normalize_activations):
                norm_factor = estimate_norm_factor(
                    sampler,
                    batch_size=int(args.batch_size),
                    device=device,
                    dtype=dtype,
                    steps=int(args.norm_factor_steps),
                )

            x = collect_dataset(
                sampler=sampler,
                n_samples=int(args.n_samples),
                batch_size=int(args.batch_size),
                device=device,
                dtype=dtype,
                normalize_activations=bool(args.normalize_activations),
                norm_factor=float(norm_factor),
            )

            per_sae: Dict[str, Dict[str, float]] = {}
            for sae_type in sae_types:
                effective_l1_coeff = (
                    0.0
                    if sae_type in ("batch_topk", "topk", "ort", "ort_new")
                    else float(args.l1_coeff)
                )
                sae_cfg = build_sae_config(
                    act_size=int(args.act_size),
                    dict_size=int(args.dict_size),
                    top_k=int(args.k),
                    device=str(args.device),
                    seed=seed,
                    dtype=dtype,
                    sae_type=str(sae_type),
                    bandwidth=float(args.bandwidth),
                    target_l0=float(args.target_l0),
                    l1_coeff=float(effective_l1_coeff),
                )
                sae = build_sae_from_config(sae_cfg).to(device=device, dtype=dtype)
                if str(args.sae_mode) == "train":
                    sae.train()
                else:
                    sae.eval()

                x_hat = reconstruct_dataset(
                    sae=sae,
                    x_cpu=x,
                    batch_size=int(args.batch_size),
                    device=device,
                    dtype=dtype,
                )
                evr = explained_variance_ratio(x, x_hat)
                evr_std = bootstrap_explained_variance_ratio_std(
                    x,
                    x_hat,
                    n_boot=int(args.bootstrap),
                    seed=int(boot_seed),
                    chunk_size=int(args.bootstrap_chunk),
                )
                per_sae[str(sae_type)] = {
                    "explained_variance_ratio": float(evr),
                    "bootstrap_std": float(evr_std),
                    "explained_variance_ratio_mse": float(explained_variance_ratio_mse(x, x_hat)),
                    "bootstrap_std_mse": float(
                        bootstrap_explained_variance_ratio_mse_std(
                            x,
                            x_hat,
                            n_boot=int(args.bootstrap),
                            seed=int(boot_seed),
                            chunk_size=int(args.bootstrap_chunk),
                        )
                    ),
                }

            key = f"{dv}|unit_coef={bool(uc)}"
            per_setting[key] = per_sae

    result = {
        "per_setting": per_setting,
        "n_samples": int(args.n_samples),
        "bootstrap": int(args.bootstrap),
        "seed": seed,
        "data_seed": data_seed,
        "bootstrap_seed": boot_seed,
        "sae_mode": str(args.sae_mode),
        "data_variants": data_variants,
        "unit_coefs": unit_coefs,
        "normalize_activations": bool(args.normalize_activations),
    }

    print(json.dumps(result, indent=2))

    if args.out_json:
        out_path = str(args.out_json)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()



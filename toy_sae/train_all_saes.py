import argparse
import os
import sys

# Allow running as either:
#   - python -m toy_sae.train_all_saes   (recommended)
#   - python toy_sae/train_all_saes.py   (this file)
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from toy_sae.train import train_single


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--act-size", type=int, default=100)
    parser.add_argument("--dict-size", type=int, default=3200)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        # default=[10, 15, 25, 30],
        # defaulf = None,
        help="Optional list of k values to run. If provided, overrides --k.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if __import__("torch").cuda.is_available() else "cpu",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--metric-every", type=int, default=500)
    parser.add_argument(
        "--base-run-dir",
        type=str,
        default="runs/toy_sae",
        help="Base directory under which per-model subdirectories are created",
    )
    parser.add_argument(
        "--sae-types",
        type=str,
        nargs="*",
        default=["jumprelu", "batch_topk", "relu", "topk", "matryoshka"],
        help="Subset of SAE types to run (default: all including ort and matryoshka)",
    )
    parser.add_argument(
        "--data-variants",
        type=str,
        nargs="*",
        default=["varying", "uniform"],
        help="Subset of data variants to run (default: both)",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=1e-3,
        help="Bandwidth for JumpReLU / StepFunction (targeted L0)",
    )
    parser.add_argument(
        "--target-l0",
        type=float,
        default=20.0,
        help="Target L0 for JumpReLU / ReLUSAE",
    )
    parser.add_argument(
        "--l1-coeff",
        type=float,
        default=1.0,
        help="Sparsity coefficient / sparsity_penalty (as in dictionary_learning JumpReLU)",
    )
    parser.add_argument(
        "--normalize-activations",
        default=True,
        action="store_true",
        help="Normalize inputs to unit mean squared norm (dictionary_learning style).",
    )
    parser.add_argument(
        "--unit_coef",
        default=False,
        help="Use unit coefficients for the weighted sum of the dictionary.",
    )
    parser.add_argument(
        "--ort-coeffs",
        type=float,
        nargs="+",
        default=[1e-9, 1e-8, 1e-7],
        help="Orthogonality penalty coefficients for OrtSAE (will run one experiment per value)",
    )
    parser.add_argument(
        "--ort-n-chunks",
        type=int,
        default=8,
        help="Number of chunks for chunked orthogonality approximation (ort_new only).",
    )
    parser.add_argument(
        "--group-fractions",
        type=float,
        nargs="+",
        default=[0.5, 0.3, 0.2],
        help="Group fractions for Matryoshka SAE (must sum to 1.0)",
    )

    args = parser.parse_args()

    ks = [int(k) for k in args.ks] if args.ks is not None else [int(args.k)]
    act_size = int(args.act_size)
    dict_size = int(args.dict_size)
    exp_factor: int | None = None
    if act_size > 0 and dict_size % act_size == 0:
        exp_factor = dict_size // act_size
    exp_dir = ""
    if exp_factor is not None and exp_factor != 32:
        exp_dir = f"exp_{exp_factor}"

    for sae_type in args.sae_types:
        for data_variant in args.data_variants:
            for k in ks:
                # For OrtSAE, iterate over all ort_coeffs
                if sae_type in ("ort", "ort_new"):
                    for ort_coeff in args.ort_coeffs:
                        run_dir = os.path.join(
                            args.base_run_dir,
                            sae_type,
                            *( [exp_dir] if exp_dir else [] ),
                            f"k_{k}",
                            f"ort_coeff_{ort_coeff}",
                            data_variant,
                            f"unit_coef_{'True' if args.unit_coef else 'False'}",
                            f"seed_{args.seed}",
                        )
                        print(
                            f"Running sae_type={sae_type}, k={k}, ort_coeff={ort_coeff}, "
                            f"data_variant={data_variant}, run_dir={run_dir}"
                        )
                        train_single(
                            steps=args.steps,
                            batch_size=args.batch_size,
                            act_size=args.act_size,
                            dict_size=args.dict_size,
                            k=int(k),
                            lr=args.lr,
                            seed=args.seed,
                            device_str=args.device,
                            log_every=args.log_every,
                            metric_every=args.metric_every,
                            run_dir=run_dir,
                            gt_path="",
                            probs_path="",
                            sae_type=sae_type,
                            data_variant=data_variant,
                            bandwidth=args.bandwidth,
                            target_l0=args.target_l0,
                            l1_coeff=args.l1_coeff,
                            normalize_activations=args.normalize_activations,
                            unit_coef=args.unit_coef,
                            ort_coeff=ort_coeff,
                            ort_n_chunks=args.ort_n_chunks,
                            group_fractions=args.group_fractions,
                        )
                else:
                    # For other SAE types, run once
                    run_dir = os.path.join(
                        args.base_run_dir,
                        sae_type,
                        *( [exp_dir] if exp_dir else [] ),
                        f"k_{k}",
                        data_variant,
                        f"unit_coef_{'True' if args.unit_coef else 'False'}",
                        f"seed_{args.seed}",
                    )
                    print(
                        f"Running sae_type={sae_type}, k={k}, data_variant={data_variant}, run_dir={run_dir}"
                    )
                    train_single(
                        steps=args.steps,
                        batch_size=args.batch_size,
                        act_size=args.act_size,
                        dict_size=args.dict_size,
                        k=int(k),
                        lr=args.lr,
                        seed=args.seed,
                        device_str=args.device,
                        log_every=args.log_every,
                        metric_every=args.metric_every,
                        run_dir=run_dir,
                        gt_path="",
                        probs_path="",
                        sae_type=sae_type,
                        data_variant=data_variant,
                        bandwidth=args.bandwidth,
                        target_l0=args.target_l0,
                        l1_coeff=args.l1_coeff,
                        normalize_activations=args.normalize_activations,
                        unit_coef=args.unit_coef,
                        ort_coeff=0.0,  # Not used for non-OrtSAE
                        ort_n_chunks=args.ort_n_chunks,
                        group_fractions=args.group_fractions,
                    )


if __name__ == "__main__":
    main()



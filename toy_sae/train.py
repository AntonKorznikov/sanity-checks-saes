"""
Training script for SAEs on synthetic sparse data.

This script trains various SAE architectures on synthetically generated sparse activations
to study initialization and freezing effects in a controlled setting where the ground truth
dictionary is known.

The synthetic data model:
1. Generate a random ground truth dictionary (unit-norm vectors)
2. Sample sparse feature coefficients (with varying probabilities)
3. Compute activations as weighted sums of dictionary vectors
4. Train SAE to recover the ground truth dictionary

Supported SAE Types:
- batch_topk: Batch-wise top-k activation (selects k features across entire batch)
- topk: Per-sample top-k activation (selects k features per sample)
- jumprelu: JumpReLU activation with learnable per-feature thresholds
- relu: ReLU with targeted L0 sparsity via learnable thresholds
- ort: TopK with orthogonality penalty on decoder weights
- ort_new: BatchTopK with chunked orthogonality penalty (memory-efficient)
- matryoshka: Matryoshka SAE (nested dictionaries)

Key Metrics:
- avg_max_cosine: Average maximum cosine similarity between GT and learned features
- explained_variance_ratio: How well the SAE reconstructs activations
- mean_max_intra_dict_cosine: Measure of feature orthogonality

Usage:
    python train.py --sae-type batch_topk --steps 50000 --k 20
"""

import argparse
import json
import os
from typing import Dict, List, Optional
import math

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from toy_sae.data import (
    SyntheticConfig,
    SyntheticActivationSampler,
    default_uniform_prob,
    default_z_range,
    ensure_dir,
)
from toy_sae.metrics import (
    avg_max_cosine,
    explained_variance_ratio,
    explained_variance_ratio_mse,
    log_scalar,
    mean_max_intra_dict_cosine,
)
from toy_sae.sae import BatchTopKSAE, JumpReLUSAE, ReLUSAE, OrtSAE, OrtNewSAE, TopKSAE

# Matryoshka SAE trainer import
try:
    from dictionary_learning.trainers.matryoshka_batch_top_k import (
        MatryoshkaBatchTopKTrainer,
    )
    HAS_MATRYOSHKA = True
except ModuleNotFoundError:
    import sys
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    inner_pkg = os.path.join(repo_root, "dictionary_learning", "dictionary_learning")
    if inner_pkg not in sys.path:
        sys.path.append(inner_pkg)
    try:
        from trainers.matryoshka_batch_top_k import (
            MatryoshkaBatchTopKTrainer,
        )
        HAS_MATRYOSHKA = True
    except ModuleNotFoundError:
        HAS_MATRYOSHKA = False


def build_sae_config(
    act_size: int,
    dict_size: int,
    top_k: int,
    device: str,
    seed: int,
    dtype: torch.dtype,
    sae_type: str,
    bandwidth: float,
    target_l0: float,
    l1_coeff: float,
    ort_coeff: float = 0.25,
    ort_n_chunks: int = 32,
) -> Dict:
    cfg: Dict = {
        "seed": seed,
        "act_size": act_size,
        "dict_size": dict_size,
        "top_k": top_k,
        "top_k_aux": max(1, act_size // 2),
        "aux_penalty": 1.0 / 32.0,
        "l1_coeff": l1_coeff,
        "n_batches_to_dead": 1_000_000,
        # Match dictionary_learning JumpReLU setup: no input normalization in trainer
        "input_unit_norm": False,
        "dtype": dtype,
        "device": device,
        "sae_type": sae_type,
        "bandwidth": bandwidth,
        "target_l0": target_l0,
        "ort_coeff": ort_coeff,
        "ort_n_chunks": int(ort_n_chunks),
    }
    return cfg


def estimate_norm_factor(
    sampler: SyntheticActivationSampler,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 100,
) -> float:
    """
    Approximate dictionary_learning.get_norm_factor:
    find scalar so activation vectors have unit mean squared norm.
    """
    total_mean_sq = 0.0
    count = 0
    steps = max(1, steps)
    with torch.no_grad():
        for _ in range(steps):
            x = sampler.sample(batch_size).to(device=device, dtype=dtype)
            mean_sq_norm = torch.mean(torch.sum(x * x, dim=1))
            total_mean_sq += float(mean_sq_norm.item())
            count += 1
    avg_mean_sq = total_mean_sq / max(count, 1)
    norm_factor = math.sqrt(avg_mean_sq) if avg_mean_sq > 0.0 else 1.0
    return norm_factor


def build_sae_from_config(cfg: Dict) -> nn.Module:
    sae_type = cfg.get("sae_type", "batch_topk")
    if sae_type == "batch_topk":
        return BatchTopKSAE(cfg)
    elif sae_type == "topk":
        return TopKSAE(cfg)
    elif sae_type == "jumprelu":
        return JumpReLUSAE(cfg)
    elif sae_type == "relu":
        return ReLUSAE(cfg)
    elif sae_type == "ort":
        return OrtSAE(cfg)
    elif sae_type == "ort_new":
        return OrtNewSAE(cfg)
    else:
        raise ValueError(f"Unknown sae_type: {sae_type!r}")


def save_checkpoint(save_dir: str, sae: nn.Module, sae_cfg: Dict, step: int) -> None:
    ensure_dir(save_dir)
    payload = {
        "state_dict": {
            "W_dec": sae.W_dec.detach().cpu(),
            "W_enc": sae.W_enc.detach().cpu(),
            "b_dec": sae.b_dec.detach().cpu(),
            "b_enc": sae.b_enc.detach().cpu(),
        },
        "config": sae_cfg,
        "step": step,
    }
    # Keep filename pattern for compatibility with existing plotting code
    torch.save(payload, os.path.join(save_dir, f"batch_topk_step_{step}.pt"))


def save_matryoshka_checkpoint(
    save_dir: str, trainer: "MatryoshkaBatchTopKTrainer", step: int
) -> None:
    ensure_dir(save_dir)
    payload = {
        "state_dict": trainer.ae.state_dict(),
        "config": trainer.config,
        "step": step,
    }
    torch.save(payload, os.path.join(save_dir, f"matryoshka_step_{step}.pt"))


def _train_matryoshka(
    *,
    steps: int,
    batch_size: int,
    act_size: int,
    dict_size: int,
    k: int,
    lr: float,
    seed: int,
    device_str: str,
    log_every: int,
    metric_every: int,
    run_dir: str,
    sampler: SyntheticActivationSampler,
    gt_dict: torch.Tensor,
    normalize_activations: bool,
    norm_factor: float,
    group_fractions: List[float],
) -> None:
    """Training loop for Matryoshka SAE using MatryoshkaBatchTopKTrainer."""
    device = torch.device(device_str)
    dtype = torch.float32

    # Create trainer
    trainer = MatryoshkaBatchTopKTrainer(
        steps=steps,
        activation_dim=act_size,
        dict_size=dict_size,
        k=k,
        layer=0,
        lm_name="toy",
        group_fractions=group_fractions,
        lr=lr,
        seed=seed,
        device=device_str,
        wandb_name="MatryoshkaBatchTopKSAE",
    )

    # Logging
    tb_dir = os.path.join(run_dir, "tb")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    ensure_dir(tb_dir)
    ensure_dir(ckpt_dir)
    writer = SummaryWriter(log_dir=tb_dir)

    # Save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(
            {
                "steps": steps,
                "batch_size": batch_size,
                "act_size": act_size,
                "dict_size": dict_size,
                "k": k,
                "lr": lr,
                "seed": seed,
                "device": device_str,
                "sae_type": "matryoshka",
                "group_fractions": group_fractions,
                "normalize_activations": normalize_activations,
                "norm_factor": norm_factor,
            },
            f,
            indent=2,
        )

    # Training loop
    for step in range(0, steps):
        x = sampler.sample(batch_size).to(device=device, dtype=dtype)
        if normalize_activations and norm_factor != 0.0:
            x = x / norm_factor
        loss_val = trainer.update(step, x)

        if (step + 1) % log_every == 0:
            log_scalar(writer, "train/loss", float(loss_val), step + 1)
            # Additional logs from trainer.loss with logging=True
            losslog = trainer.loss(x, step=step + 1, logging=True)
            log_scalar(writer, "train/l2_loss", float(losslog.losses["l2_loss"]), step + 1)
            log_scalar(writer, "train/auxk_loss", float(losslog.losses["auxk_loss"]), step + 1)
            log_scalar(writer, "train/loss_logged", float(losslog.losses["loss"]), step + 1)
            log_scalar(writer, "train/min_l2_loss_across_groups", float(losslog.losses["min_l2_loss"]), step + 1)
            log_scalar(writer, "train/max_l2_loss_across_groups", float(losslog.losses["max_l2_loss"]), step + 1)

            # Trainer running stats
            if trainer.effective_l0 >= 0:
                log_scalar(writer, "train/effective_l0", float(trainer.effective_l0), step + 1)
            if trainer.dead_features >= 0:
                log_scalar(writer, "train/dead_features", float(trainer.dead_features), step + 1)
            if trainer.pre_norm_auxk_loss >= 0:
                log_scalar(writer, "train/pre_norm_auxk_loss", float(trainer.pre_norm_auxk_loss), step + 1)

            # Explained variance ratio on current batch
            with torch.no_grad():
                x_curr = losslog.x
                x_hat = losslog.x_hat
                evr = explained_variance_ratio(x_curr, x_hat)
                evr_mse = explained_variance_ratio_mse(x_curr, x_hat)
            log_scalar(writer, "metrics/explained_variance_ratio", evr, step + 1)
            log_scalar(writer, "metrics/explained_variance_ratio_mse", evr_mse, step + 1)

        if (step + 1) % metric_every == 0:
            with torch.no_grad():
                avg_cos = avg_max_cosine(gt_dict, trainer.ae.W_dec)
            log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, step + 1)

    # Final metric and checkpoint
    with torch.no_grad():
        avg_cos = avg_max_cosine(gt_dict, trainer.ae.W_dec)
    log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, steps)
    with torch.no_grad():
        mmic = mean_max_intra_dict_cosine(trainer.ae.W_dec)
    log_scalar(writer, "metrics/mean_max_intra_dict_cosine", mmic, steps)
    save_matryoshka_checkpoint(ckpt_dir, trainer, steps)
    writer.flush()
    writer.close()


def train_single(
    *,
    steps: int,
    batch_size: int,
    act_size: int,
    dict_size: int,
    k: int,
    lr: float,
    seed: int,
    device_str: str,
    log_every: int,
    metric_every: int,
    run_dir: str,
    gt_path: str = "",
    probs_path: str = "",
    sae_type: str = "batch_topk",
    data_variant: str = "varying",
    bandwidth: float = 1e-3,
    target_l0: float = 20.0,
    l1_coeff: float = 1.0,
    normalize_activations: bool = False,
    unit_coef: bool = True,
    ort_coeff: float = 0.25,
    ort_n_chunks: int = 32,
    group_fractions: Optional[List[float]] = None,
) -> None:
    """
    Train a single SAE on synthetic data.
    
    Args:
        steps: Number of training steps
        batch_size: Batch size for training
        act_size: Activation dimension (input size)
        dict_size: Dictionary size (number of features)
        k: Sparsity parameter (number of active features)
        lr: Learning rate
        seed: Random seed
        device_str: Device to train on ("cuda" or "cpu")
        log_every: Log metrics every N steps
        metric_every: Compute expensive metrics every N steps
        run_dir: Directory to save checkpoints and logs
        gt_path: Optional path to pre-generated ground truth dictionary
        probs_path: Optional path to pre-generated feature probabilities
        sae_type: SAE architecture ("batch_topk", "topk", "jumprelu", "relu", "ort", "ort_new", "matryoshka")
        data_variant: Data generation mode ("varying" or "uniform" probabilities)
        bandwidth: Bandwidth for JumpReLU/ReLU step function approximation
        target_l0: Target L0 sparsity for JumpReLU/ReLU
        l1_coeff: L1/sparsity penalty coefficient
        normalize_activations: Whether to normalize activations to unit mean squared norm
        unit_coef: Whether to use unit-norm coefficients in synthetic data
        ort_coeff: Orthogonality penalty coefficient (for ort/ort_new)
        ort_n_chunks: Number of chunks for chunked orthogonality (ort_new only)
        group_fractions: Group fractions for Matryoshka SAE
    """
    device = torch.device(device_str)
    dtype = torch.float32

    # Synthetic data
    z_low, z_high = default_z_range(dict_size)
    synth_cfg = SyntheticConfig(
        act_size=act_size,
        dict_size=dict_size,
        z_low=float(z_low),
        z_high=float(z_high),
        seed=seed,
        device=device_str,
        dtype=dtype,
    )

    sampler_mode = "varying_probs" if data_variant == "varying" else "uniform_probs"
    uniform_prob = default_uniform_prob(dict_size, expected_l0=float(target_l0))
    if gt_path and probs_path:
        gt_loaded = torch.load(gt_path, map_location="cpu")
        probs_loaded = torch.load(probs_path, map_location="cpu")
        sampler = SyntheticActivationSampler(
            synth_cfg,
            gt_dictionary=gt_loaded,
            probs=probs_loaded,
            mode=sampler_mode,
            uniform_prob=float(uniform_prob),
            unit_coef=unit_coef,
        )
    else:
        # Try to reuse existing assets in run directory
        gt_local_path = os.path.join(run_dir, "gt_dictionary.pt")
        probs_local_path = os.path.join(run_dir, "feature_probs.pt")
        if os.path.exists(gt_local_path) and os.path.exists(probs_local_path):
            gt_loaded = torch.load(gt_local_path, map_location="cpu")
            probs_loaded = torch.load(probs_local_path, map_location="cpu")
            sampler = SyntheticActivationSampler(
                synth_cfg,
                gt_dictionary=gt_loaded,
                probs=probs_loaded,
                mode=sampler_mode,
                uniform_prob=float(uniform_prob),
                unit_coef=unit_coef,
            )
        else:
            sampler = SyntheticActivationSampler(
                synth_cfg, mode=sampler_mode, uniform_prob=float(uniform_prob), unit_coef=unit_coef
            )
    gt_dict = sampler.get_gt_dictionary()

    # Optional input normalization to unit mean squared norm (dictionary_learning style)
    norm_factor = 1.0
    if normalize_activations:
        norm_factor = estimate_norm_factor(
            sampler,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            steps=min(steps, 100),
        )

    # SAE
    # Match dictionary_learning JumpReluTrainer: use l1_coeff as sparsity_penalty
    # and keep it 0 for top-k based SAEs (sparsity comes from top-k selection, not L1).
    if sae_type in ("batch_topk", "topk", "ort", "ort_new"):
        effective_l1_coeff = 0.0
    else:
        effective_l1_coeff = l1_coeff

    # Handle Matryoshka SAE separately (uses trainer class pattern)
    if sae_type == "matryoshka":
        if not HAS_MATRYOSHKA:
            raise ImportError(
                "Matryoshka SAE requires dictionary_learning package. "
                "Make sure it's installed or available on PYTHONPATH."
            )
        _train_matryoshka(
            steps=steps,
            batch_size=batch_size,
            act_size=act_size,
            dict_size=dict_size,
            k=k,
            lr=lr,
            seed=seed,
            device_str=device_str,
            log_every=log_every,
            metric_every=metric_every,
            run_dir=run_dir,
            sampler=sampler,
            gt_dict=gt_dict,
            normalize_activations=normalize_activations,
            norm_factor=norm_factor,
            group_fractions=group_fractions if group_fractions else [0.5, 0.3, 0.2],
        )
        return

    sae_cfg = build_sae_config(
        act_size=act_size,
        dict_size=dict_size,
        top_k=k,
        device=device_str,
        seed=seed,
        dtype=dtype,
        sae_type=sae_type,
        bandwidth=bandwidth,
        target_l0=target_l0,
        l1_coeff=effective_l1_coeff,
        ort_coeff=ort_coeff,
        ort_n_chunks=ort_n_chunks,
    )
    sae = build_sae_from_config(sae_cfg).to(device=device, dtype=dtype)
    sae.train()

    # Use Adam hyperparameters matching dictionary_learning JumpReluTrainer
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.0, 0.999), eps=1e-8)

    # Logging
    tb_dir = os.path.join(run_dir, "tb")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    ensure_dir(tb_dir)
    ensure_dir(ckpt_dir)
    writer = SummaryWriter(log_dir=tb_dir)

    # Save config
    config_dict = {
        "steps": steps,
        "batch_size": batch_size,
        "act_size": act_size,
        "dict_size": dict_size,
        "k": k,
        "lr": lr,
        "seed": seed,
        "device": device_str,
        "sae_type": sae_type,
        "data_variant": data_variant,
        "bandwidth": bandwidth,
        "target_l0": target_l0,
        "l1_coeff": effective_l1_coeff,
        "normalize_activations": normalize_activations,
        "norm_factor": norm_factor,
    }
    if sae_type in ("ort", "ort_new"):
        config_dict["ort_coeff"] = ort_coeff
    if sae_type == "ort_new":
        config_dict["ort_n_chunks"] = int(ort_n_chunks)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    # Save GT dictionary and feature probabilities only if not provided externally
    if not gt_path or not probs_path:
        gt_local_path = os.path.join(run_dir, "gt_dictionary.pt")
        probs_local_path = os.path.join(run_dir, "feature_probs.pt")
        if not (os.path.exists(gt_local_path) and os.path.exists(probs_local_path)):
            torch.save(gt_dict.detach().cpu(), gt_local_path)
            torch.save(sampler.get_feature_probs().detach().cpu(), probs_local_path)

    for step in range(1, steps + 1):
        x = sampler.sample(batch_size).to(device=device, dtype=dtype)
        if normalize_activations and norm_factor != 0.0:
            x = x / norm_factor
        out = sae(x)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        if hasattr(sae, "make_decoder_weights_and_grad_unit_norm"):
            sae.make_decoder_weights_and_grad_unit_norm()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % log_every == 0:
            # Scalars from model output
            for key in ["loss", "l2_loss", "l1_loss", "l0_norm", "l1_norm", "aux_loss", "ort_loss"]:
                if key in out:
                    val = out[key]
                    val = val.item() if isinstance(val, torch.Tensor) else float(val)
                    log_scalar(writer, f"train/{key}", val, step)
            if "num_dead_features" in out:
                log_scalar(
                    writer, "train/num_dead_features", float(out["num_dead_features"]), step
                )
            if "threshold" in out:
                val = out["threshold"]
                if isinstance(val, torch.Tensor):
                    val = float(val.detach().cpu().item())
                log_scalar(writer, "train/threshold", val, step)
            # Explained variance ratio on current batch
            with torch.no_grad():
                x_hat = out["sae_out"]
                evr = explained_variance_ratio(x, x_hat)
                evr_mse = explained_variance_ratio_mse(x, x_hat)
            log_scalar(writer, "metrics/explained_variance_ratio", evr, step)
            log_scalar(writer, "metrics/explained_variance_ratio_mse", evr_mse, step)

        if step % metric_every == 0:
            with torch.no_grad():
                avg_cos = avg_max_cosine(gt_dict, sae.W_dec)
            log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, step)

    # Final metric and checkpoint
    with torch.no_grad():
        avg_cos = avg_max_cosine(gt_dict, sae.W_dec)
    log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, steps)
    with torch.no_grad():
        mmic = mean_max_intra_dict_cosine(sae.W_dec)
    log_scalar(writer, "metrics/mean_max_intra_dict_cosine", mmic, steps)
    save_checkpoint(ckpt_dir, sae, sae_cfg, steps)
    writer.flush()
    writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--act-size", type=int, default=100)
    parser.add_argument("--dict-size", type=int, default=3200)
    parser.add_argument("--k", type=int, default=20)
    # Match dictionary_learning JumpReluTrainer default lr
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--metric-every", type=int, default=500)
    parser.add_argument(
        "--run-dir", type=str, default="runs/toy_sae/batch_topk/seed_0"
    )
    parser.add_argument("--gt-path", type=str, default="")
    parser.add_argument("--probs-path", type=str, default="")
    parser.add_argument(
        "--sae-type",
        type=str,
        default="batch_topk",
        choices=["batch_topk", "topk", "jumprelu", "relu", "ort", "ort_new", "matryoshka"],
    )
    parser.add_argument(
        "--data-variant",
        type=str,
        default="varying",
        choices=["varying", "uniform"],
        help="Synthetic data activation probability variant",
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
        action="store_true",
        help="Normalize inputs to unit mean squared norm (dictionary_learning style).",
    )
    parser.add_argument(
        "--ort-coeff",
        type=float,
        default=0.0,
        help="Orthogonality penalty coefficient for OrtSAE",
    )
    parser.add_argument(
        "--ort-n-chunks",
        type=int,
        default=32,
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

    train_single(
        steps=args.steps,
        batch_size=args.batch_size,
        act_size=args.act_size,
        dict_size=args.dict_size,
        k=args.k,
        lr=args.lr,
        seed=args.seed,
        device_str=args.device,
        log_every=args.log_every,
        metric_every=args.metric_every,
        run_dir=args.run_dir,
        gt_path=args.gt_path,
        probs_path=args.probs_path,
        sae_type=args.sae_type,
        data_variant=args.data_variant,
        bandwidth=args.bandwidth,
        target_l0=args.target_l0,
        l1_coeff=args.l1_coeff,
        normalize_activations=args.normalize_activations,
        ort_coeff=args.ort_coeff,
        ort_n_chunks=args.ort_n_chunks,
        group_fractions=args.group_fractions,
    )


if __name__ == "__main__":
    main()



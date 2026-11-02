"""
Full freeze/init SAE sweep for Qwen2.5-3B.

Variants (trainer_0..5), each for BatchTopK and JumpReLU:
  0 Fully-Trained (iso)
  1 Soft-Frozen Decoder (iso)
  2 Frozen Decoder (iso)
  3 Frozen Decoder (cov)
  4 Frozen Encoder (iso)
  5 Frozen Encoder (cov)

Default layer order: mid (18) -> 25% (9) -> 75% (26).
"""

from __future__ import annotations

import argparse
import gc
import math
import os

import torch as t
from huggingface_hub import login
from transformers import AutoModelForCausalLM

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.trainers.batch_top_k import BatchTopKTrainerUnified
from dictionary_learning.trainers.jumprelu import JumpReluTrainerUnified
from dictionary_learning.training import trainSAE
from dictionary_learning.utils import get_submodule, hf_dataset_to_generator


VARIANT_SPECS = [
    # trainer_id, freeze_encoder, cos_sim_threshold, init_method, name_tag
    (0, False, 0.0, "isotropic", "dec_freeze_0.0_iso"),
    (1, False, 0.8, "isotropic", "dec_freeze_0.8_iso"),
    (2, False, 1.0, "isotropic", "dec_freeze_1.0_iso"),
    (3, False, 1.0, "covariance", "dec_freeze_1.0_cov"),
    (4, True, 1.0, "isotropic", "enc_freeze_1.0_iso"),
    (5, True, 1.0, "covariance", "enc_freeze_1.0_cov"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen2.5-3B BatchTopK + JumpReLU freeze/init sweep."
    )
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-3B")
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[18, 9, 26],
        help="Layer order (default: mid -> 25%% -> 75%%).",
    )
    parser.add_argument("--k", type=int, default=160)
    parser.add_argument("--expansion-factor", type=int, default=32)
    parser.add_argument("--ctx-len", type=int, default=512)
    parser.add_argument("--sae-batch-size", type=int, default=4096)
    parser.add_argument("--llm-batch-size", type=int, default=32)
    parser.add_argument("--total-tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--stats-samples", type=int, default=100_000)
    parser.add_argument("--hf-repo-id", type=str, default="random_sae")
    parser.add_argument(
        "--architectures",
        type=str,
        nargs="+",
        default=["btk", "jpr"],
        choices=["btk", "jpr"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device. Prefer CUDA_VISIBLE_DEVICES to pin a physical GPU.",
    )
    return parser.parse_args()


def collect_activation_stats(activation_buffer, num_samples: int = 10_000):
    activations = []
    samples_collected = 0

    print(f"Collecting {num_samples} activation samples...")
    for batch in activation_buffer:
        activations.append(batch.detach().cpu())
        samples_collected += batch.shape[0]
        if samples_collected >= num_samples:
            break

    all_activations = t.cat(activations, dim=0)[:num_samples].float()
    mean = all_activations.mean(dim=0)
    centered = all_activations - mean.unsqueeze(0)
    cov = (centered.T @ centered) / (all_activations.shape[0] - 1)
    reg = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    cov = cov + reg
    return {"mean": mean, "cov": cov}


def build_btk_configs(
    *,
    activation_dim: int,
    dict_size: int,
    k: int,
    steps: int,
    layer: int,
    model_name: str,
    device: str,
    lr: float,
    seed: int,
    activation_stats: dict,
):
    configs = []
    for trainer_id, freeze_encoder, cos_sim, init_method, tag in VARIANT_SPECS:
        configs.append(
            {
                "trainer": BatchTopKTrainerUnified,
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "lr": lr,
                "freeze_encoder": freeze_encoder,
                "cos_sim_threshold": cos_sim,
                "init_stats": activation_stats,
                "init_method": init_method,
                "warmup_steps": 0,
                "decay_start": None,
                "steps": steps,
                "seed": seed,
                "wandb_name": (
                    f"qwen25_3b_layer{layer}_k{k}_{tag}_btk_trainer_{trainer_id}"
                ),
                "device": device,
                "layer": layer,
                "lm_name": model_name,
                "submodule_name": f"resid_post_layer_{layer}",
                "checkpoint_every": None,
            }
        )
    return configs


def build_jpr_configs(
    *,
    activation_dim: int,
    dict_size: int,
    k: int,
    steps: int,
    layer: int,
    model_name: str,
    device: str,
    lr: float,
    seed: int,
    activation_stats: dict,
):
    configs = []
    for trainer_id, freeze_encoder, cos_sim, init_method, tag in VARIANT_SPECS:
        configs.append(
            {
                "trainer": JumpReluTrainerUnified,
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "bandwidth": 0.001,
                "sparsity_penalty": 1.0,
                "sparsity_warmup_steps": 5000,
                "target_l0": k,
                "lr": lr,
                "freeze_encoder": freeze_encoder,
                "cos_sim_threshold": cos_sim,
                "init_stats": activation_stats,
                "init_method": init_method,
                "warmup_steps": 0,
                "decay_start": None,
                "steps": steps,
                "seed": seed,
                "wandb_name": (
                    f"qwen25_3b_layer{layer}_k{k}_{tag}_jpr_trainer_{trainer_id}"
                ),
                "device": device,
                "layer": layer,
                "lm_name": model_name,
                "submodule_name": f"resid_post_layer_{layer}",
                "checkpoint_every": None,
            }
        )
    return configs


def make_activation_buffer(
    *,
    model,
    submodule,
    activation_dim: int,
    ctx_len: int,
    llm_batch_size: int,
    sae_batch_size: int,
    device: str,
):
    num_contexts_per_sae_batch = sae_batch_size // ctx_len
    num_inputs_in_buffer = num_contexts_per_sae_batch * 100
    generator = hf_dataset_to_generator("Skylion007/openwebtext")
    return ActivationBuffer(
        generator,
        model,
        submodule,
        n_ctxs=num_inputs_in_buffer,
        ctx_len=ctx_len,
        refresh_batch_size=llm_batch_size,
        out_batch_size=sae_batch_size,
        io="out",
        d_submodule=activation_dim,
        device=device,
        remove_bos=True,
        remove_eos=True,
        remove_all_specials=True,
        add_special_tokens=True,
        max_activation_norm_multiple=10,
    )


def run_layer(args: argparse.Namespace, model, layer: int, device: str) -> None:
    print(f"\n===== Starting layer {layer} =====")
    submodule = get_submodule(model, layer)
    activation_dim = int(model.config.hidden_size)
    dict_size = activation_dim * args.expansion_factor
    steps = math.ceil(args.total_tokens / args.sae_batch_size)

    activation_buffer = make_activation_buffer(
        model=model,
        submodule=submodule,
        activation_dim=activation_dim,
        ctx_len=args.ctx_len,
        llm_batch_size=args.llm_batch_size,
        sae_batch_size=args.sae_batch_size,
        device=device,
    )
    activation_stats = collect_activation_stats(
        activation_buffer, num_samples=args.stats_samples
    )

    builders = {
        "btk": build_btk_configs,
        "jpr": build_jpr_configs,
    }

    for arch in args.architectures:
        trainer_configs = builders[arch](
            activation_dim=activation_dim,
            dict_size=dict_size,
            k=args.k,
            steps=steps,
            layer=layer,
            model_name=args.model_name,
            device=device,
            lr=args.lr,
            seed=args.seed,
            activation_stats=activation_stats,
        )
        runs_dir = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
        )
        save_root = os.path.join(
            runs_dir,
            f"qwen25_3b_resid_layer_{layer}_k_{args.k}_{arch}",
        )
        print(
            f"Launching {len(trainer_configs)} {arch.upper()} trainers "
            f"on layer {layer} ({steps} steps)..."
        )
        trainSAE(
            data=activation_buffer,
            trainer_configs=trainer_configs,
            steps=steps,
            save_steps=None,
            save_dir=None,
            log_steps=50,
            use_tensorboard=True,
            tensorboard_log_dir=os.path.join(save_root, "tensorboard"),
            device=device,
            autocast_dtype=t.bfloat16,
            normalize_activations=True,
            verbose=False,
            hf_repo_id=args.hf_repo_id,
        )
        print(f"Finished {arch.upper()} for layer {layer}")

    # Free buffer hooks/state before next layer
    del activation_buffer
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    print(f"===== Finished layer {layer} =====\n")


def main() -> None:
    args = parse_args()
    device = args.device

    # Match existing experiment scripts' HF auth pattern.



    print(f"Visible CUDA devices: {os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')}")
    print(f"Using torch device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Layers (in order): {args.layers}")
    print(f"Architectures: {args.architectures}")

    # HF auth via env (never hardcode tokens)
    _hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if _hf:
        login(_hf)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map={"": device}, dtype=t.bfloat16
    )
    model.eval()

    for layer in args.layers:
        run_layer(args, model, layer, device)


if __name__ == "__main__":
    main()

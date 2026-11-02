import argparse
import math
import os
import torch as t
from transformers import AutoModelForCausalLM
from huggingface_hub import login

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.training import trainSAE
from dictionary_learning.trainers.batch_top_k import BatchTopKTrainerUnified
from dictionary_learning.utils import get_submodule, hf_dataset_to_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unified BatchTopK v2 sweep on Gemma in one run."
    )
    parser.add_argument("--model-name", type=str, default="google/gemma-2-2b")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--k", type=int, default=160)
    parser.add_argument("--expansion-factor", type=int, default=8)
    parser.add_argument("--ctx-len", type=int, default=512)
    parser.add_argument("--sae-batch-size", type=int, default=4096)
    parser.add_argument("--llm-batch-size", type=int, default=64)
    parser.add_argument("--total-tokens", type=int, default=50_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--stats-samples", type=int, default=100_000)
    parser.add_argument("--hf-repo-id", type=str, default="random_sae")
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="HF token (optional). If omitted, script uses existing auth.",
    )
    return parser.parse_args()


def collect_activation_stats(activation_buffer, num_samples: int = 10_000):
    """Collect mean/covariance stats for covariance initialization."""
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


def build_trainer_configs(
    *,
    activation_dim: int,
    dict_size: int,
    dict_size_32: int,
    k: int,
    steps: int,
    layer: int,
    model_name: str,
    device: str,
    lr: float,
    seed: int,
    activation_stats: dict,
):
    common = {
        "trainer": BatchTopKTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        "k": k,
        "lr": lr,
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": seed,
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
        "init_stats": activation_stats,
    }

    configs = []

    # 1) trainer_0 / trainer_1 / trainer_3 / trainer_4 with expansion factor 8
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size,
    #         "freeze_encoder": False,
    #         "cos_sim_threshold": 0.0,
    #         "init_method": "isotropic",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_dec_freeze_0.0_iso_btk_trainer_0",
    #     }
    # )
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size,
    #         "freeze_encoder": False,
    #         "cos_sim_threshold": 0.8,
    #         "init_method": "isotropic",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_dec_freeze_0.8_iso_btk_trainer_1",
    #     }
    # )
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size,
    #         "freeze_encoder": False,
    #         "cos_sim_threshold": 1.0,
    #         "init_method": "covariance",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_dec_freeze_1.0_cov_btk_trainer_3",
    #     }
    # )
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size,
    #         "freeze_encoder": True,
    #         "cos_sim_threshold": 1.0,
    #         "init_method": "isotropic",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_enc_freeze_1.0_iso_btk_trainer_4",
    #     }
    # )

    # 2) trainer_3 variant: half decoder vectors hard-frozen (expansion factor 32)
    configs.append(
        {
            **common,
            "dict_size": dict_size_32,
            "freeze_encoder": False,
            "cos_sim_threshold": 1.0,
            "hard_freeze_feature_fraction": 0.5,
            "init_method": "isotropic",
            "wandb_name": f"gemma2_2b_layer{layer}_ef32_k{k}_dec_freeze_half_iso_btk_trainer_3_half",
        }
    )

    # 3) trainer_1 variants: cos_sim_threshold 0.9 and 0.95 (expansion factor 8)
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size_32,
    #         "freeze_encoder": False,
    #         "cos_sim_threshold": 0.9,
    #         "init_method": "isotropic",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_dec_freeze_0.9_iso_btk_trainer_1_cos0p9",
    #     }
    # )
    # configs.append(
    #     {
    #         **common,
    #         "dict_size": dict_size_32,
    #         "freeze_encoder": False,
    #         "cos_sim_threshold": 0.95,
    #         "init_method": "isotropic",
    #         "wandb_name": f"gemma2_2b_layer{layer}_ef8_full_k{k}_dec_freeze_0.95_iso_btk_trainer_1_cos0p95",
    #     }
    # )

    return configs


def main():
    args = parse_args()
    device = "cuda:0" if t.cuda.is_available() else "cpu"



    # if args.hf_token:
    #     login(args.hf_token)

    # HF auth via env (never hardcode tokens)
    _hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if _hf:
        login(_hf)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()


    submodule = get_submodule(model, args.layer)
    activation_dim = int(model.config.hidden_size)
    dict_size = activation_dim * args.expansion_factor
    dict_size_32 = activation_dim * 32

    num_contexts_per_sae_batch = args.sae_batch_size // args.ctx_len
    num_inputs_in_buffer = num_contexts_per_sae_batch * 100
    generator = hf_dataset_to_generator("Skylion007/openwebtext")

    activation_buffer = ActivationBuffer(
        generator,
        model,
        submodule,
        n_ctxs=num_inputs_in_buffer,
        ctx_len=args.ctx_len,
        refresh_batch_size=args.llm_batch_size,
        out_batch_size=args.sae_batch_size,
        io="out",
        d_submodule=activation_dim,
        device=device,
        remove_bos=True,
        remove_eos=True,
        remove_all_specials=True,
        add_special_tokens=True,
    )

    steps = math.ceil(args.total_tokens / args.sae_batch_size)
    activation_stats = collect_activation_stats(
        activation_buffer, num_samples=args.stats_samples
    )
    trainer_configs = build_trainer_configs(
        activation_dim=activation_dim,
        dict_size=dict_size,
        dict_size_32=dict_size_32,
        k=args.k,
        steps=steps,
        layer=args.layer,
        model_name=args.model_name,
        device=device,
        lr=args.lr,
        seed=args.seed,
        activation_stats=activation_stats,
    )

    save_root = os.path.join(
        "../runs", f"gemma2_2b_resid_layer_{args.layer}_k_{args.k}_btk_unified_v2_full"
    )
    print(f"Launching {len(trainer_configs)} BatchTopK trainers in one run...")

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


if __name__ == "__main__":
    main()

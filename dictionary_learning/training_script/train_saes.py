"""
Training script for Sparse Autoencoders (SAEs) with random decoder initialization and freezing strategies.

This script trains SAEs on language model activations using various initialization and freezing
techniques to study the impact of random decoder initialization on SAE performance.

Key Features:
- Multiple SAE architectures (BatchTopK, JumpReLU)
- Random decoder initialization strategies:
  * Isotropic: Random unit-norm vectors
  * Covariance-based: Sampled from activation covariance
- Decoder/encoder freezing with cosine similarity thresholds
- Integration with HuggingFace Hub for model storage

Configuration:
- model_name: Language model to extract activations from
- layer: Which layer to extract activations from
- k: Sparsity parameter (number of active features)
- init_method: "isotropic" or "covariance"
- freeze_encoder: Whether to freeze the encoder
- cos_sim_threshold: Threshold for soft-freezing decoder (0.0=no freeze, 1.0=hard freeze)
"""

import math
import os
import torch as t
from transformers import AutoModelForCausalLM
import numpy as np
from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.utils import hf_dataset_to_generator, get_submodule
from dictionary_learning.training import trainSAE
from dictionary_learning.trainers.batch_top_k import BatchTopKTrainerUnified
from dictionary_learning.trainers.top_k import TopKTrainerUnified
from dictionary_learning.trainers.standard import StandardTrainer, StandardTrainerAprilUpdate
from dictionary_learning.trainers.jumprelu import JumpReluTrainer, JumpReluTrainerUnified, JumpReluAutoEncoderUnified
from huggingface_hub import login



def _run_prefix(model_name: str) -> str:
    """Short tag used in wandb / HF folder names (matches paper checkpoints)."""
    mapping = {
        "google/gemma-2-2b": "gemma2_2b",
        "gemma-2-2b": "gemma2_2b",
        "meta-llama/Meta-Llama-3-8B": "llama3_8b",
        "Qwen/Qwen2.5-3B": "qwen25_3b",
    }
    if model_name in mapping:
        return mapping[model_name]
    return model_name.split("/")[-1].replace("-", "_").replace(".", "").lower()


def main():
    device = "cuda:0" if t.cuda.is_available() else "cpu"

    # Override via env (see scripts/run_train_baselines.sh). Defaults = paper main setting.
    model_name = os.environ.get("RDICT_MODEL", "google/gemma-2-2b")
    layer = int(os.environ.get("RDICT_LAYER", "12"))
    ctx_len = 512
    total_tokens = int(os.environ.get("RDICT_TOTAL_TOKENS", "500000000"))
    checkpoint_interval = 5_000
    k = int(os.environ.get("RDICT_K", "160"))
    arch = os.environ.get("RDICT_ARCH", "jpr").lower()  # jpr | btk
    run_prefix = _run_prefix(model_name)
    arch_tag = "jpr" if arch == "jpr" else "btk"

    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()


    submodule = get_submodule(model, layer)
    activation_dim = model.config.hidden_size

    sae_batch_size = 4096
    # Gemma can use larger LLM batches; Llama often needs smaller ones.
    default_llm_bs = "512" if "gemma" in model_name.lower() else "64"
    llm_batch_size = int(os.environ.get("RDICT_LLM_BATCH_SIZE", default_llm_bs))
    num_contexts_per_sae_batch = sae_batch_size // ctx_len
    num_inputs_in_buffer = num_contexts_per_sae_batch * 100

    generator = hf_dataset_to_generator("Skylion007/openwebtext")

    activation_buffer = ActivationBuffer(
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
    )

    steps = math.ceil(total_tokens / sae_batch_size)

    expansion_factor = 32
    # Paper checkpoints use dict_size=73728 across Gemma/Llama/Qwen runs.
    dict_size = int(os.environ.get("RDICT_DICT_SIZE", "73728"))
    if dict_size <= 0:
        dict_size = activation_dim * expansion_factor

    print("Collecting activation statistics for covariance initialization...")
    activation_stats = collect_activation_stats(activation_buffer, num_samples=100000)
    print(f"Collected stats: mean shape {activation_stats['mean'].shape}, cov shape {activation_stats['cov'].shape}")

    trainer_configs = []

    trainer_configs.append({
        # "trainer": BatchTopKTrainerUnified,
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        # "k": k,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k, 

        "lr": 1e-4,
        "freeze_encoder": False,
        "cos_sim_threshold": 0.0,  
        "init_stats": activation_stats,
        "init_method": "isotropic",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_0.0_iso_jpr",
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_dec_freeze_0.0_iso_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    trainer_configs.append({
        # "trainer": BatchTopKTrainerUnified,
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        # "k": k,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k, 

        "lr": 1e-4,
        "freeze_encoder": False,
        "cos_sim_threshold": 0.8, 
        "init_stats": activation_stats,
        "init_method": "isotropic",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_0.8_iso_jpr",
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_dec_freeze_0.8_iso_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    trainer_configs.append({
        # "trainer": BatchTopKTrainerUnified,
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,

        # "k": k,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k, 

        "lr": 1e-4,
        "freeze_encoder": False,
        "cos_sim_threshold": 1.0,  # Hard freeze
        "init_stats": activation_stats,
        "init_method": "isotropic",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_1.0_iso_jpr",
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_dec_freeze_1.0_iso_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    trainer_configs.append({
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k,
        "lr": 1e-4,
        "freeze_encoder": False,
        "cos_sim_threshold": 1.0,  # Hard freeze decoder
        "init_stats": activation_stats,
        "init_method": "covariance",  # Initialize from activation covariance
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42,
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_dec_freeze_1.0_cov_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    trainer_configs.append({
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k,
        "lr": 1e-4,
        "freeze_encoder": True,  # Freeze encoder instead of decoder
        "cos_sim_threshold": 1.0,
        "init_stats": activation_stats,
        "init_method": "isotropic",  # Random unit-norm initialization
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42,
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_enc_freeze_1.0_iso_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    trainer_configs.append({
        "trainer": JumpReluTrainerUnified,
        "activation_dim": activation_dim,
        "dict_size": dict_size,
        "bandwidth": 0.001,
        "sparsity_penalty": 1.0,
        "sparsity_warmup_steps": 5000,
        "target_l0": k,
        "lr": 1e-4,
        "freeze_encoder": True,  # Freeze encoder instead of decoder
        "cos_sim_threshold": 1.0,
        "init_stats": activation_stats,
        "init_method": "covariance",  # Initialize from activation covariance
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42,
        "wandb_name": f"{run_prefix}_layer{layer}_k{k}_enc_freeze_1.0_cov_{arch_tag}",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })


    # Optionally swap JumpReLU trainers for BatchTopK (same freeze/init grid).
    if arch == "btk":
        converted = []
        for cfg in trainer_configs:
            cfg = dict(cfg)
            cfg["trainer"] = BatchTopKTrainerUnified
            cfg["k"] = k
            for drop in ("bandwidth", "sparsity_penalty", "sparsity_warmup_steps", "target_l0"):
                cfg.pop(drop, None)
            converted.append(cfg)
        trainer_configs = converted
        print(f"Using BatchTopKTrainerUnified for {len(trainer_configs)} freeze/init variants")
    else:
        print(f"Using JumpReluTrainerUnified for {len(trainer_configs)} freeze/init variants")

    # Local run root (checkpoints + tensorboard). Prefer local saves; Hub upload is optional.
    save_root = os.path.join(
        os.environ.get("RDICT_SAVE_ROOT", "../runs"),
        f"{run_prefix}_resid_layer_{layer}_k_{k}_{arch_tag}",
    )
    # Empty / unset RDICT_HF_REPO → local-only (no Hub upload).
    global_hf_repo_id = os.environ.get("RDICT_HF_REPO", "").strip() or None
    # Always keep a local save_dir so checkpoints exist without Hub.
    local_save_dir = save_root

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=None,
        save_dir=local_save_dir,
        log_steps=50,
        use_tensorboard=True,
        tensorboard_log_dir=os.path.join(save_root, "tensorboard"),
        device=device,
        autocast_dtype=t.bfloat16,
        normalize_activations=True,
        verbose=False,
        hf_repo_id=global_hf_repo_id,
    )


def collect_activation_stats(activation_buffer, num_samples=10000):
    """
    Collect activation statistics (mean and covariance) for covariance initialization.
    """
    activations = []
    samples_collected = 0
    
    print(f"Collecting {num_samples} activation samples...")
    
    for batch in activation_buffer:
        activations.append(batch.detach().cpu())
        samples_collected += batch.shape[0]
        
        if samples_collected >= num_samples:
            break
    
    all_activations = t.cat(activations, dim=0)[:num_samples] 
    
    all_activations = all_activations.float()
    
    mean = all_activations.mean(dim=0)
    centered = all_activations - mean.unsqueeze(0)
    cov = (centered.T @ centered) / (all_activations.shape[0] - 1)
    
    reg = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    cov = cov + reg
    
    return {
        "mean": mean,
        "cov": cov
    }


if __name__ == "__main__":
    main()

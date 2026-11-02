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



def main():
    device = "cuda:0" if t.cuda.is_available() else "cpu"

    # model_name = "meta-llama/Meta-Llama-3-8B"
    model_name = "google/gemma-2-2b"
    layer = 16
    ctx_len = 512
    total_tokens = 500_000_000
    checkpoint_interval = 5_000


    # HF auth via env (never hardcode tokens)
    _hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if _hf:
        login(_hf)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()


    # Select residual stream submodule for the specified layer
    submodule = get_submodule(model, layer)
    activation_dim = model.config.hidden_size

    # Buffer / batching
    sae_batch_size = 4096
    # llm_batch_size = 512
    llm_batch_size = 64
    num_contexts_per_sae_batch = sae_batch_size // ctx_len
    num_inputs_in_buffer = num_contexts_per_sae_batch * 100

    # Dataset: OpenWebText
    generator = hf_dataset_to_generator("Skylion007/openwebtext")

    # Activation buffer over residual stream outputs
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

    # Steps for ~total tokens
    steps = math.ceil(total_tokens / sae_batch_size)

    # SAE config: K fixed at 160
    expansion_factor = 32
    dict_size = activation_dim * expansion_factor
    dict_size = 73728
    k = 160

    # Collect activation statistics for covariance initialization
    print("Collecting activation statistics for covariance initialization...")
    activation_stats = collect_activation_stats(activation_buffer, num_samples=100000)
    print(f"Collected stats: mean shape {activation_stats['mean'].shape}, cov shape {activation_stats['cov'].shape}")

    trainer_configs = []

    # trainer_0
    # trainer_configs.append({
    #     # "trainer": BatchTopKTrainerUnified,
    #     "trainer": JumpReluTrainerUnified,
    #     "activation_dim": activation_dim,
    #     "dict_size": dict_size,
    #     # "k": k,
    #     "bandwidth": 0.001,
    #     "sparsity_penalty": 1.0,
    #     "sparsity_warmup_steps": 5000,
    #     "target_l0": k, 

    #     "lr": 1e-4,
    #     "freeze_encoder": False,
    #     "cos_sim_threshold": 0.0,  
    #     "init_stats": activation_stats,
    #     "init_method": "isotropic",
    #     "warmup_steps": 0,
    #     "decay_start": None,
    #     "steps": steps,
    #     "seed": 42, 
    #     # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_0.0_iso_jpr",
    #     "wandb_name": f"llama3_8b_layer{layer}_k{k}_dec_freeze_0.0_iso_jpr",
    #     "device": device,
    #     "layer": layer,
    #     "lm_name": model_name,
    #     "submodule_name": f"resid_post_layer_{layer}",
    #     "checkpoint_every": None,
    # })

    # # trainer_1
    # trainer_configs.append({
    #     # "trainer": BatchTopKTrainerUnified,
    #     "trainer": JumpReluTrainerUnified,
    #     "activation_dim": activation_dim,
    #     "dict_size": dict_size,
    #     # "k": k,
    #     "bandwidth": 0.001,
    #     "sparsity_penalty": 1.0,
    #     "sparsity_warmup_steps": 5000,
    #     "target_l0": k, 

    #     "lr": 1e-4,
    #     "freeze_encoder": False,
    #     "cos_sim_threshold": 0.8, 
    #     "init_stats": activation_stats,
    #     "init_method": "isotropic",
    #     "warmup_steps": 0,
    #     "decay_start": None,
    #     "steps": steps,
    #     "seed": 42, 
    #     # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_0.8_iso_jpr",
    #     "wandb_name": f"llama3_8b_layer{layer}_k{k}_dec_freeze_0.8_iso_jpr",
    #     "device": device,
    #     "layer": layer,
    #     "lm_name": model_name,
    #     "submodule_name": f"resid_post_layer_{layer}",
    #     "checkpoint_every": None,
    # })

    # #trainer_2
    # trainer_configs.append({
    #     # "trainer": BatchTopKTrainerUnified,
    #     "trainer": JumpReluTrainerUnified,
    #     "activation_dim": activation_dim,
    #     "dict_size": dict_size,

    #     # "k": k,
    #     "bandwidth": 0.001,
    #     "sparsity_penalty": 1.0,
    #     "sparsity_warmup_steps": 5000,
    #     "target_l0": k, 

    #     "lr": 1e-4,
    #     "freeze_encoder": False,
    #     "cos_sim_threshold": 1.0,  # Hard freeze
    #     "init_stats": activation_stats,
    #     "init_method": "isotropic",
    #     "warmup_steps": 0,
    #     "decay_start": None,
    #     "steps": steps,
    #     "seed": 42, 
    #     # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_1.0_iso_jpr",
    #     "wandb_name": f"llama3_8b_layer{layer}_k{k}_dec_freeze_1.0_iso_jpr",
    #     "device": device,
    #     "layer": layer,
    #     "lm_name": model_name,
    #     "submodule_name": f"resid_post_layer_{layer}",
    #     "checkpoint_every": None,
    # })

    # #trainer_3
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
        "init_method": "covariance",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_dec_freeze_1.0_cov_jpr",
        "wandb_name": f"llama3_8b_layer{layer}_k{k}_dec_freeze_1.0_cov_jpr",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })

    #trainer_4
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
        "freeze_encoder": True,
        "cos_sim_threshold": 1.0,  # Hard freeze
        "init_stats": activation_stats,
        "init_method": "isotropic",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_enc_freeze_1.0_cov_jpr",
        "wandb_name": f"llama3_8b_layer{layer}_k{k}_enc_freeze_1.0_cov_jpr",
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
        "freeze_encoder": True,
        "cos_sim_threshold": 1.0,  # Hard freeze
        "init_stats": activation_stats,
        "init_method": "covariance",
        "warmup_steps": 0,
        "decay_start": None,
        "steps": steps,
        "seed": 42, 
        # "wandb_name": f"gemma2_2b_layer{layer}_k{k}_enc_freeze_1.0_cov_jpr",
        "wandb_name": f"llama3_8b_layer{layer}_k{k}_enc_freeze_1.0_cov_jpr",
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": f"resid_post_layer_{layer}",
        "checkpoint_every": None,
    })





    # trainer_configs.append({
    #     "trainer": JumpReluTrainer,
    #     "activation_dim": activation_dim,
    #     "dict_size": dict_size,
    #     "bandwidth": 0.001,
    #     "sparsity_penalty": 1.0,
    #     "sparsity_warmup_steps": 5000,
    #     "target_l0": 160, 
    #     "lr": 1e-4,
    #     "warmup_steps": 0,
    #     "decay_start": None,
    #     "steps": steps,
    #     "seed": 42, 
    #     "wandb_name": f"gemma2_2b_layer{layer}_k{k}_jprelu",
    #     "device": device,
    #     "layer": layer,
    #     "lm_name": model_name,
    #     "submodule_name": f"resid_post_layer_{layer}",
    #     "checkpoint_every": None,
    # })

    # StandardTrainerAprilUpdate with varying L1 penalties
    # standard_l1_penalties = list(np.logspace(-1.50307035193, -1.18708664336, 5))
    # print(f"standard_l1_penalties: {standard_l1_penalties}")
    # for l1_penalty in standard_l1_penalties:
    #     trainer_configs.append({
    #         "trainer": StandardTrainerAprilUpdate,
    #         # "trainer": StandardTrainer,
    #         "activation_dim": activation_dim,
    #         "dict_size": dict_size,
    #         "lr": 1e-4,
    #         "l1_penalty": l1_penalty,
    #         "warmup_steps": 1000,
    #         "sparsity_warmup_steps": 5000,
    #         "decay_start": None,
    #         "steps": steps,
    #         "seed": 42,
    #         "wandb_name": f"gemma2_2b_layer{layer}_april_relu_l1_{str(l1_penalty).replace('.', 'p')}",
    #         "device": device,
    #         "layer": layer,
    #         "lm_name": model_name,
    #         "submodule_name": f"resid_post_layer_{layer}",
    #         "checkpoint_every": None,
    #     })


    # save_root = os.path.join("../runs", f"gemma2_resid_layer_{layer}_k_{k}_btk")
    save_root = os.path.join("../runs", f"llama3_8b_resid_layer_{layer}_k_{k}_jpr")

    # Use a single HF repo for all trainers
    global_hf_repo_id = "random_sae"

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=None,
        save_dir=None,  # do not save local checkpoints; push to HF instead
        log_steps=50,  # log every 50 steps (includes cos stats)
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
    
    # Concatenate all collected activations
    all_activations = t.cat(activations, dim=0)[:num_samples]  # Truncate to exact number
    
    # Convert to float32 for numerical stability in covariance computation and inversion
    all_activations = all_activations.float()
    
    # Compute mean and covariance
    mean = all_activations.mean(dim=0)
    centered = all_activations - mean.unsqueeze(0)
    cov = (centered.T @ centered) / (all_activations.shape[0] - 1)
    
    # Add regularization to ensure positive-definite matrix
    reg = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    cov = cov + reg
    
    return {
        "mean": mean,
        "cov": cov
    }


if __name__ == "__main__":
    main()

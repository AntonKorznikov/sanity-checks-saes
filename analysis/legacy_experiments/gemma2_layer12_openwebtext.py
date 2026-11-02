import math
import os
import torch as t
from transformers import AutoModelForCausalLM

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.utils import hf_dataset_to_generator, get_submodule
from dictionary_learning.training import trainSAE, compute_activation_stats
from dictionary_learning.trainers.top_k import TopKTrainer, AutoEncoderTopK


def main():
    device = "cuda:0" if t.cuda.is_available() else "cpu"

    model_name = "google/gemma-2-2b"
    layer = 12  # 12th layer residual stream
    ctx_len = 512
    total_tokens = 500_000_000

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", torch_dtype=t.bfloat16
    ).to(device)
    model.eval()

    # Select residual stream submodule for the specified layer
    submodule = get_submodule(model, layer)
    activation_dim = model.config.hidden_size

    # Buffer / batching
    sae_batch_size = 8192  # tokens per SAE step
    llm_batch_size = 512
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

    # Compute steps to reach ~500k tokens
    steps = math.ceil(total_tokens / sae_batch_size)

    # Pre-pass: compute mean and covariance from a few batches of true activations
    stats_steps = min(5, steps)  # ~5 * 8192 ≈ 40k tokens for stable stats
    init_stats = compute_activation_stats(activation_buffer, steps=stats_steps, dtype=t.float32)

    # SAE configs
    expansion_factor = 32
    dict_size = activation_dim * expansion_factor
    k_values = [80, 160, 320]

    trainer_configs = []
    # Toggle: initialize unfrozen SAEs the same way as frozen (use stats + encoder=decoder^T scaled)
    init_unfrozen_like_frozen = False
    for k in k_values:
        # Fully trainable TopK SAE
        trainer_configs.append(
            {
                "trainer": TopKTrainer,
                "dict_class": AutoEncoderTopK,
                "lr": None,  # use scaling law
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "auxk_alpha": 1 / 32,
                "warmup_steps": 0,
                "decay_start": None,
                "steps": steps,
                "seed": 42,
                "wandb_name": f"TopK_full_gemma2_layer{layer}_k{k}",
                "device": device,
                "layer": layer,
                "lm_name": model_name,
                "submodule_name": f"resid_post_layer_{layer}",
                "freeze_decoder": False,
                "init_like_frozen": init_unfrozen_like_frozen,
                **({"init_stats": init_stats} if init_unfrozen_like_frozen else {}),
            }
        )

        # Frozen-decoder TopK SAE initialized from activation stats
        # trainer_configs.append(
        #     {
        #         "trainer": TopKTrainer,
        #         "dict_class": AutoEncoderTopK,
        #         "lr": None,  # use scaling law
        #         "activation_dim": activation_dim,
        #         "dict_size": dict_size,
        #         "k": k,
        #         "auxk_alpha": 1 / 32,
        #         "warmup_steps": 0,
        #         "decay_start": None,
        #         "steps": steps,
        #         "seed": 42,
        #         "wandb_name": f"TopK_frozen_gemma2_layer{layer}_k{k}",
        #         "device": device,
        #         "layer": layer,
        #         "lm_name": model_name,
        #         "submodule_name": f"resid_post_layer_{layer}",
        #         "freeze_decoder": True,
        #         "init_stats": init_stats,
        #         "init_like_frozen": True,
        #     }
        # )

    save_root = os.path.join("./runs", f"gemma2_resid_layer_{layer}")

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=None,
        save_dir=save_root,
        log_steps=5,
        use_tensorboard=True,
        tensorboard_log_dir=os.path.join(save_root, "tensorboard"),
        device=device,
        autocast_dtype=t.bfloat16,
        verbose=False,
    )


if __name__ == "__main__":
    main()



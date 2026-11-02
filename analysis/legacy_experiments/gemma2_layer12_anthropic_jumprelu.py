import math
import os
import torch as t
from transformers import AutoModelForCausalLM

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.utils import hf_dataset_to_generator, get_submodule
from dictionary_learning.training import trainSAE
from dictionary_learning.trainers.jumprelu_anthropic import JumpReLUAnthropicTrainer, JumpReluAutoEncoder


def main():
    device = "cuda:0" if t.cuda.is_available() else "cpu"

    model_name = "google/gemma-2-2b"
    layer = 12
    ctx_len = 512
    total_tokens = 500_000_000

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()

    # Select residual stream submodule for the specified layer
    submodule = get_submodule(model, layer)
    activation_dim = model.config.hidden_size

    # Buffer / batching
    sae_batch_size = 8192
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

    # Steps for ~total tokens
    steps = math.ceil(total_tokens / sae_batch_size)

    # SAE config: expansion factor and Anthropics defaults
    expansion_factor = 32
    dict_size = activation_dim * expansion_factor

    trainer_configs = []

    trainer_configs.append(
        {
            "trainer": JumpReLUAnthropicTrainer,
            "dict_class": JumpReluAutoEncoder,
            "lr": 2e-4,
            "activation_dim": activation_dim,
            "dict_size": dict_size,
            "steps": steps,
            "seed": 42,
            "wandb_name": f"Anthropic_JumpReLU_gemma2_layer{layer}",
            "device": device,
            "layer": layer,
            "lm_name": model_name,
            "submodule_name": f"resid_post_layer_{layer}",
            # Anthropic hyperparameters
            "bandwidth": 2.0,
            "lambda_s": 20.0,
            "lambda_p": 3e-5,
            "c_tanh": 4.0,
        }
    )

    trainer_configs.append(
        {
            "trainer": JumpReLUAnthropicTrainer,
            "dict_class": JumpReluAutoEncoder,
            "lr": 2e-4,
            "activation_dim": activation_dim,
            "dict_size": dict_size,
            "steps": steps,
            "seed": 42,
            "wandb_name": f"Anthropic_JumpReLU_gemma2_layer{layer}",
            "device": device,
            "layer": layer,
            "lm_name": model_name,
            "submodule_name": f"resid_post_layer_{layer}",
            # Anthropic hyperparameters
            "bandwidth": 2.0,
            "lambda_s": 20.0,
            "lambda_p": 3e-4,
            "c_tanh": 4.0,
        }
    )


    save_root = os.path.join("./runs", f"gemma2_resid_layer_{layer}_anthropic_jumprelu")

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=None,
        save_dir=save_root,
        log_steps=50,
        use_tensorboard=True,
        tensorboard_log_dir=os.path.join(save_root, "tensorboard"),
        device=device,
        autocast_dtype=t.bfloat16,
        verbose=False,
    )


if __name__ == "__main__":
    main()



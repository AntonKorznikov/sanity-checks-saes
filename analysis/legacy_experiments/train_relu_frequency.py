import math
import os
import torch as t
from transformers import AutoModelForCausalLM

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.utils import hf_dataset_to_generator, get_submodule
from dictionary_learning.training import trainSAE
from dictionary_learning.trainers import ReLUFrequencyTrainer


def main():
    device = "cuda:0" if t.cuda.is_available() else "cpu"

    # Model / submodule selection
    model_name = "google/gemma-2-2b"
    layer = 12  # residual stream layer index
    ctx_len = 512

    # Total tokens to pass through buffer for calibration
    total_tokens = 1_000_000  # adjust as needed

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

    # Steps to reach desired token budget
    steps = math.ceil(total_tokens / sae_batch_size)

    # SAE size (expansion factor)
    expansion = 32
    dict_size = activation_dim * expansion

    # Try several target activation frequencies
    t_values = [1e-2, 1e-3, 1e-4]

    trainer_configs = []
    for i, t_target in enumerate(t_values):
        trainer_configs.append(
            {
                "trainer": ReLUFrequencyTrainer,
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "steps": steps,
                "device": device,
                "layer": layer,
                "lm_name": model_name,
                "t_target": t_target,
                "wandb_name": f"ReLUFreq_t_{t_target:g}",
                "submodule_name": f"resid_post_layer_{layer}",
                # Optional: custom index to separate save dirs
                "trainer_index": i,
            }
        )

    save_root = os.path.join("./runs", f"gemma2_resid_layer_{layer}_relu_freq")

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=None,
        save_dir=save_root,
        log_steps=10,
        use_tensorboard=True,
        tensorboard_log_dir=os.path.join(save_root, "tensorboard"),
        device=device,
        autocast_dtype=t.bfloat16,
        verbose=False,
    )


if __name__ == "__main__":
    main()



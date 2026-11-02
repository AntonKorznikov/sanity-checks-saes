import os
import math
import json
import torch as t
import numpy as np
from transformers import AutoModelForCausalLM

from dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.utils import get_submodule, hf_dataset_to_generator
from dictionary_learning.training import trainSAE, compute_activation_stats
from dictionary_learning.trainers.top_k import TopKTrainer, AutoEncoderTopK


def load_feature_stats(stats_path: str):
    with open(stats_path, "r") as f:
        return json.load(f)


def compute_per_k_init_from_trained(run_dir: str, threshold: float = 1.0):
    """
    For each unfrozen trained SAE in run_dir, build per-K initialization:
    - b_dec := trained b_dec for that SAE
    - b_enc := trained encoder.bias for that SAE
    - cov := covariance of decoder columns filtered to cos(init, final) < threshold
    Returns dict: K -> (init_stats: {mean, cov}, b_enc)
    """
    # Find trainer_* dirs
    trainer_dirs = [
        os.path.join(run_dir, d)
        for d in sorted(os.listdir(run_dir))
        if d.startswith("trainer_") and os.path.isdir(os.path.join(run_dir, d))
    ]

    per_k = {}
    for td in trainer_dirs:
        cfg_path = os.path.join(td, "config.json")
        try:
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
        except Exception:
            continue
        if cfg.get("trainer", {}).get("freeze_decoder", False):
            continue
        k_val = cfg.get("trainer", {}).get("k", None)
        if k_val is None:
            continue

        # Load final weights and biases
        ae_path = os.path.join(td, "ae.pt")
        if not os.path.exists(ae_path):
            continue
        state = t.load(ae_path, map_location="cpu")
        Wt = state["decoder.weight"].to(dtype=t.float32)
        b_dec = state.get("b_dec")
        b_enc = state.get("encoder.bias")
        if b_dec is None or b_enc is None:
            continue
        b_dec = b_dec.to(dtype=t.float32)
        b_enc = b_enc.to(dtype=t.float32)

        # Load initial decoder (for cosine filtering)
        init_path = os.path.join(td, "initial_decoder.pt")
        if not os.path.exists(init_path):
            init_path = os.path.join(td, "decoder_step_0.pt")
        if not os.path.exists(init_path):
            continue
        W0 = t.load(init_path, map_location="cpu").to(dtype=t.float32)

        # Filter columns by cosine similarity threshold
        W0_n = t.linalg.norm(W0, dim=0).clamp_min(1e-12)
        Wt_n = t.linalg.norm(Wt, dim=0).clamp_min(1e-12)
        cos = ((W0 * Wt).sum(dim=0) / (W0_n * Wt_n))
        mask = (cos < threshold)
        Wt_filt = Wt[:, mask]
        if Wt_filt.numel() == 0:
            continue

        mean_col = Wt_filt.mean(dim=1, keepdim=True)
        mean_col1 = Wt_filt.mean(dim=1, keepdim=False)
        # centered = Wt_filt
        centered = Wt_filt - mean_col
        N = centered.shape[1]
        cov = (centered @ centered.T) / max(N - 1, 1)

        per_k[int(k_val)] = ({"mean": b_dec + mean_col1, "cov": cov}, b_enc)

    if not per_k:
        raise RuntimeError("No per-K initialization could be computed from trained SAEs.")

    return per_k


def main():
    device = "cuda" if t.cuda.is_available() else "cpu"

    # Previous run directory with trained SAEs and stats
    prev_run_dir = os.environ.get("PREV_RUN_DIR", "/home/korznikov/random_dict/runs/gemma2_resid_layer_12")

    # New run parameters (reuse model/layer/ctx_len/steps)
    model_name = "google/gemma-2-2b"
    layer = 12
    ctx_len = 512
    total_tokens = 500_000_000

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()

    # Submodule and dims
    submodule = get_submodule(model, layer)
    activation_dim = model.config.hidden_size

    # Buffer / batching
    sae_batch_size = 8192
    llm_batch_size = 512
    num_contexts_per_sae_batch = sae_batch_size // ctx_len
    num_inputs_in_buffer = num_contexts_per_sae_batch * 100

    # Dataset: OpenWebText
    generator = hf_dataset_to_generator("Skylion007/openwebtext")

    # Activation buffer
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

    # Steps
    steps = math.ceil(total_tokens / sae_batch_size)

    # Compute per-K init from trained SAEs (filtered by cosine < 0.5)
    per_k_stats = compute_per_k_init_from_trained(prev_run_dir, threshold=1.0)

    # SAE configs
    expansion_factor = 32
    dict_size = activation_dim * expansion_factor
    k_values = [80, 160, 320]

    trainer_configs = []
    for idx, k in enumerate(k_values, start=6):
        if k not in per_k_stats:
            raise RuntimeError(f"Trained SAE for K={k} not found in {prev_run_dir}")
        init_stats, b_enc = per_k_stats[k]
        trainer_configs.append(
            {
                "trainer": TopKTrainer,
                "dict_class": AutoEncoderTopK,
                "lr": None,
                "activation_dim": activation_dim,
                "dict_size": dict_size,
                "k": k,
                "auxk_alpha": 0.0,  # no aux loss for frozen
                "warmup_steps": 0,
                "decay_start": None,
                "steps": steps,
                "seed": 42,
                "wandb_name": f"TopK_frozen_from_trained_gemma2_layer{layer}_k{k}",
                "device": device,
                "layer": layer,
                "lm_name": model_name,
                "submodule_name": f"resid_post_layer_{layer}",
                "freeze_decoder": True,
                "init_stats": init_stats,
                "init_b_enc": b_enc,
                "init_like_frozen": True,
                "trainer_index": idx,
                # Encoder = decoder^T scaled by 1/20
                # This is handled by init_like_frozen path; scale can be applied in trainer if needed.
            }
        )

    # Save new trainers to a separate folder to avoid clobbering, but log to the same tensorboard dir
    save_root = os.path.join(prev_run_dir + "_frozen_from_trained")
    os.makedirs(save_root, exist_ok=True)

    # Train with a separate TensorBoard directory for this run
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

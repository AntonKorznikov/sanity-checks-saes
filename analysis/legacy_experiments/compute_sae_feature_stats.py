import os
import json
import argparse
from typing import List, Dict

import torch as t
from transformers import AutoModelForCausalLM

from dictionary_learning.utils import get_submodule, load_dictionary, hf_dataset_to_generator
from dictionary_learning.pytorch_buffer import ActivationBuffer


def find_trainer_dirs(run_dir: str) -> List[str]:
    return [
        os.path.join(run_dir, d)
        for d in sorted(os.listdir(run_dir))
        if d.startswith("trainer_") and os.path.isdir(os.path.join(run_dir, d))
    ]


def is_unfrozen(trainer_dir: str) -> bool:
    cfg_path = os.path.join(trainer_dir, "config.json")
    try:
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        return not cfg.get("trainer", {}).get("freeze_decoder", False)
    except Exception:
        return False


def load_initial_decoder(trainer_dir: str) -> t.Tensor:
    init_path = os.path.join(trainer_dir, "initial_decoder.pt")
    if os.path.exists(init_path):
        return t.load(init_path, map_location="cpu")
    step0 = os.path.join(trainer_dir, "decoder_step_0.pt")
    if os.path.exists(step0):
        return t.load(step0, map_location="cpu")
    raise FileNotFoundError(
        f"No initial decoder found in {trainer_dir} (expected initial_decoder.pt or decoder_step_0.pt)"
    )


@t.no_grad()
def compute_stats_for_trainer(
    trainer_dir: str,
    model: AutoModelForCausalLM,
    layer: int,
    dataset_name: str,
    ctx_len: int,
    sae_batch_size: int,
    llm_batch_size: int,
    num_tokens: int,
    device: str,
) -> Dict:
    # Load SAE (final)
    dictionary, cfg = load_dictionary(trainer_dir, device)
    dictionary = dictionary.to(device=device, dtype=model.dtype)
    dictionary.eval()

    # Initial decoder for cosine similarity
    W0 = load_initial_decoder(trainer_dir).to(dtype=t.float32).cpu()
    Wt = dictionary.decoder.weight.detach().to(dtype=t.float32).cpu()
    # Cosine per column
    W0_norm = t.linalg.norm(W0, dim=0).clamp_min(1e-12)
    Wt_norm = t.linalg.norm(Wt, dim=0).clamp_min(1e-12)
    cos_sim = ((W0 * Wt).sum(dim=0) / (W0_norm * Wt_norm)).cpu().tolist()

    # Build activation buffer over same layer
    submodule = get_submodule(model, layer)
    activation_dim = cfg["trainer"]["activation_dim"]
    generator = hf_dataset_to_generator(dataset_name)
    buffer = ActivationBuffer(
        generator,
        model,
        submodule,
        n_ctxs=(sae_batch_size // ctx_len) * 20,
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

    dict_size = cfg["trainer"]["dict_size"]
    active_counts = t.zeros(dict_size, dtype=t.long, device=device)
    sum_active_mag = t.zeros(dict_size, dtype=t.float32, device=device)
    seen_tokens = 0

    for acts in buffer:
        # acts: [B, D]
        f = dictionary.encode(acts.to(device))  # topk already applied
        # Count actives and magnitudes
        active_mask = f > 0
        active_counts += active_mask.sum(dim=0).to(dtype=t.long)
        sum_active_mag += f.sum(dim=0).to(dtype=t.float32)
        seen_tokens += f.shape[0]
        if seen_tokens >= num_tokens:
            break

    active_counts = active_counts[:dict_size]
    sum_active_mag = sum_active_mag[:dict_size]
    # Frequencies and conditional magnitude
    freq = (active_counts.to(dtype=t.float32) / max(seen_tokens, 1)).cpu().tolist()
    with t.no_grad():
        denom = active_counts.clamp_min(1).to(dtype=t.float32)
        avg_mag = (sum_active_mag / denom).cpu().tolist()

    # Labels
    k = cfg["trainer"].get("k")
    wandb_name = cfg["trainer"].get("wandb_name", os.path.basename(trainer_dir))

    return {
        "trainer_dir": trainer_dir,
        "label": wandb_name,
        "k": k,
        "cos_sim": cos_sim,
        "activation_frequency": freq,
        "avg_active_magnitude": avg_mag,
        "seen_tokens": seen_tokens,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute per-feature stats for unfrozen SAEs and save JSON")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--ctx_len", type=int, default=128)
    parser.add_argument("--num_tokens", type=int, default=200_000)
    parser.add_argument("--sae_batch_size", type=int, default=8192)
    parser.add_argument("--llm_batch_size", type=int, default=512)
    parser.add_argument("--dataset", type=str, default="Skylion007/openwebtext")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if t.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", dtype=t.bfloat16
    ).to(device)
    model.eval()

    trainers = [d for d in find_trainer_dirs(args.run_dir) if is_unfrozen(d)]
    if len(trainers) == 0:
        raise RuntimeError("No unfrozen trainers found.")

    results = []
    for td in trainers:
        stats = compute_stats_for_trainer(
            td,
            model=model,
            layer=args.layer,
            dataset_name=args.dataset,
            ctx_len=args.ctx_len,
            sae_batch_size=args.sae_batch_size,
            llm_batch_size=args.llm_batch_size,
            num_tokens=args.num_tokens,
            device=device,
        )
        results.append(stats)

    out_path = args.out or os.path.join(args.run_dir, "feature_stats.json")
    with open(out_path, "w") as f:
        json.dump({"results": results}, f)
    print(f"Saved stats to {out_path}")


if __name__ == "__main__":
    main()



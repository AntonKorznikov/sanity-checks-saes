import os
import re
import json
import argparse
from typing import List, Dict

import torch as t
import numpy as np
import matplotlib.pyplot as plt


def find_trainer_dirs(run_dir: str) -> List[str]:
    return [
        os.path.join(run_dir, d)
        for d in sorted(os.listdir(run_dir))
        if d.startswith("trainer_") and os.path.isdir(os.path.join(run_dir, d))
    ]


def load_config(trainer_dir: str) -> Dict:
    cfg_path = os.path.join(trainer_dir, "config.json")
    with open(cfg_path, "r") as f:
        return json.load(f)


def is_unfrozen(trainer_dir: str) -> bool:
    try:
        cfg = load_config(trainer_dir)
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


def list_checkpoint_steps(trainer_dir: str):
    steps = []
    for fname in os.listdir(trainer_dir):
        if fname.startswith("decoder_step_") and fname.endswith(".pt"):
            try:
                step = int(fname[len("decoder_step_") : -3])
                steps.append(step)
            except ValueError:
                continue
    return sorted(steps)


def load_decoder_step(trainer_dir: str, step: int) -> t.Tensor:
    path = os.path.join(trainer_dir, f"decoder_step_{step}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return t.load(path, map_location="cpu")


def cosine_sim_columns(W0_DF: t.Tensor, Wt_DF: t.Tensor) -> np.ndarray:
    W0 = W0_DF.to(dtype=t.float32)
    Wt = Wt_DF.to(dtype=t.float32)
    W0n = t.linalg.norm(W0, dim=0).clamp_min(1e-12)
    Wtn = t.linalg.norm(Wt, dim=0).clamp_min(1e-12)
    dots = (W0 * Wt).sum(dim=0)
    cos = dots / (W0n * Wtn)
    return cos.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Plot cosine similarity histograms vs initialization for decoder checkpoints")
    parser.add_argument("--run_dir", type=str, required=True, help="Path with trainer_* folders")
    parser.add_argument("--out_dir", type=str, default=None, help="Output dir; defaults to run_dir/decoder_plots_steps")
    parser.add_argument("--bins", type=int, default=50)
    args = parser.parse_args()

    run_dir = args.run_dir
    out_dir = args.out_dir or os.path.join(run_dir, "decoder_plots_steps")
    os.makedirs(out_dir, exist_ok=True)

    trainers = [d for d in find_trainer_dirs(run_dir) if is_unfrozen(d)]
    if len(trainers) == 0:
        raise RuntimeError("No unfrozen trainers found.")

    # Labels and initial decoders
    labels = []
    inits = {}
    steps_union = set()
    for td in trainers:
        cfg = load_config(td)
        k = cfg.get("trainer", {}).get("k", None)
        name = cfg.get("trainer", {}).get("wandb_name", os.path.basename(td))
        labels.append(f"{name}\n(k={k})" if k is not None else name)

        W0 = load_initial_decoder(td)
        inits[td] = W0
        steps = list_checkpoint_steps(td)
        for s in steps:
            steps_union.add(s)

    steps_sorted = sorted(steps_union)

    # Generate a plot per step comparing to step 0
    for step in steps_sorted:
        n = len(trainers)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
        axes = axes[0]

        for ax, td, label in zip(axes, trainers, labels):
            try:
                W0 = inits[td]
                Wt = load_decoder_step(td, step)
                assert W0.shape == Wt.shape, f"Shape mismatch for {td}: {W0.shape} vs {Wt.shape}"
                cos = cosine_sim_columns(W0, Wt)
                ax.hist(cos, bins=args.bins, range=(-1.0, 1.0), color="#1f77b4", alpha=0.85)
                ax.set_title(label)
                ax.set_xlabel("cosine similarity (init vs step)")
                ax.set_ylabel("count")
            except FileNotFoundError:
                ax.axis("off")
                ax.set_title(f"{label}\n(missing step {step})")
            except Exception as e:
                ax.axis("off")
                ax.set_title(f"{label}\n(error: {e}")

        fig.suptitle(f"Decoder column cosine similarity — step {step} vs initialization")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        path = os.path.join(out_dir, f"cos_sim_step_{step}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()



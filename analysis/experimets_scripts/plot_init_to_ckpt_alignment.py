import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gc
import torch as t
import matplotlib.pyplot as plt
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError


def _maybe_set_style(style: str) -> None:
    """Set plotting style to match toy_sae conventions."""
    if style == "mpl":
        return
    if style != "seaborn":
        raise ValueError(f"Unsupported style: {style!r} (expected 'mpl' or 'seaborn')")
    try:
        import seaborn as sns  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            "Requested --style seaborn but seaborn is not available. "
            "Install it (e.g. `pip install seaborn`) or use --style mpl."
        ) from e

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        },
    )


@dataclass
class CheckpointSelection:
    """Logical indices into a sorted list of checkpoint steps."""

    first: int
    second: int
    third: int
    middle: int
    last: int


# Match trainer name mapping used in SAEBench plotting utilities
TRAINER_NAME_MAP: Dict[int, str] = {
    0: "orig",
    1: "freeze_dec_soft",
    2: "freeze_dec",
    3: "hard_dec_cov",
    4: "freeze_enc",
    5: "hard_enc_cov",
}


def list_checkpoint_steps(hf_repo_id: str, trainer_subdir: str) -> List[int]:
    """
    List all training checkpoint steps for a given trainer subdir, excluding 'ae_init.pt'.

    Expects files like '<trainer_subdir>/checkpoints/ae_<step>.pt'.
    """
    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo_id, repo_type="model")

    prefix = f"{trainer_subdir}/checkpoints/ae_"
    steps: List[int] = []
    for f in files:
        if not f.startswith(prefix) or not f.endswith(".pt"):
            continue
        # strip prefix and suffix
        name = f[len(prefix) : -len(".pt")]
        if name == "init":
            # skip the init checkpoint; we use it separately
            continue
        try:
            step = int(name)
        except ValueError:
            continue
        steps.append(step)

    steps = sorted(set(steps))
    if not steps:
        raise FileNotFoundError(
            f"No training checkpoints found for {trainer_subdir} in {hf_repo_id}"
        )
    return steps


def choose_steps(steps: List[int]) -> Tuple[CheckpointSelection, List[int]]:
    """
    Given a sorted list of step indices, choose first, second, third, middle, and last.

    Returns:
        selection: CheckpointSelection with indices into the `steps` list
        chosen_steps: the actual step values in the same order
    """
    n = len(steps)
    if n < 3:
        raise ValueError(f"Need at least 3 checkpoints; found {n}")

    # Prefer explicit semantic mapping for early checkpoints:
    # first → step 5000, second → 10000, third → 15000, if present.
    preferred_steps = [5000, 10000, 15000]
    explicit_indices: List[int] = []
    for s in preferred_steps:
        if s in steps:
            explicit_indices.append(steps.index(s))

    if len(explicit_indices) >= 3:
        first_idx, second_idx, third_idx = explicit_indices[:3]
    else:
        # Fallback: just take the first three checkpoints chronologically
        first_idx = 0
        second_idx = min(1, n - 1)
        third_idx = min(2, n - 1)

    middle_idx = n // 2
    last_idx = n - 1

    selection = CheckpointSelection(
        first=first_idx,
        second=second_idx,
        third=third_idx,
        middle=middle_idx,
        last=last_idx,
    )
    ordered_indices = [
        selection.first,
        selection.second,
        selection.third,
        selection.middle,
        selection.last,
    ]
    chosen_steps = [steps[i] for i in ordered_indices]
    return selection, chosen_steps


def load_weight_from_hf(
    hf_repo_id: str,
    trainer_subdir: str,
    filename: str,
    device: str,
    key_candidates: List[str],
) -> t.Tensor:
    """
    Download a SAE checkpoint from HF and return the requested weight matrix.

    key_candidates: ordered list of keys to try in the state_dict.
    """
    ckpt_path = hf_hub_download(
        repo_id=hf_repo_id,
        filename=f"{trainer_subdir}/{filename}",
    )
    state_dict = t.load(ckpt_path, map_location="cpu")

    for key in key_candidates:
        if key in state_dict:
            return state_dict[key].to(device=device, dtype=t.float32)

    raise KeyError(
        f"None of the keys {key_candidates} found in checkpoint {filename} "
        f"for trainer_subdir={trainer_subdir}"
    )


def load_decoder_weight_from_hf(
    hf_repo_id: str, trainer_subdir: str, filename: str, device: str
) -> t.Tensor:
    """Download decoder weights; accepts decoder.weight or W_dec."""
    return load_weight_from_hf(
        hf_repo_id,
        trainer_subdir,
        filename,
        device,
        key_candidates=["decoder.weight", "W_dec"],
    )


def load_encoder_weight_from_hf(
    hf_repo_id: str, trainer_subdir: str, filename: str, device: str
) -> t.Tensor:
    """Download encoder weights; accepts encoder.weight or W_enc."""
    return load_weight_from_hf(
        hf_repo_id,
        trainer_subdir,
        filename,
        device,
        key_candidates=["encoder.weight", "W_enc"],
    )


def compute_cos_init_to_ckpt(W_init: t.Tensor, W_ckpt: t.Tensor) -> t.Tensor:
    """
    Cosine similarity between initialization and a later checkpoint
    for each feature (same dict_size).
    """
    device = W_init.device
    if W_init.shape != W_ckpt.shape:
        raise ValueError(
            f"Init and checkpoint must have same shape, got {W_init.shape} vs {W_ckpt.shape}"
        )

    # Some architectures store weights as [activation_dim, dict_size]
    # while others use [dict_size, activation_dim]. We want a cosine per
    # feature, so we normalize along the activation dimension and sum along
    # the feature dimension. Assume the larger dimension is dict_size.
    d0, d1 = W_init.shape
    if d0 >= d1:
        # Shape [dict_size, activation_dim]: features are rows (dim=0)
        Wi = W_init / (W_init.norm(dim=1, keepdim=True) + 1e-12)
        Wc = W_ckpt / (W_ckpt.norm(dim=1, keepdim=True) + 1e-12)
        cos = (Wi * Wc).sum(dim=1)  # [dict_size]
    else:
        # Shape [activation_dim, dict_size]: features are columns (dim=1)
        Wi = W_init / (W_init.norm(dim=0, keepdim=True) + 1e-12)
        Wc = W_ckpt / (W_ckpt.norm(dim=0, keepdim=True) + 1e-12)
        cos = (Wi * Wc).sum(dim=0)  # [dict_size]

    return cos.to(device)


def extract_trainer_id(trainer_subdir: str) -> int | None:
    """
    Extract numeric trainer id from a wandb-style subdir, e.g. *_trainer_0.
    Returns None if no trainer id is found.
    """
    m = re.search(r"_trainer_(\d+)", trainer_subdir)
    if not m:
        return None
    return int(m.group(1))


def extract_k_from_subdir(trainer_subdir: str) -> int | None:
    """
    Extract k value from a wandb-style subdir, e.g. ..._k160_...
    Returns None if no k is found.
    """
    m = re.search(r"_k(\d+)_", trainer_subdir)
    if not m:
        return None
    return int(m.group(1))


def collect_cosine_for_trainer(
    hf_repo_id: str,
    trainer_subdir: str,
    device: str,
) -> Tuple[
    Dict[str, t.Tensor], Dict[str, int], Dict[str, t.Tensor], Dict[str, int]
]:
    """
    For a single trainer subdir, compute decoder and encoder alignment:
      - Always: cosine(init, final) using ae_final.pt (decoder + encoder)
      - Additionally for trainer_0 only: cosine(init, ckpt) for
        first, second, third, middle, and last checkpoints (decoder + encoder).

    Returns:
        dec_cos_dict, dec_label_to_step, enc_cos_dict, enc_label_to_step
    """
    dec_cos_dict: Dict[str, t.Tensor] = {}
    dec_label_to_step: Dict[str, int] = {}
    enc_cos_dict: Dict[str, t.Tensor] = {}
    enc_label_to_step: Dict[str, int] = {}

    # Load init decoder
    try:
        W_dec_init = load_decoder_weight_from_hf(
            hf_repo_id=hf_repo_id,
            trainer_subdir=trainer_subdir,
            filename="checkpoints/ae_init.pt",
            device=device,
        ).to(device)
    except EntryNotFoundError:
        print(
            f"[WARN] Skipping {trainer_subdir}: no 'checkpoints/ae_init.pt' found "
            f"in repo {hf_repo_id}."
        )
        return dec_cos_dict, dec_label_to_step, enc_cos_dict, enc_label_to_step

    # Load init encoder (optional)
    have_enc = True
    try:
        W_enc_init = load_encoder_weight_from_hf(
            hf_repo_id=hf_repo_id,
            trainer_subdir=trainer_subdir,
            filename="checkpoints/ae_init.pt",
            device=device,
        ).to(device)
    except Exception:
        have_enc = False

    # Decoder final
    try:
        W_dec_final = load_decoder_weight_from_hf(
            hf_repo_id=hf_repo_id,
            trainer_subdir=trainer_subdir,
            filename="ae_final.pt",
            device=device,
        ).to(device)
    except Exception as e:  # noqa: BLE001
        print(
            f"[WARN] Skipping {trainer_subdir}: could not load 'ae_final.pt' "
            f"from repo {hf_repo_id} ({e})."
        )
        return dec_cos_dict, dec_label_to_step, enc_cos_dict, enc_label_to_step

    # Encoder final
    if have_enc:
        try:
            W_enc_final = load_encoder_weight_from_hf(
                hf_repo_id=hf_repo_id,
                trainer_subdir=trainer_subdir,
                filename="ae_final.pt",
                device=device,
            ).to(device)
        except Exception:
            have_enc = False

    # Decoder final cosine
    cos_final_dec = compute_cos_init_to_ckpt(W_dec_init, W_dec_final)
    dec_cos_dict["final"] = cos_final_dec.detach().cpu()
    dec_label_to_step["final"] = -1

    # Encoder final cosine
    if have_enc:
        cos_final_enc = compute_cos_init_to_ckpt(W_enc_init, W_enc_final)
        enc_cos_dict["final"] = cos_final_enc.detach().cpu()
        enc_label_to_step["final"] = -1

    # Trainer 0: add intermediate checkpoints
    trainer_id = extract_trainer_id(trainer_subdir)
    if trainer_id == 0:
        steps = list_checkpoint_steps(hf_repo_id, trainer_subdir)
        _, chosen_steps = choose_steps(steps)
        labels = ["first", "second", "third", "middle", "last"]

        for label, step in zip(labels, chosen_steps):
            ckpt_filename = f"checkpoints/ae_{step}.pt"
            # Decoder ckpt
            W_dec_ckpt = load_decoder_weight_from_hf(
                hf_repo_id=hf_repo_id,
                trainer_subdir=trainer_subdir,
                filename=ckpt_filename,
                device=device,
            ).to(device)
            cos_vals_dec = compute_cos_init_to_ckpt(W_dec_init, W_dec_ckpt)
            dec_cos_dict[label] = cos_vals_dec.detach().cpu()
            dec_label_to_step[label] = step

            # Encoder ckpt
            if have_enc:
                try:
                    W_enc_ckpt = load_encoder_weight_from_hf(
                        hf_repo_id=hf_repo_id,
                        trainer_subdir=trainer_subdir,
                        filename=ckpt_filename,
                        device=device,
                    ).to(device)
                    cos_vals_enc = compute_cos_init_to_ckpt(W_enc_init, W_enc_ckpt)
                    enc_cos_dict[label] = cos_vals_enc.detach().cpu()
                    enc_label_to_step[label] = step
                    del W_enc_ckpt
                except Exception:
                    pass

            del W_dec_ckpt
            gc.collect()
            try:
                t.cuda.empty_cache()  # type: ignore
            except Exception:
                pass

    # Cleanup large tensors
    del W_dec_init, W_dec_final
    if have_enc:
        try:
            del W_enc_init, W_enc_final  # type: ignore
        except Exception:
            pass
    gc.collect()
    try:
        t.cuda.empty_cache()  # type: ignore
    except Exception:
        pass

    return dec_cos_dict, dec_label_to_step, enc_cos_dict, enc_label_to_step


def collect_encoder_cosine_for_trainer(
    hf_repo_id: str,
    trainer_subdir: str,
    device: str,
) -> Tuple[Dict[str, t.Tensor], Dict[str, int]]:
    """
    Same as collect_cosine_for_trainer but for the encoder weights.
    """
    cos_dict: Dict[str, t.Tensor] = {}
    label_to_step: Dict[str, int] = {}

    # Load init encoder. If missing, skip this trainer.
    try:
        W_init = load_encoder_weight_from_hf(
            hf_repo_id=hf_repo_id,
            trainer_subdir=trainer_subdir,
            filename="checkpoints/ae_init.pt",
            device=device,
        ).to(device)
    except EntryNotFoundError:
        print(
            f"[WARN] Skipping encoder metrics for {trainer_subdir}: "
            f"no 'checkpoints/ae_init.pt' found in repo {hf_repo_id}."
        )
        return cos_dict, label_to_step
    except KeyError as e:
        print(
            f"[WARN] Skipping encoder metrics for {trainer_subdir}: "
            f"no encoder weights in init checkpoint ({e})."
        )
        return cos_dict, label_to_step

    # Final encoder weights
    try:
        W_final = load_encoder_weight_from_hf(
            hf_repo_id=hf_repo_id,
            trainer_subdir=trainer_subdir,
            filename="ae_final.pt",
            device=device,
        ).to(device)
    except Exception as e:  # noqa: BLE001
        print(
            f"[WARN] Skipping encoder metrics for {trainer_subdir}: "
            f"could not load 'ae_final.pt' encoder weights ({e})."
        )
        return cos_dict, label_to_step

    cos_final = compute_cos_init_to_ckpt(W_init, W_final)
    cos_dict["final"] = cos_final.detach().cpu()
    label_to_step["final"] = -1

    trainer_id = extract_trainer_id(trainer_subdir)
    if trainer_id == 0:
        steps = list_checkpoint_steps(hf_repo_id, trainer_subdir)
        _, chosen_steps = choose_steps(steps)

        labels = [
            "first",
            "second",
            "third",
            "middle",
            "last",
        ]

        for label, step in zip(labels, chosen_steps):
            ckpt_filename = f"checkpoints/ae_{step}.pt"
            try:
                W_ckpt = load_encoder_weight_from_hf(
                    hf_repo_id=hf_repo_id,
                    trainer_subdir=trainer_subdir,
                    filename=ckpt_filename,
                    device=device,
                ).to(device)
            except Exception as e:  # noqa: BLE001
                print(
                    f"[WARN] Skipping encoder ckpt {ckpt_filename} for {trainer_subdir}: {e}"
                )
                continue
            cos_vals = compute_cos_init_to_ckpt(W_init, W_ckpt)
            cos_dict[label] = cos_vals.detach().cpu()
            label_to_step[label] = step

    return cos_dict, label_to_step


def plot_cosine_histograms(
    cos_dict: Dict[str, t.Tensor],
    label_to_step: Dict[str, int],
    method_label: str,
    trainer_id: int | None,
    color: str,
    output_dir: str,
    style: str = "mpl",
) -> None:
    """
    Plot one separate figure per histogram:
      - Always 'final' (ae_final) for every trainer id
      - For trainer_0 only, also first/second/third/middle/last checkpoints.
    """
    _maybe_set_style(style)
    os.makedirs(output_dir, exist_ok=True)

    # Preferred label order for trainer_0; others will effectively only have 'final'
    ordered_labels = ["first", "second", "third", "middle", "last", "final"]

    for lbl in ordered_labels:
        if lbl not in cos_dict:
            continue

        vals = cos_dict[lbl].numpy()
        step = label_to_step.get(lbl, -1)

        fig, ax = plt.subplots(figsize=(8, 6))
        
        if style == "seaborn":
            import seaborn as sns  # type: ignore
            sns.histplot(
                vals,
                bins=50,
                binrange=(0.0, 1.0),
                stat="density",
                ax=ax,
                color=color,
                alpha=1.0,
            )
        else:
            ax.hist(
                vals,
                bins=50,
                range=(0.0, 1.0),
                density=True,
                color=color,
                alpha=1.0,
            )

        # Title and labels
        if lbl == "final":
            subtitle = "final (ae_final)"
        else:
            subtitle = f"{lbl} (step {step})"

        if trainer_id is not None:
            trainer_name = TRAINER_NAME_MAP.get(trainer_id, f"tr{trainer_id}")
            tr_suffix = f"trainer{trainer_id}_{trainer_name}"
        else:
            trainer_name = "unknown"
            tr_suffix = "trainer_unknown"

        ax.set_xlabel("Cos-Sim(init feature, feature at step)", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.set_title(f"{method_label} [{trainer_name}]: {subtitle}", fontsize=12)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.grid(alpha=0.7, linestyle="--")
        ax.set_xlim(0.0, 1.02)

        # File name: e.g. batchtopk_k160_trainer0_orig_first_cos_hist.png
        safe_method = method_label.lower().replace(" ", "_").replace("=", "")
        out_name = f"{safe_method}_{tr_suffix}_{lbl}_cos_hist.png"
        out_path = os.path.join(output_dir, out_name)

        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=300)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot cosine similarities between initialization and multiple training "
            "checkpoints for BTK k=160 and JPR k=160 SAEs."
        )
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default="AntonKorznikov/random_sae",
        help="HuggingFace repo id containing the SAEs.",
    )
    parser.add_argument(
        "--trainer-btk-subdirs",
        type=str,
        nargs="+",
        default=[
            # k=80
            "gemma2_2b_layer12_k80_dec_freeze_0.0_iso_btk_trainer_0",
            "gemma2_2b_layer12_k80_dec_freeze_0.8_iso_btk_trainer_1",
            "gemma2_2b_layer12_k80_enc_freeze_1.0_cov_btk_trainer_4",
            # k=160
            "gemma2_2b_layer12_k160_dec_freeze_0.0_iso_btk_trainer_0",
            "gemma2_2b_layer12_k160_dec_freeze_0.8_iso_btk_trainer_1",
            "gemma2_2b_layer12_k160_enc_freeze_1.0_cov_btk_trainer_4",
            # k=320
            "gemma2_2b_layer12_k320_dec_freeze_0.0_iso_btk_trainer_0",
            "gemma2_2b_layer12_k320_dec_freeze_0.8_iso_btk_trainer_1",
            "gemma2_2b_layer12_k320_enc_freeze_1.0_cov_btk_trainer_4",
        ],
        help=(
            "Subdirs (wandb_names) for BTK k=80/160/320 SAEs. "
            "Defaults to Gemma-2-2B layer12 trainers 0,1,4."
        ),
    )
    parser.add_argument(
        "--trainer-jpr-subdirs",
        type=str,
        nargs="+",
        default=[
            # k=80
            "gemma2_2b_layer12_k80_dec_freeze_0.0_iso_jpr_trainer_0",
            "gemma2_2b_layer12_k80_dec_freeze_0.8_iso_jpr_trainer_1",
            "gemma2_2b_layer12_k80_enc_freeze_1.0_cov_jpr_trainer_4",
            # k=160
            "gemma2_2b_layer12_k160_dec_freeze_0.0_iso_jpr_trainer_0",
            "gemma2_2b_layer12_k160_dec_freeze_0.8_iso_jpr_trainer_1",
            "gemma2_2b_layer12_k160_enc_freeze_1.0_cov_jpr_trainer_4",
            # k=320
            "gemma2_2b_layer12_k320_dec_freeze_0.0_iso_jpr_trainer_0",
            "gemma2_2b_layer12_k320_dec_freeze_0.8_iso_jpr_trainer_1",
            "gemma2_2b_layer12_k320_enc_freeze_1.0_cov_jpr_trainer_4",
        ],
        help=(
            "Subdirs (wandb_names) for JPR k=80/160/320 SAEs. "
            "Defaults to Gemma-2-2B layer12 trainers 0,1,4."
        ),
    )
    parser.add_argument(
        "--trainer-tk-subdirs",
        type=str,
        nargs="+",
        default=[
            # k=80
            "gemma2_2b_layer12_k80_dec_freeze_0.0_iso_tk_trainer_0",
            "gemma2_2b_layer12_k80_dec_freeze_0.8_iso_tk_trainer_1",
            "gemma2_2b_layer12_k80_enc_freeze_1.0_cov_tk_trainer_4",
            # k=160
            "gemma2_2b_layer12_k160_dec_freeze_0.0_iso_tk_trainer_0",
            "gemma2_2b_layer12_k160_dec_freeze_0.8_iso_tk_trainer_1",
            "gemma2_2b_layer12_k160_enc_freeze_1.0_cov_tk_trainer_4",
            # k=320
            "gemma2_2b_layer12_k320_dec_freeze_0.0_iso_tk_trainer_0",
            "gemma2_2b_layer12_k320_dec_freeze_0.8_iso_tk_trainer_1",
            "gemma2_2b_layer12_k320_enc_freeze_1.0_cov_tk_trainer_4",
        ],
        help=(
            "Subdirs (wandb_names) for TopK SAEs (k=80/160/320). "
            "Defaults to Gemma-2-2B layer12 trainers 0,1,4."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if t.cuda.is_available() else "cpu",
        help="Device for cosine similarity computations.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="btk_jpr_init_to_ckpt_plots",
        help="Directory where plots will be saved.",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="mpl",
        choices=["mpl", "seaborn"],
        help="Plotting backend/style: 'mpl' (matplotlib) or 'seaborn' (seaborn theme + seaborn plotting).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = args.device
    hf_repo_id = args.hf_repo_id
    output_dir = args.output_dir
    style = args.style

    # Colors matching the lighter palette used in toy_sae plots
    btk_color = "#5EA1FF"
    jpr_color = "#FF765E"

    def handle_trainer_group(subdirs, base_out, method_label_base, color):
        for sub in subdirs:
            trainer_id = extract_trainer_id(sub)
            dec_cos, dec_label_to_step, enc_cos, enc_label_to_step = collect_cosine_for_trainer(
                hf_repo_id=hf_repo_id,
                trainer_subdir=sub,
                device=device,
            )
            k_val = extract_k_from_subdir(sub)
            k_suffix = f"k{k_val}" if k_val is not None else "k_unknown"
            tr_suffix = f"trainer_{trainer_id}" if trainer_id is not None else "trainer_unknown"
            base_dir = os.path.join(base_out, k_suffix, tr_suffix)

            if dec_cos:
                method_label = f"{method_label_base} (decoder) k={k_val}" if k_val is not None else f"{method_label_base} (decoder)"
                plot_cosine_histograms(
                    cos_dict=dec_cos,
                    label_to_step=dec_label_to_step,
                    method_label=method_label,
                    trainer_id=trainer_id,
                    color=color,
                    output_dir=os.path.join(base_dir, "decoder"),
                    style=style,
                )
            if enc_cos:
                method_label = f"{method_label_base} (encoder) k={k_val}" if k_val is not None else f"{method_label_base} (encoder)"
                plot_cosine_histograms(
                    cos_dict=enc_cos,
                    label_to_step=enc_label_to_step,
                    method_label=method_label,
                    trainer_id=trainer_id,
                    color=color,
                    output_dir=os.path.join(base_dir, "encoder"),
                    style=style,
                )

            gc.collect()
            try:
                t.cuda.empty_cache()  # type: ignore
            except Exception:
                pass

    # ----- BTK -----
    handle_trainer_group(
        subdirs=args.trainer_btk_subdirs,
        base_out=os.path.join(output_dir, "btk"),
        method_label_base="BatchTopK",
        color=btk_color,
    )

    # ----- JPR -----
    handle_trainer_group(
        subdirs=args.trainer_jpr_subdirs,
        base_out=os.path.join(output_dir, "jpr"),
        method_label_base="JumpReLU",
        color=jpr_color,
    )

    # ----- TopK SAEs (tk) -----
    handle_trainer_group(
        subdirs=args.trainer_tk_subdirs,
        base_out=os.path.join(output_dir, "tk"),
        method_label_base="TopK",
        color="#1f77b4",
    )


if __name__ == "__main__":
    main()




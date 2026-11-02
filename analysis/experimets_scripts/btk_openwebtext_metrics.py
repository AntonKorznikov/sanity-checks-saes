import argparse
import gc
import json
import logging
import os
import re
from collections import Counter
from typing import Iterable, List, Tuple, Optional

import torch as t
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dictionary_learning.utils import get_submodule, hf_dataset_to_generator
from dictionary_learning.pytorch_buffer import collect_activations
from dictionary_learning.trainers.batch_top_k import BatchTopKSAEUnified
from dictionary_learning.trainers.jumprelu import JumpReluAutoEncoderUnified
from dictionary_learning.trainers.top_k import AutoEncoderTopKUnified


def load_sae_from_hf(
    hf_repo_id: str,
    trainer_subdir: str,
    device: str,
) -> Tuple[t.nn.Module, dict]:
    """
    Load a trained SAE (BTK/JPR/TK) and its trainer config from a HuggingFace repo.

    Returns:
        sae: The loaded SAE on the specified device.
        trainer_cfg: The trainer config dict (config["trainer"]).
    """
    # Download config and weights from HF
    config_path = hf_hub_download(
        repo_id=hf_repo_id, filename=f"{trainer_subdir}/config.json"
    )
    ae_path = hf_hub_download(
        repo_id=hf_repo_id, filename=f"{trainer_subdir}/ae_final.pt"
    )

    with open(config_path, "r") as f:
        config = json.load(f)
    trainer_cfg = config["trainer"]

    dict_class = trainer_cfg.get("dict_class", None)
    activation_dim = int(trainer_cfg["activation_dim"])
    dict_size = int(trainer_cfg["dict_size"])

    state_dict = t.load(ae_path, map_location=device)

    freeze_encoder = bool(trainer_cfg.get("freeze_encoder", True))
    cos_sim_threshold = float(trainer_cfg.get("cos_sim_threshold", 0.0))

    if dict_class in ("BatchTopKSAEUnified", "BatchTopKSAE"):
        k = trainer_cfg.get("k", None)
        if k is None:
            raise ValueError("Trainer config must contain 'k' for BatchTopKSAEUnified.")
        sae: t.nn.Module = BatchTopKSAEUnified(
            activation_dim=activation_dim,
            dict_size=dict_size,
            k=int(k),
            freeze_encoder=freeze_encoder,
            cos_sim_threshold=cos_sim_threshold,
        )
    elif dict_class in ("AutoEncoderTopKUnified", "AutoEncoderTopK"):
        k = trainer_cfg.get("k", None)
        if k is None:
            raise ValueError("Trainer config must contain 'k' for AutoEncoderTopKUnified.")
        sae = AutoEncoderTopKUnified(
            activation_dim=activation_dim,
            dict_size=dict_size,
            k=int(k),
            freeze_encoder=freeze_encoder,
            cos_sim_threshold=cos_sim_threshold,
        )
    elif dict_class in ("JumpReluAutoEncoderUnified", "JumpReluAutoEncoder"):
        sae = JumpReluAutoEncoderUnified(
            activation_dim=activation_dim,
            dict_size=dict_size,
            device=device,
            freeze_encoder=freeze_encoder,
            cos_sim_threshold=cos_sim_threshold,
        )
    else:
        raise ValueError(f"Unsupported dict_class={dict_class!r} for {trainer_subdir}")

    sae.load_state_dict(state_dict)
    sae.to(device)
    sae.eval()
    return sae, trainer_cfg


def infer_method_from_subdir(trainer_subdir: str) -> str:
    if "_btk_" in trainer_subdir:
        return "btk"
    if "_jpr_" in trainer_subdir:
        return "jpr"
    if "_tk_" in trainer_subdir:
        return "tk"
    return "unknown"


def encode_sae(sae: t.nn.Module, method: str, x: t.Tensor) -> t.Tensor:
    """
    Normalize the different SAE encode APIs to return feature activations [N, F].
    """
    if method == "btk":
        # BatchTopKSAEUnified.encode(x, return_active=False, use_threshold=False)
        return sae.encode(x, return_active=False, use_threshold=False)  # type: ignore[attr-defined]
    if method == "tk":
        # AutoEncoderTopKUnified.encode(x, return_topk=False, use_threshold=False)
        return sae.encode(x, return_topk=False, use_threshold=False)  # type: ignore[attr-defined]
    if method == "jpr":
        # JumpReluAutoEncoderUnified.encode(x)
        return sae.encode(x)  # type: ignore[attr-defined]
    raise ValueError(f"Unknown method={method!r}")


def prepare_model_and_tokenizer(
    lm_name: str,
    layer: int,
    device: str,
    ctx_len: int,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer, t.nn.Module]:
    """
    Load the base LM, tokenizer, and select the appropriate submodule for activations.
    """
    model = AutoModelForCausalLM.from_pretrained(
        lm_name,
        device_map="auto",
        torch_dtype=t.bfloat16,
    ).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    submodule = get_submodule(model, layer)

    return model, tokenizer, submodule


def get_text_batch(generator, batch_size: int) -> Optional[List[str]]:
    texts = []
    try:
        for _ in range(batch_size):
            texts.append(next(generator))
    except StopIteration:
        if not texts:
            return None
    return texts


def compute_metrics(
    sae: t.nn.Module,
    trainer_cfg: dict,
    trainer_subdir: str,
    device: str,
    max_tokens: int,
    ctx_len: int,
    llm_batch_size: int,
    *,
    model: AutoModelForCausalLM | None = None,
    tokenizer: AutoTokenizer | None = None,
    submodule: t.nn.Module | None = None,
    remove_bos: bool = True,
    remove_eos: bool = True,
    remove_all_specials: bool = True,
) -> Tuple[
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    t.Tensor,
    int,
]:
    """
    Stream OpenWebText through the LM + SAE and compute:
      - activation frequency per feature
      - unconditional mean activation per feature
      - count-based P(feature is activated on Top-K tokens | feature is activated)
      - activation-mass-based fraction captured by Top-K tokens

    Returns (all tensors have shape [F]):
        activation_freq: activation frequency per feature.
        mean_activation: unconditional mean activation per feature.
        p_top1_count, p_top3_count, p_top5_count, p_top10_count:
            count-based Top-K probabilities.
        mass_top1, mass_top3, mass_top5, mass_top10:
            activation-mass-based Top-K fractions.
        top1_token_ids: top-1 token id per feature (by count, or -1 if inactive).
        total_tokens: total number of valid token positions processed.
    """
    lm_name = trainer_cfg["lm_name"]
    layer = int(trainer_cfg["layer"])

    if model is None or tokenizer is None or submodule is None:
        model, tokenizer, submodule = prepare_model_and_tokenizer(
            lm_name=lm_name,
            layer=layer,
            device=device,
            ctx_len=ctx_len,
        )

    # Data generator: OpenWebText
    text_gen = hf_dataset_to_generator("Skylion007/openwebtext")

    dict_size = int(getattr(sae, "dict_size"))
    method = infer_method_from_subdir(trainer_subdir)

    total_tokens = 0
    active_counts = t.zeros(dict_size, dtype=t.long)
    # Sum of activations across all token positions (for unconditional mean)
    sum_activations = t.zeros(dict_size, dtype=t.double)
    # Per-feature token co-occurrence counts and activation masses
    token_feature_count_counters: List[Counter] = [Counter() for _ in range(dict_size)]
    token_feature_mass_counters: List[Counter] = [Counter() for _ in range(dict_size)]

    logger = logging.getLogger(__name__)
    logger.info(
        f"Starting metrics computation on OpenWebText with max_tokens={max_tokens}, "
        f"ctx_len={ctx_len}, llm_batch_size={llm_batch_size}"
    )

    step = 0
    with tqdm(total=max_tokens, desc="Processing tokens", unit="tok") as pbar:
        while total_tokens < max_tokens:
            texts = get_text_batch(text_gen, llm_batch_size)
            if texts is None:
                logger.info("Reached end of OpenWebText stream.")
                break

            tokens = tokenizer(
                texts,
                return_tensors="pt",
                max_length=ctx_len,
                padding=True,
                truncation=True,
                add_special_tokens=True,
            ).to(device)

            with t.no_grad():
                hidden_states_BLD = collect_activations(
                    model=model,
                    submodule=submodule,
                    inputs_BL=tokens,
                    use_no_grad=True,
                )

            # Mask out padding, BOS, EOS, and optionally all special tokens
            mask = tokens["attention_mask"] != 0

            if remove_bos:
                if tokenizer.bos_token_id is not None:
                    bos_mask = tokens["input_ids"] == tokenizer.bos_token_id
                    mask = mask & ~bos_mask
                else:
                    # remove first non-pad token if no bos token id
                    assert mask.dim() == 2, "expected shape (batch_size, seq_len)"
                    first_one = (mask.to(t.int64).cumsum(dim=1) == 1) & mask
                    mask = mask & ~first_one

            if remove_eos and tokenizer.eos_token_id is not None:
                eos_mask = tokens["input_ids"] == tokenizer.eos_token_id
                mask = mask & ~eos_mask

            if remove_all_specials:
                try:
                    special_ids = tokenizer.all_special_ids
                    if len(special_ids) > 0:
                        ids_BL = tokens["input_ids"]
                        specials_mask = t.isin(
                            ids_BL, t.tensor(special_ids, device=ids_BL.device)
                        )
                        mask = mask & ~specials_mask
                except Exception:
                    pass

            # Apply mask and flatten
            ids_BL = tokens["input_ids"]
            flat_mask = mask.view(-1)
            hidden_flat = hidden_states_BLD.view(-1, hidden_states_BLD.shape[-1])[flat_mask]
            tokens_flat = ids_BL.view(-1)[flat_mask]

            if hidden_flat.numel() == 0:
                continue

            if total_tokens + hidden_flat.shape[0] > max_tokens:
                keep = max_tokens - total_tokens
                if keep <= 0:
                    break
                hidden_flat = hidden_flat[:keep]
                tokens_flat = tokens_flat[:keep]

            hidden_flat = hidden_flat.to(device)

            with t.no_grad():
                feat_acts = encode_sae(sae, method, hidden_flat)  # [N, F]

            # Update global token count and progress bar
            num_tokens_batch = int(feat_acts.shape[0])
            total_tokens += num_tokens_batch
            pbar.update(num_tokens_batch)

            step += 1
            if step % 10 == 0:
                logger.info(
                    f"Step {step}: processed {total_tokens} / {max_tokens} tokens"
                )

            # Unconditional sum of activations (includes zeros)
            sum_activations += feat_acts.sum(dim=0).double().cpu()

            # Active mask and per-feature activation counts
            active_mask = feat_acts > 0
            active_counts += active_mask.sum(dim=0).cpu()

            # Co-occurrence counts and activation mass per (feature, token)
            pos_idx, feat_idx = active_mask.nonzero(as_tuple=True)
            if pos_idx.numel() > 0:
                pos_idx_cpu = pos_idx.cpu()
                feat_idx_cpu = feat_idx.cpu()
                tokens_flat_cpu = tokens_flat.cpu()
                feat_vals_cpu = feat_acts[pos_idx, feat_idx].detach().cpu()

                for p, f, v in zip(
                    pos_idx_cpu.tolist(),
                    feat_idx_cpu.tolist(),
                    feat_vals_cpu.tolist(),
                ):
                    tok_id = int(tokens_flat_cpu[p].item())
                    token_feature_count_counters[f][tok_id] += 1
                    token_feature_mass_counters[f][tok_id] += float(v)

    # Compute activation frequency and unconditional mean activation
    if total_tokens > 0:
        activation_freq = active_counts.double() / float(total_tokens)
        mean_activation = sum_activations / float(total_tokens)
    else:
        activation_freq = t.zeros(dict_size, dtype=t.double)
        mean_activation = t.zeros(dict_size, dtype=t.double)

    # Top-K metrics (count-based and mass-based)
    Ks = [1, 3, 5, 10]
    max_k = max(Ks)

    p_top_count = {k: t.zeros(dict_size, dtype=t.double) for k in Ks}
    mass_top = {k: t.zeros(dict_size, dtype=t.double) for k in Ks}
    top1_token_ids = t.full((dict_size,), -1, dtype=t.long)

    for f in range(dict_size):
        count_counter = token_feature_count_counters[f]
        mass_counter = token_feature_mass_counters[f]

        total_count_f = active_counts[f].item()
        if total_count_f > 0 and count_counter:
            most_common_counts = count_counter.most_common(max_k)
            tok1, count1 = most_common_counts[0]
            top1_token_ids[f] = tok1

            for k in Ks:
                k_items = most_common_counts[: min(k, len(most_common_counts))]
                c_k = sum(c for _, c in k_items)
                p_top_count[k][f] = float(c_k) / float(total_count_f)

        total_mass_f = sum(mass_counter.values())
        if total_mass_f > 0 and mass_counter:
            most_common_mass = mass_counter.most_common(max_k)
            for k in Ks:
                k_items_m = most_common_mass[: min(k, len(most_common_mass))]
                m_k = sum(v for _, v in k_items_m)
                mass_top[k][f] = float(m_k) / float(total_mass_f)

    return (
        activation_freq,
        mean_activation,
        p_top_count[1],
        p_top_count[3],
        p_top_count[5],
        p_top_count[10],
        mass_top[1],
        mass_top[3],
        mass_top[5],
        mass_top[10],
        top1_token_ids,
        total_tokens,
    )


def save_metrics(
    activation_freq: t.Tensor,
    mean_activation: t.Tensor,
    p_top1_count: t.Tensor,
    p_top3_count: t.Tensor,
    p_top5_count: t.Tensor,
    p_top10_count: t.Tensor,
    mass_top1: t.Tensor,
    mass_top3: t.Tensor,
    mass_top5: t.Tensor,
    mass_top10: t.Tensor,
    top1_token_ids: t.Tensor,
    total_tokens: int,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # Save metrics
    metrics_path = os.path.join(output_dir, "openwebtext_metrics.pt")
    t.save(
        {
            "activation_freq": activation_freq,
            "mean_activation": mean_activation,
            "p_top1_count": p_top1_count,
            "p_top3_count": p_top3_count,
            "p_top5_count": p_top5_count,
            "p_top10_count": p_top10_count,
            "mass_top1": mass_top1,
            "mass_top3": mass_top3,
            "mass_top5": mass_top5,
            "mass_top10": mass_top10,
            "top1_token_ids": top1_token_ids,
            "total_tokens": total_tokens,
        },
        metrics_path,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute SAE feature metrics on OpenWebText for BTK/JPR/TK SAEs."
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default="AntonKorznikov/random_sae",
        help="HuggingFace repo id where the SAE was saved (e.g. 'username/random_sae').",
    )
    parser.add_argument(
        "--model-prefix",
        type=str,
        default="gemma2_2b_layer12",
        help="Only run SAEs whose location starts with this prefix (e.g. 'gemma2_2b_layer12').",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["btk", "jpr", "tk"],
        help="Which SAE methods to run: btk, jpr, tk.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[80, 160, 320],
        help="Which k values to run (parsed from the location name).",
    )
    parser.add_argument(
        "--trainer-ids",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4, 5],
        help="Which trainer ids to run (parsed from the location name).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if t.cuda.is_available() else "cpu",
        help="Device to run evaluation on.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1_000_000,
        help="Maximum number of (masked) token positions to evaluate.",
    )
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=512,
        help="Context length for tokenization (should match training).",
    )
    parser.add_argument(
        "--llm-batch-size",
        type=int,
        default=64,
        help="Batch size for LM forward passes.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="openwebtext_metrics_multi",
        help="Root directory to save per-SAE metrics.",
    )
    parser.add_argument(
        "--keep-model-loaded",
        action="store_true",
        help="Keep the LM and tokenizer loaded across SAEs (faster, uses more VRAM).",
    )
    return parser.parse_args()


def discover_locations(
    hf_repo_id: str,
    model_prefix: str,
    methods: Iterable[str],
    ks: Iterable[int],
    trainer_ids: Iterable[int],
) -> List[str]:
    """
    Discover SAE locations by scanning config.json files in the HF repo and filtering
    by location naming pattern.
    """
    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo_id, repo_type="model")
    config_files = [f for f in files if f.endswith("/config.json")]

    method_alt = "|".join(sorted(set(methods)))
    k_alt = "|".join(str(int(k)) for k in sorted(set(ks)))
    tr_alt = "|".join(str(int(tid)) for tid in sorted(set(trainer_ids)))

    pat = re.compile(
        rf"^(?P<loc>{re.escape(model_prefix)}_k(?P<k>{k_alt})_.*_(?P<m>{method_alt})_trainer_(?P<tr>{tr_alt}))\/config\.json$"
    )

    locs: List[str] = []
    for f in config_files:
        m = pat.match(f)
        if not m:
            continue
        locs.append(m.group("loc"))
    return sorted(set(locs))


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    device = args.device

    locations = discover_locations(
        hf_repo_id=args.hf_repo_id,
        model_prefix=args.model_prefix,
        methods=args.methods,
        ks=args.ks,
        trainer_ids=args.trainer_ids,
    )
    logger.info(f"Discovered {len(locations)} SAE locations to run.")
    for loc in locations[:20]:
        logger.info(f"  - {loc}")

    model = tokenizer = submodule = None
    if args.keep_model_loaded and locations:
        # Load from the first location's config.json (assumes same LM/layer across the sweep)
        cfg_path = hf_hub_download(repo_id=args.hf_repo_id, filename=f"{locations[0]}/config.json")
        with open(cfg_path, "r") as f:
            cfg0 = json.load(f)
        trainer0 = cfg0["trainer"]
        model, tokenizer, submodule = prepare_model_and_tokenizer(
            lm_name=trainer0["lm_name"],
            layer=int(trainer0["layer"]),
            device=device,
            ctx_len=args.ctx_len,
        )

    for trainer_subdir in tqdm(locations, desc="SAEs"):
        method = infer_method_from_subdir(trainer_subdir)
        k_match = re.search(r"_k(\d+)_", trainer_subdir)
        k_val = int(k_match.group(1)) if k_match else -1
        tr_match = re.search(r"_trainer_(\d+)", trainer_subdir)
        tr_id = int(tr_match.group(1)) if tr_match else -1

        out_dir = os.path.join(
            args.output_dir,
            method,
            f"k{k_val}",
            f"trainer_{tr_id}",
            trainer_subdir,
        )

        try:
            sae, trainer_cfg = load_sae_from_hf(
                hf_repo_id=args.hf_repo_id,
                trainer_subdir=trainer_subdir,
                device=device,
            )
        except (EntryNotFoundError, KeyError, ValueError) as e:
            logger.warning(f"Skipping {trainer_subdir}: {e}")
            continue

        try:
            (
                activation_freq,
                mean_activation,
                p_top1_count,
                p_top3_count,
                p_top5_count,
                p_top10_count,
                mass_top1,
                mass_top3,
                mass_top5,
                mass_top10,
                top1_token_ids,
                total_tokens,
            ) = compute_metrics(
                sae=sae,
                trainer_cfg=trainer_cfg,
                trainer_subdir=trainer_subdir,
                device=device,
                max_tokens=args.max_tokens,
                ctx_len=args.ctx_len,
                llm_batch_size=args.llm_batch_size,
                model=model,
                tokenizer=tokenizer,
                submodule=submodule,
            )

            save_metrics(
                activation_freq=activation_freq,
                mean_activation=mean_activation,
                p_top1_count=p_top1_count,
                p_top3_count=p_top3_count,
                p_top5_count=p_top5_count,
                p_top10_count=p_top10_count,
                mass_top1=mass_top1,
                mass_top3=mass_top3,
                mass_top5=mass_top5,
                mass_top10=mass_top10,
                top1_token_ids=top1_token_ids,
                total_tokens=total_tokens,
                output_dir=out_dir,
            )
        finally:
            # Free SAE weights aggressively between runs
            try:
                del sae
            except Exception:
                pass
            gc.collect()
            try:
                t.cuda.empty_cache()  # type: ignore
            except Exception:
                pass

    # Optionally free model too
    if model is not None and not args.keep_model_loaded:
        try:
            del model, tokenizer, submodule
        except Exception:
            pass
        gc.collect()
        try:
            t.cuda.empty_cache()  # type: ignore
        except Exception:
            pass


if __name__ == "__main__":
    main()



import argparse
import logging
import os
from typing import Tuple, List, Optional

import torch as t
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dictionary_learning.utils import get_submodule, hf_dataset_to_generator
from dictionary_learning.pytorch_buffer import collect_activations
from dictionary_learning.trainers.batch_top_k import BatchTopKSAEUnified


def load_decoder_weight_from_hf(
    hf_repo_id: str, trainer_subdir: str, filename: str, device: str
) -> t.Tensor:
    """
    Download a SAE checkpoint from HF and return the decoder weight matrix.

    Expects the checkpoint to be a state_dict with a 'decoder.weight' key
    of shape [activation_dim, dict_size].
    """
    ckpt_path = hf_hub_download(
        repo_id=hf_repo_id, filename=f"{trainer_subdir}/{filename}"
    )
    state_dict = t.load(ckpt_path, map_location="cpu")
    if "decoder.weight" not in state_dict:
        raise KeyError(
            f"'decoder.weight' not found in checkpoint {filename} "
            f"for trainer_subdir={trainer_subdir}"
        )
    W = state_dict["decoder.weight"].to(t.float32)  # [D, F]
    return W.to(device)


def load_sae_from_hf(
    hf_repo_id: str,
    trainer_subdir: str,
    device: str,
) -> Tuple[BatchTopKSAEUnified, dict]:
    """
    Load a trained BatchTopKSAEUnified SAE and its config from a HuggingFace repo.
    """
    config_path = hf_hub_download(
        repo_id=hf_repo_id, filename=f"{trainer_subdir}/config.json"
    )
    ae_path = hf_hub_download(
        repo_id=hf_repo_id, filename=f"{trainer_subdir}/ae_final.pt"
    )

    import json

    with open(config_path, "r") as f:
        config = json.load(f)
    trainer_cfg = config["trainer"]

    dict_class = trainer_cfg.get("dict_class", None)
    if dict_class != "BatchTopKSAEUnified":
        raise ValueError(
            f"Expected dict_class='BatchTopKSAEUnified' in config, got {dict_class}"
        )

    activation_dim = trainer_cfg["activation_dim"]
    dict_size = trainer_cfg["dict_size"]
    k = trainer_cfg.get("k", None)
    if k is None:
        raise ValueError("Trainer config must contain 'k' for BatchTopKSAEUnified.")

    freeze_encoder = trainer_cfg.get("freeze_encoder", True)
    cos_sim_threshold = trainer_cfg.get("cos_sim_threshold", 0.0)

    sae = BatchTopKSAEUnified(
        activation_dim=activation_dim,
        dict_size=dict_size,
        k=k,
        freeze_encoder=freeze_encoder,
        cos_sim_threshold=float(cos_sim_threshold),
    )
    state_dict = t.load(ae_path, map_location=device)
    sae.load_state_dict(state_dict)
    sae.to(device)
    sae.eval()

    return sae, trainer_cfg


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


def compute_cos_sim_columns(
    W_a: t.Tensor, W_b: t.Tensor, chunk_size: int = 1024
) -> Tuple[t.Tensor, t.Tensor]:
    """
    For each feature (column) of W_a, compute cosine similarity to the closest
    feature (column) in W_b.

    Returns:
        max_cos: Tensor[F_a] of max cosine similarities.
        argmax_idx: Tensor[F_a] of indices in B achieving the max.
    """
    device = W_a.device
    assert (
        W_a.shape[0] == W_b.shape[0]
    ), "Decoder matrices must have same activation_dim."

    # Normalize columns
    Wb = W_b / (W_b.norm(dim=0, keepdim=True) + 1e-12)
    F_a = W_a.shape[1]

    max_cos = t.full((F_a,), -1.0, dtype=t.float32, device=device)
    argmax_idx = t.full((F_a,), -1, dtype=t.long, device=device)

    for start in range(0, F_a, chunk_size):
        end = min(start + chunk_size, F_a)
        Wa_chunk = W_a[:, start:end]
        Wa_chunk = Wa_chunk / (Wa_chunk.norm(dim=0, keepdim=True) + 1e-12)
        # [chunk, F_b]
        cos_chunk = Wa_chunk.t() @ Wb
        vals, idxs = cos_chunk.max(dim=1)
        max_cos[start:end] = vals
        argmax_idx[start:end] = idxs

    return max_cos, argmax_idx


def compute_cos_init_to_ckpt(W_init: t.Tensor, W_ckpt: t.Tensor) -> t.Tensor:
    """
    Cosine similarity between initialization and first training checkpoint
    for each feature (same dict_size).
    """
    device = W_init.device
    assert W_init.shape == W_ckpt.shape, "Init and checkpoint must have same shape."
    Wi = W_init / (W_init.norm(dim=0, keepdim=True) + 1e-12)
    Wc = W_ckpt / (W_ckpt.norm(dim=0, keepdim=True) + 1e-12)
    return (Wi * Wc).sum(dim=0)  # [F]


def compute_activation_freq_for_a(
    sae: BatchTopKSAEUnified,
    trainer_cfg: dict,
    device: str,
    max_tokens: int,
    ctx_len: int,
    llm_batch_size: int,
    remove_bos: bool = True,
    remove_eos: bool = True,
    remove_all_specials: bool = True,
) -> t.Tensor:
    """
    Compute activation frequency for each feature in A by running the SAE on
    OpenWebText activations, similar to btk_openwebtext_metrics but only
    tracking frequency.
    """
    lm_name = trainer_cfg["lm_name"]
    layer = trainer_cfg["layer"]

    model, tokenizer, submodule = prepare_model_and_tokenizer(
        lm_name=lm_name,
        layer=layer,
        device=device,
        ctx_len=ctx_len,
    )

    text_gen = hf_dataset_to_generator("Skylion007/openwebtext")

    dict_size = sae.dict_size
    total_tokens = 0
    active_counts = t.zeros(dict_size, dtype=t.long)

    logger = logging.getLogger(__name__)
    logger.info(
        f"Computing activation frequencies for A with max_tokens={max_tokens}, "
        f"ctx_len={ctx_len}, llm_batch_size={llm_batch_size}"
    )

    step = 0
    with tqdm(total=max_tokens, desc="Freq A: processing tokens", unit="tok") as pbar:
        while total_tokens < max_tokens:
            texts = get_text_batch(text_gen, llm_batch_size)
            if texts is None:
                logger.info("Reached end of OpenWebText stream while computing freq.")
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

            ids_BL = tokens["input_ids"]
            flat_mask = mask.view(-1)
            hidden_flat = hidden_states_BLD.view(-1, hidden_states_BLD.shape[-1])[
                flat_mask
            ]

            if hidden_flat.numel() == 0:
                continue

            if total_tokens + hidden_flat.shape[0] > max_tokens:
                keep = max_tokens - total_tokens
                if keep <= 0:
                    break
                hidden_flat = hidden_flat[:keep]

            hidden_flat = hidden_flat.to(device)

            with t.no_grad():
                feat_acts = sae.encode(
                    hidden_flat, return_active=False, use_threshold=False
                )  # [N, F]

            num_tokens_batch = int(feat_acts.shape[0])
            total_tokens += num_tokens_batch
            pbar.update(num_tokens_batch)

            step += 1
            if step % 10 == 0:
                logger.info(
                    f"Freq A step {step}: processed {total_tokens} / {max_tokens} tokens"
                )

            active_mask = feat_acts > 0
            active_counts += active_mask.sum(dim=0).cpu()

    if total_tokens == 0:
        return t.zeros(dict_size, dtype=t.float32)

    activation_freq = active_counts.to(dtype=t.float32) / float(total_tokens)
    return activation_freq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare k=160 and k=80 SAEs and track feature evolution for k=160 "
            "using decoder cosine similarities."
        )
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default="AntonKorznikov/random_sae",
        help="HuggingFace repo id containing the SAEs.",
    )
    parser.add_argument(
        "--trainer-a-subdir",
        type=str,
        default="gemma2_2b_layer12_k160_dec_freeze_0.0_iso_btk_trainer_0",
        help="Subdir (wandb_name) for k=160 SAE (final).",
    )
    parser.add_argument(
        "--trainer-b-subdir",
        type=str,
        default="gemma2_2b_layer12_k80_dec_freeze_0.0_iso_btk_trainer_0",
        help="Subdir (wandb_name) for k=80 SAE (final).",
    )
    parser.add_argument(
        "--trainer-a-ckpt-step",
        type=int,
        default=5000,
        help="Step index of the first training checkpoint for k=160 SAE "
        "(used as C; checkpoint filename is checkpoints/ae_{step}.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if t.cuda.is_available() else "cpu",
        help="Device for cosine similarity computations.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1024,
        help="Chunk size (number of features) when computing A vs B cosine matrix.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1_000_000,
        help="Maximum number of (masked) token positions to evaluate for A's frequency.",
    )
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=512,
        help="Context length for tokenization when computing A's frequency.",
    )
    parser.add_argument(
        "--llm-batch-size",
        type=int,
        default=64,
        help="Batch size for LM forward passes when computing A's frequency.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="btk_feature_evolution_metrics.pt",
        help="Where to save the resulting feature metrics.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    device = args.device

    logger.info(
        f"Loading SAE A for frequency computation from HF repo '{args.hf_repo_id}', "
        f"trainer_subdir='{args.trainer_a_subdir}'."
    )
    sae_a, trainer_cfg_a = load_sae_from_hf(
        hf_repo_id=args.hf_repo_id,
        trainer_subdir=args.trainer_a_subdir,
        device=device,
    )

    logger.info("Computing activation frequencies for A on OpenWebText.")
    activation_freq_a = compute_activation_freq_for_a(
        sae=sae_a,
        trainer_cfg=trainer_cfg_a,
        device=device,
        max_tokens=args.max_tokens,
        ctx_len=args.ctx_len,
        llm_batch_size=args.llm_batch_size,
    ).cpu()  # [F_a]

    logger.info(
        f"Loading decoder weights for A (final), B (final), init, and first checkpoint "
        f"from HF repo '{args.hf_repo_id}'."
    )
    # A final
    W_a = load_decoder_weight_from_hf(
        hf_repo_id=args.hf_repo_id,
        trainer_subdir=args.trainer_a_subdir,
        filename="ae_final.pt",
        device=device,
    )
    # B final (k=80)
    W_b = load_decoder_weight_from_hf(
        hf_repo_id=args.hf_repo_id,
        trainer_subdir=args.trainer_b_subdir,
        filename="ae_final.pt",
        device=device,
    )
    # A init (ae_init.pt)
    W_init = load_decoder_weight_from_hf(
        hf_repo_id=args.hf_repo_id,
        trainer_subdir=args.trainer_a_subdir,
        filename="checkpoints/ae_init.pt",
        device=device,
    )
    # A first training checkpoint (ae_{step}.pt)
    ckpt_filename = f"checkpoints/ae_{args.trainer_a_ckpt_step}.pt"
    W_ckpt = load_decoder_weight_from_hf(
        hf_repo_id=args.hf_repo_id,
        trainer_subdir=args.trainer_a_subdir,
        filename=ckpt_filename,
        device=device,
    )

    if W_a.shape[1] != activation_freq_a.shape[0]:
        raise ValueError(
            f"Dict size of A ({W_a.shape[1]}) does not match activation_freq "
            f"length ({activation_freq_a.shape[0]}). Make sure metrics were "
            "computed for the same SAE as trainer-a-subdir."
        )

    logger.info("Computing cosine similarity from each feature in A to closest in B.")
    cos_to_B, idx_in_B = compute_cos_sim_columns(W_a, W_b, chunk_size=args.chunk_size)

    logger.info(
        "Computing cosine similarity between A's initialization and first checkpoint."
    )
    cos_init_to_ckpt = compute_cos_init_to_ckpt(W_init, W_ckpt)

    logger.info(f"Saving feature evolution metrics to {args.output_path}")
    save_dir = os.path.dirname(args.output_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    t.save(
        {
            "activation_freq_a": activation_freq_a,
            "cos_to_B": cos_to_B.cpu(),
            "closest_idx_in_B": idx_in_B.cpu(),
            "cos_init_to_ckpt": cos_init_to_ckpt.cpu(),
            "shape_W_a": tuple(W_a.shape),
            "shape_W_b": tuple(W_b.shape),
        },
        args.output_path,
    )


if __name__ == "__main__":
    main()



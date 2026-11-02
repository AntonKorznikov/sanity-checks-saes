"""
Streaming SAE Evaluation Script

This script evaluates Sparse Autoencoders (SAEs) from a HuggingFace repository using
a memory-efficient streaming approach. Instead of loading all SAEs at once, it:

1. Enumerates SAEs in the repository (downloading only config files)
2. Loads one SAE at a time
3. Runs selected evaluations on that SAE
4. Cleans up (deletes temporary files, frees GPU memory)
5. Moves to the next SAE

This approach enables evaluation of large collections of SAEs with limited memory.

Supported Evaluations:
- core: L0 sparsity, explained variance, loss recovered
- core_std: Variance estimation for explained variance
- sparse_probing: Sparse feature probing tasks
- ravel: Causal editing / disentanglement metrics
- scr: Spurious Correlation Removal
- tpp: Targeted Probe Perturbation
- autointerp: Automated interpretation (requires OpenAI API key)
- absorption: Feature absorption metrics
- unlearning: Unlearning evaluation

Usage:
    Edit the configuration section in main() to set:
    - repo_id: HuggingFace repository containing your SAEs
    - model_name: Model used for evaluation
    - eval_types: List of evaluations to run
    - filters: Include/exclude patterns for SAE selection
"""

import json
import os
import re
import shutil
import gc
import traceback
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from tqdm import tqdm

import sae_bench.custom_saes.base_sae as base_sae
import sae_bench.custom_saes.batch_topk_sae as batch_topk_sae
import sae_bench.custom_saes.gated_sae as gated_sae
import sae_bench.custom_saes.jumprelu_sae as jumprelu_sae
import sae_bench.custom_saes.relu_sae as relu_sae
import sae_bench.custom_saes.topk_sae as topk_sae
import sae_bench.evals.absorption.main as absorption
import sae_bench.evals.autointerp.main as autointerp
import sae_bench.evals.core.main as core
import sae_bench.evals.ravel.main as ravel
import sae_bench.evals.scr_and_tpp.main as scr_and_tpp
import sae_bench.evals.sparse_probing.main as sparse_probing
import sae_bench.evals.unlearning.main as unlearning
import sae_bench.sae_bench_utils.general_utils as general_utils

# Minimal model configs (extend if needed)
MODEL_CONFIGS = {
    "google/gemma-2-2b": {
        "batch_size": 32,
        "dtype": "bfloat16",
        "layers": [5, 12, 19],
        "d_model": 2304,
    },
    "gemma-2-2b": {
        "batch_size": 32,
        "dtype": "bfloat16",
        "layers": [5, 12, 19],
        "d_model": 2304,
    },
    "pythia-160m-deduped": {
        "batch_size": 256,
        "dtype": "float32",
        "layers": [8],
        "d_model": 768,
    },
    "pythia-70m-deduped": {
        "batch_size": 512,
        "dtype": "float32",
        "layers": [3, 4],
        "d_model": 512,
    },
    "meta-llama/Meta-Llama-3-8B": {
        "batch_size": 64,
        "dtype": "bfloat16",
        "layers": [16],
        "d_model": 4096,
    },
    "Qwen/Qwen2.5-3B": {
        "batch_size": 64,
        "dtype": "bfloat16",
        "layers": [9, 18],
        "d_model": 2048,
    },
    "qwen2.5-3b": {
        "batch_size": 64,
        "dtype": "bfloat16",
        "layers": [9, 18],
        "d_model": 2048,
    },
}

# Default output folders
output_folders = {
    "absorption": "eval_results/absorption",
    "autointerp": "eval_results/autointerp",
    "core": "eval_results/core",
    "core_std": "eval_results/core_std",
    "scr": "eval_results/scr",
    "tpp": "eval_results/tpp",
    "sparse_probing": "eval_results/sparse_probing",
    "unlearning": "eval_results/unlearning",
    "ravel": "eval_results/ravel",
}

# Map trainer classes reported in config.json -> loader function
TRAINER_LOADERS = {
    "MatryoshkaBatchTopKTrainer": batch_topk_sae.load_dictionary_learning_matryoshka_batch_topk_sae,
    "BatchTopKTrainer": batch_topk_sae.load_dictionary_learning_batch_topk_sae,
    "BatchTopKTrainerUnified": batch_topk_sae.load_dictionary_learning_batch_topk_sae,
    "TopKTrainer": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerCosReg": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerUnified": topk_sae.load_dictionary_learning_topk_sae,
    "StandardTrainerAprilUpdate": relu_sae.load_dictionary_learning_relu_sae,
    "StandardTrainer": relu_sae.load_dictionary_learning_relu_sae,
    "PAnnealTrainer": relu_sae.load_dictionary_learning_relu_sae,
    "JumpReluTrainer": jumprelu_sae.load_dictionary_learning_jump_relu_sae,
    "JumpReluTrainerUnified": jumprelu_sae.load_dictionary_learning_jump_relu_sae,
    "GatedSAETrainer": gated_sae.load_dictionary_learning_gated_sae,
}


def get_all_hf_repo_autoencoders(repo_id: str, download_location: str = "downloaded_saes") -> List[str]:
    """
    Download only config.json files to enumerate SAE locations within a repo.
    Returns a list of '<wandb_name/.../trainer_x>' location strings.
    """
    download_location = os.path.join(download_location, repo_id.replace("/", "_"))
    config_dir = snapshot_download(
        repo_id,
        allow_patterns=["*config.json"],
        local_dir=download_location,
        force_download=False,
    )
    config_locations: List[str] = []
    for root, _, files in os.walk(config_dir):
        for file in files:
            if file == "config.json":
                config_locations.append(os.path.join(root, file))

    repo_locations: List[str] = []
    for config in config_locations:
        repo_location = config.split(f"{download_location}/")[1].split("/config.json")[0]
        repo_locations.append(repo_location)
    return repo_locations


def filter_keywords(items: List[str], include_keywords: List[str], exclude_keywords: List[str]) -> List[str]:
    def include(item: str) -> bool:
        if include_keywords:
            if not any(k in item for k in include_keywords):
                return False
        if exclude_keywords:
            if any(k in item for k in exclude_keywords):
                return False
        return True

    return [x for x in items if include(x)]


def choose_weight_filename(api: HfApi, repo_id: str, location: str) -> str:
    """
    Prefer ae_final.pt, fallback to ae.pt, else latest checkpoint in checkpoints/.
    Returns the path_in_repo to pass to loaders.
    """
    candidates = [
        f"{location}/ae_final.pt",
        f"{location}/ae.pt",
    ]
    files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    for cand in candidates:
        if cand in files:
            return cand

    # Fallback to latest checkpoint
    prefix = f"{location}/checkpoints/"
    ckpts = [f for f in files if f.startswith(prefix) and f.endswith(".pt")]
    if not ckpts:
        raise FileNotFoundError(f"No weights found for {location} in {repo_id}")

    def extract_step(name: str) -> int:
        # Expect .../ae_<step>.pt
        m = re.search(r"ae_(\d+|init)\.pt$", name)
        if not m:
            return -1
        val = m.group(1)
        if val == "init":
            return -1
        return int(val)

    ckpts_sorted = sorted(ckpts, key=extract_step, reverse=True)
    return ckpts_sorted[0]


def discover_local_sae_dirs(root: str) -> List[str]:
    """Find folders under ``root`` that contain config.json and ae*.pt."""
    found: List[str] = []
    root = os.path.abspath(root)
    for dirpath, _dirnames, filenames in os.walk(root):
        if "config.json" not in filenames:
            continue
        if "ae.pt" in filenames or "ae_final.pt" in filenames:
            found.append(dirpath)
    return sorted(found)


def choose_local_weight_basename(sae_dir: str) -> str:
    for name in ("ae_final.pt", "ae.pt"):
        if os.path.isfile(os.path.join(sae_dir, name)):
            return name
    raise FileNotFoundError(f"No ae.pt / ae_final.pt in {sae_dir}")


def load_dictionary_learning_sae_from_local_dir(
    sae_dir: str,
    model_name: str,
    device: str,
    dtype: torch.dtype,
) -> base_sae.BaseSAE:
    """Load an SAE from a local folder with config.json + ae*.pt (no Hub)."""
    sae_dir = os.path.abspath(sae_dir)
    config_path = os.path.join(sae_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    trainer_class = config["trainer"]["trainer_class"]
    if trainer_class not in TRAINER_LOADERS:
        raise ValueError(f"Unsupported trainer class in config: {trainer_class}")
    weight_name = choose_local_weight_basename(sae_dir)
    print(f"[SAE LOAD LOCAL] {sae_dir} | trainer={trainer_class} | weights={weight_name}")
    loader_fn = TRAINER_LOADERS[trainer_class]
    return loader_fn(
        repo_id=sae_dir,
        filename=weight_name,
        layer=None,
        model_name=model_name,
        device=device,  # type: ignore
        dtype=dtype,
        local_dir=sae_dir,  # type: ignore
    )


def load_dictionary_learning_sae_by_location(
    repo_id: str,
    location: str,
    model_name: str,
    device: str,
    dtype: torch.dtype,
    download_root: str = "SAEBench/temp_sae_load",
) -> base_sae.BaseSAE:
    """
    Load an SAE from a specific location in a HuggingFace repository.
    
    Reads the config.json to identify the trainer class, then uses the appropriate
    loader function to load the SAE weights. Uses a per-SAE temporary directory
    for isolation and easy cleanup.
    
    Args:
        repo_id: HuggingFace repository ID (e.g., "username/repo-name")
        location: Path within the repository to the SAE (e.g., "experiment1/trainer_0")
        model_name: Name of the language model the SAE was trained on
        device: Device to load the SAE onto ("cuda" or "cpu")
        dtype: Data type for the SAE weights
        download_root: Root directory for temporary downloads
        
    Returns:
        Loaded SAE object
    """
    """
    Reads config.json to identify trainer class, chooses the appropriate loader,
    and loads the SAE using per-SAE temp directory.
    """
    # Per-SAE temp directory for isolation and easy cleanup
    local_dir = os.path.join(download_root, repo_id.replace("/", "_"), location.replace("/", "_"))
    os.makedirs(local_dir, exist_ok=True)

    # Download config.json to identify trainer
    config_filename = f"{location}/config.json"
    path_to_config = hf_hub_download(
        repo_id=repo_id,
        filename=config_filename,
        force_download=False,
        local_dir=local_dir,
    )
    with open(path_to_config) as f:
        config = json.load(f)
    trainer_class = config["trainer"]["trainer_class"]
    if trainer_class not in TRAINER_LOADERS:
        raise ValueError(f"Unsupported trainer class in config: {trainer_class}")

    # Determine best weight file to fetch
    api = HfApi()
    weights_filename = choose_weight_filename(api, repo_id, location)

    print(f"[SAE LOAD] {location} | trainer={trainer_class} | weights={weights_filename}")

    loader_fn = TRAINER_LOADERS[trainer_class]
    # Loader functions accept a local dir parameter (named local_dir or similar) through keyword arguments
    # Standardize by passing local_dir via named arg matching each loader signature.
    # All of our loaders accept local_dir (relu/topk/batch/jumprelu); gated_sae uses default so we pass if accepted.
    try:
        sae = loader_fn(
            repo_id=repo_id,
            filename=weights_filename,
            layer=None,
            model_name=model_name,
            device=device,  # type: ignore
            dtype=dtype,
            local_dir=local_dir,  # type: ignore
        )
    except TypeError:
        # Fallback if a loader doesn't accept local_dir named argument
        sae = loader_fn(
            repo_id=repo_id,
            filename=weights_filename,
            layer=None,
            model_name=model_name,
            device=device,  # type: ignore
            dtype=dtype,
        )
    return sae


def run_core_std_eval(
    selected_saes: List[Tuple[str, base_sae.BaseSAE]],
    output_folder: str,
    llm_dtype: str,
    device: str,
    n_runs: int = 10,
    n_batches_per_run: int = 20,
) -> None:
    """
    Run explained variance computation n_runs times with smaller batch sizes to compute
    mean and std. Uses get_variance_with_training_buffer directly for efficiency.
    """
    from sae_bench.evals.core.main import get_variance_with_training_buffer
    
    os.makedirs(output_folder, exist_ok=True)
    
    for sae_id, sae in selected_saes:
        # Check if already computed
        output_file = os.path.join(output_folder, f"{sae_id}_custom_sae_eval_results.json")
        if os.path.exists(output_file):
            print(f"[core_std] Skipping {sae_id} - already exists")
            continue
        
        explained_variances: List[float] = []
        l0_values: List[float] = []
        
        print(f"[core_std] Running {n_runs} iterations for {sae_id}...")
        for run_idx in range(n_runs):
            try:
                # Use get_variance_with_training_buffer directly - no model needed as it loads its own
                result = get_variance_with_training_buffer(
                    sae=sae,
                    model=None,  # Function loads its own model
                    n_batches=n_batches_per_run,
                    device=device,
                )
                
                ev = result.get("explained_variance_training_matched")
                l0 = result.get("l0_training_matched")
                
                if ev is not None:
                    explained_variances.append(float(ev))
                    if l0 is not None:
                        l0_values.append(float(l0))
                    print(f"  Run {run_idx + 1}/{n_runs}: EV = {ev:.4f}, L0 = {l0:.1f}")
                    
            except Exception as e:
                print(f"  Run {run_idx + 1}/{n_runs} failed: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Compute statistics
        if explained_variances:
            ev_array = np.array(explained_variances)
            l0_array = np.array(l0_values) if l0_values else None
            
            result_data: Dict[str, Any] = {
                "sae_id": sae_id,
                "n_runs": len(explained_variances),
                "n_batches_per_run": n_batches_per_run,
                "eval_result_metrics": {
                    "reconstruction_quality": {
                        "explained_variance_mean": float(ev_array.mean()),
                        "explained_variance_std": float(ev_array.std()),
                        "explained_variance_values": explained_variances,
                    }
                },
            }
            
            if l0_array is not None:
                result_data["eval_result_metrics"]["sparsity"] = {
                    "l0_mean": float(l0_array.mean()),
                    "l0_std": float(l0_array.std()),
                    "l0_values": l0_values,
                }
            
            with open(output_file, "w") as f:
                json.dump(result_data, f, indent=2)
            
            print(f"[core_std] {sae_id}: EV = {ev_array.mean():.4f} ± {ev_array.std():.4f}")
        else:
            print(f"[core_std] {sae_id}: No valid runs completed")


def run_selected_evals_for_single_sae(
    model_name: str,
    selected_saes: List[Tuple[str, base_sae.BaseSAE]],
    device: str,
    llm_batch_size: int,
    llm_dtype: str,
    eval_types: List[str],
    api_key: str | None,
    random_seed: int,
    force_rerun: bool,
):
    """
    Run selected evaluations on a single SAE (or list of SAEs).
    
    Args:
        model_name: Name of the language model
        selected_saes: List of (sae_id, sae) tuples to evaluate
        device: Device to run evaluations on
        llm_batch_size: Batch size for language model forward passes
        llm_dtype: Data type for language model ("float32", "bfloat16", etc.)
        eval_types: List of evaluation types to run (see EVAL_TYPES below)
        api_key: OpenAI API key (required for autointerp evaluation)
        random_seed: Random seed for reproducibility
        force_rerun: Whether to rerun evaluations even if results already exist
    """
    eval_runners = {
        "absorption": (
            lambda saes, is_final: absorption.run_eval(
                absorption.AbsorptionEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    llm_batch_size=llm_batch_size,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                output_folders["absorption"],
                force_rerun,
            )
        ),
        "autointerp": (
            lambda saes, is_final: autointerp.run_eval(
                autointerp.AutoInterpEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    llm_batch_size=llm_batch_size,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                api_key,  # type: ignore
                output_folders["autointerp"],
                force_rerun,
            )
        ),
        "core": (
            lambda saes, is_final: core.multiple_evals(
                selected_saes=saes,
                n_eval_reconstruction_batches=200,
                # n_eval_reconstruction_batches=10,
                n_eval_sparsity_variance_batches=2000,
                # n_eval_sparsity_variance_batches=10,
                eval_batch_size_prompts=16,
                compute_featurewise_density_statistics=True,
                compute_featurewise_weight_based_metrics=True,
                exclude_special_tokens_from_reconstruction=True,
                dataset="Skylion007/openwebtext",
                context_size=512,
                output_folder=output_folders["core"],
                verbose=True,
                dtype=llm_dtype,
                device=device,
            )
        ),
        "ravel": (
            lambda saes, is_final: ravel.run_eval(
                ravel.RAVELEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    llm_batch_size=llm_batch_size // 4,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                output_folders["ravel"],
                force_rerun,
            )
        ),
        "scr": (
            lambda saes, is_final: scr_and_tpp.run_eval(
                scr_and_tpp.ScrAndTppEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    perform_scr=True,
                    llm_batch_size=llm_batch_size,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                "eval_results",
                force_rerun,
                clean_up_activations=is_final,
                save_activations=True,
            )
        ),
        "tpp": (
            lambda saes, is_final: scr_and_tpp.run_eval(
                scr_and_tpp.ScrAndTppEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    perform_scr=False,
                    llm_batch_size=llm_batch_size,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                "eval_results",
                force_rerun,
                clean_up_activations=is_final,
                save_activations=True,
            )
        ),
        "sparse_probing": (
            lambda saes, is_final: sparse_probing.run_eval(
                sparse_probing.SparseProbingEvalConfig(
                    model_name=model_name,
                    random_seed=random_seed,
                    llm_batch_size=llm_batch_size,
                    llm_dtype=llm_dtype,
                ),
                saes,
                device,
                output_folders["sparse_probing"],
                force_rerun,
                clean_up_activations=is_final,
                save_activations=True,
            )
        ),
        "unlearning": (
            lambda saes, is_final: unlearning.run_eval(
                unlearning.UnlearningEvalConfig(
                    model_name="gemma-2-2b-it",
                    random_seed=random_seed,
                    llm_dtype=llm_dtype,
                    llm_batch_size=llm_batch_size // 8,
                ),
                saes,
                device,
                output_folders["unlearning"],
                force_rerun,
            )
        ),
        "core_std": (
            lambda saes, is_final: run_core_std_eval(
                selected_saes=saes,
                output_folder=output_folders["core_std"],
                llm_dtype=llm_dtype,
                device=device,
                n_runs=3,
                n_batches_per_run=5,
            )
        ),
    }

    for eval_type in eval_types:
        if eval_type not in eval_runners:
            raise ValueError(f"Unsupported eval type: {eval_type}")

    for eval_type in tqdm(eval_types, desc="Evaluations"):
        if eval_type == "autointerp" and api_key is None:
            print("Skipping autointerp evaluation due to missing API key")
            continue
        if eval_type == "unlearning":
            if not os.path.exists("./sae_bench/evals/unlearning/data/bio-forget-corpus.jsonl"):
                print("Skipping unlearning evaluation due to missing bio-forget-corpus.jsonl")
                continue

        print(f"\nRunning {eval_type} evaluation\n")
        eval_runners[eval_type](selected_saes, True)


def main():
    """
    Main function: Enumerate SAEs from a HuggingFace repository and evaluate them
    one-by-one in a memory-efficient streaming manner.
    
    Edit the configuration section below to specify:
    - repo_id: Your HuggingFace repository containing SAEs
    - model_name: The language model your SAEs were trained on
    - eval_types: Which evaluations to run (see list below)
    - filters: Patterns to include/exclude specific SAEs
    """
    RANDOM_SEED = 42
    device = general_utils.setup_environment()

    # --------- User configuration (edit as needed) ----------
    # Prefer the CLI wrapper (local checkpoints):
    #   python scripts/run_evals.py --local-sae-root "$RDICT_LOCAL_SAE_ROOT" --help
    # Direct Hub listing below is optional/legacy — leave RDICT_HF_REPO empty for local-only.
    repo_id = os.environ.get("RDICT_HF_REPO", "").strip()
    local_sae_root = os.environ.get("RDICT_LOCAL_SAE_ROOT", "").strip()

    # Model used for SAE training and evaluation
    model_name = os.environ.get("RDICT_MODEL", "google/gemma-2-2b")

    # Evaluation types to run:
    # - "core": Basic metrics (L0, explained variance, loss recovered)
    # - "core_std": Variance estimation for explained variance
    # - "sparse_probing": Sparse feature probing tasks
    # - "ravel": RAVEL causal editing / disentanglement
    # - "scr": Spurious Correlation Removal
    # - "tpp": Targeted Probe Perturbation
    # - "absorption": Feature absorption metrics
    # - "autointerp": Automated interpretation (requires OpenAI API key)
    # - "unlearning": Unlearning evaluation
    eval_types = [
        "core",
        # "core_std",
        # "sparse_probing",
        # "ravel",
        # "scr",
        # "tpp",
        # "absorption",
        # "autointerp",
        # "unlearning",
    ]
    filters = {
        # OR semantics: keep SAE if ANY include keyword matches
        "include": ["tk", "btk", "jpr", "relu"],
        "exclude": ["checkpoints"],
    }
    force_rerun = False
    # -------------------------------------------------------

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    llm_batch_size = MODEL_CONFIGS[model_name]["batch_size"]
    str_dtype = MODEL_CONFIGS[model_name]["dtype"]
    torch_dtype = general_utils.str_to_dtype(str_dtype)

    if "autointerp" in eval_types:
        try:
            with open("openai_api_key.txt") as f:
                api_key = f.read().strip()
        except FileNotFoundError:
            print("autointerp selected but openai_api_key.txt missing; autointerp will be skipped")
            api_key = None
    else:
        api_key = None

    use_local = bool(local_sae_root)
    if use_local:
        print(f"\nEnumerating local SAEs under {local_sae_root}...\n")
        sae_locations = discover_local_sae_dirs(local_sae_root)
    else:
        if not repo_id:
            raise ValueError(
                "Set RDICT_LOCAL_SAE_ROOT for local folders, or RDICT_HF_REPO for optional/legacy Hub mode."
            )
        print(f"\nEnumerating SAEs in Hub repo {repo_id} (optional/legacy)...\n")
        sae_locations = get_all_hf_repo_autoencoders(repo_id)

    sae_locations = filter_keywords(
        sae_locations,
        include_keywords=filters.get("include", []),
        exclude_keywords=filters.get("exclude", []),
    )

    print(f"Found {len(sae_locations)} SAEs after filtering.")

    # Evaluate one-by-one, cleaning up each time
    for i, sae_location in enumerate(tqdm(sae_locations, desc="SAEs")):
        try:
            if use_local:
                sae = load_dictionary_learning_sae_from_local_dir(
                    sae_dir=sae_location,
                    model_name=model_name,
                    device=device,
                    dtype=torch_dtype,
                )
                unique_sae_id = sae_location.replace("/", "_").replace(os.sep, "_")
            else:
                sae = load_dictionary_learning_sae_by_location(
                    repo_id=repo_id,
                    location=sae_location,
                    model_name=model_name,
                    device=device,
                    dtype=torch_dtype,
                    download_root="SAEBench/temp_sae_load",
                )
                unique_sae_id = f"{repo_id.split('/')[-1]}_{sae_location.replace('/', '_')}"
            selected_saes = [(unique_sae_id, sae)]

            for folder in output_folders.values():
                os.makedirs(folder, exist_ok=True)

            run_selected_evals_for_single_sae(
                model_name=model_name,
                selected_saes=selected_saes,
                device=device,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
                eval_types=eval_types,
                api_key=api_key,
                random_seed=RANDOM_SEED,
                force_rerun=force_rerun,
            )
        except Exception as e:
            print(f"Error evaluating {sae_location}: {e}")
            tb = traceback.format_exc()
            print(tb)
        finally:
            try:
                del sae  # type: ignore
            except Exception:
                pass
            gc.collect()
            try:
                torch.cuda.empty_cache()  # type: ignore
            except Exception:
                pass
            if not use_local:
                temp_dir = os.path.join(
                    "SAEBench/temp_sae_load",
                    repo_id.replace("/", "_"),
                    sae_location.replace("/", "_"),
                )
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()



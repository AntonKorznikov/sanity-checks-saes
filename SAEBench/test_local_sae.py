import json
import os
import torch
from pathlib import Path

import sae_bench.custom_saes.base_sae as base_sae
import sae_bench.custom_saes.batch_topk_sae as batch_topk_sae
import sae_bench.custom_saes.gated_sae as gated_sae
import sae_bench.custom_saes.jumprelu_sae as jumprelu_sae
import sae_bench.custom_saes.relu_sae as relu_sae
import sae_bench.custom_saes.relu_frequency_sae as relu_frequency_sae
import sae_bench.custom_saes.topk_sae as topk_sae
import sae_bench.evals.absorption.main as absorption
import sae_bench.evals.autointerp.main as autointerp
import sae_bench.evals.core.main as core
import sae_bench.evals.ravel.main as ravel
import sae_bench.evals.scr_and_tpp.main as scr_and_tpp
import sae_bench.evals.sparse_probing.main as sparse_probing
import sae_bench.evals.unlearning.main as unlearning
import sae_bench.sae_bench_utils.general_utils as general_utils


MODEL_CONFIGS = {
    "pythia-70m-deduped": {
        "batch_size": 512,
        "dtype": "float32",
        "layers": [3, 4],
        "d_model": 512,
    },
    "pythia-160m-deduped": {
        "batch_size": 256,
        "dtype": "float32",
        "layers": [8],
        "d_model": 768,
    },
    "gemma-2-2b": {
        "batch_size": 32,
        "dtype": "bfloat16",
        "layers": [5, 12, 19],
        "d_model": 2304,
    },
}


TRAINER_LOADERS = {
    "MatryoshkaBatchTopKTrainer": batch_topk_sae.load_dictionary_learning_matryoshka_batch_topk_sae,
    "BatchTopKTrainer": batch_topk_sae.load_dictionary_learning_batch_topk_sae,
    "TopKTrainer": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerCosReg": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerStatsInit": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerCosProj": topk_sae.load_dictionary_learning_topk_sae,
    "TopKTrainerFrozenEnc": topk_sae.load_dictionary_learning_topk_sae,
    "StandardTrainerAprilUpdate": relu_sae.load_dictionary_learning_relu_sae,
    "StandardTrainer": relu_sae.load_dictionary_learning_relu_sae,
    "PAnnealTrainer": relu_sae.load_dictionary_learning_relu_sae,
    "JumpReluTrainer": jumprelu_sae.load_dictionary_learning_jump_relu_sae,
    "GatedSAETrainer": gated_sae.load_dictionary_learning_gated_sae,
    "ReLUFrequencyTrainer": relu_frequency_sae.load_dictionary_learning_relu_frequency_sae,
}


def load_local_sae(
    sae_path: str,
    model_name: str,
    layer: int,
    device: str,
    dtype: torch.dtype,
) -> base_sae.BaseSAE:
    """
    Load a locally trained SAE from dictionary_learning.
    
    Args:
        sae_path: Path to the SAE directory containing config.json and ae.pt
        model_name: Name of the model the SAE was trained on
        layer: Layer number the SAE was trained on
        device: Device to load the SAE on
        dtype: Data type for the SAE
    
    Returns:
        Loaded SAE object
    """
    sae_path = Path(sae_path)
    config_file = sae_path / "config.json"
    ae_file = sae_path / "ae.pt"
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found at {config_file}")
    if not ae_file.exists():
        raise FileNotFoundError(f"Autoencoder file not found at {ae_file}")
    
    with open(config_file) as f:
        config = json.load(f)
    
    trainer_class = config["trainer"]["trainer_class"]
    
    if trainer_class not in TRAINER_LOADERS:
        raise ValueError(
            f"Unsupported trainer class: {trainer_class}. "
            f"Supported classes: {list(TRAINER_LOADERS.keys())}"
        )
    
    # Load the SAE weights directly from local path
    sae_state = torch.load(ae_file, map_location=device)
    
    # Remap keys from dictionary_learning format to SAEBench format
    # Note: dictionary_learning uses nn.Linear which stores weights in [out, in] format
    # and applies them as x @ weight.T. SAEBench uses direct matrix multiplication.
    # - encoder.weight is [dict_size, activation_dim], SAEBench W_enc is [activation_dim, dict_size]
    # - decoder.weight is [activation_dim, dict_size], SAEBench W_dec is [dict_size, activation_dim]
    remapped_state = {}
    
    if "encoder.weight" in sae_state:
        # Transpose encoder weights from [dict_size, activation_dim] to [activation_dim, dict_size]
        remapped_state["W_enc"] = sae_state["encoder.weight"].T
    
    if "decoder.weight" in sae_state:
        # Transpose decoder weights from [activation_dim, dict_size] to [dict_size, activation_dim]
        remapped_state["W_dec"] = sae_state["decoder.weight"].T
    
    if "encoder.bias" in sae_state:
        remapped_state["b_enc"] = sae_state["encoder.bias"]
    
    # Map decoder bias -> b_dec (handle multiple possible save formats)
    if "b_dec" in sae_state:
        remapped_state["b_dec"] = sae_state["b_dec"]
    elif "decoder.bias" in sae_state:
        remapped_state["b_dec"] = sae_state["decoder.bias"]
    elif "bias" in sae_state:
        remapped_state["b_dec"] = sae_state["bias"]
    else:
        # Some trainers may omit decoder bias; default to zeros
        remapped_state["b_dec"] = torch.zeros(
            config["trainer"]["activation_dim"]
        )
    
    # For TopK SAEs, k is stored in the state dict
    if "k" in sae_state:
        remapped_state["k"] = sae_state["k"]
    
    sae_state = remapped_state
    
    # Get the appropriate loader function
    loader_func = TRAINER_LOADERS[trainer_class]
    
    # Create a wrapper SAE object
    # We need to adapt this to work with local files instead of HuggingFace repos
    # For now, we'll load the state dict manually and create the appropriate SAE object
    
    print(f"Loading SAE with trainer class: {trainer_class}")
    print(f"SAE path: {sae_path}")
    print(f"Model: {model_name}, Layer: {layer}")
    
    # Load using a temporary approach - save to a temp location that mimics HF structure
    # This is a workaround since the loader functions expect HF repo structure
    temp_dir = Path("temp_sae_load")
    temp_dir.mkdir(exist_ok=True)
    
    # The loader functions will try to download from HF, so we'll patch this
    # Actually, let's just create the SAE object directly based on the trainer class
    from sae_bench.custom_saes import base_sae
    
    # For TopK SAE types
    if "TopK" in trainer_class or "topk" in trainer_class.lower():
        from sae_bench.custom_saes.topk_sae import TopKSAE
        sae = TopKSAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            k=config["trainer"].get("k", 64),
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    # For Gated SAE
    elif "Gated" in trainer_class:
        from sae_bench.custom_saes.gated_sae import GatedSAE
        sae = GatedSAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    # For JumpReLU SAE
    elif "JumpRelu" in trainer_class or "JumpReLU" in trainer_class:
        from sae_bench.custom_saes.jumprelu_sae import JumpReLUSAE
        sae = JumpReLUSAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    # For ReLU Frequency SAE
    elif "ReLUFrequency" in trainer_class:
        from sae_bench.custom_saes.relu_frequency_sae import ReLUFrequencySAE
        sae = ReLUFrequencySAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    # For BatchTopK SAE
    elif "BatchTopK" in trainer_class:
        from sae_bench.custom_saes.batch_topk_sae import BatchTopKSAE
        sae = BatchTopKSAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            k=config["trainer"].get("k", 64),
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    # Default to ReLU SAE (Standard, PAnneal, etc.)
    else:
        from sae_bench.custom_saes.relu_sae import ReluSAE
        sae = ReluSAE(
            d_in=config["trainer"]["activation_dim"],
            d_sae=config["trainer"]["dict_size"],
            model_name=model_name,
            hook_layer=layer,
            device=device,
            dtype=dtype,
        )
    
    # Load the state dict
    sae.load_state_dict(sae_state, strict=True)
    sae.eval()
    
    # Set context_size from buffer config or use default
    if "buffer" in config and "ctx_len" in config["buffer"]:
        sae.cfg.context_size = config["buffer"]["ctx_len"]
    else:
        # Default context size if not specified
        sae.cfg.context_size = 526
    
    # Always prepend BOS for evaluations
    sae.cfg.prepend_bos = True
    
    return sae


def run_evals_on_local_sae(
    sae_path: str,
    sae_name: str,
    model_name: str,
    layer: int,
    device: str,
    eval_types: list[str],
    random_seed: int = 42,
    api_key: str | None = None,
    force_rerun: bool = False,
    output_base_dir: str = "eval_results",
):
    """
    Run SAE Bench evaluations on a locally trained SAE.
    
    Args:
        sae_path: Path to the SAE directory (containing config.json and ae.pt)
        sae_name: Unique identifier for this SAE (used in result filenames)
        model_name: Name of the model (must be in MODEL_CONFIGS)
        layer: Layer number the SAE was trained on
        device: Device to run evaluations on
        eval_types: List of evaluation types to run
        random_seed: Random seed for reproducibility
        api_key: OpenRouter API key (required for autointerp)
        force_rerun: Whether to force rerun existing evaluations
        output_base_dir: Base directory for saving results
    """
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Supported models: {list(MODEL_CONFIGS.keys())}"
        )
    
    llm_batch_size = MODEL_CONFIGS[model_name]["batch_size"]
    str_dtype = MODEL_CONFIGS[model_name]["dtype"]
    torch_dtype = general_utils.str_to_dtype(str_dtype)
    
    # Load the SAE
    print(f"\nLoading SAE from {sae_path}...")
    sae = load_local_sae(
        sae_path=sae_path,
        model_name=model_name,
        layer=layer,
        device=device,
        dtype=torch_dtype,
    )
    print("SAE loaded successfully!")
    
    selected_saes = [(sae_name, sae)]

    sae.cfg.prepend_bos = True
    
    # Define evaluation runners
    eval_runners = {
        "absorption": lambda: absorption.run_eval(
            absorption.AbsorptionEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
            ),
            selected_saes,
            device,
            f"{output_base_dir}/absorption",
            force_rerun,
        ),
        "autointerp": lambda: autointerp.run_eval(
            autointerp.AutoInterpEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
                n_latents=100,
            ),
            selected_saes,
            device,
            api_key,
            f"{output_base_dir}/autointerp",
            force_rerun,
        ),
        "core": lambda: core.multiple_evals(
            selected_saes=selected_saes,
            n_eval_reconstruction_batches=200,
            n_eval_sparsity_variance_batches=200,
            eval_batch_size_prompts=16,
            compute_featurewise_density_statistics=True,
            compute_featurewise_weight_based_metrics=True,
            exclude_special_tokens_from_reconstruction=True,
            dataset="Skylion007/openwebtext",
            context_size=526,
            output_folder=f"{output_base_dir}/core",
            verbose=True,
            dtype=str_dtype,
            device=device,
        ),
        "ravel": lambda: ravel.run_eval(
            ravel.RAVELEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                llm_batch_size=llm_batch_size // 4,
                llm_dtype=str_dtype,
            ),
            selected_saes,
            device,
            f"{output_base_dir}/ravel",
            force_rerun,
        ),
        "scr": lambda: scr_and_tpp.run_eval(
            scr_and_tpp.ScrAndTppEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                perform_scr=True,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
            ),
            selected_saes,
            device,
            output_base_dir,
            force_rerun,
            clean_up_activations=True,
            save_activations=True,
        ),
        "tpp": lambda: scr_and_tpp.run_eval(
            scr_and_tpp.ScrAndTppEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                perform_scr=False,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
            ),
            selected_saes,
            device,
            output_base_dir,
            force_rerun,
            clean_up_activations=True,
            save_activations=True,
        ),
        "sparse_probing": lambda: sparse_probing.run_eval(
            sparse_probing.SparseProbingEvalConfig(
                model_name=model_name,
                random_seed=random_seed,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
            ),
            selected_saes,
            device,
            f"{output_base_dir}/sparse_probing",
            force_rerun,
            clean_up_activations=True,
            save_activations=True,
        ),
        "unlearning": lambda: unlearning.run_eval(
            unlearning.UnlearningEvalConfig(
                model_name="gemma-2-2b-it",
                random_seed=random_seed,
                llm_dtype=str_dtype,
                llm_batch_size=llm_batch_size // 8,
            ),
            selected_saes,
            device,
            f"{output_base_dir}/unlearning",
            force_rerun,
        ),
    }
    
    # Validate eval types
    for eval_type in eval_types:
        if eval_type not in eval_runners:
            raise ValueError(
                f"Unsupported eval type: {eval_type}. "
                f"Supported types: {list(eval_runners.keys())}"
            )
    
    # Run evaluations
    for eval_type in eval_types:
        # Skip checks
        if eval_type == "autointerp" and api_key is None:
            print(f"\n⚠️  Skipping {eval_type}: No API key provided")
            continue
        
        if eval_type == "unlearning":
            if not os.path.exists(
                "./SAEBench/sae_bench/evals/unlearning/data/bio-forget-corpus.jsonl"
            ):
                print(f"\n⚠️  Skipping {eval_type}: Missing bio-forget-corpus.jsonl")
                continue
        
        print(f"\n{'='*60}")
        print(f"Running {eval_type.upper()} evaluation")
        print(f"{'='*60}")
        
        try:
            # Create output directory
            os.makedirs(f"{output_base_dir}/{eval_type}", exist_ok=True)
            
            # Run evaluation
            eval_runners[eval_type]()
            
            print(f"✓ {eval_type} evaluation completed successfully")
        
        except Exception as e:
            print(f"✗ Error running {eval_type} evaluation: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print("All evaluations completed!")
    print(f"Results saved to: {output_base_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    """
    Test locally trained SAE(s) with SAE Bench.
    
    CONFIGURATION:
    1. Add SAE configurations to the SAES list below
    2. Each SAE needs: path (to directory with config.json and ae.pt), name, model_name, and layer
    3. Choose which eval_types you want to run
    4. (Optional) Provide API key for autointerp evaluation
    
    NOTES:
    - The SAE directory should follow dictionary_learning's standard format
    - Add your model to MODEL_CONFIGS if it's not already there
    - Unlearning requires WMDP dataset and instruct-tuned models
    - Absorption/Unlearning not recommended for models < 2B params
    """
    
    # ========== CONFIGURATION ==========
    
    # List of SAEs to evaluate
    # Each entry: (path, unique_name, model_name, layer)
    SAES = [
        # ("../dictionary_learning/runs/gemma2_resid_layer_12_cosreg_proj_160/trainer_0", "original", "gemma-2-2b", 12), 
        # ("../dictionary_learning/runs/gemma2_resid_layer_12_cosreg_proj_160/trainer_4", "dec_iso_1.00", "gemma-2-2b", 12),
        # ("../dictionary_learning/runs/gemma2_resid_layer_12_cosreg_proj_160/trainer_2", "dec_iso_0.70", "gemma-2-2b", 12),
        # ("../dictionary_learning/runs/gemma2_resid_layer_12_cosreg_proj_160/trainer_3", "dec_iso_0.80", "gemma-2-2b", 12),

        # ("../dictionary_learning/runs/gemma2_resid_layer_12_cosreg_proj_160_freeze/trainer_2", "dec_iso_0.95", "gemma-2-2b", 12),

        # ("../dictionary_learning/runs/gemma2_resid_layer_12_stats_init/trainer_3", "dec_cov_1.00", "gemma-2-2b", 12),

        # ("../dictionary_learning/runs/gemma2_resid_layer_12_frozen_enc_160/trainer_0", "enc_iso_1.00", "gemma-2-2b", 12),

        ("../dictionary_learning/runs/gemma2_resid_layer_12_relu_freq/trainer_0", "relu_frequency_1e-2", "gemma-2-2b", 12),
        ("../dictionary_learning/runs/gemma2_resid_layer_12_relu_freq/trainer_1", "relu_frequency_1e-3", "gemma-2-2b", 12),
        ("../dictionary_learning/runs/gemma2_resid_layer_12_relu_freq/trainer_2", "relu_frequency_1e-4", "gemma-2-2b", 12),

        
        # ("../runs/gemma2_resid_layer_12_cosreg_160/trainer_0", "trainer_0", "gemma-2-2b", 12),
        # ("../runs/gemma2_resid_layer_12_cosreg_320/trainer_1", "trainer_1", "gemma-2-2b", 12),
        # ("../runs/gemma2_resid_layer_12_cosreg_160/trainer_2", "trainer_2", "gemma-2-2b", 12),
        # ("../runs/gemma2_resid_layer_12_cosreg_320/trainer_3", "trainer_3", "gemma-2-2b", 12),
    ]

    OUTPUT_DIR = "eval_results_relu_frequency"
    
    # Evaluation types to run (applies to all SAEs)
    eval_types = [
        # "core",           # Core metrics (reconstruction, sparsity, etc.)
        # "absorption",     # Feature absorption (requires 2B+ model)
        "scr",            # Sparse Coding Reconstruction
        "tpp",            # Token Pair Prediction
        # "sparse_probing", # Sparse probing tasks
        # "autointerp",     # Auto-interpretation (requires OpenAI API key)
        # # "unlearning",     # Unlearning (requires instruct model + WMDP data)
        # "ravel",          # RAVEL evaluation
    ]
    
    # Optional: OpenAI API key for autointerp
    API_KEY = None
    if "autointerp" in eval_types:
        try:
            with open("openai_api_key.txt") as f:
                API_KEY = f.read().strip()
        except FileNotFoundError:
            print("⚠️  Warning: openai_api_key.txt not found. Autointerp will be skipped.")
    
    # Other settings
    RANDOM_SEED = 42
    FORCE_RERUN = True  # Set to True to overwrite existing results
    
    # ===================================
    
    # Setup
    device = general_utils.setup_environment()
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting SAE Bench Evaluation")
    print(f"{'='*60}")
    print(f"   Number of SAEs: {len(SAES)}")
    print(f"   Device: {device}")
    print(f"   Evaluations: {', '.join(eval_types)}")
    print(f"   Output directory: {OUTPUT_DIR}")
    print(f"{'='*60}\n")
    
    # Run evaluations for each SAE
    for idx, (sae_path, sae_name, model_name, layer) in enumerate(SAES, 1):
        print(f"\n{'#'*60}")
        print(f"# SAE {idx}/{len(SAES)}: {sae_name}")
        print(f"{'#'*60}")
        print(f"   Path: {sae_path}")
        print(f"   Model: {model_name}")
        print(f"   Layer: {layer}")
        print(f"{'#'*60}\n")
        
        try:
            run_evals_on_local_sae(
                sae_path=sae_path,
                sae_name=sae_name,
                model_name=model_name,
                layer=layer,
                device=device,
                eval_types=eval_types,
                random_seed=RANDOM_SEED,
                api_key=API_KEY,
                force_rerun=FORCE_RERUN,
                output_base_dir=OUTPUT_DIR,
            )
            print(f"\n✓ Successfully completed evaluations for {sae_name}")
        except Exception as e:
            print(f"\n✗ Error evaluating {sae_name}: {e}")
            import traceback
            traceback.print_exc()
            print(f"\nContinuing to next SAE...\n")
            continue
    
    print(f"\n{'='*60}")
    print(f"🎉 All SAE evaluations completed!")
    print(f"{'='*60}")
    print(f"   Total SAEs processed: {len(SAES)}")
    print(f"   Results location: {OUTPUT_DIR}/")
    print(f"{'='*60}\n")


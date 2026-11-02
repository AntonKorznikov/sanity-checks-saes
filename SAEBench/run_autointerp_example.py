"""
Example script for running autointerp evaluation with OpenRouter API.

This script demonstrates how to run autointerp on your local SAEs using OpenRouter.
"""

from test_local_sae import run_evals_on_local_sae

# Configuration
SAE_PATH = "runs/gemma2_resid_layer_12_cosreg_160/trainer_0"  # Path to your SAE
SAE_NAME = "cosreg_gemma2_layer12_trainer_0"  # Unique name for this SAE
MODEL_NAME = "gemma-2-2b"  # Model name
LAYER = 12  # Layer number
DEVICE = "cuda"  # or "cpu"
OUTPUT_DIR = "eval_results_160"  # Where to save results

# Read OpenRouter API key
# Make sure you have created openai_api_key.txt with your OpenRouter API key
try:
    with open("openai_api_key.txt") as f:
        api_key = f.read().strip()
        print(f"✓ Loaded OpenRouter API key")
except FileNotFoundError:
    print("ERROR: Please create openai_api_key.txt with your OpenRouter API key")
    print("Get your key from: https://openrouter.ai/keys")
    exit(1)

# Run autointerp evaluation
print(f"\nRunning autointerp evaluation on {SAE_NAME}...")
print(f"SAE path: {SAE_PATH}")
print(f"Model: {MODEL_NAME}, Layer: {LAYER}")
print(f"Results will be saved to: {OUTPUT_DIR}/autointerp/\n")

run_evals_on_local_sae(
    sae_path=SAE_PATH,
    sae_name=SAE_NAME,
    model_name=MODEL_NAME,
    layer=LAYER,
    device=DEVICE,
    eval_types=["autointerp"],  # Only run autointerp
    api_key=api_key,
    force_rerun=False,  # Set to True to rerun existing evaluations
    output_base_dir=OUTPUT_DIR,
)

print("\n✓ Autointerp evaluation complete!")
print(f"Results saved to: {OUTPUT_DIR}/autointerp/{SAE_NAME}_eval_results.json")


#!/usr/bin/env bash
# Create conda env + install Python deps for this package.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda/Anaconda, then re-run." >&2
  exit 1
fi

ENV_NAME="${CONDA_ENV_NAME:-rdict}"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists. Activate with: conda activate $ENV_NAME"
else
  conda env create -f environment.yml -n "$ENV_NAME"
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate hooks may reference unset vars; nounset off around activate
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
set +u
conda activate "$ENV_NAME"
set -u

echo "Install a CUDA-matched PyTorch build from https://pytorch.org if needed, e.g.:"
echo "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
pip install -r requirements.txt

# Editable installs for local packages (so imports resolve from repo root)
pip install -e ./dictionary_learning
pip install -e ./SAEBench

cp -n .env.example .env 2>/dev/null || true
echo
echo "Done. Next:"
echo "  conda activate $ENV_NAME"
echo "  ./scripts/run_toy.sh"
echo "  ./scripts/plot_paper_figures.sh"
echo "  # optional (gated base LMs for advanced train/eval): huggingface-cli login"
echo "  # optional (autointerp): cp SAEBench/openai_api_key.txt.example SAEBench/openai_api_key.txt"

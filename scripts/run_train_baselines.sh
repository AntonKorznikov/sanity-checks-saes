#!/usr/bin/env bash
# Train paper-style random-init / freeze SAE baselines on LM activations.
#
# Optional advanced path: assumes GPU + Hub access to the *base LM* and
# OpenWebText. Checkpoints save locally under RDICT_SAVE_ROOT. Leave
# RDICT_HF_REPO unset unless you intentionally want to upload.
#
# Edits are controlled via env vars (see below). The entrypoint is
# dictionary_learning/training_script/train_saes.py which launches the
# full freeze/init trainer grid for one (model, layer, k).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/dictionary_learning/training_script"

# Paper defaults (Gemma-2-2B residual stream layer 12, k=160)
export RDICT_MODEL="${RDICT_MODEL:-google/gemma-2-2b}"
export RDICT_LAYER="${RDICT_LAYER:-12}"
export RDICT_K="${RDICT_K:-160}"
export RDICT_TOTAL_TOKENS="${RDICT_TOTAL_TOKENS:-500000000}"
export RDICT_SAVE_ROOT="${RDICT_SAVE_ROOT:-../../runs}"
export RDICT_ARCH="${RDICT_ARCH:-jpr}"   # jpr | btk
# Local-only by default. Set RDICT_HF_REPO only if you want Hub upload.
export RDICT_HF_REPO="${RDICT_HF_REPO:-}"

echo "Training baselines with:"
echo "  model=$RDICT_MODEL layer=$RDICT_LAYER k=$RDICT_K arch=$RDICT_ARCH"
echo "  tokens=$RDICT_TOTAL_TOKENS save_root=$RDICT_SAVE_ROOT"
if [[ -n "$RDICT_HF_REPO" ]]; then
  echo "  hf_repo=$RDICT_HF_REPO (upload enabled)"
else
  echo "  hf_repo=(none; local checkpoints only)"
fi
echo
echo "Other presets:"
echo "  RDICT_MODEL=meta-llama/Meta-Llama-3-8B RDICT_LAYER=16 $0"
echo "  RDICT_MODEL=Qwen/Qwen2.5-3B RDICT_LAYER=18 RDICT_ARCH=btk $0"
echo "  RDICT_K=80   # L0 sweep member"
echo

python train_saes.py

echo
echo "Expected outputs:"
echo "  - TensorBoard under \$RDICT_SAVE_ROOT/<run_name>/tensorboard/"
echo "  - Local checkpoints under \$RDICT_SAVE_ROOT/<run_name>/trainer_*/ (ae.pt + config.json)"
if [[ -n "$RDICT_HF_REPO" ]]; then
  echo "  - Optional Hub upload to $RDICT_HF_REPO (needs write token)"
fi

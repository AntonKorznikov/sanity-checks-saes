#!/usr/bin/env bash
# Toy synthetic SAE experiments (CPU or GPU). No LM / HF weights required.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STEPS="${STEPS:-50000}"          # paper-scale grid uses 500k; default 50k for a smoke run
DEVICE="${DEVICE:-}"             # empty -> auto in Python
BASE_RUN_DIR="${BASE_RUN_DIR:-runs/toy_sae}"
# Paper toy setup: n=100, expansion 32 → dict_size 3200, L0/k ≈ 20
DICT_SIZE="${DICT_SIZE:-3200}"
ACT_SIZE="${ACT_SIZE:-100}"
K="${K:-20}"

echo "=== Single smoke run (BatchTopK; dict_size=$DICT_SIZE) ==="
python toy_sae/train.py \
  --sae-type batch_topk \
  --steps "$STEPS" \
  --k "$K" \
  --dict-size "$DICT_SIZE" \
  --act-size "$ACT_SIZE" \
  --run-dir "${BASE_RUN_DIR}/batch_topk/smoke_seed_0" \
  ${DEVICE:+--device "$DEVICE"}

echo
echo "=== Optional full grid (set RUN_ALL=1) ==="
if [[ "${RUN_ALL:-0}" == "1" ]]; then
  python toy_sae/train_all_saes.py \
    --steps "$STEPS" \
    --dict-size "$DICT_SIZE" \
    --act-size "$ACT_SIZE" \
    --k "$K" \
    --base-run-dir "$BASE_RUN_DIR" \
    ${DEVICE:+--device "$DEVICE"}
  echo "Plot alignment (after training):"
  echo "  python toy_sae/plot_all_alignment.py --base-run-dir $BASE_RUN_DIR"
fi

echo
echo "Outputs under: $BASE_RUN_DIR"
echo "Expected: config.json, metrics logs, checkpoints (*.pt) per run."

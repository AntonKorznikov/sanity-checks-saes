#!/usr/bin/env bash
# Regenerate main SAEBench comparison figures from bundled (or freshly computed) metrics.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

./scripts/prepare_eval_results.sh

cd SAEBench
OUT_K160="${OUT_K160:-eval_results/figures_k160}"
OUT_VS_K="${OUT_VS_K:-eval_results/figures_vs_k}"

echo "=== k=160 freeze-variant comparisons (MODEL_SUBSTR=gemma2_2b_layer12) ==="
python plotting_scripts/plot_sae_bench_k160.py --output-dir "$OUT_K160" --methods btk,jpr,tk,relu

echo "=== vs-k L0 sweeps ==="
python plotting_scripts/plot_sae_bench_vs_k.py --output-dir "$OUT_VS_K"

echo
echo "Expected PNGs under:"
echo "  SAEBench/$OUT_K160"
echo "  SAEBench/$OUT_VS_K"
echo
echo "Autointerp panels need SAEBench/eval_results/autointerp/*.json (not bundled;"
echo "re-run with --eval-types autointerp and an OpenAI key, or skip those panels)."

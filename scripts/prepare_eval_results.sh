#!/usr/bin/env bash
# Copy slim paper metrics into SAEBench/eval_results/ so plotting scripts find them.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/results/paper_eval_metrics"
DST="$ROOT/SAEBench/eval_results"

if [[ ! -d "$SRC/core" ]]; then
  echo "Missing $SRC (expected bundled paper metrics)." >&2
  exit 1
fi

mkdir -p "$DST"
for d in core sparse_probing ravel scr tpp absorption core_std; do
  if [[ -d "$SRC/$d" ]]; then
    mkdir -p "$DST/$d"
    # Prefer rsync if available; else cp
    if command -v rsync >/dev/null 2>&1; then
      rsync -a "$SRC/$d/" "$DST/$d/"
    else
      cp -R "$SRC/$d/." "$DST/$d/"
    fi
    echo "Synced $d -> $DST/$d"
  fi
done

echo
echo "Ready. From SAEBench/ run e.g.:"
echo "  python plotting_scripts/plot_sae_bench_k160.py --output-dir eval_results/figures_k160"
echo "  python plotting_scripts/plot_sae_bench_vs_k.py --output-dir eval_results/figures_vs_k"
echo
echo "Note: core/ files are metrics-only (feature-density details stripped)."
echo "Re-run SAEBench 'core' evals if you need full eval_result_details histograms."

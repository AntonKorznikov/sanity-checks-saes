# Paper eval metrics (slim)

Metrics-only SAEBench JSON dumps sufficient to regenerate main paper figures
via `SAEBench/plotting_scripts/plot_sae_bench_k160.py` and `plot_sae_bench_vs_k.py`.

- `core/`: full `eval_result_details` (feature-density histograms, ~20MB/file) **stripped**
- other folders: full JSON (already small)

Copy or symlink into `SAEBench/eval_results/` before plotting:

```bash
./scripts/prepare_eval_results.sh
```

Autointerp JSONs (~45MB) are **not** included; re-run with an OpenAI key or omit autointerp panels.

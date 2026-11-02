# Sanity Checks for Sparse Autoencoders

Code for **Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?** — toy SAE experiments, freeze/random baselines, and scripts to regenerate the main Gemma-2-2B layer-12 figures from bundled metrics.

## Install

```bash
./scripts/setup_env.sh
conda activate rdict
```

## Toy experiments

```bash
./scripts/run_toy.sh
python toy_sae/plot_all_alignment.py --base-run-dir runs/toy_sae
```

Paper-scale sweep: `RUN_ALL=1 STEPS=500000 ./scripts/run_toy.sh`

## Paper figures

```bash
./scripts/plot_paper_figures.sh
```

Writes PNGs under `SAEBench/eval_results/figures_k160/` and `figures_vs_k/`.

## Layout

| Path | Contents |
|------|----------|
| `dictionary_learning/` | SAE training library |
| `SAEBench/` | Evaluation suite and plot scripts |
| `toy_sae/` | Synthetic-data experiments |
| `results/paper_eval_metrics/` | Slim metrics for main figures |
| `scripts/` | Setup, toy, plots, optional train/eval |
| `configs/PAPER_GRID.md` | Hyperparameter grid |

Built on [dictionary_learning](https://github.com/saprmarks/dictionary_learning) and [SAEBench](https://github.com/adamkarvonen/SAEBench). MIT License.

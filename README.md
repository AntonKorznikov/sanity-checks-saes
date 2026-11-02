# Sanity Checks for Sparse Autoencoders

Code for **Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?** — toy SAE experiments, freeze/random baselines, SAEBench evals, and regeneration of the main Gemma-2-2B layer-12 figures from bundled metrics.

## Setup

```bash
./scripts/setup_env.sh
conda activate rdict
```

Requires conda. For GPU train/eval, install a CUDA-matched PyTorch build if needed. Hyperparameter reference: [`configs/PAPER_GRID.md`](configs/PAPER_GRID.md).

## Toy experiments

No LM weights required.

```bash
./scripts/run_toy.sh
python toy_sae/plot_all_alignment.py --base-run-dir runs/toy_sae
```

Paper-scale sweep: `RUN_ALL=1 STEPS=500000 ./scripts/run_toy.sh`

Outputs under `runs/toy_sae/**` (`config.json`, metrics, `*.pt`).

## Paper figures

Regenerate main panels from the bundled slim metrics:

```bash
./scripts/plot_paper_figures.sh
```

Syncs `results/paper_eval_metrics/` → `SAEBench/eval_results/` and writes PNGs to `SAEBench/eval_results/figures_k160/` and `figures_vs_k/`.

## Train baselines

GPU plus access to the base LM and OpenWebText. Defaults: Gemma-2-2B residual stream layer 12, k=160, JumpReLU (`jpr`).

```bash
./scripts/run_train_baselines.sh

RDICT_K=80 RDICT_ARCH=btk ./scripts/run_train_baselines.sh
RDICT_MODEL=meta-llama/Meta-Llama-3-8B RDICT_LAYER=16 ./scripts/run_train_baselines.sh
RDICT_MODEL=Qwen/Qwen2.5-3B RDICT_LAYER=18 RDICT_ARCH=btk ./scripts/run_train_baselines.sh
```

Checkpoints go under `RDICT_SAVE_ROOT` (default `runs/` relative to `dictionary_learning/training_script/`, i.e. repo `runs/`):

```text
$RDICT_SAVE_ROOT/<run_name>/trainer_*/ae.pt
$RDICT_SAVE_ROOT/<run_name>/trainer_*/config.json
```

Folder names follow `{model}_layer{L}_k{K}_{dec|enc}_freeze_{thr}_{iso|cov}_{btk|jpr|tk}_trainer_{id}`. Trainer ids and the L0/k grid are documented in [`configs/PAPER_GRID.md`](configs/PAPER_GRID.md); example configs (no weights) live in [`configs/examples/`](configs/examples/).

## Evaluate local SAEs

Point evals at a tree of SAE folders (`config.json` + `ae.pt` / `ae_final.pt`):

```bash
export RDICT_LOCAL_SAE_ROOT=/path/to/saes   # e.g. your RDICT_SAVE_ROOT tree
python scripts/run_evals.py \
  --local-sae-root "$RDICT_LOCAL_SAE_ROOT" \
  --model-name google/gemma-2-2b \
  --eval-types core sparse_probing ravel scr tpp absorption \
  --include gemma2_2b_layer12_k160
```

Filter further with repeated `--include` / `--include-any` / `--exclude`. Results land in `SAEBench/eval_results/<eval_type>/`. After writing metrics there, re-run `./scripts/plot_paper_figures.sh` (or the plot scripts under `SAEBench/plotting_scripts/`).

## Paths

| Path / env | Role |
|------------|------|
| `dictionary_learning/` | SAE training library |
| `SAEBench/` | Evaluation suite and plot scripts |
| `toy_sae/` | Synthetic-data experiments |
| `results/paper_eval_metrics/` | Slim metrics for main Gemma L12 figures |
| `scripts/` | Setup, toy, train, eval, plots |
| `configs/PAPER_GRID.md` | Hyperparameter grid |
| `configs/examples/` | Example `config.json` files (weights omitted) |
| `RDICT_SAVE_ROOT` | Local train output root (default `runs/`) |
| `RDICT_LOCAL_SAE_ROOT` | Local SAE tree for `scripts/run_evals.py` |

Built on [dictionary_learning](https://github.com/saprmarks/dictionary_learning) and [SAEBench](https://github.com/adamkarvonen/SAEBench). MIT License.

# Sanity Checks for Sparse Autoencoders

Code for **Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?**  
Toy SAE experiments, freeze/random baselines, SAEBench evals, and Gemma-2-2B layer-12 figure regen from bundled metrics.

**Prereqs (one line):** conda; GPU + tens of GB disk + `huggingface-cli login` for train/eval on gated LMs (Gemma/Llama); toy + paper-figure plots need neither.

```bash
./scripts/setup_env.sh
conda activate rdict
```

Hyperparameters: [`configs/PAPER_GRID.md`](configs/PAPER_GRID.md).

**Smoke vs paper-scale.** Defaults are smoke-sized (e.g. toy `STEPS=50000`). Paper-scale: toy `RUN_ALL=1 STEPS=500000`; LM train `RDICT_TOTAL_TOKENS=500000000` (~500M tokens). Plots from bundled metrics are already paper-scale.

---

## Reproduce paper results

### 1. Toy — constant / variable

```bash
# smoke (one BatchTopK run)
STEPS=1000 ./scripts/run_toy.sh

# paper-scale grid: uniform (=constant) + varying × SAE types
RUN_ALL=1 STEPS=500000 ./scripts/run_toy.sh
python toy_sae/plot_all_alignment.py --base-run-dir runs/toy_sae
```

Outputs: `runs/toy_sae/**` (`config.json`, metrics, `*.pt`) and alignment PNGs.

### 2. Gemma L12 figures (bundled metrics)

```bash
./scripts/plot_paper_figures.sh
```

Syncs `results/paper_eval_metrics/` → `SAEBench/eval_results/` and writes PNGs under `SAEBench/eval_results/figures_k160/` and `figures_vs_k/`.

### 3. Train one freeze grid

```bash
# Gemma-2-2B residual L12, k=160, JumpReLU (trainer_0..5 freeze/init grid)
./scripts/run_train_baselines.sh

RDICT_K=80 RDICT_ARCH=btk ./scripts/run_train_baselines.sh
RDICT_MODEL=meta-llama/Meta-Llama-3-8B RDICT_LAYER=16 ./scripts/run_train_baselines.sh
```

Checkpoints: `$RDICT_SAVE_ROOT/<run_name>/trainer_*/{ae.pt,config.json}` (default root `runs/`).

### 4. Eval + plot

```bash
export RDICT_LOCAL_SAE_ROOT=/path/to/saes   # your train tree
python scripts/run_evals.py \
  --local-sae-root "$RDICT_LOCAL_SAE_ROOT" \
  --model-name google/gemma-2-2b \
  --eval-types core sparse_probing ravel scr tpp absorption \
  --include gemma2_2b_layer12_k160
./scripts/plot_paper_figures.sh
```

---

## Worked example (figures from this repo alone)

```bash
git clone https://github.com/AntonKorznikov/sanity-checks-saes.git
cd sanity-checks-saes
./scripts/setup_env.sh && conda activate rdict

./scripts/plot_paper_figures.sh
ls SAEBench/eval_results/figures_k160/main_k160_btk_comparison_4variants.png
ls SAEBench/eval_results/figures_vs_k/explained_variance_paired_vs_k_no_ci.png
```

You should see those PNGs (and sibling metric panels) under `SAEBench/eval_results/figures_*/`. No GPU, no Hub login.

Optional toy check:

```bash
STEPS=500 ./scripts/run_toy.sh
ls runs/toy_sae/batch_topk/smoke_seed_0/config.json
```

You should see a finished run dir with `config.json` and a checkpoint `*.pt`.

---

## Figure → command (main Gemma L12)

| Paper figure | Regenerate |
|--------------|------------|
| Main 4-variant summary (BTK k=160) | `./scripts/plot_paper_figures.sh` → `figures_k160/main_k160_btk_comparison_4variants.png` |
| Explained variance vs L0 | same → `figures_vs_k/explained_variance_paired_vs_k_no_ci.png` |
| Sparse probing (top-1) vs L0 | same → `figures_vs_k/sae_top_1_test_accuracy_paired_vs_k_no_ci.png` |
| RAVEL disentanglement vs L0 | same → `figures_vs_k/disentanglement_score_paired_vs_k_no_ci.png` |
| CE / KL / top-5 probing (appendix) | same → `figures_vs_k/{ce_loss_with_sae,kl_div_with_sae,sae_top_5_test_accuracy}_paired_vs_k_no_ci.png` |
| TopK 4-variant (appendix) | same → `figures_k160/main_k160_tk_comparison_4variants.png` |

Autointerp histogram panels need `SAEBench/eval_results/autointerp/*.json` (not in the slim bundle).

---

## Layout

| Path | Role |
|------|------|
| `dictionary_learning/` | SAE training |
| `SAEBench/` | Evals + plot scripts |
| `toy_sae/` | Synthetic experiments |
| `results/paper_eval_metrics/` | Slim metrics for main Gemma L12 figures |
| `scripts/` | setup / toy / train / eval / plots |
| `configs/PAPER_GRID.md` | Hyperparameter grid |
| `configs/examples/` | Example `config.json` (no weights) |
| `RDICT_SAVE_ROOT` | Train output root (default `runs/`) |
| `RDICT_LOCAL_SAE_ROOT` | Local SAE tree for `scripts/run_evals.py` |

Built on [dictionary_learning](https://github.com/saprmarks/dictionary_learning) and [SAEBench](https://github.com/adamkarvonen/SAEBench). MIT License.

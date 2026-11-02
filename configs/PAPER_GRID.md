# Paper experiment grid (reference)

Hyperparameters used for the main language-model SAE results. Example
`config.json` files under `configs/examples/` document trainer settings
(weights omitted). Train locally with `./scripts/run_train_baselines.sh`
(`RDICT_SAVE_ROOT`); this release does not center on Hub SAE downloads.

## Shared training settings

| Setting | Value |
|---------|--------|
| Dataset | `Skylion007/openwebtext` |
| Context length | 512 |
| Tokens per SAE | ~500M (`steps ≈ ceil(5e8 / 4096)`) |
| SAE batch size | 4096 |
| Learning rate | 1e-4 |
| Seed | 42 |
| Expansion / dict size | expansion 32 → e.g. Gemma-2-2B `dict_size=73728` (`d_model=2304`) |
| Architectures | BatchTopK (`btk`), JumpReLU (`jpr`), TopK (`tk`), ReLU L1 (`april_relu`) |
| Toy synthetic | `act_size=100`, **`dict_size=3200`**, L0/k ≈ 20 |

## Models / layers (paper)

| Model | Hub id (base LM) | Layer(s) | Main k |
|-------|------------------|----------|--------|
| Gemma-2-2B | `google/gemma-2-2b` | **12** (main), 19 (appendix) | **160** + L0 sweep |
| Llama-3-8B | `meta-llama/Meta-Llama-3-8B` | **16** | 160 |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B` | **18** (and 9) | 160 |

## Freeze / init variants → trainer ids

Checkpoint folder names look like:

`{model}_layer{L}_k{K}_{dec|enc}_freeze_{thr}_{iso|cov}_{btk|jpr|tk}_trainer_{id}`

| trainer_id | Meaning |
|------------|---------|
| 0 | Fully trained decoder (`cos_sim_threshold=0.0`), isotropic init |
| 1 | Soft-frozen decoder (`cos_sim_threshold=0.8`), isotropic |
| 2 | Hard-frozen decoder (`cos_sim_threshold=1.0`), isotropic |
| 3 | Hard-frozen decoder (`1.0`), **covariance** init |
| 4 / 5 | Frozen encoder (`freeze_encoder=True`), cov (and sometimes iso) |

## L0 / k sweep (Gemma-2-2B layer 12)

`k ∈ {80, 115, 160, 225, 320}` for BTK and JPR (same freeze grid as above).

## Toy synthetic experiments

See `toy_sae/` — no LM weights required. Default sweep: multiple SAE types × `uniform`/`varying` data × optional k list. Config example: `configs/examples/toy_sae/batch_topk_uniform.json`.

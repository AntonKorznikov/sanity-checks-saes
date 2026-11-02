# Example configs

These `config.json` files document trainer hyperparameters used for paper SAE
runs (weights omitted). They are for inspection and for matching local
checkpoint folder names — not a Hub download index.

| Folder | Contents |
|--------|----------|
| `gemma2_btk/` | Gemma-2-2B L12 k=160 BatchTopK freeze/init variants |
| `gemma2_jpr/` | JumpReLU counterpart |
| `llama3_jpr/` | Llama-3-8B L16 JumpReLU |
| `l0_sweep/` | Gemma BTK fully-trained (`trainer_0`) at k=80/115/225/320 |
| `toy_sae/` | Synthetic training hyperparameters (`dict_size=3200`) |

Training entrypoints build equivalent configs in code (`train_saes.py` / env vars).

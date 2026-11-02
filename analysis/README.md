# Extra analysis / cluster scripts

Optional scripts used on the lab machines beyond the paper entrypoints in `dictionary_learning/training_script/` and `SAEBench/`.

| Folder | Source | Contents |
|--------|--------|----------|
| `experimets_scripts/` | airi-1 `random_dict/dictionary_learning/experimets_scripts/` | Unified BTK/JPR training (`btk_unified*.py`, `qwen25_3b_unified.py`), metrics & alignment plots |
| `legacy_experiments/` | airi-2 `random_dict/dictionary_learning/experiments/` | Earlier gemma-2 layer-12 OpenWebText / freeze / cosreg scripts |

Paths and absolute cluster directories inside these files may need editing for local use. Prefer the paper scripts in the README for a clean reproduction path.

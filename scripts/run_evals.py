#!/usr/bin/env python3
"""CLI wrapper for paper SAEBench streaming evals.

Advanced path: evaluate SAE folders you already have locally
(``config.json`` + ``ae.pt`` / ``ae_final.pt``). This is the supported
workflow for strangers — not downloading paper weights from the Hub.

Examples (from repo root):

  export RDICT_LOCAL_SAE_ROOT=/path/to/my_saes
  python scripts/run_evals.py \\
    --local-sae-root \"$RDICT_LOCAL_SAE_ROOT\" \\
    --model-name google/gemma-2-2b \\
    --eval-types core sparse_probing ravel scr tpp absorption \\
    --include gemma2_2b_layer12_k160 --include btk

Optional/legacy Hub listing+download (not the release default):

  python scripts/run_evals.py --repo-id <user/repo> --include ...
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import traceback


def _ensure_saebench_cwd_and_path() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sae_bench_dir = os.path.join(root, "SAEBench")
    if sae_bench_dir not in sys.path:
        sys.path.insert(0, sae_bench_dir)
    # Many SAEBench helpers assume CWD is SAEBench/
    os.chdir(sae_bench_dir)
    return sae_bench_dir


def main() -> None:
    _ensure_saebench_cwd_and_path()

    from tqdm import tqdm
    import torch

    from sae_bench.sae_bench_utils import general_utils
    from sae_bench.custom_saes import run_random_sae_streaming_evals as ev

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--local-sae-root",
        default=os.environ.get("RDICT_LOCAL_SAE_ROOT", ""),
        help="Local directory tree of SAE folders (config.json + ae*.pt). "
        "Preferred path. Env: RDICT_LOCAL_SAE_ROOT.",
    )
    p.add_argument(
        "--repo-id",
        default="",
        help="Optional/legacy: Hub repo id to list/download SAEs. "
        "Leave empty when using --local-sae-root.",
    )
    p.add_argument(
        "--model-name",
        default="google/gemma-2-2b",
        choices=sorted(ev.MODEL_CONFIGS.keys()),
    )
    p.add_argument(
        "--eval-types",
        nargs="+",
        default=["core"],
        help="One or more of: core core_std sparse_probing ravel scr tpp absorption autointerp unlearning",
    )
    p.add_argument(
        "--include",
        action="append",
        default=[],
        help="Substring that MUST appear (AND across flags). "
        "Example: --include gemma2_2b_layer12_k160 --include btk",
    )
    p.add_argument(
        "--include-any",
        action="append",
        default=[],
        help="OR-group of substrings (at least one must match). "
        "Example: --include-any btk --include-any jpr. "
        "Combined with --include (AND).",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=["checkpoints"],
        help="Exclude keyword. Repeatable.",
    )
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--download-root",
        default="temp_sae_load",
        help="Per-SAE temp download root for legacy Hub mode (relative to SAEBench/)",
    )
    args = p.parse_args()

    local_root = (args.local_sae_root or "").strip()
    repo_id = (args.repo_id or "").strip()
    if not local_root and not repo_id:
        p.error(
            "Provide --local-sae-root / RDICT_LOCAL_SAE_ROOT (preferred), "
            "or --repo-id for optional/legacy Hub download."
        )

    device = general_utils.setup_environment()
    cfg = ev.MODEL_CONFIGS[args.model_name]
    llm_batch_size = cfg["batch_size"]
    str_dtype = cfg["dtype"]
    torch_dtype = general_utils.str_to_dtype(str_dtype)

    api_key = None
    if "autointerp" in args.eval_types:
        key_path = "openai_api_key.txt"
        if os.path.isfile(key_path):
            with open(key_path) as f:
                api_key = f.read().strip()
        elif os.environ.get("OPENAI_API_KEY"):
            api_key = os.environ["OPENAI_API_KEY"]
        else:
            print("autointerp requested but no openai_api_key.txt / OPENAI_API_KEY; will skip")

    include_all = args.include
    include_any = args.include_any or ["btk", "jpr", "tk", "relu"]
    print(f"Model: {args.model_name}")
    print(f"Evals: {args.eval_types}")
    print(f"Include (AND): {include_all}  Include-any (OR): {include_any}  Exclude: {args.exclude}")

    use_local = bool(local_root)
    if use_local:
        print(f"Local SAE root: {local_root}")
        sae_locations = ev.discover_local_sae_dirs(local_root)
    else:
        print(f"Hub repo (optional/legacy): {repo_id}")
        sae_locations = ev.get_all_hf_repo_autoencoders(repo_id)

    filtered = []
    for loc in sae_locations:
        if include_all and not all(k in loc for k in include_all):
            continue
        if include_any and not any(k in loc for k in include_any):
            continue
        if args.exclude and any(k in loc for k in args.exclude):
            continue
        filtered.append(loc)
    sae_locations = filtered
    print(f"Found {len(sae_locations)} SAEs after filtering.")

    for folder in ev.output_folders.values():
        os.makedirs(folder, exist_ok=True)

    for sae_location in tqdm(sae_locations, desc="SAEs"):
        sae = None
        try:
            if use_local:
                sae = ev.load_dictionary_learning_sae_from_local_dir(
                    sae_dir=sae_location,
                    model_name=args.model_name,
                    device=device,
                    dtype=torch_dtype,
                )
                unique_sae_id = sae_location.replace("/", "_").replace(os.sep, "_")
            else:
                sae = ev.load_dictionary_learning_sae_by_location(
                    repo_id=repo_id,
                    location=sae_location,
                    model_name=args.model_name,
                    device=device,
                    dtype=torch_dtype,
                    download_root=args.download_root,
                )
                unique_sae_id = f"{repo_id.split('/')[-1]}_{sae_location.replace('/', '_')}"
            selected_saes = [(unique_sae_id, sae)]
            ev.run_selected_evals_for_single_sae(
                model_name=args.model_name,
                selected_saes=selected_saes,
                device=device,
                llm_batch_size=llm_batch_size,
                llm_dtype=str_dtype,
                eval_types=args.eval_types,
                api_key=api_key,
                random_seed=args.seed,
                force_rerun=args.force_rerun,
            )
        except Exception as e:
            print(f"Error evaluating {sae_location}: {e}")
            print(traceback.format_exc())
        finally:
            try:
                del sae
            except Exception:
                pass
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if not use_local:
                temp_dir = os.path.join(
                    args.download_root,
                    repo_id.replace("/", "_"),
                    sae_location.replace("/", "_"),
                )
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)

    print("\nOutputs under SAEBench/eval_results/<eval_type>/")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Optional / legacy: list or download SAE checkpoints from a Hugging Face repo.

Not part of Quick start. The public release does not require strangers to fetch
paper SAE weights from the Hub. Prefer training locally
(``./scripts/run_train_baselines.sh``) or pointing evals at folders you already
have (``RDICT_LOCAL_SAE_ROOT`` / ``scripts/run_evals.py --local-sae-root``).

Examples (only if you personally use a Hub repo):
  python scripts/download_hf_saes.py --list --repo-id <user/repo>
  python scripts/download_hf_saes.py --repo-id <user/repo> --include gemma2_2b_layer12_k160
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List


def _filter(names: List[str], include: List[str], exclude: List[str]) -> List[str]:
    out = []
    for n in names:
        if include and not all(k in n for k in include):
            continue
        if any(k in n for k in exclude):
            continue
        out.append(n)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--repo-id",
        required=True,
        help="Hub repo id (no default — this helper is optional/legacy).",
    )
    p.add_argument(
        "--download-dir",
        default="downloaded_saes",
        help="Local root; files land under <dir>/<repo_with_underscores>/...",
    )
    p.add_argument("--list", action="store_true", help="Only list SAE folder names (no download)")
    p.add_argument(
        "--include",
        action="append",
        default=[],
        help="Substring that must appear (AND). Repeatable.",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=["checkpoints"],
        help="Substring to exclude. Repeatable.",
    )
    args = p.parse_args()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        print("Install huggingface_hub: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    api = HfApi()
    files = api.list_repo_files(args.repo_id)
    # Folders that contain config.json
    folders = sorted(
        {os.path.dirname(f) for f in files if f.endswith("/config.json") or f.endswith("config.json")}
    )
    folders = [f for f in folders if f]
    folders = _filter(folders, args.include, args.exclude)

    print(f"Repo: {args.repo_id}")
    print(f"Matched {len(folders)} SAE folders")
    for f in folders:
        print(f"  {f}")

    if args.list:
        return

    local_root = os.path.join(args.download_dir, args.repo_id.replace("/", "_"))
    os.makedirs(local_root, exist_ok=True)
    allow = []
    for folder in folders:
        allow.append(f"{folder}/*")
    if allow:
        snapshot_download(
            repo_id=args.repo_id,
            allow_patterns=allow,
            local_dir=local_root,
        )
    print(f"\nDone. Weights under: {local_root}")
    print("Tip: prefer --local-sae-root for evals; Hub download is optional/legacy.")


if __name__ == "__main__":
    main()

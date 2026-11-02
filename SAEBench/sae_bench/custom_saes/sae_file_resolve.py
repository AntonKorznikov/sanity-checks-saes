"""Resolve SAE weight/config paths from a local folder or (optionally) the Hub.

Local folders are preferred. Hub download is a fallback for optional/legacy use.
"""

from __future__ import annotations

import os
from typing import Optional


def resolve_sae_artifact(
    repo_id: str,
    filename: str,
    local_dir: Optional[str] = None,
) -> str:
    """Return a filesystem path to ``filename``.

    Resolution order:
    1. Absolute ``filename`` if it exists
    2. ``repo_id/filename`` when ``repo_id`` is an existing directory
    3. ``local_dir/filename`` and ``local_dir/basename(filename)``
    4. ``huggingface_hub.hf_hub_download`` (optional/legacy Hub path)
    """
    if os.path.isabs(filename) and os.path.isfile(filename):
        return filename

    candidates = []
    if os.path.isdir(repo_id):
        candidates.append(os.path.join(repo_id, filename))
        candidates.append(os.path.join(repo_id, os.path.basename(filename)))
    if local_dir:
        candidates.append(os.path.join(local_dir, filename))
        candidates.append(os.path.join(local_dir, os.path.basename(filename)))

    for path in candidates:
        if path and os.path.isfile(path):
            return path

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        force_download=False,
        local_dir=local_dir,
    )

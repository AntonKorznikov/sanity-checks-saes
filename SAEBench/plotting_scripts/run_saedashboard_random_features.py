#!/usr/bin/env python3
"""
Generate SAEDashboard HTML for dictionary_learning JumpReLU SAEs.

- Model: google/gemma-2-2b (TransformerLens)
- Tokens: streaming Skylion007/openwebtext
- Features: by default, the exact latents used in SAEBench autointerp JSON results
  (keys of eval_result_unstructured).

SAEDashboard repo: https://github.com/jbloomAus/SAEDashboard.git
"""

from __future__ import annotations

import argparse
import json
import os
import math
import random
import shutil
import sys
from pathlib import Path
import urllib.request
from urllib.error import HTTPError, URLError

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformer_lens import HookedTransformer
from torch import Tensor

# Ensure we import repo-local SAEBench (not site-packages), even when running `python scripts/...`.
_SAEBENCH_ROOT = Path(__file__).resolve().parents[1]
if str(_SAEBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAEBENCH_ROOT))

from sae_bench.custom_saes.batch_topk_sae import load_dictionary_learning_batch_topk_sae
from sae_bench.custom_saes.jumprelu_sae import load_dictionary_learning_jump_relu_sae
from sae_bench.custom_saes.topk_sae import load_dictionary_learning_topk_sae
from sae_bench.custom_saes.relu_sae import load_dictionary_learning_relu_sae

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _patch_encoder_for_saedashboard(sae, *, batchtopk_force_topk: bool = False) -> None:
    """Patch missing SAE-Lens methods/attrs used by SAEDashboard."""
    def fold_W_dec_norm():
        try:
            ok = bool(sae.check_decoder_norms())
        except Exception:
            ok = False
        if not ok:
            sae.normalize_decoder()
        return sae

    sae.fold_W_dec_norm = fold_W_dec_norm  # type: ignore[attr-defined]
    sae.hook_z_reshaping_mode = False  # type: ignore[attr-defined]
    sae.turn_off_forward_pass_hook_z_reshaping = lambda: None  # type: ignore[attr-defined]

    # SAEDashboard checks isinstance(encoder.activation_fn, TopK)
    if not hasattr(sae, "activation_fn"):
        sae.activation_fn = None  # type: ignore[attr-defined]

    # SAEDashboard (as of sae_dashboard==0.7.x) only knows a fixed set of architectures
    # inside FeatureMaskingContext. Our custom SAEs may set cfg.architecture to values
    # like "topk" / "batch_topk", which will crash with "Invalid architecture".
    #
    # For visualization, we treat these as "standard". For BatchTopK specifically,
    # the *correct* inference behavior is typically threshold-gating (not fixed top-k),
    # because fixed top-k will inflate activation frequencies to ~k/d_sae.
    arch = getattr(getattr(sae, "cfg", None), "architecture", None)
    if arch in {"topk", "batch_topk", "matryoshka_batch_topk"}:
        # TopK-like SAEs: treat as standard for masking, but special-case BatchTopK.
        #
        # SAEDashboard feature masking only knows how to mask extra per-feature buffers
        # (like `threshold`) for certain architectures (e.g. jumprelu). BatchTopK uses
        # an additional `decoder_rescale` vector to convert a scalar global threshold
        # into per-feature thresholds, and SAEDashboard doesn't know to mask it.
        #
        # Fix: convert BatchTopK's scalar threshold + decoder_rescale into an explicit
        # per-feature threshold vector and mark the architecture as "jumprelu" so
        # FeatureMaskingContext masks the threshold vector correctly.
        if arch in {"batch_topk", "matryoshka_batch_topk"} and hasattr(sae, "use_threshold"):
            if batchtopk_force_topk:
                try:
                    sae.use_threshold = False  # type: ignore[attr-defined]
                except Exception:
                    pass
                sae.cfg.architecture = "standard"  # type: ignore[attr-defined]
            else:
                sae.cfg.architecture = "jumprelu"  # type: ignore[attr-defined]
                try:
                    import torch.nn as nn  # local import to avoid hard dep at import time

                    thr = getattr(sae, "threshold", None)
                    rescale = getattr(sae, "decoder_rescale", None)
                    if thr is not None and rescale is not None:
                        # Only convert if threshold is scalar; if it's already a vector,
                        # keep as-is.
                        if getattr(thr, "ndim", 0) == 0:
                            per_feat_thr = (thr.detach() * rescale.detach()).to(
                                device=sae.device, dtype=sae.dtype
                            )
                            setattr(sae, "threshold", nn.Parameter(per_feat_thr))
                except Exception:
                    # If anything goes wrong, fall back to standard masking.
                    sae.cfg.architecture = "standard"  # type: ignore[attr-defined]
        else:
            sae.cfg.architecture = "standard"  # type: ignore[attr-defined]


def _load_openwebtext_tokens(model: HookedTransformer, n_prompts: int, ctx_len: int) -> torch.Tensor:
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True, trust_remote_code=True)

    texts: list[str] = []
    for row in iter(ds):
        t = row.get("text", "")
        if isinstance(t, str) and t.strip():
            texts.append(t)
            if len(texts) >= n_prompts:
                break
    if len(texts) < n_prompts:
        raise RuntimeError(f"Only got {len(texts)} prompts, expected {n_prompts}")

    tok = model.tokenizer
    assert tok is not None, "TransformerLens model has no tokenizer"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    enc = tok(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=ctx_len,
        add_special_tokens=True,
    )
    return enc["input_ids"]


def _features_from_autointerp_json(path: Path) -> list[int]:
    with open(path, "r") as f:
        data = json.load(f)
    d = data.get("eval_result_unstructured", {})
    feats = sorted({int(k) for k in d.keys()})
    if not feats:
        raise ValueError(f"No features found in {path} (expected eval_result_unstructured keys).")
    return feats


def _explanations_from_autointerp_json(path: Path) -> dict[int, str]:
    with open(path, "r") as f:
        data = json.load(f)
    d = data.get("eval_result_unstructured", {})
    explanations: dict[int, str] = {}
    for k, v in d.items():
        try:
            feat = int(k)
        except Exception:
            continue
        if not isinstance(v, dict):
            continue
        exp = v.get("explanation", "")
        if isinstance(exp, str) and exp.strip():
            explanations[feat] = exp.strip()
    return explanations


def _autointerp_info_from_json(path: Path) -> dict[int, dict[str, object]]:
    """Return {feature_id: {"explanation": str, "score": float}} from SAEBench autointerp JSON."""
    with open(path, "r") as f:
        data = json.load(f)
    d = data.get("eval_result_unstructured", {})
    info: dict[int, dict[str, object]] = {}
    for k, v in d.items():
        try:
            feat = int(k)
        except Exception:
            continue
        if not isinstance(v, dict):
            continue
        exp = v.get("explanation", "")
        score = v.get("score", None)
        exp_ok = isinstance(exp, str) and exp.strip()
        score_ok = isinstance(score, (int, float))
        if exp_ok or score_ok:
            info[feat] = {
                "explanation": exp.strip() if exp_ok else "",
                "score": float(score) if score_ok else None,
            }
    return info


def _features_sorted_by_autointerp_score(
    path: Path,
) -> tuple[list[int], dict[int, dict[str, object]]]:
    """
    Return (features, info) where `features` are sorted by decreasing AutoInterp score.
    Features with missing/non-numeric scores are placed at the end (then sorted by feature id).
    """
    info = _autointerp_info_from_json(path)
    if not info:
        raise ValueError(f"No features found in {path} (expected eval_result_unstructured keys).")

    def _score_sort_key(feat: int) -> tuple[int, float, int]:
        score_obj = info.get(feat, {}).get("score", None)
        if isinstance(score_obj, (int, float)):
            return (0, -float(score_obj), feat)
        return (1, 0.0, feat)

    features = sorted(info.keys(), key=_score_sort_key)
    return features, info


def _inject_autointerp_info_into_html(html_path: Path, info: dict[int, dict[str, object]]) -> None:
    """
    Inject a per-feature AutoInterp explanation into the saved SAEDashboard HTML.
    This keeps SAEDashboard as-is and post-processes the output file.
    """
    marker = "AUTOINTERP_EXPLANATIONS_INJECTED_V2"
    html = html_path.read_text()
    if marker in html:
        return

    # Keys in JS object are feature IDs as strings.
    info_js = json.dumps({str(k): v for k, v in info.items()})

    container_html = (
        "<div id='autointerp-explanation-container' "
        "style='margin: 8px 0; padding: 8px 10px; border: 1px solid #ddd; border-radius: 6px; "
        "font-family: system-ui; max-width: 1400px;'>"
        "<div style='font-weight:600;'>AutoInterp</div>"
        "<div id='autointerp-score' style='margin-top: 4px;'></div>"
        "<div id='autointerp-explanation' style='white-space: pre-wrap; margin-top: 4px;'></div>"
        "</div>"
    )

    needle = "<div id='dropdown-container'></div>"
    if needle in html:
        html = html.replace(needle, needle + "\n" + container_html, 1)
    else:
        html = container_html + "\n" + html

    # We update the explanation whenever the dropdown selection changes.
    # SAEDashboard keys for feature-centric vis are feature IDs (strings), so we read the selected key.
    script = f"""
<script>
// {marker}
(function() {{
  const AUTOINTERP = {info_js};

  function getSelectedKey() {{
    const selects = Array.from(document.querySelectorAll("select[id^='select-']"));
    if (selects.length === 0) return null;
    selects.sort((a, b) => {{
      const ai = parseInt(a.id.split("-")[1], 10);
      const bi = parseInt(b.id.split("-")[1], 10);
      return ai - bi;
    }});
    return selects.map(s => s.value).join("|");
  }}

  function featureIdFromKey(key) {{
    if (!key) return null;
    const firstPart = key.split("|")[0];
    const n = parseInt(firstPart, 10);
    if (!Number.isFinite(n)) return null;
    return String(n);
  }}

  function updateExplanation() {{
    const container = document.getElementById("autointerp-explanation-container");
    const scoreDiv = document.getElementById("autointerp-score");
    const div = document.getElementById("autointerp-explanation");
    if (!container || !div || !scoreDiv) return;

    const key = getSelectedKey();
    const featureId = featureIdFromKey(key);
    const entry = (featureId && AUTOINTERP[featureId]) ? AUTOINTERP[featureId] : null;
    const text = (entry && entry.explanation) ? entry.explanation : "";
    const score = (entry && (entry.score === 0 || entry.score)) ? entry.score : null;

    if (text || score !== null) {{
      container.style.display = "";
      div.textContent = text;
      scoreDiv.textContent = (score === null) ? "" : ("score = " + Number(score).toFixed(3));
    }} else {{
      container.style.display = "none";
      div.textContent = "";
      scoreDiv.textContent = "";
    }}
  }}

  window.addEventListener("change", (e) => {{
    const t = e.target;
    if (t && t.id && t.id.startsWith("select-")) {{
      updateExplanation();
    }}
  }}, true);

  window.addEventListener("DOMContentLoaded", () => {{
    setTimeout(updateExplanation, 0);
  }});
}})();
</script>
"""
    html_path.write_text(html + "\n" + script)

def _ensure_saedashboard_local_assets(html_path: Path) -> None:
    """
    SAEDashboard HTML references D3 + Plotly from CDNs by default. If the viewer has
    no internet access (or the CDN is blocked), the dashboard renders blank.

    Fix: download the JS assets next to the HTML and rewrite <script src=...> to local paths.
    """
    assets: list[tuple[str, str]] = [
        ("https://d3js.org/d3.v6.min.js", "d3.v6.min.js"),
        ("https://cdn.plot.ly/plotly-latest.min.js", "plotly-latest.min.js"),
    ]

    out_dir = html_path.parent
    html = html_path.read_text()
    changed = False

    for url, fname in assets:
        dst = out_dir / fname
        if not dst.exists():
            try:
                urllib.request.urlretrieve(url, dst)  # noqa: S310 (controlled, pinned URLs)
            except (HTTPError, URLError, OSError) as e:
                print(f"[WARN] Could not download {url} -> {dst}: {e}")
                continue

        needle = f'<script src="{url}"></script>'
        repl = f'<script src="{fname}"></script>'
        if needle in html:
            html = html.replace(needle, repl)
            changed = True

    if changed:
        html_path.write_text(html)

def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _tokens_to_html_context(
    tok,
    token_ids: list[int],
    *,
    highlight_idx: int,
    highlight_intensity: float = 1.0,
) -> str:
    """
    Render tokens as HTML, highlighting one token.
    Uses tokenizer.convert_ids_to_tokens for stable token-level rendering.
    """
    toks = tok.convert_ids_to_tokens(token_ids)
    parts: list[str] = []
    # Activated token highlight:
    # - Always orange (does NOT depend on activation strength)
    # - Bold text for quick visual scan
    #
    # Note: keep `highlight_intensity` in the signature for API compatibility.
    _ = highlight_intensity
    highlight_style = (
        "background: #f7a13e;"  # light orange
        "border: 1px solid #ff5500;"  # orange border
        "border-radius: 4px;"
        "padding: 0 2px;"
        "box-shadow: 0 1px 0 rgba(0,0,0,0.07);"
        "font-weight: 700;"
    )
    for i, t in enumerate(toks):
        t_str = str(t)
        # SentencePiece-style word boundary marker (e.g. Gemma): make it more readable.
        if t_str.startswith("▁"):
            t_str = " " + t_str[1:]
        else:
            t_str = " " + t_str
        if i == highlight_idx:
            parts.append(f"<span style=\"{highlight_style}\">{_html_escape(t_str)}</span>")
        else:
            parts.append(_html_escape(t_str))
    return "".join(parts).lstrip()


@torch.inference_mode()
def _top_activating_contexts_streaming(
    *,
    model: HookedTransformer,
    sae,
    tokens: Tensor,  # [prompts, seq]
    features: list[int],
    ignore_tokens: set[int],
    device: torch.device,
    dtype: str,
    minibatch_size_tokens: int,
    short_n_contexts: int,
) -> dict[int, list[tuple[float, int, int]]]:
    """
    Return {feature_id: [(act, prompt_idx, pos), ...]} with up to `short_n_contexts`
    top-activating positions per feature, computed without storing all activations.
    """
    from sae_dashboard.feature_data_generator import FeatureMaskingContext

    if minibatch_size_tokens <= 0:
        raise ValueError("minibatch_size_tokens must be > 0 for short pages generation")

    # Keep top-k per feature as a small sorted list (ascending by act).
    top: dict[int, list[tuple[float, int, int]]] = {f: [] for f in features}

    tok = model.tokenizer
    if tok is None:
        raise RuntimeError("Model has no tokenizer")

    ignore_list = sorted(ignore_tokens)
    ignore_tensor = (
        torch.tensor(ignore_list, device=device, dtype=torch.long) if ignore_list else None
    )

    n_prompts, seq_len = tokens.shape
    for mb_start in range(0, n_prompts, minibatch_size_tokens):
        mb_end = min(n_prompts, mb_start + minibatch_size_tokens)
        toks_mb = tokens[mb_start:mb_end].to(device)

        # Mask out special tokens so they can't win top-activations.
        ignore_mask = torch.zeros_like(toks_mb, dtype=torch.bool)
        if ignore_tensor is not None:
            ignore_mask = torch.isin(toks_mb, ignore_tensor)  # type: ignore[arg-type]

        # Get model activations at the SAE hook point, then encode.
        # (SAEs operate on activations like resid_post, not on token IDs.)
        _, cache = model.run_with_cache(  # type: ignore[misc]
            toks_mb,
            names_filter=[sae.cfg.hook_name],
            return_type=None,
        )
        primary_acts = cache[sae.cfg.hook_name].to(sae.device)

        # Compute feature activations only for the requested features via masking context.
        with FeatureMaskingContext(sae, features):
            acts_mb = sae.encode(primary_acts)
            # acts_mb is expected to be [B, L, feats] in SAEDashboard.
            acts_mb = acts_mb.to(device=device, dtype=torch.float32)

        # Flatten tokens/time.
        B = toks_mb.shape[0]
        T = B * seq_len
        acts_flat = acts_mb.reshape(T, len(features))
        ignore_flat = ignore_mask.reshape(T)
        if torch.any(ignore_flat):
            acts_flat = acts_flat.clone()
            acts_flat[ignore_flat, :] = float("-inf")

        # Top-k per feature in one call: returns [k, feats]
        k = min(short_n_contexts, T)
        vals, idxs = torch.topk(acts_flat, k=k, dim=0, largest=True, sorted=False)

        # Merge into global top lists.
        idxs = idxs.cpu()
        vals = vals.cpu()
        for j, feat_id in enumerate(features):
            existing = top[feat_id]
            for r in range(k):
                v = float(vals[r, j].item())
                if v == float("-inf") or v != v:
                    continue
                flat_idx = int(idxs[r, j].item())
                prompt_off = flat_idx // seq_len
                pos = flat_idx % seq_len
                prompt_idx = mb_start + prompt_off
                existing.append((v, prompt_idx, pos))

            # Keep only top N, deduplicate identical positions.
            # Sort by act descending, then prompt/pos.
            existing = list({(p, s): (a, p, s) for (a, p, s) in existing}.values())
            existing.sort(key=lambda t: (-t[0], t[1], t[2]))
            top[feat_id] = existing[:short_n_contexts]

    return top


def _write_short_feature_pages(
    *,
    out_dir: Path,
    model: HookedTransformer,
    tokens: Tensor,  # CPU ok
    features: list[int],
    top_positions: dict[int, list[tuple[float, int, int]]],
    autointerp_info: dict[int, dict[str, object]] | None,
    context_buffer: int,
) -> None:
    tok = model.tokenizer
    if tok is None:
        raise RuntimeError("Model has no tokenizer")

    short_dir = out_dir / "short_feature_pages"
    short_dir.mkdir(parents=True, exist_ok=True)

    # Index
    rows: list[str] = []
    for feat_id in features:
        info = (autointerp_info or {}).get(feat_id, {})
        score = info.get("score", None)
        score_str = "N/A" if score is None else f"{float(score):.4f}"
        rows.append(
            f"<tr><td><a href='latent_{feat_id}.html'>{feat_id}</a></td>"
            f"<td>{_html_escape(score_str)}</td></tr>"
        )
    index_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Short Latent Pages</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; }}
    table {{ border-collapse: collapse; }}
    td, th {{ border: 1px solid #ddd; padding: 6px 8px; }}
    th {{ background: #f6f6f6; text-align: left; }}
  </style>
</head>
<body>
  <h2>Short Latent Pages</h2>
  <table>
    <thead><tr><th>Latent</th><th>AutoInterp score</th></tr></thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    (short_dir / "index.html").write_text(index_html)

    # Per-feature pages
    tokens_cpu = tokens.detach().cpu()
    n_prompts, seq_len = tokens_cpu.shape
    for feat_id in features:
        info = (autointerp_info or {}).get(feat_id, {})
        explanation = str(info.get("explanation", "") or "")
        score = info.get("score", None)
        score_str = "N/A" if score is None else f"{float(score):.4f}"

        contexts_html: list[str] = []
        feat_positions = top_positions.get(feat_id, [])
        max_act = max((float(a) for (a, _, _) in feat_positions), default=0.0)
        for rank, (act, p_idx, pos) in enumerate(top_positions.get(feat_id, []), start=1):
            if not (0 <= p_idx < n_prompts and 0 <= pos < seq_len):
                continue
            lo = max(0, pos - context_buffer)
            hi = min(seq_len, pos + context_buffer + 1)
            token_ids = [int(x) for x in tokens_cpu[p_idx, lo:hi].tolist()]
            highlight_idx = pos - lo
            intensity = 1.0 if max_act <= 0 else float(act) / float(max_act)
            ctx = _tokens_to_html_context(
                tok,
                token_ids,
                highlight_idx=highlight_idx,
                highlight_intensity=intensity,
            )
            contexts_html.append(
                "<div style='margin: 10px 0; padding: 8px 10px; border: 1px solid #ddd; border-radius: 8px;'>"
                f"<div style='font-size: 14px; line-height: 1.45;'>{ctx}</div>"
                "</div>"
            )

        page = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Latent {feat_id}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; max-width: 1100px; }}
    a {{ color: #0b57d0; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .top {{ margin-bottom: 12px; }}
    .header-line {{ font-size: 18px; font-weight: 700; white-space: pre-wrap; color: #222; }}
  </style>
</head>
<body>
  <div class="top">
    <div style="margin-bottom: 6px;"><a href="index.html">← index</a></div>
    <div class="header-line">Latent: {feat_id}, autointerp score: { _html_escape(score_str) }</div>
    <div class="header-line" style="margin-top: 6px;">{ _html_escape("Latent description: ") }{ _html_escape(explanation) }</div>
  </div>
  {''.join(contexts_html) if contexts_html else "<div>No contexts found.</div>"}
</body>
</html>
"""
        (short_dir / f"latent_{feat_id}.html").write_text(page)


def _features_random(d_sae: int, n_features: int, seed: int) -> list[int]:
    if n_features > d_sae:
        raise ValueError(f"n_features={n_features} > d_sae={d_sae}")
    rng = random.Random(seed)
    return rng.sample(range(d_sae), n_features)


def _load_dictionary_learning_config(repo_id: str, loc: str, local_dir: str) -> dict:
    """Download and return dictionary_learning config.json for a given SAE location."""
    config_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{loc}/config.json",
        force_download=False,
        local_dir=local_dir,
    )
    with open(config_path, "r") as f:
        return json.load(f)


def _load_dictionary_learning_sae_for_loc(
    *,
    repo_id: str,
    loc: str,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    local_dir: str,
    verbose: bool,
):
    """
    Auto-detect trainer_class from config.json and load the matching custom SAE.
    This lets us dashboard both JumpReLU and BatchTopK (and others) with one script.
    """
    cfg = _load_dictionary_learning_config(repo_id=repo_id, loc=loc, local_dir=local_dir)
    trainer_class = (cfg.get("trainer", {}) or {}).get("trainer_class", None)
    filename = f"{loc}/ae_final.pt"

    if trainer_class in {"BatchTopKTrainer", "BatchTopKTrainerUnified"}:
        return load_dictionary_learning_batch_topk_sae(
            repo_id=repo_id,
            filename=filename,
            model_name=model_name,
            device=device,
            dtype=dtype,
            local_dir=local_dir,
            verbose=verbose,
        )
    if trainer_class in {"TopKTrainer", "TopKTrainerCosReg", "TopKTrainerUnified"}:
        return load_dictionary_learning_topk_sae(
            repo_id=repo_id,
            filename=filename,
            model_name=model_name,
            device=device,
            dtype=dtype,
            local_dir=local_dir,
            use_threshold_at_inference=False,
        )
    if trainer_class in {"StandardTrainer", "PAnnealTrainer", "StandardTrainerAprilUpdate"}:
        return load_dictionary_learning_relu_sae(
            repo_id=repo_id,
            filename=filename,
            model_name=model_name,
            device=device,
            dtype=dtype,
            local_dir=local_dir,
        )
    if trainer_class in {"JumpReluTrainer", "JumpReluTrainerUnified"}:
        return load_dictionary_learning_jump_relu_sae(
            repo_id=repo_id,
            filename=filename,
            model_name=model_name,
            device=device,
            dtype=dtype,
            local_dir=local_dir,
        )

    raise ValueError(f"Unsupported trainer_class={trainer_class!r} for loc={loc!r} (repo_id={repo_id!r})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--hf-repo-id", default="...")
    p.add_argument(
        "--sae-locations",
        nargs="+",
        default=[
            # "gemma2_2b_layer12_k160_dec_freeze_0.0_iso_jpr_trainer_0",
            # "gemma2_2b_layer12_k160_dec_freeze_0.0_iso_btk_trainer_0",

            # "gemma2_2b_layer12_k160_enc_freeze_1.0_cov_jpr_trainer_4",
            # "gemma2_2b_layer12_k160_enc_freeze_1.0_cov_btk_trainer_4",

            # "gemma2_2b_layer12_k160_dec_freeze_0.8_iso_jpr_trainer_1",
            "gemma2_2b_layer12_k160_dec_freeze_0.8_iso_btk_trainer_1",

            # "gemma2_2b_layer12_k160_dec_freeze_1.0_cov_jpr_trainer_3",
            # "gemma2_2b_layer12_k160_dec_freeze_1.0_cov_btk_trainer_3",
        ],
    )
    p.add_argument("--model-name", default="google/gemma-2-2b")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=sorted(DTYPE_MAP.keys()), default="bfloat16")
    p.add_argument("--n-prompts", type=int, default=30_000)
    p.add_argument("--ctx-len", type=int, default=512)
    p.add_argument("--minibatch-size-tokens", type=int, default=8)
    p.add_argument("--minibatch-size-features", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--context-multiplier",
        type=float,
        default=2,
        help="Multiply SAEDashboard SequencesConfig.buffer (context around the activated token).",
    )

    p.add_argument("--output-root", default="saedashboard_outputs")
    p.add_argument("--hf-local-dir", default="SAEBench/downloaded_saes")

    p.add_argument("--features-source", choices=["autointerp", "random"], default="autointerp")
    p.add_argument("--autointerp-results-dir", default="eval_results/autointerp")
    p.add_argument("--n-features", type=int, default=200, help="Used only when --features-source=random")
    p.add_argument(
        "--mode",
        choices=["short", "full"],
        default="full",
        help=(
            "short: only keep top-activating contexts per feature (no full activation storage / no SaeVisRunner). "
            "full: run the full SAEDashboard feature dashboard (very memory/disk heavy for large n-prompts)."
        ),
    )
    p.add_argument(
        "--batchtopk-force-topk",
        action="store_true",
        help="Force BatchTopK SAEs to use fixed top-k inference (disables threshold gating). "
        "This will typically increase activation frequencies to ~k/d_sae.",
    )

    p.add_argument(
        "--cache-mode",
        choices=["none", "keep", "delete"],
        default="none",
        help="Cache SAEDashboard activations to disk: none (no cache_dir), keep, or delete after HTML.",
    )
    p.add_argument(
        "--write-short-pages",
        action="store_true",
        help="Additionally write per-feature short HTML pages (score + explanation + top contexts).",
    )
    p.add_argument("--short-n-contexts", type=int, default=7)
    p.add_argument("--short-context-buffer", type=int, default=8)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    output_root = Path(args.output_root)
    hf_local_dir = str(Path(args.hf_local_dir))

    model = HookedTransformer.from_pretrained(args.model_name, device=str(device), dtype=dtype)
    model.eval()

    tokens = _load_openwebtext_tokens(model, n_prompts=args.n_prompts, ctx_len=args.ctx_len)

    ignore_tokens: set[int] = set()
    if model.tokenizer is not None:
        for tid in (model.tokenizer.bos_token_id, model.tokenizer.eos_token_id, model.tokenizer.pad_token_id):
            if tid is not None:
                ignore_tokens.add(int(tid))

    # NOTE: We import sae_dashboard lazily in the "full" path to avoid pulling in heavy dependencies
    # when running in the lightweight "short" mode.

    for loc in args.sae_locations:
        sae = _load_dictionary_learning_sae_for_loc(
            repo_id=args.hf_repo_id,
            loc=loc,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            local_dir=hf_local_dir,
            verbose=args.verbose,
        )
        _patch_encoder_for_saedashboard(sae, batchtopk_force_topk=args.batchtopk_force_topk)

        autointerp_info: dict[int, dict[str, object]] = {}
        if args.features_source == "autointerp":
            autopath = Path(args.autointerp_results_dir) / f"random_sae_{loc}_custom_sae_eval_results.json"
            features, autointerp_info = _features_sorted_by_autointerp_score(autopath)
            print(
                f"[INFO] {loc}: using {len(features)} autointerp features (sorted by score desc) from {autopath}"
            )
        else:
            features = _features_random(sae.cfg.d_sae, args.n_features, seed=args.seed)

        out_dir = output_root / loc
        out_dir.mkdir(parents=True, exist_ok=True)
        out_html = out_dir / "feature_dashboard.html"

        # Lightweight mode: only compute & write top-activating contexts per feature.
        # This avoids storing the full [n_prompts, ctx_len, n_features] activation tensor and avoids
        # writing model activation caches to disk.
        if args.mode == "short":
            top_positions = _top_activating_contexts_streaming(
                model=model,
                sae=sae,
                tokens=tokens,
                features=features,
                ignore_tokens=ignore_tokens,
                device=device,
                dtype=args.dtype,
                minibatch_size_tokens=args.minibatch_size_tokens,
                short_n_contexts=args.short_n_contexts,
            )
            _write_short_feature_pages(
                out_dir=out_dir,
                model=model,
                tokens=tokens,
                features=features,
                top_positions=top_positions,
                autointerp_info=autointerp_info if autointerp_info else None,
                context_buffer=args.short_context_buffer,
            )
            print(f"[OK] Wrote short pages: {out_dir / 'short_feature_pages' / 'index.html'}")
            continue

        # Full SAEDashboard mode (may be extremely memory / disk heavy).
        from sae_dashboard.data_writing_fns import save_feature_centric_vis
        from sae_dashboard.layout import SaeVisLayoutConfig
        from sae_dashboard.sae_vis_data import SaeVisConfig
        from sae_dashboard.sae_vis_runner import SaeVisRunner

        cache_dir = None
        if args.cache_mode != "none":
            cache_dir = out_dir / (
                "cache_model_activations"
                f"_ctx{args.ctx_len}"
                f"_n{args.n_prompts}"
                f"_mb{args.minibatch_size_tokens}"
            )

        # Increase context window (tokens around the max-activation token).
        feature_layout = SaeVisLayoutConfig.default_feature_centric_layout()
        if (
            feature_layout.seq_cfg is not None
            and feature_layout.seq_cfg.buffer is not None
            and args.context_multiplier is not None
        ):
            left, right = feature_layout.seq_cfg.buffer
            new_left = max(0, int(math.ceil(left * args.context_multiplier)))
            new_right = max(0, int(math.ceil(right * args.context_multiplier)))
            feature_layout.seq_cfg.buffer = (new_left, new_right)

        cfg = SaeVisConfig(
            hook_point=sae.cfg.hook_name,
            features=features,
            minibatch_size_features=args.minibatch_size_features,
            minibatch_size_tokens=args.minibatch_size_tokens,
            device=str(device),
            dtype=args.dtype,
            ignore_tokens=ignore_tokens,
            seed=args.seed,
            verbose=args.verbose,
            cache_dir=cache_dir,
            feature_centric_layout=feature_layout,
        )

        sae_vis_data = SaeVisRunner(cfg).run(encoder=sae, model=model, tokens=tokens)
        save_feature_centric_vis(sae_vis_data=sae_vis_data, filename=out_html)
        print(f"[OK] Wrote: {out_html}")

        # Make the saved HTML viewable without relying on external CDNs.
        _ensure_saedashboard_local_assets(out_html)

        if args.features_source == "autointerp" and autointerp_info:
            _inject_autointerp_info_into_html(out_html, autointerp_info)

        if args.write_short_pages:
            # Streaming scan for top contexts per feature, then write small per-feature HTML.
            top_positions = _top_activating_contexts_streaming(
                model=model,
                sae=sae,
                tokens=tokens,
                features=features,
                ignore_tokens=ignore_tokens,
                device=device,
                dtype=args.dtype,
                minibatch_size_tokens=args.minibatch_size_tokens,
                short_n_contexts=args.short_n_contexts,
            )
            _write_short_feature_pages(
                out_dir=out_dir,
                model=model,
                tokens=tokens,
                features=features,
                top_positions=top_positions,
                autointerp_info=autointerp_info if autointerp_info else None,
                context_buffer=args.short_context_buffer,
            )
            print(f"[OK] Wrote short pages: {out_dir / 'short_feature_pages' / 'index.html'}")

        if args.cache_mode == "delete" and cache_dir is not None:
            cache_dir_abs = cache_dir.resolve()
            out_dir_abs = out_dir.resolve()
            if out_dir_abs in cache_dir_abs.parents and cache_dir_abs.exists():
                shutil.rmtree(cache_dir_abs)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
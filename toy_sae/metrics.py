from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


@torch.no_grad()
def avg_max_cosine(gt_dictionary: torch.Tensor, decoder_weights: torch.Tensor) -> float:
    """
    For each GT feature g_i, compute max cosine similarity across SAE features (decoder rows),
    then average over all i.
    Args:
        gt_dictionary: (D, H) unit-norm ground truth features
        decoder_weights: (dict_size, H) decoder rows (will be normalized per-row)
    Returns:
        float average of max cosines per GT feature
    """
    gt = F.normalize(gt_dictionary, p=2, dim=-1)
    W = F.normalize(decoder_weights, p=2, dim=-1)
    # Cosine matrix: (D, dict_size)
    cos = gt @ W.T
    vals, _ = cos.max(dim=1)
    return vals.mean().item()


def log_scalar(writer: SummaryWriter, tag: str, value: float, step: int) -> None:
    writer.add_scalar(tag, value, step)


@torch.no_grad()
def mean_max_intra_dict_cosine(decoder_weights: torch.Tensor) -> float:
    """
    For each SAE feature (decoder row), compute its maximum cosine similarity with any other
    feature in the same dictionary. Return the mean across features.
    """
    W = F.normalize(decoder_weights, p=2, dim=-1)
    cos = W @ W.T  # (F, F)
    # Avoid self-similarity by masking or setting diagonal to -inf
    cos = cos - torch.eye(cos.size(0), device=cos.device, dtype=cos.dtype) * 2.0
    vals, _ = cos.max(dim=1)
    return vals.mean().item()


@torch.no_grad()
def explained_variance_ratio(x: torch.Tensor, x_hat: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Explained variance ratio (EVR) used in toy_sae training:

      EVR = (Var(x) - Var(x - x_hat)) / Var(x)

    where Var(.) is computed per-dimension across the batch and then summed.
    This matches the computation previously in `toy_sae/train.py`.
    """
    # Match torch.var default behavior used in train.py (unbiased variance).
    total_var = torch.var(x, dim=0).sum()
    resid = x - x_hat
    unexplained = torch.var(resid, dim=0).sum()
    evr = (total_var - unexplained) / (total_var + eps)
    return float(evr.item())


@torch.no_grad()
def explained_variance_ratio_mse(x: torch.Tensor, x_hat: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Alternative EVR variant:

      EVR_MSE = 1 - MSE(x, x_hat) / Var(x)

    where:
    - Var(x) is computed per-dimension across the batch and then summed (same denominator as EVR).
    - MSE(x, x_hat) here means the *uncentered* mean squared reconstruction error per-dimension,
      summed across dimensions:

        MSE_sum = mean_over_batch( (x - x_hat)^2 ) summed over dimensions

    This differs from `explained_variance_ratio`, which uses Var(x - x_hat) (i.e., it subtracts the
    residual mean per dimension and therefore does not penalize a constant reconstruction bias as
    strongly).
    """
    total_var = torch.var(x, dim=0).sum()
    resid = x - x_hat
    mse_sum = resid.pow(2).mean(dim=0).sum()
    evr = 1 - mse_sum / (total_var + eps)
    return float(evr.item())


@torch.no_grad()
def bootstrap_explained_variance_ratio_std(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    chunk_size: int = 25,
    eps: float = 1e-12,
) -> float:
    """
    Bootstrap standard deviation of EVR by resampling examples (rows) with replacement.

    Notes:
    - This bootstraps the EVR statistic directly; it's not a CI helper.
    - Uses chunking to keep memory bounded.
    """
    if x.ndim != 2 or x_hat.ndim != 2:
        raise ValueError(f"Expected x and x_hat to be 2D, got {tuple(x.shape)} and {tuple(x_hat.shape)}")
    if x.shape != x_hat.shape:
        raise ValueError(f"x and x_hat must have same shape, got {tuple(x.shape)} vs {tuple(x_hat.shape)}")
    n = int(x.shape[0])
    if n <= 1 or n_boot <= 1:
        return 0.0

    # Bootstrap indices are drawn on CPU for reproducibility, then moved as needed.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    device = x.device
    evrs = []
    chunk_size = max(1, int(chunk_size))
    for start in range(0, int(n_boot), chunk_size):
        b = min(chunk_size, int(n_boot) - start)
        idx = torch.randint(low=0, high=n, size=(b, n), generator=gen, device="cpu")
        idx = idx.to(device=device)

        # Gather to (b, n, d) in a bounded-size chunk, then compute EVR per bootstrap sample.
        xb = x[idx]
        xhb = x_hat[idx]
        # per bootstrap sample:
        total_var = torch.var(xb, dim=1).sum(dim=1)  # (b,)
        resid = xb - xhb
        unexplained = torch.var(resid, dim=1).sum(dim=1)  # (b,)
        evr = (total_var - unexplained) / (total_var + eps)
        evrs.append(evr.detach().to("cpu"))

    evr_all = torch.cat(evrs, dim=0).float()
    return float(torch.std(evr_all, unbiased=True).item())


@torch.no_grad()
def bootstrap_explained_variance_ratio_mse_std(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    chunk_size: int = 25,
    eps: float = 1e-12,
) -> float:
    """
    Bootstrap standard deviation of `explained_variance_ratio_mse` by resampling examples (rows)
    with replacement.
    """
    if x.ndim != 2 or x_hat.ndim != 2:
        raise ValueError(f"Expected x and x_hat to be 2D, got {tuple(x.shape)} and {tuple(x_hat.shape)}")
    if x.shape != x_hat.shape:
        raise ValueError(f"x and x_hat must have same shape, got {tuple(x.shape)} vs {tuple(x_hat.shape)}")
    n = int(x.shape[0])
    if n <= 1 or n_boot <= 1:
        return 0.0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    device = x.device
    evrs = []
    chunk_size = max(1, int(chunk_size))
    for start in range(0, int(n_boot), chunk_size):
        b = min(chunk_size, int(n_boot) - start)
        idx = torch.randint(low=0, high=n, size=(b, n), generator=gen, device="cpu")
        idx = idx.to(device=device)

        xb = x[idx]
        xhb = x_hat[idx]
        total_var = torch.var(xb, dim=1).sum(dim=1)  # (b,)
        resid = xb - xhb
        mse_sum = resid.pow(2).mean(dim=1).sum(dim=1)  # (b,)
        evr = 1 - mse_sum / (total_var + eps)
        evrs.append(evr.detach().to("cpu"))

    evr_all = torch.cat(evrs, dim=0).float()
    return float(torch.std(evr_all, unbiased=True).item())


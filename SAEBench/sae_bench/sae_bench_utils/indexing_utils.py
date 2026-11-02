import einops
import torch
from jaxtyping import Float, Int
from torch import Tensor


def get_k_largest_indices(
    x: Float[Tensor, "batch seq"],
    k: int,
    buffer: int = 0,
    no_overlap: bool = False,
) -> Int[Tensor, "k 2"]:
    """
    Args:
        x:          The 2D tensor to get the top k largest elements from.
        k:          The number of top elements to get.
        buffer:     We won't choose any elements within `buffer` from the start or end of their seq (this helps if we
                    want more context around the chosen tokens).
        no_overlap: If True, this ensures that no 2 top-activating tokens are in the same seq and within `buffer` of
                    each other.

    Returns:
        indices: The index positions of the top k largest elements.
    """
    x = x[:, buffer:-buffer]
    indices = x.flatten().argsort(-1, descending=True)
    rows = indices // x.size(1)
    cols = indices % x.size(1) + buffer

    if no_overlap:
        unique_indices = []
        seen_positions = set()
        for row, col in zip(rows.tolist(), cols.tolist()):
            if (row, col) not in seen_positions:
                unique_indices.append((row, col))
                for offset in range(-buffer, buffer + 1):
                    seen_positions.add((row, col + offset))
            if len(unique_indices) == k:
                break
        rows, cols = torch.tensor(
            unique_indices, dtype=torch.int64, device=x.device
        ).unbind(dim=-1)

    return torch.stack((rows, cols), dim=1)[:k]


def get_iw_sample_indices(
    x: Float[Tensor, "batch seq"],
    k: int,
    buffer: int = 0,
    use_squared_values: bool = True,
) -> Int[Tensor, "k 2"]:
    """
    This function returns k indices from x, importance-sampled (i.e. chosen with probabilities in proportion to their
    values). This is mean to be an alternative to quantile sampling, which accomplishes a similar thing.

    Also includes an optional threshold above which we won't sample.
    """
    # NOTE:
    # We intentionally avoid `torch.multinomial` here because it has practical limits on
    # the number of categories (e.g. ~16M on some CUDA backends), and autointerp can
    # require sampling over 100M+ token positions.
    #
    # We use weighted reservoir sampling without replacement (Efraimidis–Spirakis):
    # for each item i with weight w_i, draw u ~ Uniform(0,1) and compute key = log(u)/w_i.
    # Keeping the top-k keys yields an exact sample without replacement proportional to weights.
    x = x[:, buffer:-buffer]
    n_rows, n_cols = x.shape
    total = n_rows * n_cols
    if k <= 0 or total == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=x.device)
    k = min(k, total)

    flat = x.reshape(-1)
    chunk_size = min(2_000_000, total)  # trade-off between speed and peak memory

    reservoir_keys = torch.empty((0,), device=x.device, dtype=torch.float32)
    reservoir_idx = torch.empty((0,), device=x.device, dtype=torch.int64)

    neg_inf = torch.tensor(float("-inf"), device=x.device, dtype=torch.float32)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        w = flat[start:end].float()
        if use_squared_values:
            w = w.square()

        # Build keys for this chunk (masked to -inf when weight is zero)
        u = torch.rand((end - start,), device=x.device, dtype=torch.float32)
        keys = torch.full((end - start,), neg_inf.item(), device=x.device, dtype=torch.float32)
        mask = w > 0
        if mask.any():
            keys[mask] = torch.log(u[mask]) / w[mask]
        else:
            continue

        idx = torch.arange(start, end, device=x.device, dtype=torch.int64)

        if reservoir_keys.numel() == 0:
            topk = min(k, keys.numel())
            reservoir_keys, pos = torch.topk(keys, topk, largest=True)
            reservoir_idx = idx[pos]
        else:
            combined_keys = torch.cat([reservoir_keys, keys], dim=0)
            combined_idx = torch.cat([reservoir_idx, idx], dim=0)
            topk = min(k, combined_keys.numel())
            reservoir_keys, pos = torch.topk(combined_keys, topk, largest=True)
            reservoir_idx = combined_idx[pos]

    rows = reservoir_idx // n_cols
    cols = reservoir_idx % n_cols + buffer
    return torch.stack((rows, cols), dim=1)[:k]


def index_with_buffer(
    x: Float[Tensor, "batch seq"],
    indices: Int[Tensor, "k 2"],
    buffer: int = 0,
) -> Float[Tensor, "k buffer_x2_plus1"]:
    """
    This function returns the tensor you get when indexing into `x` with indices, and taking a +-buffer range around
    each index. For example, if `indices` is a list of the top activating tokens (returned by `get_k_largest_indices`),
    then this function can get you the sequence context.
    """
    assert indices.ndim == 2, "indices must have 2 dimensions"
    assert indices.shape[1] == 2, "indices must have 2 columns"
    rows, cols = indices.unbind(dim=-1)
    rows = einops.repeat(rows, "k -> k buffer", buffer=buffer * 2 + 1)
    cols = einops.repeat(cols, "k -> k buffer", buffer=buffer * 2 + 1) + torch.arange(
        -buffer, buffer + 1, device=cols.device
    )
    return x[rows, cols]

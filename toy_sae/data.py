import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# Expansion-factor-specific defaults (act_size=100):
# - expansion 32  -> dict_size 3200
# - expansion 64  -> dict_size 6400
# - expansion 128 -> dict_size 12800
#
# For uniform_probs we want E[#active] ~= 20, so p = 20 / dict_size.
# For varying_probs we want the specified z ranges (user-provided).
_DEFAULT_Z_RANGES_BY_DICT_SIZE = {
    3200: (-5.500, -1.209360),
    6400: (-5.500, -1.545831),
    12800: (-5.500, -1.885853),
}


def default_uniform_prob(dict_size: int, expected_l0: float = 20.0) -> float:
    dict_size = int(dict_size)
    if dict_size <= 0:
        raise ValueError(f"dict_size must be > 0, got {dict_size}")
    return float(expected_l0) / float(dict_size)


def default_z_range(dict_size: int) -> tuple[float, float]:
    dict_size = int(dict_size)
    return _DEFAULT_Z_RANGES_BY_DICT_SIZE.get(dict_size, (-5.500, -1.209360))


@dataclass
class SyntheticConfig:
    act_size: int = 100
    dict_size: int = 100*32
    z_low: float = -5.500
    z_high: float = -1.209360
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32


# @dataclass
# class SyntheticConfig:
#     act_size: int = 2304
#     dict_size: int = 2**16
#     z_low: float = -5.5
#     z_high: float = -2.074247
#     seed: int = 0
#     device: str = "cuda" if torch.cuda.is_available() else "cpu"
#     dtype: torch.dtype = torch.float32


class SyntheticActivationSampler:
    """
    Generates synthetic activations X in R^{B x H} as a sum of unit-norm dictionary
    features with Bernoulli activations. Each GT feature has probability p_i where
    z_i ~ U[z_low, z_high] and p_i = 10 ** z_i. When active, the coefficient is 1.
    """

    def __init__(
        self,
        cfg: SyntheticConfig,
        gt_dictionary: Optional[torch.Tensor] = None,
        probs: Optional[torch.Tensor] = None,
        mode: str = "varying_probs",
        uniform_prob: float = 0.00625,
        unit_coef: bool = True,
    ):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.mode = mode
        self.uniform_prob = uniform_prob
        self.unit_coef = unit_coef
        gen = torch.Generator(device="cpu")
        gen.manual_seed(cfg.seed)

        if gt_dictionary is not None and probs is not None:
            self.gt_dictionary = gt_dictionary.to(self.device, dtype=cfg.dtype)
            self.probs = probs.to(self.device, dtype=cfg.dtype)
        else:
            # Sample GT dictionary on the unit sphere in R^{H}
            gt = torch.randn((cfg.dict_size, cfg.act_size), generator=gen, dtype=cfg.dtype)
            gt = F.normalize(gt, p=2, dim=-1)
            self.gt_dictionary = gt.to(self.device)

            # Sample per-feature activation probabilities
            if mode == "varying_probs":
                z = torch.empty(cfg.dict_size, dtype=cfg.dtype).uniform_(
                    cfg.z_low, cfg.z_high, generator=gen
                )
                self.probs = (10.0 ** z).to(self.device)
            elif mode == "uniform_probs":
                self.probs = torch.full(
                    (cfg.dict_size,),
                    float(uniform_prob),
                    dtype=cfg.dtype,
                    device=self.device,
                )
            else:
                raise ValueError(f"Unknown SyntheticActivationSampler mode: {mode!r}")

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        """
        Returns:
            x: Tensor of shape (B, H)
        """
        # Bernoulli mask over features per example: shape (B, D)
        m = torch.rand((batch_size, self.cfg.dict_size), device=self.device) < self.probs
        m = m.to(dtype=self.cfg.dtype)
        # Sample positive coefficients for active features from LogNormal(mu=0, std=0.25)
        # i.e., log-coeff ~ Normal(0, 0.25)
        log_coefs = torch.randn((batch_size, self.cfg.dict_size), device=self.device, dtype=self.cfg.dtype) * 0.25
        coefs = torch.exp(log_coefs)
        if self.unit_coef:
            weighted = m
        else:
            weighted = m * coefs
        x = weighted @ self.gt_dictionary
        return x

    def get_gt_dictionary(self) -> torch.Tensor:
        return self.gt_dictionary

    def get_feature_probs(self) -> torch.Tensor:
        return self.probs


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)



"""
ReLU SAE bias calibration trainer.

Builds a standard ReLU SAE with z = ReLU(W_enc @ x + b_enc) and does not train
weights. It collects encoder preactivations over `steps` batches and sets
b_enc so that each feature fires with target frequency t:

    b_enc[j] = -quantile((W_enc x)_j, 1 - t)

Then saving is handled by the standard training loop like other trainers.
"""

from typing import Optional

import torch as t
import torch.nn as nn

from ..dictionary import AutoEncoderNew
from .trainer import SAETrainer


class ReLUFrequencyTrainer(SAETrainer):
    """
    Calibrate encoder bias for ReLU SAE to hit target activation frequency t.

    No optimization of weights; only sets b_enc from data statistics.
    """

    def __init__(
        self,
        steps: int,
        activation_dim: int,
        dict_size: int,
        layer: int,
        lm_name: str,
        t_target: float = 1e-3,
        dict_class=AutoEncoderNew,
        device: Optional[str] = None,
        wandb_name: Optional[str] = "ReLUFrequencyTrainer",
        submodule_name: Optional[str] = None,
    ):
        super().__init__(seed=None)

        assert layer is not None and lm_name is not None
        self.layer = layer
        self.lm_name = lm_name
        self.submodule_name = submodule_name

        self.steps = int(steps)
        self.t_target = float(t_target)
        self.wandb_name = wandb_name

        # Initialize dictionary (standard ReLU SAE: z = ReLU(W_enc @ x + b_enc))
        self.ae = dict_class(activation_dim, dict_size)

        if device is None:
            self.device = "cuda" if t.cuda.is_available() else "cpu"
        else:
            self.device = device
        # Run entirely in BF16 for speed and to match LLM activations
        self.ae.to(self.device, dtype=t.bfloat16)

        # Streaming per-feature (1 - t_target) quantile estimate on GPU (float32)
        self._q_est = None  # type: Optional[t.Tensor]  # [dict_size] on device
        self._ema_alpha = 0.05  # smoothing for EMA of batch quantiles

        # No optimizer/scheduler; we only calibrate bias once at the end
        self.optimizer = None
        self.scheduler = None

    def _encoder_linear_no_bias(self, x: t.Tensor) -> t.Tensor:
        """Compute (W_enc @ x) without bias, matching nn.Linear convention.

        Encoder is shape [dict_size, activation_dim]. nn.functional.linear expects
        weight [out_features, in_features].
        """
        return nn.functional.linear(x, self.ae.encoder.weight, bias=None)

    @t.no_grad()
    def _finalize_bias(self):
        if self._q_est is None:
            return
        b_enc = -self._q_est.to(dtype=self.ae.encoder.bias.dtype, device=self.ae.encoder.bias.device)
        self.ae.encoder.bias.data.copy_(b_enc)

    def loss(self, x, step: int, logging=False, **kwargs):
        """Do not run forward/inference.
        Only provide cheap placeholders for logging compatibility.
        """
        x = x.to(self.device, dtype=t.bfloat16)
        # No prediction: set x_hat = x (implies zero error), f = zeros
        x_hat = x
        f = t.zeros(x.shape[0], self.ae.dict_size, device=self.device, dtype=t.bfloat16)

        # Minimal scalar losses for logging (no computation cost)
        l2_loss = t.tensor(0.0)
        recon_loss = t.tensor(0.0)
        l1_loss = t.tensor(0.0)
        loss = recon_loss

        if not logging:
            return loss
        else:
            return (
                x,
                x_hat,
                f,
                {
                    "l2_loss": float(l2_loss),
                    "mse_loss": float(recon_loss),
                    "sparsity_loss": float(l1_loss),
                    "loss": float(loss),
                },
            )

    @t.no_grad()
    def update(self, step, activations):
        # Streaming update of per-feature (1 - t_target) quantile using EMA of batch quantiles
        # Ensure input dtype matches encoder weight dtype to avoid matmul dtype mismatch
        x = activations.to(self.device, dtype=self.ae.encoder.weight.dtype)
        # Compute pre-activations on device in BF16, upcast to FP32 for quantile
        pre_no_bias_fp32 = self._encoder_linear_no_bias(x).detach().to(t.float32)
        q = 1.0 - self.t_target
        q = min(max(q, 0.0), 1.0)
        # Quantile on device (CUDA) in float32
        batch_q = t.quantile(pre_no_bias_fp32, q=q, dim=0)  # [dict_size] float32 on device
        if self._q_est is None:
            self._q_est = batch_q
        else:
            self._q_est = (1.0 - self._ema_alpha) * self._q_est + self._ema_alpha * batch_q

        # On final step, set b_enc to hit frequency target
        if step >= self.steps - 1:
            self._finalize_bias()

    @property
    def config(self):
        return {
            "dict_class": "AutoEncoderNew",
            "trainer_class": "ReLUFrequencyTrainer",
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "steps": self.steps,
            "t_target": self.t_target,
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
        }



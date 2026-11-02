from collections import namedtuple

import torch
import torch.autograd as autograd
from torch import nn
from typing import Optional

from ..dictionary import Dictionary, JumpReluAutoEncoder
from ..trainers.trainer import (
    SAETrainer,
    get_lr_schedule,
    get_sparsity_warmup_fn,
    set_decoder_norm_to_unit_norm,
    remove_gradient_parallel_to_decoder_directions,
)

import math
from typing import Optional, Dict
import torch as t


class RectangleFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return ((x > -0.5) & (x < 0.5)).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[(x <= -0.5) | (x >= 0.5)] = 0
        return grad_input


class JumpReLUFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, bandwidth):
        ctx.save_for_backward(x, threshold, torch.tensor(bandwidth))
        return x * (x > threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold, bandwidth_tensor = ctx.saved_tensors
        bandwidth = bandwidth_tensor.item()
        x_grad = (x > threshold).float() * grad_output
        threshold_grad = (
            -(threshold / bandwidth)
            * RectangleFunction.apply((x - threshold) / bandwidth)
            * grad_output
        )
        return x_grad, threshold_grad, None  # None for bandwidth


class StepFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, bandwidth):
        ctx.save_for_backward(x, threshold, torch.tensor(bandwidth))
        return (x > threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold, bandwidth_tensor = ctx.saved_tensors
        bandwidth = bandwidth_tensor.item()
        x_grad = torch.zeros_like(x)
        threshold_grad = (
            -(1.0 / bandwidth) * RectangleFunction.apply((x - threshold) / bandwidth) * grad_output
        )
        return x_grad, threshold_grad, None  # None for bandwidth


class JumpReluTrainer(nn.Module, SAETrainer):
    """
    Trains a JumpReLU autoencoder.

    Note does not use learning rate or sparsity scheduling as in the paper.
    """

    def __init__(
        self,
        steps: int,  # total number of steps to train for
        activation_dim: int,
        dict_size: int,
        layer: int,
        lm_name: str,
        dict_class=JumpReluAutoEncoder,
        seed: Optional[int] = None,
        # TODO: What's the default lr use in the paper?
        lr: float = 7e-5,
        bandwidth: float = 0.001,
        sparsity_penalty: float = 1.0,
        warmup_steps: int = 1000,  # lr warmup period at start of training and after each resample
        sparsity_warmup_steps: Optional[int] = 2000,  # sparsity warmup period at start of training
        decay_start: Optional[int] = None,  # decay learning rate after this many steps
        target_l0: float = 20.0,
        device: str = "cpu",
        wandb_name: str = "JumpRelu",
        submodule_name: Optional[str] = None,
    ):
        super().__init__()

        # TODO: Should just be args, and this should be commonised
        assert layer is not None, "Layer must be specified"
        assert lm_name is not None, "Language model name must be specified"
        self.lm_name = lm_name
        self.layer = layer
        self.submodule_name = submodule_name
        self.device = device
        self.steps = steps
        self.lr = lr
        self.seed = seed

        self.bandwidth = bandwidth
        self.sparsity_coefficient = sparsity_penalty
        self.warmup_steps = warmup_steps
        self.sparsity_warmup_steps = sparsity_warmup_steps
        self.decay_start = decay_start
        self.target_l0 = target_l0

        # TODO: Better auto-naming (e.g. in BatchTopK package)
        self.wandb_name = wandb_name

        # TODO: Why not just pass in the initialised autoencoder instead?
        self.ae = dict_class(
            activation_dim=activation_dim,
            dict_size=dict_size,
            device=device,
        ).to(self.device)

        # Parameters from the paper
        self.optimizer = torch.optim.Adam(self.ae.parameters(), lr=lr, betas=(0.0, 0.999), eps=1e-8)

        lr_fn = get_lr_schedule(
            steps,
            warmup_steps,
            decay_start,
            resample_steps=None,
            sparsity_warmup_steps=sparsity_warmup_steps,
        )

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_fn)

        self.sparsity_warmup_fn = get_sparsity_warmup_fn(steps, sparsity_warmup_steps)

        # Purely for logging purposes
        self.dead_feature_threshold = 10_000_000
        self.num_tokens_since_fired = torch.zeros(dict_size, dtype=torch.long, device=device)
        self.dead_features = -1
        self.logging_parameters = ["dead_features"]

    def loss(self, x: torch.Tensor, step: int, logging=False, **_):
        # Note: We are using threshold, not log_threshold as in this notebook:
        # https://colab.research.google.com/drive/1PlFzI_PWGTN9yCQLuBcSuPJUjgHL7GiD#scrollTo=yP828a6uIlSO
        # I had poor results when using log_threshold and it would complicate the scale_biases() function

        sparsity_scale = self.sparsity_warmup_fn(step)
        x = x.to(self.ae.W_enc.dtype)

        pre_jump = x @ self.ae.W_enc + self.ae.b_enc
        f = JumpReLUFunction.apply(pre_jump, self.ae.threshold, self.bandwidth)

        active_indices = f.sum(0) > 0
        did_fire = torch.zeros_like(self.num_tokens_since_fired, dtype=torch.bool)
        did_fire[active_indices] = True
        self.num_tokens_since_fired += x.size(0)
        self.num_tokens_since_fired[active_indices] = 0
        self.dead_features = (
            (self.num_tokens_since_fired > self.dead_feature_threshold).sum().item()
        )

        recon = self.ae.decode(f)

        recon_loss = (x - recon).pow(2).sum(dim=-1).mean()
        l0 = StepFunction.apply(f, self.ae.threshold, self.bandwidth).sum(dim=-1).mean()

        sparsity_loss = (
            self.sparsity_coefficient * ((l0 / self.target_l0) - 1).pow(2) * sparsity_scale
        )
        loss = recon_loss + sparsity_loss

        if not logging:
            return loss
        else:
            return namedtuple("LossLog", ["x", "recon", "f", "losses"])(
                x,
                recon,
                f,
                {
                    "l2_loss": recon_loss.item(),
                    "loss": loss.item(),
                },
            )

    def update(self, step, x):
        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        # We must transpose because we are using nn.Parameter, not nn.Linear
        self.ae.W_dec.grad = remove_gradient_parallel_to_decoder_directions(
            self.ae.W_dec.T, self.ae.W_dec.grad.T, self.ae.activation_dim, self.ae.dict_size
        ).T
        torch.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        # We must transpose because we are using nn.Parameter, not nn.Linear
        self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
            self.ae.W_dec.T, self.ae.activation_dim, self.ae.dict_size
        ).T

        return loss.item()

    @property
    def config(self):
        return {
            "trainer_class": "JumpReluTrainer",
            "dict_class": "JumpReluAutoEncoder",
            "lr": self.lr,
            "steps": self.steps,
            "seed": self.seed,
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
            "bandwidth": self.bandwidth,
            "sparsity_penalty": self.sparsity_coefficient,
            "sparsity_warmup_steps": self.sparsity_warmup_steps,
            "target_l0": self.target_l0,
        }


class JumpReluAutoEncoderUnified(Dictionary, nn.Module):
    """
    Unified JumpReLU SAE supporting encoder/decoder freezing and cosine constraints.
    """

    def __init__(
        self,
        activation_dim: int,
        dict_size: int,
        device: str | None = None,
        freeze_encoder: bool = True,
        cos_sim_threshold: float = 0.0,
    ):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size

        # Parameters follow the original JumpReluAutoEncoder shapes
        dev = device if device is not None else "cpu"
        self.W_enc = nn.Parameter(t.empty(activation_dim, dict_size, device=dev))
        self.b_enc = nn.Parameter(t.zeros(dict_size, device=dev))
        self.W_dec = nn.Parameter(
            nn.init.kaiming_uniform_(t.empty(dict_size, activation_dim, device=dev))
        )
        self.b_dec = nn.Parameter(t.zeros(activation_dim, device=dev))

        # Threshold is learnable for JumpReLU
        self.threshold = nn.Parameter(t.ones(dict_size, device=dev) * 0.001)

        # Initialize tied weights: unit-norm decoder rows and encoder as transpose
        with t.no_grad():
            self.W_dec.data = self.W_dec / self.W_dec.norm(dim=1, keepdim=True).clamp(min=1e-12)
            self.W_enc.data = self.W_dec.data.T.clone()

        # Optional hard freeze at initialization if threshold >= 1.0
        if cos_sim_threshold >= 1.0:
            if freeze_encoder:
                self.W_enc.requires_grad = False
            else:
                self.W_dec.requires_grad = False

        self.apply_b_dec_to_input = False

    def encode(self, x: t.Tensor, output_pre_jump: bool = False):
        if self.apply_b_dec_to_input:
            x = x - self.b_dec
        pre_jump = x @ self.W_enc + self.b_enc
        f = nn.ReLU()(pre_jump * (pre_jump > self.threshold))
        if output_pre_jump:
            return f, pre_jump
        return f

    def decode(self, f: t.Tensor) -> t.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, x: t.Tensor, output_features: bool = False):
        f = self.encode(x)
        x_hat = self.decode(f)
        if output_features:
            return x_hat, f
        return x_hat

    def scale_biases(self, scale: float):
        self.b_dec.data *= scale
        self.b_enc.data *= scale
        self.threshold.data *= scale

    @classmethod
    def from_pretrained(
        cls,
        path: str | None = None,
        dtype: t.dtype = t.float32,
        device: t.device | None = None,
        **kwargs,
    ):
        state_dict = t.load(path)
        activation_dim, dict_size = state_dict["W_enc"].shape
        autoencoder = JumpReluAutoEncoderUnified(activation_dim, dict_size, device=str(device) if device is not None else None)
        autoencoder.load_state_dict(state_dict)
        return autoencoder.to(dtype=dtype, device=device)


class JumpReluTrainerUnified(JumpReluTrainer):
    """
    Unified JumpReLU training with configurable freezing, cosine projection, and initialization.
    """

    def __init__(
        self,
        steps: int,
        activation_dim: int,
        dict_size: int,
        layer: int,
        lm_name: str,
        freeze_encoder: bool = True,
        cos_sim_threshold: float = 0.0,  # 0.0=no constraint, (0,1)=soft, 1.0=hard
        init_method: str = "isotropic",  # "isotropic" or "covariance"
        lr: float = 7e-5,
        bandwidth: float = 0.001,
        sparsity_penalty: float = 1.0,
        warmup_steps: int = 1000,
        sparsity_warmup_steps: Optional[int] = 2000,
        decay_start: Optional[int] = None,
        target_l0: float = 20.0,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        wandb_name: str = "JumpReluTrainerUnified",
        submodule_name: Optional[str] = None,
        init_stats: Optional[Dict[str, t.Tensor]] = None,  # {"mean": [D], "cov": [D,D]}
    ):
        assert init_method in ["isotropic", "covariance"], "init_method must be 'isotropic' or 'covariance'"
        if init_method == "covariance" and init_stats is None:
            raise ValueError("init_stats must be provided when init_method='covariance'")

        self.freeze_encoder = freeze_encoder
        self.cos_sim_threshold = float(cos_sim_threshold)
        self.init_method = init_method
        self.seed = seed

        # Seed before AE construction for reproducibility
        if seed is not None:
            t.manual_seed(seed)
            t.cuda.manual_seed_all(seed)

        # Build using unified AE via lambda to accept base class construction signature
        super().__init__(
            steps=steps,
            activation_dim=activation_dim,
            dict_size=dict_size,
            layer=layer,
            lm_name=lm_name,
            dict_class=lambda activation_dim, dict_size, device=None: JumpReluAutoEncoderUnified(
                activation_dim=activation_dim,
                dict_size=dict_size,
                device=device,
                freeze_encoder=freeze_encoder,
                cos_sim_threshold=self.cos_sim_threshold,
            ),
            seed=seed,
            lr=lr,
            bandwidth=bandwidth,
            sparsity_penalty=sparsity_penalty,
            warmup_steps=warmup_steps,
            sparsity_warmup_steps=sparsity_warmup_steps,
            decay_start=decay_start,
            target_l0=target_l0,
            device=device if device is not None else ("cuda" if t.cuda.is_available() else "cpu"),
            wandb_name=wandb_name,
            submodule_name=submodule_name,
        )

        # Extend logging with cosine projection stats
        self.logging_parameters.extend([
            "cos_sim_mean",
            "cos_sim_q5",
            "cos_sim_q25",
            "num_projected_features",
        ])
        self.cos_sim_mean = -1.0
        self.cos_sim_q5 = -1.0
        self.cos_sim_q25 = -1.0
        self.num_projected_features = 0

        # Custom initialization and store initial matrix for projection
        self._initialize_unified_architecture(init_stats)
        with t.no_grad():
            if self.freeze_encoder:
                self.W_init = self.ae.W_enc.data.clone()
            else:
                self.W_init = self.ae.W_dec.data.clone()

        # Apply hard freezing by toggling requires_grad handled in AE, but ensure here as well
        if self.cos_sim_threshold >= 1.0:
            if self.freeze_encoder:
                self.ae.W_enc.requires_grad = False
            else:
                self.ae.W_dec.requires_grad = False

    def _initialize_unified_architecture(self, init_stats: Optional[Dict[str, t.Tensor]] = None):
        with t.no_grad():
            if self.init_method == "covariance":
                mean = init_stats.get("mean", None)
                cov = init_stats.get("cov", None)
                assert mean is not None and cov is not None, "init_stats must contain 'mean' and 'cov'"
                mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                cov = cov.to(self.device, dtype=self.ae.b_dec.dtype)

                # Re-seed to ensure deterministic sampling after parent init
                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)

                jitter = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                L = t.linalg.cholesky(cov + jitter)
                z = t.randn(self.ae.dict_size, cov.shape[0], device=self.device, dtype=cov.dtype)
                samples_FD = z @ L.T  # [F, D]
                self.ae.W_dec.data = samples_FD
                self.ae.W_enc.data = self.ae.W_dec.data.T.clone()

                # Scale non-constrained parameters slightly (match TopKUnified style)
                if self.freeze_encoder:
                    self.ae.W_dec.data *= (2.0 / float(self.ae.dict_size))
                else:
                    self.ae.W_enc.data *= (2.0 / float(self.ae.dict_size))

                self.ae.b_dec.data = mean.clone()
                self.ae.b_enc.data.zero_()
            else:
                # Isotropic init: Gaussian with Var=2/dict_size (fan_in=dict_size)
                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)

                std = math.sqrt(2.0 / float(self.ae.dict_size))
                self.ae.W_dec.data = t.randn(
                    self.ae.dict_size, self.ae.activation_dim, device=self.device, dtype=self.ae.W_dec.dtype
                ) * std
                # Unit normalize rows to be safe
                self.ae.W_dec.data = self.ae.W_dec.data / self.ae.W_dec.data.norm(dim=1, keepdim=True).clamp(min=1e-12)
                self.ae.W_enc.data = self.ae.W_dec.data.T.clone()
                self.ae.b_enc.data.zero_()
                if init_stats is not None and init_stats.get("mean", None) is not None:
                    mean = init_stats["mean"].to(self.device, dtype=self.ae.b_dec.dtype)
                    self.ae.b_dec.data = mean.clone()
                # else: median will be set at step 0 in update

    def _cosine_stats(self) -> t.Tensor:
        if getattr(self, "W_init", None) is None:
            return t.tensor([1.0], device=self.ae.b_dec.device)
        if self.freeze_encoder:
            W = self.ae.W_enc  # [D, F] columns are features
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            Wn = W / (t.linalg.norm(W, dim=0, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=0, keepdim=True) + 1e-12)
            cos = (Wn * W0n).sum(dim=0)  # [F]
        else:
            W = self.ae.W_dec  # [F, D] rows are features
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            Wn = W / (t.linalg.norm(W, dim=1, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=1, keepdim=True) + 1e-12)
            cos = (Wn * W0n).sum(dim=1)  # [F]
        return cos

    def _project_weights(self):
        # No projection if unconstrained or hard-frozen
        if self.cos_sim_threshold <= 0.0 or getattr(self, "W_init", None) is None:
            self.num_projected_features = 0
            return
        if self.cos_sim_threshold >= 1.0:
            self.num_projected_features = 0
            return

        tau = float(self.cos_sim_threshold)
        with t.no_grad():
            if self.freeze_encoder:
                W = self.ae.W_enc.data  # [D, F]
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                W_norm = t.linalg.norm(W, dim=0, keepdim=True).clamp(min=1e-12)
                W0_norm = t.linalg.norm(W0, dim=0, keepdim=True).clamp(min=1e-12)
                Wn = W / W_norm
                W0n = W0 / W0_norm
                cos = (Wn * W0n).sum(dim=0, keepdim=True)  # [1, F]
                thr_mask = (cos.squeeze(0) < tau)  # [F]
                self.num_projected_features = int(thr_mask.sum().item())
                if thr_mask.any():
                    w_perp = W - (W0n * cos)  # [D, F]
                    u = w_perp / w_perp.norm(dim=0, keepdim=True).clamp(min=1e-8)
                    w_new = tau * W0n + (1.0 - tau * tau) ** 0.5 * u
                    W[:, thr_mask] = w_new[:, thr_mask]
                    self.ae.W_enc.data.copy_(W)
            else:
                W = self.ae.W_dec.data  # [F, D]
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                W_norm = t.linalg.norm(W, dim=1, keepdim=True).clamp(min=1e-12)
                W0_norm = t.linalg.norm(W0, dim=1, keepdim=True).clamp(min=1e-12)
                Wn = W / W_norm
                W0n = W0 / W0_norm
                cos = (Wn * W0n).sum(dim=1, keepdim=True)  # [F, 1]
                thr_mask = (cos.squeeze(1) < tau)  # [F]
                self.num_projected_features = int(thr_mask.sum().item())
                if thr_mask.any():
                    w_perp = W - (cos * W0n)  # [F, D]
                    u = w_perp / w_perp.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    w_new = tau * W0n + (1.0 - tau * tau) ** 0.5 * u
                    W[thr_mask, :] = w_new[thr_mask, :]
                    self.ae.W_dec.data.copy_(W)

    def _apply_unit_norm(self):
        # Decide which matrix to normalize
        if self.cos_sim_threshold == 0.0:
            # Standard behavior: unit norm on decoder rows
            self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
                self.ae.W_dec.T, self.ae.activation_dim, self.ae.dict_size
            ).T
        elif self.freeze_encoder:
            # Unit-normalize encoder columns
            with t.no_grad():
                norms = t.linalg.norm(self.ae.W_enc, dim=0, keepdim=True).clamp(min=1e-12)
                self.ae.W_enc.data = self.ae.W_enc / norms
        else:
            # Unit-normalize decoder rows
            self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
                self.ae.W_dec.T, self.ae.activation_dim, self.ae.dict_size
            ).T

    def loss(self, x: t.Tensor, step: int, logging: bool = False, **_):
        # Use the same loss as base JumpReluTrainer
        sparsity_scale = self.sparsity_warmup_fn(step)
        x = x.to(self.ae.W_enc.dtype)
        pre_jump = x @ self.ae.W_enc + self.ae.b_enc
        f = JumpReLUFunction.apply(pre_jump, self.ae.threshold, self.bandwidth)

        active_indices = f.sum(0) > 0
        did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
        did_fire[active_indices] = True
        self.num_tokens_since_fired += x.size(0)
        self.num_tokens_since_fired[active_indices] = 0
        self.dead_features = (self.num_tokens_since_fired > self.dead_feature_threshold).sum().item()

        recon = self.ae.decode(f)
        recon_loss = (x - recon).pow(2).sum(dim=-1).mean()
        l0 = StepFunction.apply(f, self.ae.threshold, self.bandwidth).sum(dim=-1).mean()
        sparsity_loss = self.sparsity_coefficient * ((l0 / self.target_l0) - 1).pow(2) * sparsity_scale
        loss = recon_loss + sparsity_loss

        # Cosine stats for logging
        cos = self._cosine_stats()
        if cos.numel() > 0:
            self.cos_sim_mean = float(cos.mean().detach().cpu())
            q = t.quantile(cos.detach().cpu(), t.tensor([0.05, 0.25]))
            self.cos_sim_q5 = float(q[0])
            self.cos_sim_q25 = float(q[1])
        else:
            self.cos_sim_mean = -1.0
            self.cos_sim_q5 = -1.0
            self.cos_sim_q25 = -1.0

        if not logging:
            return loss
        return namedtuple("LossLog", ["x", "recon", "f", "losses"])(
            x,
            recon,
            f,
            {
                "l2_loss": recon_loss.item(),
                "loss": loss.item(),
            },
        )

    def update(self, step, x):
        # Initialize decoder bias to median at first step if not provided via init_stats
        if step == 0:
            with t.no_grad():
                median = t.median(x, dim=0).values.to(self.ae.b_dec.dtype)
                self.ae.b_dec.data = median

        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        # Remove gradient component parallel to decoder directions only if trainable/available
        if self.ae.W_dec.requires_grad and self.ae.W_dec.grad is not None:
            self.ae.W_dec.grad = remove_gradient_parallel_to_decoder_directions(
                self.ae.W_dec.T, self.ae.W_dec.grad.T, self.ae.activation_dim, self.ae.dict_size
            ).T

        torch.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        # Projection and unit-norm enforcement
        self._project_weights()
        self._apply_unit_norm()

        return loss.item()

    @property
    def config(self):
        base = super().config
        base.update(
            {
                "trainer_class": "JumpReluTrainerUnified",
                "dict_class": "JumpReluAutoEncoderUnified",
                "freeze_encoder": self.freeze_encoder,
                "cos_sim_threshold": self.cos_sim_threshold,
                "init_method": self.init_method,
            }
        )
        return base


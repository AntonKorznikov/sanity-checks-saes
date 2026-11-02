import os
import math
import torch as t
import torch.nn as nn
import torch.nn.functional as F
import einops
from collections import namedtuple
from typing import Optional

from ..dictionary import Dictionary
from ..trainers.trainer import (
    SAETrainer,
    get_lr_schedule,
    set_decoder_norm_to_unit_norm,
    remove_gradient_parallel_to_decoder_directions,
)


class BatchTopKSAE(Dictionary, nn.Module):
    def __init__(self, activation_dim: int, dict_size: int, k: int):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size

        assert isinstance(k, int) and k > 0, f"k={k} must be a positive integer"
        self.register_buffer("k", t.tensor(k, dtype=t.int))
        self.register_buffer("threshold", t.tensor(-1.0, dtype=t.float32))

        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        self.decoder.weight.data = set_decoder_norm_to_unit_norm(
            self.decoder.weight, activation_dim, dict_size
        )

        self.encoder = nn.Linear(activation_dim, dict_size)
        self.encoder.weight.data = self.decoder.weight.T.clone()
        self.encoder.bias.data.zero_()
        self.b_dec = nn.Parameter(t.zeros(activation_dim))

    def encode(
        self, x: t.Tensor, return_active: bool = False, use_threshold: bool = True
    ):
        post_relu_feat_acts_BF = nn.functional.relu(self.encoder(x - self.b_dec))

        if use_threshold:
            encoded_acts_BF = post_relu_feat_acts_BF * (
                post_relu_feat_acts_BF > self.threshold
            )
        else:
            # Flatten and perform batch top-k
            flattened_acts = post_relu_feat_acts_BF.flatten()
            post_topk = flattened_acts.topk(self.k * x.size(0), sorted=False, dim=-1)

            encoded_acts_BF = (
                t.zeros_like(post_relu_feat_acts_BF.flatten())
                .scatter_(-1, post_topk.indices, post_topk.values)
                .reshape(post_relu_feat_acts_BF.shape)
            )

        if return_active:
            return encoded_acts_BF, encoded_acts_BF.sum(0) > 0, post_relu_feat_acts_BF
        else:
            return encoded_acts_BF

    def decode(self, x: t.Tensor) -> t.Tensor:
        return self.decoder(x) + self.b_dec

    def forward(self, x: t.Tensor, output_features: bool = False):
        encoded_acts_BF = self.encode(x)
        x_hat_BD = self.decode(encoded_acts_BF)

        if not output_features:
            return x_hat_BD
        else:
            return x_hat_BD, encoded_acts_BF

    def scale_biases(self, scale: float):
        self.encoder.bias.data *= scale
        self.b_dec.data *= scale
        if self.threshold >= 0:
            self.threshold *= scale

    @classmethod
    def from_pretrained(cls, path, k=None, device=None, **kwargs) -> "BatchTopKSAE":
        state_dict = t.load(path)
        dict_size, activation_dim = state_dict["encoder.weight"].shape
        if k is None:
            k = state_dict["k"].item()
        elif "k" in state_dict and k != state_dict["k"].item():
            raise ValueError(f"k={k} != {state_dict['k'].item()}=state_dict['k']")

        autoencoder = cls(activation_dim, dict_size, k)
        autoencoder.load_state_dict(state_dict)
        if device is not None:
            autoencoder.to(device)
        return autoencoder


class BatchTopKTrainer(SAETrainer):
    def __init__(
        self,
        steps: int,  # total number of steps to train for
        activation_dim: int,
        dict_size: int,
        k: int,
        layer: int,
        lm_name: str,
        dict_class: type = BatchTopKSAE,
        lr: Optional[float] = None,
        auxk_alpha: float = 1 / 32,
        warmup_steps: int = 1000,
        decay_start: Optional[int] = None,  # when does the lr decay start
        threshold_beta: float = 0.999,
        threshold_start_step: int = 1000,
        k_anneal_steps: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        wandb_name: str = "BatchTopKSAE",
        submodule_name: Optional[str] = None,
    ):
        super().__init__(seed)
        assert layer is not None and lm_name is not None
        self.layer = layer
        self.lm_name = lm_name
        self.submodule_name = submodule_name
        self.wandb_name = wandb_name
        self.steps = steps
        self.decay_start = decay_start
        self.warmup_steps = warmup_steps
        self.k = k
        self.threshold_beta = threshold_beta
        self.threshold_start_step = threshold_start_step
        self.k_anneal_steps = k_anneal_steps

        if seed is not None:
            t.manual_seed(seed)
            t.cuda.manual_seed_all(seed)

        self.ae = dict_class(activation_dim, dict_size, k)

        if device is None:
            self.device = "cuda" if t.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.ae.to(self.device)

        if lr is not None:
            self.lr = lr
        else:
            # Auto-select LR using 1 / sqrt(d) scaling law from Figure 3 of the paper
            scale = dict_size / (2**14)
            self.lr = 2e-4 / scale**0.5

        self.auxk_alpha = auxk_alpha
        self.dead_feature_threshold = 10_000_000
        self.top_k_aux = activation_dim // 2  # Heuristic from B.1 of the paper
        self.num_tokens_since_fired = t.zeros(dict_size, dtype=t.long, device=device)
        self.logging_parameters = [
            "effective_l0",
            "dead_features",
            "pre_norm_auxk_loss",
        ]
        self.effective_l0 = -1
        self.dead_features = -1
        self.pre_norm_auxk_loss = -1

        self.optimizer = t.optim.Adam(
            self.ae.parameters(), lr=self.lr, betas=(0.9, 0.999)
        )

        lr_fn = get_lr_schedule(steps, warmup_steps, decay_start=decay_start)

        self.scheduler = t.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_fn)

    def update_annealed_k(
        self, step: int, activation_dim: int, k_anneal_steps: Optional[int] = None
    ) -> None:
        """Update k buffer in-place with annealed value"""
        if k_anneal_steps is None:
            return

        assert 0 <= k_anneal_steps < self.steps, (
            "k_anneal_steps must be >= 0 and < steps."
        )
        # self.k is the target k set for the trainer, not the dictionary's current k
        assert activation_dim > self.k, "activation_dim must be greater than k"

        step = min(step, k_anneal_steps)
        ratio = step / k_anneal_steps
        annealed_value = activation_dim * (1 - ratio) + self.k * ratio

        # Update in-place
        self.ae.k.fill_(int(annealed_value))

    def get_auxiliary_loss(self, residual_BD: t.Tensor, post_relu_acts_BF: t.Tensor):
        dead_features = self.num_tokens_since_fired >= self.dead_feature_threshold
        self.dead_features = int(dead_features.sum())

        if dead_features.sum() > 0:
            k_aux = min(self.top_k_aux, dead_features.sum())

            auxk_latents = t.where(dead_features[None], post_relu_acts_BF, -t.inf)

            # Top-k dead latents
            auxk_acts, auxk_indices = auxk_latents.topk(k_aux, sorted=False)

            auxk_buffer_BF = t.zeros_like(post_relu_acts_BF)
            auxk_acts_BF = auxk_buffer_BF.scatter_(
                dim=-1, index=auxk_indices, src=auxk_acts
            )

            # Note: decoder(), not decode(), as we don't want to apply the bias
            x_reconstruct_aux = self.ae.decoder(auxk_acts_BF)
            l2_loss_aux = (
                (residual_BD.float() - x_reconstruct_aux.float())
                .pow(2)
                .sum(dim=-1)
                .mean()
            )

            self.pre_norm_auxk_loss = l2_loss_aux

            # normalization from OpenAI implementation: https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/kernels.py#L614
            residual_mu = residual_BD.mean(dim=0)[None, :].broadcast_to(
                residual_BD.shape
            )
            loss_denom = (
                (residual_BD.float() - residual_mu.float()).pow(2).sum(dim=-1).mean()
            )
            normalized_auxk_loss = l2_loss_aux / loss_denom

            return normalized_auxk_loss.nan_to_num(0.0)
        else:
            self.pre_norm_auxk_loss = -1
            return t.tensor(0, dtype=residual_BD.dtype, device=residual_BD.device)

    def update_threshold(self, f: t.Tensor):
        device_type = "cuda" if f.is_cuda else "cpu"
        with t.autocast(device_type=device_type, enabled=False), t.no_grad():
            active = f[f > 0]

            if active.size(0) == 0:
                min_activation = 0.0
            else:
                min_activation = active.min().detach().to(dtype=t.float32)

            if self.ae.threshold < 0:
                self.ae.threshold = min_activation
            else:
                self.ae.threshold = (self.threshold_beta * self.ae.threshold) + (
                    (1 - self.threshold_beta) * min_activation
                )

    def loss(self, x, step=None, logging=False):
        f, active_indices_F, post_relu_acts_BF = self.ae.encode(
            x, return_active=True, use_threshold=False
        )
        # l0 = (f != 0).float().sum(dim=-1).mean().item()

        if step > self.threshold_start_step:
            self.update_threshold(f)

        x_hat = self.ae.decode(f)

        e = x - x_hat

        self.effective_l0 = self.ae.k.item()

        num_tokens_in_step = x.size(0)
        did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
        did_fire[active_indices_F] = True
        self.num_tokens_since_fired += num_tokens_in_step
        self.num_tokens_since_fired[did_fire] = 0

        l2_loss = e.pow(2).sum(dim=-1).mean()
        auxk_loss = self.get_auxiliary_loss(e.detach(), post_relu_acts_BF)
        loss = l2_loss + self.auxk_alpha * auxk_loss

        if not logging:
            return loss
        else:
            return namedtuple("LossLog", ["x", "x_hat", "f", "losses"])(
                x,
                x_hat,
                f,
                {
                    "l2_loss": l2_loss.item(),
                    "auxk_loss": auxk_loss.item(),
                    "loss": loss.item(),
                },
            )

    def update(self, step, x):
        if step == 0:
            median = self.geometric_median(x)
            median = median.to(self.ae.b_dec.dtype)
            self.ae.b_dec.data = median

        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        self.ae.decoder.weight.grad = remove_gradient_parallel_to_decoder_directions(
            self.ae.decoder.weight,
            self.ae.decoder.weight.grad,
            self.ae.activation_dim,
            self.ae.dict_size,
        )
        t.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        self.update_annealed_k(step, self.ae.activation_dim, self.k_anneal_steps)

        # Make sure the decoder is still unit-norm
        self.ae.decoder.weight.data = set_decoder_norm_to_unit_norm(
            self.ae.decoder.weight, self.ae.activation_dim, self.ae.dict_size
        )

        return loss.item()

    @property
    def config(self):
        return {
            "trainer_class": "BatchTopKTrainer",
            "dict_class": "BatchTopKSAE",
            "lr": self.lr,
            "steps": self.steps,
            "auxk_alpha": self.auxk_alpha,
            "warmup_steps": self.warmup_steps,
            "decay_start": self.decay_start,
            "threshold_beta": self.threshold_beta,
            "threshold_start_step": self.threshold_start_step,
            "top_k_aux": self.top_k_aux,
            "seed": self.seed,
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "k": self.ae.k.item(),
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
            "checkpoint_every": getattr(self, "checkpoint_every", None),
        }

    @staticmethod
    def geometric_median(points: t.Tensor, max_iter: int = 100, tol: float = 1e-5):
        guess = points.mean(dim=0)
        prev = t.zeros_like(guess)
        weights = t.ones(len(points), device=points.device)

        for _ in range(max_iter):
            prev = guess
            weights = 1 / t.norm(points - guess, dim=1)
            weights /= weights.sum()
            guess = (weights.unsqueeze(1) * points).sum(dim=0)
            if t.norm(guess - prev) < tol:
                break

        return guess


class BatchTopKSAEUnified(Dictionary, nn.Module):
    """Unified Batch TopK SAE supporting encoder/decoder freezing and cosine constraints.

    Identical to `AutoEncoderTopKUnified` in structure, but uses batch top-k gating
    (global over the flattened batch) when `use_threshold=False`.
    """

    def __init__(
        self,
        activation_dim: int,
        dict_size: int,
        k: int,
        freeze_encoder: bool = True,
        cos_sim_threshold: float = 0.0,
    ):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.freeze_encoder = freeze_encoder

        assert isinstance(k, int) and k > 0, f"k={k} must be a positive integer"
        self.register_buffer("k", t.tensor(k, dtype=t.int))
        self.register_buffer("threshold", t.tensor(-1.0, dtype=t.float32))

        # Decoder without unit norm constraint initially (will be enforced in trainer)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))

        # Encoder initialized as transpose of decoder
        self.encoder = nn.Linear(activation_dim, dict_size)
        self.encoder.weight.data = self.decoder.weight.T.clone()
        self.encoder.bias.data.zero_()

        # Optionally hard-freeze encoder or decoder on initialization
        if cos_sim_threshold >= 1.0:
            if freeze_encoder:
                self.encoder.weight.requires_grad = False
            else:
                self.decoder.weight.requires_grad = False

        self.b_dec = nn.Parameter(t.zeros(activation_dim))

    def encode(
        self,
        x: t.Tensor,
        return_active: bool = False,
        use_threshold: bool = False,
    ):
        post_relu_feat_acts_BF = nn.functional.relu(self.encoder(x - self.b_dec))

        if use_threshold:
            encoded_acts_BF = post_relu_feat_acts_BF * (
                post_relu_feat_acts_BF > self.threshold
            )
            if return_active:
                return encoded_acts_BF, (encoded_acts_BF.sum(0) > 0), post_relu_feat_acts_BF
            return encoded_acts_BF

        # Batch top-k over the entire batch (flattened)
        flattened_acts = post_relu_feat_acts_BF.flatten()
        post_topk = flattened_acts.topk(self.k * x.size(0), sorted=False, dim=-1)
        encoded_acts_BF = (
            t.zeros_like(flattened_acts)
            .scatter_(-1, post_topk.indices, post_topk.values)
            .reshape(post_relu_feat_acts_BF.shape)
        )

        if return_active:
            return encoded_acts_BF, (encoded_acts_BF.sum(0) > 0), post_relu_feat_acts_BF
        else:
            return encoded_acts_BF

    def decode(self, x: t.Tensor) -> t.Tensor:
        return self.decoder(x) + self.b_dec

    def forward(self, x: t.Tensor, output_features: bool = False):
        encoded_acts_BF = self.encode(x)
        x_hat_BD = self.decode(encoded_acts_BF)
        if not output_features:
            return x_hat_BD
        else:
            return x_hat_BD, encoded_acts_BF

    def scale_biases(self, scale: float):
        self.encoder.bias.data *= scale
        self.b_dec.data *= scale
        if self.threshold >= 0:
            self.threshold *= scale

    @classmethod
    def from_pretrained(cls, path, k=None, device=None, **kwargs) -> "BatchTopKSAEUnified":
        state_dict = t.load(path)
        dict_size, activation_dim = state_dict["encoder.weight"].shape
        if k is None:
            k = state_dict["k"].item()
        elif "k" in state_dict and k != state_dict["k"].item():
            raise ValueError(f"k={k} != {state_dict['k'].item()}=state_dict['k']")

        freeze_encoder = state_dict.get("freeze_encoder", True)
        cos_sim_threshold = state_dict.get("cos_sim_threshold", 0.0)
        autoencoder = cls(
            activation_dim,
            dict_size,
            k,
            freeze_encoder=freeze_encoder,
            cos_sim_threshold=cos_sim_threshold,
        )
        autoencoder.load_state_dict(state_dict)
        if device is not None:
            autoencoder.to(device)
        return autoencoder


class BatchTopKTrainerUnified(SAETrainer):
    """
    Unified Batch Top-K SAE training with configurable freezing and initialization.

    Mirrors `TopKTrainerUnified` but uses batch top-k gating via `BatchTopKSAEUnified`.
    """

    def __init__(
        self,
        steps: int,
        activation_dim: int,
        dict_size: int,
        k: int,
        layer: int,
        lm_name: str,
        freeze_encoder: bool = True,
        cos_sim_threshold: float = 0.0,
        init_method: str = "isotropic",
        lr: Optional[float] = None,
        auxk_alpha: float = 1 / 32,
        warmup_steps: int = 1000,
        decay_start: Optional[int] = None,
        threshold_beta: float = 0.999,
        threshold_start_step: int = 1000,
        k_anneal_steps: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        wandb_name: str = "BatchTopKTrainerUnified",
        submodule_name: Optional[str] = None,
        init_stats: Optional[dict] = None,
    ):
        super().__init__(seed)

        assert init_method in ["isotropic", "covariance"], (
            f"init_method must be 'isotropic' or 'covariance', got {init_method}"
        )
        if init_method == "covariance" and init_stats is None:
            raise ValueError("init_stats must be provided when init_method='covariance'")

        assert layer is not None and lm_name is not None
        self.layer = layer
        self.lm_name = lm_name
        self.submodule_name = submodule_name
        self.wandb_name = wandb_name

        self.steps = steps
        self.decay_start = decay_start
        self.warmup_steps = warmup_steps
        self.k = k
        self.threshold_beta = threshold_beta
        self.threshold_start_step = threshold_start_step
        self.k_anneal_steps = k_anneal_steps

        self.freeze_encoder = freeze_encoder
        self.cos_sim_threshold = float(cos_sim_threshold)
        self.init_method = init_method

        if seed is not None:
            t.manual_seed(seed)
            t.cuda.manual_seed_all(seed)

        # Initialize autoencoder with unified batch variant
        self.ae = BatchTopKSAEUnified(
            activation_dim,
            dict_size,
            k,
            freeze_encoder=freeze_encoder,
            cos_sim_threshold=self.cos_sim_threshold,
        )

        if device is None:
            self.device = "cuda" if t.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.ae.to(self.device)

        # LR selection
        if lr is not None:
            self.lr = lr
        else:
            scale = dict_size / (2**14)
            self.lr = 2e-4 / scale**0.5

        self.auxk_alpha = auxk_alpha
        self.dead_feature_threshold = 1_000_000
        self.top_k_aux = activation_dim // 2
        self.num_tokens_since_fired = t.zeros(dict_size, dtype=t.long, device=device)
        self.logging_parameters = [
            "effective_l0",
            "dead_features",
            "pre_norm_auxk_loss",
        ]
        self.effective_l0 = -1
        self.dead_features = -1
        self.pre_norm_auxk_loss = -1

        # Custom initialization for the unified architecture
        self._initialize_unified_architecture(init_stats)

        # Store initial weights for projection and handle soft/hard freezing
        if self.cos_sim_threshold > 0.0:
            with t.no_grad():
                if freeze_encoder:
                    self.W_init = self.ae.encoder.weight.detach().clone()
                    if self.cos_sim_threshold >= 1.0:
                        self.ae.encoder.weight.requires_grad = False
                    else:
                        self.ae.encoder.weight.requires_grad = True
                else:
                    self.W_init = self.ae.decoder.weight.detach().clone()
                    if self.cos_sim_threshold >= 1.0:
                        self.ae.decoder.weight.requires_grad = False
                    else:
                        self.ae.decoder.weight.requires_grad = True
        else:
            self.W_init = None

        # Optimizer and scheduler for trainable params only
        trainable_params = [
            p for _, p in self.ae.named_parameters() if p.requires_grad
        ]
        self.optimizer = t.optim.Adam(trainable_params, lr=self.lr, betas=(0.9, 0.999))
        lr_fn = get_lr_schedule(steps, warmup_steps, decay_start=decay_start)
        self.scheduler = t.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_fn)

        # Extra logging parameters for cosine similarity tracking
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

    def _initialize_unified_architecture(self, init_stats: Optional[dict] = None):
        with t.no_grad():
            if self.init_method == "covariance":
                mean = init_stats.get("mean", None)
                cov = init_stats.get("cov", None)
                assert mean is not None and cov is not None, "init_stats must contain 'mean' and 'cov'"
                mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                cov = cov.to(self.device, dtype=self.ae.b_dec.dtype)

                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)

                jitter = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                L = t.linalg.cholesky(cov + jitter)
                z = t.randn(self.ae.dict_size, cov.shape[0], device=self.device, dtype=cov.dtype)
                samples_FD = (z @ L.T)
                self.ae.decoder.weight.data = samples_FD.T.contiguous()

                self.ae.encoder.weight.data = self.ae.decoder.weight.T.clone()

                if self.freeze_encoder:
                    self.ae.decoder.weight.data *= (2/float(self.ae.dict_size))
                else:
                    self.ae.encoder.weight.data *= (2/float(self.ae.dict_size))

                self.ae.b_dec.data = mean.clone()
            else:
                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)

                std = math.sqrt(2.0 / float(self.ae.dict_size))
                self.ae.decoder.weight.data = (
                    t.randn(
                        self.ae.activation_dim,
                        self.ae.dict_size,
                        device=self.device,
                        dtype=self.ae.decoder.weight.dtype,
                    ) * std
                )
                self.ae.encoder.weight.data = self.ae.decoder.weight.T.clone()
                self.ae.encoder.bias.data.zero_()

                if init_stats is not None:
                    mean = init_stats.get("mean", None)
                    if mean is not None:
                        mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                        self.ae.b_dec.data = mean.clone()

    def _cosine_stats(self) -> t.Tensor:
        if self.W_init is None:
            return t.tensor([1.0], device=self.ae.decoder.weight.device)

        if self.freeze_encoder:
            W = self.ae.encoder.weight
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            Wn = W / (t.linalg.norm(W, dim=1, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=1, keepdim=True) + 1e-12)
            cos = (Wn * W0n).sum(dim=1)
        else:
            W = self.ae.decoder.weight
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            Wn = W / (t.linalg.norm(W, dim=0, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=0, keepdim=True) + 1e-12)
            cos = (Wn * W0n).sum(dim=0)
        return cos

    def _project_weights(self):
        if self.cos_sim_threshold <= 0.0 or self.W_init is None:
            self.num_projected_features = 0
            return
        if self.cos_sim_threshold >= 1.0:
            self.num_projected_features = 0
            return

        with t.no_grad():
            if self.freeze_encoder:
                W = self.ae.encoder.weight.data
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                W_norm = t.linalg.norm(W, dim=1, keepdim=True).clamp(min=1e-12)
                W_normalized = W / W_norm
                W0_norm = t.linalg.norm(W0, dim=1, keepdim=True).clamp(min=1e-12)
                W0_normalized = W0 / W0_norm
                cos = (W_normalized * W0_normalized).sum(dim=1, keepdim=True)
                thr_mask = (cos.squeeze(1) < self.cos_sim_threshold)
                self.num_projected_features = int(thr_mask.sum().item())
                if thr_mask.any():
                    w_perp = W - cos * W0_normalized
                    u = w_perp / w_perp.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    w_new = (
                        self.cos_sim_threshold * W0_normalized
                        + (1 - self.cos_sim_threshold**2) ** 0.5 * u
                    )
                    W[thr_mask] = w_new[thr_mask]
                    self.ae.encoder.weight.data.copy_(W)
            else:
                W = self.ae.decoder.weight.data
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                W_norm = t.linalg.norm(W, dim=0, keepdim=True).clamp(min=1e-12)
                W_normalized = W / W_norm
                W0_norm = t.linalg.norm(W0, dim=0, keepdim=True).clamp(min=1e-12)
                W0_normalized = W0 / W0_norm
                cos = (W_normalized * W0_normalized).sum(dim=0, keepdim=True)
                thr_mask = (cos.squeeze(0) < self.cos_sim_threshold)
                self.num_projected_features = int(thr_mask.sum().item())
                if thr_mask.any():
                    w_perp = W - cos * W0_normalized
                    u = w_perp / w_perp.norm(dim=0, keepdim=True).clamp(min=1e-8)
                    w_new = (
                        self.cos_sim_threshold * W0_normalized
                        + (1 - self.cos_sim_threshold**2) ** 0.5 * u
                    )
                    W[:, thr_mask] = w_new[:, thr_mask]
                    self.ae.decoder.weight.data.copy_(W)

    def _apply_unit_norm(self):
        if self.cos_sim_threshold == 0.0:
            target_matrix = self.ae.decoder.weight
            activation_dim = self.ae.activation_dim
            dict_size = self.ae.dict_size
            target_matrix.data = set_decoder_norm_to_unit_norm(
                target_matrix, activation_dim, dict_size
            )
        elif self.freeze_encoder:
            target_matrix = self.ae.encoder.weight
            with t.no_grad():
                norms = t.linalg.norm(target_matrix, dim=1, keepdim=True)
                norms = t.clamp(norms, min=1e-12)
                target_matrix.data = target_matrix / norms
        else:
            target_matrix = self.ae.decoder.weight
            activation_dim = self.ae.activation_dim
            dict_size = self.ae.dict_size
            target_matrix.data = set_decoder_norm_to_unit_norm(
                target_matrix, activation_dim, dict_size
            )

    def update_threshold(self, f: t.Tensor):
        device_type = "cuda" if f.is_cuda else "cpu"
        with t.autocast(device_type=device_type, enabled=False), t.no_grad():
            active = f[f > 0]
            if active.size(0) == 0:
                min_activation = 0.0
            else:
                min_activation = active.min().detach().to(dtype=t.float32)
            if self.ae.threshold < 0:
                self.ae.threshold = min_activation
            else:
                self.ae.threshold = (self.threshold_beta * self.ae.threshold) + (
                    (1 - self.threshold_beta) * min_activation
                )

    def get_auxiliary_loss(self, residual_BD: t.Tensor, post_relu_acts_BF: t.Tensor):
        dead_features = self.num_tokens_since_fired >= self.dead_feature_threshold
        self.dead_features = int(dead_features.sum())
        if self.dead_features > 0:
            k_aux = min(self.top_k_aux, self.dead_features)
            auxk_latents = t.where(dead_features[None], post_relu_acts_BF, -t.inf)
            auxk_acts, auxk_indices = auxk_latents.topk(k_aux, sorted=False)
            auxk_buffer_BF = t.zeros_like(post_relu_acts_BF)
            auxk_acts_BF = auxk_buffer_BF.scatter_(
                dim=-1, index=auxk_indices, src=auxk_acts
            )
            x_reconstruct_aux = self.ae.decoder(auxk_acts_BF)
            l2_loss_aux = (
                (residual_BD.float() - x_reconstruct_aux.float())
                .pow(2)
                .sum(dim=-1)
                .mean()
            )
            self.pre_norm_auxk_loss = l2_loss_aux
            residual_mu = residual_BD.mean(dim=0)[None, :].broadcast_to(
                residual_BD.shape
            )
            loss_denom = (
                (residual_BD.float() - residual_mu.float()).pow(2).sum(dim=-1).mean()
            )
            normalized_auxk_loss = l2_loss_aux / loss_denom
            return normalized_auxk_loss.nan_to_num(0.0)
        else:
            self.pre_norm_auxk_loss = -1
            return t.tensor(0, dtype=residual_BD.dtype, device=residual_BD.device)

    def loss(self, x, step=None, logging=False):
        f, active_indices_F, post_relu_acts_BF = self.ae.encode(
            x, return_active=True, use_threshold=False
        )
        if step > self.threshold_start_step:
            self.update_threshold(f)
        x_hat = self.ae.decode(f)
        e = x - x_hat
        self.effective_l0 = self.ae.k.item()
        num_tokens_in_step = x.size(0)
        did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
        did_fire[active_indices_F] = True
        self.num_tokens_since_fired += num_tokens_in_step
        self.num_tokens_since_fired[did_fire] = 0
        l2_loss = e.pow(2).sum(dim=-1).mean()
        auxk_loss = (
            self.get_auxiliary_loss(e.detach(), post_relu_acts_BF)
            if self.auxk_alpha > 0
            else t.tensor(0.0, dtype=e.dtype, device=e.device)
        )

        # Cosine stats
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

        loss = l2_loss + self.auxk_alpha * auxk_loss
        if not logging:
            return loss
        else:
            return namedtuple("LossLog", ["x", "x_hat", "f", "losses"])(
                x,
                x_hat,
                f,
                {
                    "l2_loss": l2_loss.item(),
                    "auxk_loss": auxk_loss.item() if isinstance(auxk_loss, t.Tensor) else auxk_loss,
                    "loss": loss.item(),
                },
            )

    def update(self, step, x):
        if step == 0:
            median = BatchTopKTrainer.geometric_median(x)
            median = median.to(self.ae.b_dec.dtype)
            self.ae.b_dec.data = median

        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()
        t.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        self.update_annealed_k(step, self.ae.activation_dim, self.k_anneal_steps)

        self._project_weights()
        self._apply_unit_norm()
        return loss.item()

    def update_annealed_k(
        self, step: int, activation_dim: int, k_anneal_steps: Optional[int] = None
    ) -> None:
        if k_anneal_steps is None:
            return
        assert 0 <= k_anneal_steps < self.steps
        assert activation_dim > self.k, "activation_dim must be greater than k"
        step = min(step, k_anneal_steps)
        ratio = step / k_anneal_steps
        annealed_value = activation_dim * (1 - ratio) + self.k * ratio
        self.ae.k.fill_(int(annealed_value))

    @property
    def config(self):
        return {
            "trainer_class": "BatchTopKTrainerUnified",
            "dict_class": "BatchTopKSAEUnified",
            "lr": self.lr,
            "steps": self.steps,
            "auxk_alpha": self.auxk_alpha,
            "warmup_steps": self.warmup_steps,
            "decay_start": self.decay_start,
            "threshold_beta": self.threshold_beta,
            "threshold_start_step": self.threshold_start_step,
            "seed": self.seed,
            "activation_dim": self.ae.activation_dim,
            "dict_size": self.ae.dict_size,
            "k": self.ae.k.item(),
            "device": self.device,
            "layer": self.layer,
            "lm_name": self.lm_name,
            "wandb_name": self.wandb_name,
            "submodule_name": self.submodule_name,
            "freeze_encoder": self.freeze_encoder,
            "cos_sim_threshold": self.cos_sim_threshold,
            "init_method": self.init_method,
        }


# Backwards-compatible alias with requested naming
BatchAutoEncoderTopKUnified = BatchTopKSAEUnified

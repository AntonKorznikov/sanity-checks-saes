"""
Implements the SAE training scheme from https://arxiv.org/abs/2406.04093.
Significant portions of this code have been copied from https://github.com/EleutherAI/sae/blob/main/sae
"""

import einops
import math
import torch as t
import torch.nn as nn
from collections import namedtuple
from typing import Optional

from ..config import DEBUG
from ..dictionary import Dictionary
from ..trainers.trainer import (
    SAETrainer,
    get_lr_schedule,
    set_decoder_norm_to_unit_norm,
    remove_gradient_parallel_to_decoder_directions,
)


@t.no_grad()
def geometric_median(points: t.Tensor, max_iter: int = 100, tol: float = 1e-5):
    """Compute the geometric median `points`. Used for initializing decoder bias."""
    # Initialize our guess as the mean of the points
    guess = points.mean(dim=0)
    prev = t.zeros_like(guess)

    # Weights for iteratively reweighted least squares
    weights = t.ones(len(points), device=points.device)

    for _ in range(max_iter):
        prev = guess

        # Compute the weights
        weights = 1 / t.norm(points - guess, dim=1)

        # Normalize the weights
        weights /= weights.sum()

        # Compute the new geometric median
        guess = (weights.unsqueeze(1) * points).sum(dim=0)

        # Early stopping condition
        if t.norm(guess - prev) < tol:
            break

    return guess


class AutoEncoderTopK(Dictionary, nn.Module):
    """
    The top-k autoencoder architecture and initialization used in https://arxiv.org/abs/2406.04093
    NOTE: (From Adam Karvonen) There is an unmaintained implementation using Triton kernels in the topk-triton-implementation branch.
    We abandoned it as we didn't notice a significant speedup and it added complications, which are noted
    in the AutoEncoderTopK class docstring in that branch.

    With some additional effort, you can train a Top-K SAE with the Triton kernels and modify the state dict for compatibility with this class.
    Notably, the Triton kernels currently have the decoder to be stored in nn.Parameter, not nn.Linear, and the decoder weights must also
    be stored in the same shape as the encoder.
    """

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
        self, x: t.Tensor, return_topk: bool = False, use_threshold: bool = False
    ):
        post_relu_feat_acts_BF = nn.functional.relu(self.encoder(x - self.b_dec))

        if use_threshold:
            encoded_acts_BF = post_relu_feat_acts_BF * (
                post_relu_feat_acts_BF > self.threshold
            )
            if return_topk:
                post_topk = post_relu_feat_acts_BF.topk(self.k, sorted=False, dim=-1)
                return (
                    encoded_acts_BF,
                    post_topk.values,
                    post_topk.indices,
                    post_relu_feat_acts_BF,
                )
            else:
                return encoded_acts_BF

        post_topk = post_relu_feat_acts_BF.topk(self.k, sorted=False, dim=-1)

        # We can't split immediately due to nnsight
        tops_acts_BK = post_topk.values
        top_indices_BK = post_topk.indices

        buffer_BF = t.zeros_like(post_relu_feat_acts_BF)
        encoded_acts_BF = buffer_BF.scatter_(
            dim=-1, index=top_indices_BK, src=tops_acts_BK
        )

        if return_topk:
            return encoded_acts_BF, tops_acts_BK, top_indices_BK, post_relu_feat_acts_BF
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

    def from_pretrained(path, k: Optional[int] = None, device=None):
        """
        Load a pretrained autoencoder from a file.
        """
        state_dict = t.load(path)
        dict_size, activation_dim = state_dict["encoder.weight"].shape

        if k is None:
            k = state_dict["k"].item()
        elif "k" in state_dict and k != state_dict["k"].item():
            raise ValueError(f"k={k} != {state_dict['k'].item()}=state_dict['k']")

        autoencoder = AutoEncoderTopK(activation_dim, dict_size, k)
        autoencoder.load_state_dict(state_dict)
        if device is not None:
            autoencoder.to(device)
        return autoencoder


class AutoEncoderTopKUnified(Dictionary, nn.Module):
    """Unified TopK SAE supporting encoder/decoder freezing and cosine constraints."""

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

        # Decoder without unit norm constraint initially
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
        return_topk: bool = False,
        use_threshold: bool = False,
    ):
        post_relu_feat_acts_BF = nn.functional.relu(self.encoder(x - self.b_dec))

        if use_threshold:
            encoded_acts_BF = post_relu_feat_acts_BF * (
                post_relu_feat_acts_BF > self.threshold
            )
            if return_topk:
                post_topk = post_relu_feat_acts_BF.topk(self.k, sorted=False, dim=-1)
                return (
                    encoded_acts_BF,
                    post_topk.values,
                    post_topk.indices,
                    post_relu_feat_acts_BF,
                )
            return encoded_acts_BF

        post_topk = post_relu_feat_acts_BF.topk(self.k, sorted=False, dim=-1)
        tops_acts_BK = post_topk.values
        top_indices_BK = post_topk.indices

        buffer_BF = t.zeros_like(post_relu_feat_acts_BF)
        encoded_acts_BF = buffer_BF.scatter_(
            dim=-1, index=top_indices_BK, src=tops_acts_BK
        )

        if return_topk:
            return encoded_acts_BF, tops_acts_BK, top_indices_BK, post_relu_feat_acts_BF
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
    def from_pretrained(cls, path, k=None, device=None, **kwargs) -> "AutoEncoderTopKUnified":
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


class TopKTrainer(SAETrainer):
    """
    Top-K SAE training scheme.
    """

    def __init__(
        self,
        steps: int,  # total number of steps to train for
        activation_dim: int,
        dict_size: int,
        k: int,
        layer: int,
        lm_name: str,
        dict_class: type = AutoEncoderTopK,
        lr: Optional[float] = None,
        auxk_alpha: float = 1 / 32,  # see Appendix A.2
        warmup_steps: int = 1000,
        decay_start: Optional[int] = None,  # when does the lr decay start
        threshold_beta: float = 0.999,
        threshold_start_step: int = 1000,
        k_anneal_steps: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        wandb_name: str = "AutoEncoderTopK",
        submodule_name: Optional[str] = None,
        freeze_decoder: bool = False,
        init_stats: Optional[dict] = None,  # {"mean": Tensor[D], "cov": Tensor[D,D]}
        init_like_frozen: bool = False,
        init_b_enc: Optional[t.Tensor] = None,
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

        # Initialise autoencoder
        self.ae = dict_class(activation_dim, dict_size, k)
        if device is None:
            self.device = "cuda" if t.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.ae.to(self.device)

        # Optional initialization from activation statistics
        # If provided, set decoder columns by sampling from N(0, cov) and set bias to mean
        self._use_init_stats_bias = init_stats is not None
        # self.init_like_frozen = True
        self.init_like_frozen = init_like_frozen
        if init_stats is not None:
            with t.no_grad():
                mean = init_stats.get("mean", None)
                cov = init_stats.get("cov", None)
                assert mean is not None and cov is not None, "init_stats must contain 'mean' and 'cov'"
                mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                cov = cov.to(self.device, dtype=self.ae.b_dec.dtype)
                # Cholesky factorization for sampling; add small jitter for numerical stability
                jitter = 1e-6 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                L = t.linalg.cholesky(cov + jitter)
                z = t.randn(self.ae.dict_size, cov.shape[0], device=self.device, dtype=cov.dtype)
                # Samples shape: [F, D]
                samples_FD = (z @ L.T)  # zero-mean features with covariance 'cov'
                # Assign as decoder weights (expects [D, F]) and unit-normalize columns
                self.ae.decoder.weight.data = samples_FD.T.contiguous()
                self.ae.decoder.weight.data = set_decoder_norm_to_unit_norm(
                    self.ae.decoder.weight, self.ae.activation_dim, self.ae.dict_size
                )
                # Encoder init: if decoder is frozen OR init_like_frozen, use transpose; else, standard Linear init
                if freeze_decoder or self.init_like_frozen:
                    self.ae.encoder.weight.data = 0.05 * self.ae.decoder.weight.T.clone()
                else:
                    nn.init.kaiming_uniform_(self.ae.encoder.weight, a=math.sqrt(5))
                # Initialize encoder bias
                if init_b_enc is not None:
                    self.ae.encoder.bias.data = init_b_enc.to(self.device, dtype=self.ae.encoder.bias.dtype).clone()
                else:
                    self.ae.encoder.bias.data.zero_()
                # Set decoder bias to mean
                self.ae.b_dec.data = mean.clone()

        # Whether to keep decoder fixed during training
        self.freeze_decoder = freeze_decoder
        if self.freeze_decoder:
            # Ensure decoder doesn't receive gradients and isn't optimized
            for p in self.ae.decoder.parameters():
                p.requires_grad = False

        if lr is not None:
            self.lr = lr
        else:
            # Auto-select LR using 1 / sqrt(d) scaling law from Figure 3 of the paper
            scale = dict_size / (2**14)
            self.lr = 2e-4 / scale**0.5

        self.auxk_alpha = auxk_alpha
        self.dead_feature_threshold = 1_000_000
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

        # Optimizer and scheduler
        if self.freeze_decoder:
            # Optimize everything except decoder parameters
            params = [p for n, p in self.ae.named_parameters() if not n.startswith("decoder.")]
        else:
            params = list(self.ae.parameters())
        self.optimizer = t.optim.Adam(
            params, lr=self.lr, betas=(0.9, 0.999)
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

        if self.dead_features > 0:
            k_aux = min(self.top_k_aux, self.dead_features)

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

    def update_threshold(self, top_acts_BK: t.Tensor):
        device_type = "cuda" if top_acts_BK.is_cuda else "cpu"
        with t.autocast(device_type=device_type, enabled=False), t.no_grad():
            active = top_acts_BK.clone().detach()
            active[active <= 0] = float("inf")
            min_activations = active.min(dim=1).values.to(dtype=t.float32)
            min_activation = min_activations.mean()

            B, K = active.shape
            assert len(active.shape) == 2
            assert min_activations.shape == (B,)

            if self.ae.threshold < 0:
                self.ae.threshold = min_activation
            else:
                self.ae.threshold = (self.threshold_beta * self.ae.threshold) + (
                    (1 - self.threshold_beta) * min_activation
                )

    def loss(self, x, step=None, logging=False):
        # Run the SAE
        f, top_acts_BK, top_indices_BK, post_relu_acts_BF = self.ae.encode(
            x, return_topk=True, use_threshold=False
        )

        if step > self.threshold_start_step:
            self.update_threshold(top_acts_BK)

        x_hat = self.ae.decode(f)

        # Measure goodness of reconstruction
        e = x - x_hat

        # Update the effective L0 (again, should just be K)
        self.effective_l0 = top_acts_BK.size(1)

        # Update "number of tokens since fired" for each features
        num_tokens_in_step = x.size(0)
        did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
        did_fire[top_indices_BK.flatten()] = True
        self.num_tokens_since_fired += num_tokens_in_step
        self.num_tokens_since_fired[did_fire] = 0

        l2_loss = e.pow(2).sum(dim=-1).mean()
        # Disable auxiliary loss when decoder is frozen
        if self.freeze_decoder or not (self.auxk_alpha > 0):
            auxk_loss = t.tensor(0.0, dtype=e.dtype, device=e.device)
            self.pre_norm_auxk_loss = -1
        else:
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
        # Initialise the decoder bias (only if not provided via init_stats)
        if step == 0 and not getattr(self, "_use_init_stats_bias", False):
            median = geometric_median(x)
            median = median.to(self.ae.b_dec.dtype)
            self.ae.b_dec.data = median

        # compute the loss
        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        # clip grad norm and remove grads parallel to decoder directions (if decoder is trainable)
        if not self.freeze_decoder and self.ae.decoder.weight.grad is not None:
            self.ae.decoder.weight.grad = remove_gradient_parallel_to_decoder_directions(
                self.ae.decoder.weight,
                self.ae.decoder.weight.grad,
                self.ae.activation_dim,
                self.ae.dict_size,
            )
        t.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        # do a training step
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        self.update_annealed_k(step, self.ae.activation_dim, self.k_anneal_steps)

        # Make sure the decoder is still unit-norm (only when trainable)
        if not self.freeze_decoder:
            self.ae.decoder.weight.data = set_decoder_norm_to_unit_norm(
                self.ae.decoder.weight, self.ae.activation_dim, self.ae.dict_size
            )

        return loss.item()

    @property
    def config(self):
        return {
            "trainer_class": "TopKTrainer",
            "dict_class": "AutoEncoderTopK",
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
            "freeze_decoder": self.freeze_decoder,
            "init_like_frozen": self.init_like_frozen,
        }


class TopKTrainerUnified(TopKTrainer):
    """
    Unified Top-K SAE training with configurable freezing and initialization.
    
    Key features:
    - Freeze either encoder OR decoder (mutually exclusive)
    - No freezing (threshold=0), soft freezing (0<threshold<1), or hard freezing (threshold=1)
    - Two initialization modes: isotropic Gaussian or covariance-based
    - Unit norm constraint applied only to frozen/soft-frozen matrix (or W_dec if nothing frozen)
    - Reproducible initialization with seed control
    """

    def __init__(
        self,
        steps: int,  # total number of steps to train for
        activation_dim: int,
        dict_size: int,
        k: int,
        layer: int,
        lm_name: str,
        freeze_encoder: bool = True,  # If True, freeze W_enc; if False, freeze W_dec
        cos_sim_threshold: float = 0.0,  # 0.0 = no freezing, 0.0-1.0 = soft, 1.0 = hard
        init_method: str = "isotropic",  # "isotropic" or "covariance"
        lr: Optional[float] = None,
        auxk_alpha: float = 1 / 32,  # see Appendix A.2
        warmup_steps: int = 1000,
        decay_start: Optional[int] = None,  # when does the lr decay start
        threshold_beta: float = 0.999,
        threshold_start_step: int = 1000,
        k_anneal_steps: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        wandb_name: str = "TopKTrainerUnified",
        submodule_name: Optional[str] = None,
        init_stats: Optional[dict] = None,  # {"mean": Tensor[D], "cov": Tensor[D,D]}
    ):
        # Validate parameters
        assert init_method in ["isotropic", "covariance"], f"init_method must be 'isotropic' or 'covariance', got {init_method}"
        if init_method == "covariance" and init_stats is None:
            raise ValueError("init_stats must be provided when init_method='covariance'")
        
        self.freeze_encoder = freeze_encoder
        self.cos_sim_threshold = float(cos_sim_threshold)
        self.init_method = init_method
        
        # Set seed for reproducibility before creating autoencoder
        if seed is not None:
            t.manual_seed(seed)
            t.cuda.manual_seed_all(seed)
        
        # Initialize with unified autoencoder class
        # Don't pass init_stats to parent if we're doing isotropic initialization,
        # so parent doesn't do covariance initialization that we'll just overwrite
        parent_init_stats = init_stats if self.init_method == "covariance" else None
        super().__init__(
            steps=steps,
            activation_dim=activation_dim,
            dict_size=dict_size,
            k=k,
            layer=layer,
            lm_name=lm_name,
            dict_class=lambda *args, **kwargs: AutoEncoderTopKUnified(
                *args, 
                freeze_encoder=freeze_encoder, 
                cos_sim_threshold=self.cos_sim_threshold,
                **kwargs
            ),
            lr=lr,
            auxk_alpha=auxk_alpha,
            warmup_steps=warmup_steps,
            decay_start=decay_start,
            threshold_beta=threshold_beta,
            threshold_start_step=threshold_start_step,
            k_anneal_steps=k_anneal_steps,
            seed=seed,
            device=device,
            wandb_name=wandb_name,
            submodule_name=submodule_name,
            freeze_decoder=False,  # We handle freezing manually
            init_stats=parent_init_stats,
            init_like_frozen=False,
        )

        # Set _use_init_stats_bias flag correctly (needed for update method)
        # Even if we didn't pass init_stats to parent, we might use it for bias initialization
        self._use_init_stats_bias = init_stats is not None
        
        # Custom initialization for the unified architecture
        self._initialize_unified_architecture(init_stats)

        # Store initial weights for projection and handle soft/hard freezing
        if self.cos_sim_threshold > 0.0:
            with t.no_grad():
                if freeze_encoder:
                    self.W_init = self.ae.encoder.weight.detach().clone()
                    # For hard freezing (threshold >= 1.0), ensure encoder is frozen
                    if self.cos_sim_threshold >= 1.0:
                        self.ae.encoder.weight.requires_grad = False
                    # For soft freezing, unfreeze the encoder to allow training with projection
                    elif self.cos_sim_threshold < 1.0:
                        self.ae.encoder.weight.requires_grad = True
                else:
                    self.W_init = self.ae.decoder.weight.detach().clone()
                    # For hard freezing (threshold >= 1.0), ensure decoder is frozen
                    if self.cos_sim_threshold >= 1.0:
                        self.ae.decoder.weight.requires_grad = False
                    # For soft freezing, unfreeze the decoder to allow training with projection
                    elif self.cos_sim_threshold < 1.0:
                        self.ae.decoder.weight.requires_grad = True
        else:
            self.W_init = None

        # Determine which parameters to train based on freezing and soft constraints
        trainable_params = []
        for name, param in self.ae.named_parameters():
            if param.requires_grad:  # Only include parameters that are trainable
                trainable_params.append(param)
        
        self.optimizer = t.optim.Adam(
            trainable_params, lr=self.lr, betas=(0.9, 0.999)
        )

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
        """Initialize the unified architecture components with seed control."""
        with t.no_grad():
            if self.init_method == "covariance":
                # Use provided statistics for initialization
                mean = init_stats.get("mean", None)
                cov = init_stats.get("cov", None)
                assert mean is not None and cov is not None, "init_stats must contain 'mean' and 'cov'"
                mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                cov = cov.to(self.device, dtype=self.ae.b_dec.dtype)
                
                # Set seed for reproducible sampling
                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)
                
                # Initialize decoder weights from covariance matrix
                # Add more regularization to ensure positive-definite matrix
                jitter = 1e-4 * t.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                L = t.linalg.cholesky(cov + jitter)
                z = t.randn(self.ae.dict_size, cov.shape[0], device=self.device, dtype=cov.dtype)
                samples_FD = (z @ L.T)  # zero-mean features with covariance 'cov'
                self.ae.decoder.weight.data = samples_FD.T.contiguous()
                
                # Re-initialize encoder weights as transpose of decoder weights
                self.ae.encoder.weight.data = self.ae.decoder.weight.T.clone()
                
                # Scale non-constrained parameters by 1/500
                if self.freeze_encoder:
                    # Encoder is frozen, scale decoder (non-constrained)
                    self.ae.decoder.weight.data *= (2/float(self.ae.dict_size))
                else:
                    # Decoder is frozen, scale encoder (non-constrained)
                    self.ae.encoder.weight.data *= (2/float(self.ae.dict_size))
                
                # Initialize decoder bias to mean
                self.ae.b_dec.data = mean.clone()
                
            else:  # init_method == "isotropic"
                # Set seed for reproducible initialization
                # IMPORTANT: Reset seed here to ensure deterministic initialization after parent class may have consumed RNG state
                if self.seed is not None:
                    t.manual_seed(self.seed)
                    t.cuda.manual_seed_all(self.seed)
                
                # Re-initialize decoder weights with scaled isotropic normal (parent class may have overwritten with covariance)
                # Gaussian matching Kaiming (fan_in=dict_size): Var = 2 / dict_size
                std = math.sqrt(2.0 / float(self.ae.dict_size))
                # Use randn explicitly to ensure we use the reset seed
                # Create new tensor with randn to avoid any in-place operation issues
                self.ae.decoder.weight.data = (
                    t.randn(
                        self.ae.activation_dim, 
                        self.ae.dict_size, 
                        device=self.device, 
                        dtype=self.ae.decoder.weight.dtype
                    ) * std
                )
                
                # Re-initialize encoder weights as transpose of decoder
                self.ae.encoder.weight.data = self.ae.decoder.weight.T.clone()
                
                # Initialize encoder bias to zero
                self.ae.encoder.bias.data.zero_()
                
                # For bias: use mean if init_stats provided (for consistency), otherwise leave for median init in update
                if init_stats is not None:
                    mean = init_stats.get("mean", None)
                    if mean is not None:
                        mean = mean.to(self.device, dtype=self.ae.b_dec.dtype)
                        self.ae.b_dec.data = mean.clone()
                # Otherwise, b_dec will be initialized to median in the first update step

    def _cosine_stats(self) -> t.Tensor:
        """Return per-feature cosine similarities between current and initial weights."""
        if self.W_init is None:
            return t.tensor([1.0], device=self.ae.decoder.weight.device)
        
        if self.freeze_encoder:
            W = self.ae.encoder.weight  # [dict_size, activation_dim]
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            # Normalize each row (feature) along dim=1
            Wn = W / (t.linalg.norm(W, dim=1, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=1, keepdim=True) + 1e-12)
            # Cosine similarity via dot product (for unit vectors)
            cos = (Wn * W0n).sum(dim=1)
        else:
            W = self.ae.decoder.weight  # [activation_dim, dict_size]
            W0 = self.W_init.to(device=W.device, dtype=W.dtype)
            # Normalize each column (feature) along dim=0
            Wn = W / (t.linalg.norm(W, dim=0, keepdim=True) + 1e-12)
            W0n = W0 / (t.linalg.norm(W0, dim=0, keepdim=True) + 1e-12)
            # Cosine similarity via dot product (for unit vectors)
            cos = (Wn * W0n).sum(dim=0)
        return cos

    def _project_weights(self):
        """Project weights to enforce cosine similarity threshold."""
        # Skip projection if threshold is 0.0 (no constraint) or W_init not stored
        if self.cos_sim_threshold <= 0.0 or self.W_init is None:
            self.num_projected_features = 0
            return
        
        # If threshold is 1.0, matrix is already hard-frozen via requires_grad=False
        if self.cos_sim_threshold >= 1.0:
            self.num_projected_features = 0
            return
        
        with t.no_grad():
            if self.freeze_encoder:
                W = self.ae.encoder.weight.data  # [dict_size, activation_dim]
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                
                # Normalize each row (feature) along dim=1 for cosine computation
                W_norm = t.linalg.norm(W, dim=1, keepdim=True).clamp(min=1e-12)
                W_normalized = W / W_norm
                W0_norm = t.linalg.norm(W0, dim=1, keepdim=True).clamp(min=1e-12)
                W0_normalized = W0 / W0_norm
                
                # Compute cosine similarity for each feature (dot product of normalized rows)
                cos = (W_normalized * W0_normalized).sum(dim=1, keepdim=True)  # [dict_size, 1]
                
                # Identify features that need projection
                thr_mask = (cos.squeeze(1) < self.cos_sim_threshold)  # [dict_size]
                self.num_projected_features = int(thr_mask.sum().item())
                
                if thr_mask.any():
                    # For features that need projection, compute the projection
                    # Component perpendicular to w0
                    w_perp = W - cos * W0_normalized  # [dict_size, activation_dim]
                    
                    # Unit vector in perpendicular direction
                    u = w_perp / w_perp.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    
                    # Construct projected vector with desired cosine similarity
                    # w_new = threshold * w0_normalized + sqrt(1 - threshold^2) * u
                    w_new = (
                        self.cos_sim_threshold * W0_normalized
                        + (1 - self.cos_sim_threshold**2) ** 0.5 * u
                    )
                    
                    # Apply projection only to features that exceeded threshold
                    W[thr_mask] = w_new[thr_mask]
                    
                    # Update the weights
                    self.ae.encoder.weight.data.copy_(W)
            else:
                W = self.ae.decoder.weight.data  # [activation_dim, dict_size]
                W0 = self.W_init.to(device=W.device, dtype=W.dtype)
                
                # Normalize each column (feature) along dim=0 for cosine computation
                W_norm = t.linalg.norm(W, dim=0, keepdim=True).clamp(min=1e-12)
                W_normalized = W / W_norm
                W0_norm = t.linalg.norm(W0, dim=0, keepdim=True).clamp(min=1e-12)
                W0_normalized = W0 / W0_norm
                
                # Compute cosine similarity for each feature (dot product of normalized columns)
                cos = (W_normalized * W0_normalized).sum(dim=0, keepdim=True)  # [1, dict_size]
                
                # Identify features that need projection
                thr_mask = (cos.squeeze(0) < self.cos_sim_threshold)  # [dict_size]
                self.num_projected_features = int(thr_mask.sum().item())
                
                if thr_mask.any():
                    # For features that need projection, compute the projection
                    # Component perpendicular to w0
                    w_perp = W - cos * W0_normalized  # [activation_dim, dict_size]
                    
                    # Unit vector in perpendicular direction
                    u = w_perp / w_perp.norm(dim=0, keepdim=True).clamp(min=1e-8)
                    
                    # Construct projected vector with desired cosine similarity
                    # w_new = threshold * w0_normalized + sqrt(1 - threshold^2) * u
                    w_new = (
                        self.cos_sim_threshold * W0_normalized
                        + (1 - self.cos_sim_threshold**2) ** 0.5 * u
                    )
                    
                    # Apply projection only to features that exceeded threshold
                    W[:, thr_mask] = w_new[:, thr_mask]
                    
                    # Update the weights
                    self.ae.decoder.weight.data.copy_(W)

    def _apply_unit_norm(self):
        """Apply unit norm constraint to the appropriate matrix."""
        # Determine which matrix should have unit norm constraint
        if self.cos_sim_threshold == 0.0:
            # No freezing: apply unit norm to W_dec (standard behavior)
            target_matrix = self.ae.decoder.weight
            activation_dim = self.ae.activation_dim
            dict_size = self.ae.dict_size
            # Apply unit norm constraint using standard function
            target_matrix.data = set_decoder_norm_to_unit_norm(
                target_matrix, activation_dim, dict_size
            )
        elif self.freeze_encoder:
            # Encoder frozen/soft-frozen: apply unit norm to W_enc columns
            target_matrix = self.ae.encoder.weight
            # W_enc shape: [dict_size, activation_dim] for nn.Linear
            # Normalize each column (feature vector) to unit norm using dim=1
            with t.no_grad():
                norms = t.linalg.norm(target_matrix, dim=1, keepdim=True)
                norms = t.clamp(norms, min=1e-12)  # Avoid division by zero
                target_matrix.data = target_matrix / norms
        else:
            # Decoder frozen/soft-frozen: apply unit norm to W_dec columns
            target_matrix = self.ae.decoder.weight
            activation_dim = self.ae.activation_dim
            dict_size = self.ae.dict_size
            # Apply unit norm constraint using standard function
            target_matrix.data = set_decoder_norm_to_unit_norm(
                target_matrix, activation_dim, dict_size
            )

    def loss(self, x, step=None, logging=False):
        # Base TopK forward and reconstruction loss
        f, top_acts_BK, top_indices_BK, post_relu_acts_BF = self.ae.encode(
            x, return_topk=True, use_threshold=False
        )

        if step > self.threshold_start_step:
            self.update_threshold(top_acts_BK)

        x_hat = self.ae.decode(f)
        e = x - x_hat

        # Track K and dead feature statistics as in base class
        self.effective_l0 = top_acts_BK.size(1)
        num_tokens_in_step = x.size(0)
        did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
        did_fire[top_indices_BK.flatten()] = True
        self.num_tokens_since_fired += num_tokens_in_step
        self.num_tokens_since_fired[did_fire] = 0

        l2_loss = e.pow(2).sum(dim=-1).mean()
        auxk_loss = (
            self.get_auxiliary_loss(e.detach(), post_relu_acts_BF)
            if self.auxk_alpha > 0
            else t.tensor(0.0, dtype=e.dtype, device=e.device)
        )

        # Compute cosine stats for logging
        cos = self._cosine_stats()  # [dict_size]
        
        # Update logging stats
        if cos.numel() > 0:
            self.cos_sim_mean = float(cos.mean().detach().cpu())
            # quantiles
            q = t.quantile(cos.detach().cpu(), t.tensor([0.05, 0.25]))
            self.cos_sim_q5 = float(q[0])
            self.cos_sim_q25 = float(q[1])
        else:
            self.cos_sim_mean = -1.0
            self.cos_sim_q5 = -1.0
            self.cos_sim_q25 = -1.0

        # No cosine regularization loss - projection handles constraints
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
        # Initialize the decoder bias to median (only if not provided via init_stats)
        if step == 0 and not getattr(self, "_use_init_stats_bias", False):
            median = geometric_median(x)
            median = median.to(self.ae.b_dec.dtype)
            self.ae.b_dec.data = median

        # compute the loss
        x = x.to(self.device)
        loss = self.loss(x, step=step)
        loss.backward()

        # clip grad norm (no need to remove grads parallel to decoder directions since one matrix is frozen)
        t.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        # do a training step
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        self.update_annealed_k(step, self.ae.activation_dim, self.k_anneal_steps)

        # Project weights to enforce cosine similarity threshold
        self._project_weights()

        # Apply unit norm constraint to appropriate matrix
        self._apply_unit_norm()

        # Print every 100th step (starting from 0)
        # if step % 100 == 0:
        #     trainer_name = self.wandb_name
        #     W_dec = self.ae.decoder.weight
        #     first_feature = W_dec[:, 0]  # First feature (first column)
        #     first_5_values = first_feature[:5].cpu().detach().numpy()
        #     print(f"Step {step} - Trainer: {trainer_name} - First 5 values of first feature in W_dec: {first_5_values}")

        #     W_enc = self.ae.encoder.weight
        #     first_feature = W_enc[:, 0]  # First feature (first column)
        #     first_5_values = first_feature[:5].cpu().detach().numpy()
        #     print(f"Step {step} - Trainer: {trainer_name} - First 5 values of first feature in W_enc: {first_5_values}")

        return loss.item()

    @property
    def config(self):
        base = super().config
        base.update({
            "trainer_class": "TopKTrainerUnified",
            "dict_class": "AutoEncoderTopKUnified",
            "freeze_encoder": self.freeze_encoder,
            "cos_sim_threshold": self.cos_sim_threshold,
            "init_method": self.init_method,
        })
        return base

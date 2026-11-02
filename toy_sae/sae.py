"""
Sparse Autoencoder (SAE) architecture implementations.

This module provides various SAE architectures for learning sparse representations:

- BaseAutoencoder: Abstract base class with common functionality
- BatchTopKSAE: Batch-wise top-k activation (selects k features across entire batch)
- TopKSAE: Per-sample top-k activation (selects k features per sample)
- JumpReLUSAE: JumpReLU activation with learnable per-feature thresholds and targeted L0
- ReLUSAE: ReLU activation with learnable thresholds and targeted L0 sparsity
- OrtSAE: TopK with orthogonality penalty to encourage diverse features
- OrtNewSAE: BatchTopK with chunked orthogonality penalty (memory-efficient)

All SAEs follow the standard encoder-decoder architecture:
- Encoder: Linear layer (optionally with bias) + activation function
- Decoder: Linear layer with unit-norm weights
- Loss: Reconstruction loss + sparsity penalty + auxiliary losses

Key Features:
- Dead feature detection and auxiliary loss for revival
- Unit-norm decoder weights (enforced during training)
- Optional input normalization
- Flexible sparsity control mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from dataclasses import dataclass


class BaseAutoencoder(nn.Module):
    """
    Base class for all SAE models.
    
    Provides common functionality:
    - Weight initialization (Kaiming uniform)
    - Dead feature tracking
    - Input preprocessing (optional normalization)
    - Unit-norm decoder weight enforcement
    """

    def __init__(self, cfg):
        super().__init__()

        self.config = cfg
        torch.manual_seed(self.config["seed"])

        self.b_dec = nn.Parameter(torch.zeros(self.config["act_size"]))
        self.b_enc = nn.Parameter(torch.zeros(self.config["dict_size"]))
        self.W_enc = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.config["act_size"], self.config["dict_size"])
            )
        )
        self.W_dec = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.config["dict_size"], self.config["act_size"])
            )
        )
        self.W_dec.data[:] = self.W_enc.t().data
        self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
        self.num_batches_not_active = torch.zeros((self.config["dict_size"],)).to(
            cfg["device"]
        )

        self.to(cfg["dtype"]).to(cfg["device"])
        self.device = cfg['device']

    def preprocess_input(self, x):
        if self.config["input_unit_norm"]:
            x_mean = x.mean(dim=-1, keepdim=True)
            x = x - x_mean
            x_std = x.std(dim=-1, keepdim=True)
            x = x / (x_std + 1e-5)
            return x, x_mean, x_std
        return x, None, None

    def postprocess_output(self, x_reconstruct, x_mean, x_std):
        if self.config["input_unit_norm"]:
            x_reconstruct = x_reconstruct * x_std + x_mean
        return x_reconstruct

    @torch.no_grad()
    def make_decoder_weights_and_grad_unit_norm(self):
        W_dec_normed = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
        W_dec_grad_proj = (self.W_dec.grad * W_dec_normed).sum(
            -1, keepdim=True
        ) * W_dec_normed
        self.W_dec.grad -= W_dec_grad_proj
        self.W_dec.data = W_dec_normed

    @torch.no_grad()
    def update_inactive_features(self, acts):
        self.num_batches_not_active += (acts.sum(0) == 0).float()
        self.num_batches_not_active[acts.sum(0) > 0] = 0

    def encode(self, x):
        raise NotImplementedError("Encode method must be implemented by subclasses")



class BatchTopKSAE(BaseAutoencoder):
    """
    Batch-wise top-k SAE.
    
    Activation mechanism: Selects the top-k features across the entire batch,
    allowing different samples to activate different numbers of features.
    This encourages efficient feature usage across the batch.
    
    At inference time, uses a learned threshold for top-k selection.
    """
    
    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer('threshold', torch.tensor(0.0))
        
    def compute_activations(self, x):
        x_cent = x - self.b_dec
        pre_acts = x_cent @ self.W_enc
        acts = F.relu(pre_acts)
        
        if self.training:
            acts_topk = torch.topk(
                acts.flatten(), 
                self.config["top_k"] * x.shape[0], 
                dim=-1
            )
            acts_topk = (
                torch.zeros_like(acts.flatten())
                .scatter(-1, acts_topk.indices, acts_topk.values)
                .reshape(acts.shape)
            )
        else:
            acts_topk = torch.where(acts > self.threshold, acts, torch.zeros_like(acts))
        
        return acts, acts_topk

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        acts, acts_topk = self.compute_activations(x)
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec
        self.update_threshold(acts_topk)
        self.update_inactive_features(acts_topk)
        output = self.get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        acts, acts_topk = self.compute_activations(x)
        return acts_topk
    
    def decode(self, acts_topk):
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec
        return self.postprocess_output(x_reconstruct, self.x_mean, self.x_std)

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(-1).mean()
        l1_loss = self.config["l1_coeff"] * l1_norm
        l0_norm = (acts_topk > 0).float().sum(-1).mean()
        aux_loss = self.get_auxiliary_loss(x, x_reconstruct, acts)
        loss = l2_loss + l1_loss + aux_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()
        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
            "threshold": self.threshold,
        }
        return output

    def get_auxiliary_loss(self, x, x_reconstruct, acts):
        dead_features = self.num_batches_not_active >= self.config["n_batches_to_dead"]
        if dead_features.sum() > 0:
            residual = x.float() - x_reconstruct.float()
            acts_topk_aux = torch.topk(
                acts[:, dead_features],
                min(self.config["top_k_aux"], dead_features.sum()),
                dim=-1,
            )
            acts_aux = torch.zeros_like(acts[:, dead_features]).scatter(
                -1, acts_topk_aux.indices, acts_topk_aux.values
            )
            x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]
            l2_loss_aux = (
                self.config["aux_penalty"]
                * (x_reconstruct_aux.float() - residual.float()).pow(2).mean()
            )
            return l2_loss_aux
        return torch.tensor(0, dtype=x.dtype, device=x.device)
        
    @torch.no_grad()
    def update_threshold(self, acts_topk, lr=0.01):
        positive_mask = acts_topk > 0
        if positive_mask.any():
            min_positive = acts_topk[positive_mask].min()
            self.threshold = (1 - lr) * self.threshold + lr * min_positive


class TopKSAE(BaseAutoencoder):
    """
    Per-sample top-k SAE.
    
    Activation mechanism: Selects exactly k features per sample.
    This ensures consistent sparsity across all samples but may be less flexible
    than batch-wise top-k.
    """
    
    def __init__(self, cfg):
        super().__init__(cfg)

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)

        x_cent = x - self.b_dec
        acts = F.relu(x_cent @ self.W_enc)
        acts_topk = torch.topk(acts, self.config["top_k"], dim=-1)
        acts_topk = torch.zeros_like(acts).scatter(
            -1, acts_topk.indices, acts_topk.values
        )
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec

        self.update_inactive_features(acts_topk)
        output = self.get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        x_cent = x - self.b_dec
        acts = F.relu(x_cent @ self.W_enc)
        acts_topk = torch.topk(acts, self.config["top_k"], dim=-1)
        acts_topk = torch.zeros_like(acts).scatter(
            -1, acts_topk.indices, acts_topk.values
        )
        return acts_topk

    def decode(self, acts):
        out = acts @ self.W_dec + self.b_dec
        return self.postprocess_output(out, self.x_mean, self.x_std)

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(-1).mean()
        l1_loss = self.config["l1_coeff"] * l1_norm
        l0_norm = (acts_topk > 0).float().sum(-1).mean()
        aux_loss = self.get_auxiliary_loss(x, x_reconstruct, acts)
        loss = l2_loss + l1_loss + aux_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()
        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
        }
        return output

    def get_auxiliary_loss(self, x, x_reconstruct, acts):
        dead_features = self.num_batches_not_active >= self.config["n_batches_to_dead"]
        if dead_features.sum() > 0:
            residual = x.float() - x_reconstruct.float()
            acts_topk_aux = torch.topk(
                acts[:, dead_features],
                min(self.config["top_k_aux"], dead_features.sum()),
                dim=-1,
            )
            acts_aux = torch.zeros_like(acts[:, dead_features]).scatter(
                -1, acts_topk_aux.indices, acts_topk_aux.values
            )
            x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]
            l2_loss_aux = (
                self.config["aux_penalty"]
                * (x_reconstruct_aux.float() - residual.float()).pow(2).mean()
            )
            return l2_loss_aux
        return torch.tensor(0, dtype=x.dtype, device=x.device)
        

class RectangleFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return ((x > -0.5) & (x < 0.5)).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[(x <= -0.5) | (x >= 0.5)] = 0
        return grad_input


class JumpReLUFunction(autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float
    ) -> torch.Tensor:
        bandwidth_tensor = torch.tensor(bandwidth, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, threshold, bandwidth_tensor)
        return x * (x > threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold, bandwidth_tensor = ctx.saved_tensors
        bandwidth = float(bandwidth_tensor.item())
        x_grad = (x > threshold).float() * grad_output
        threshold_grad = (
            -(threshold / bandwidth)
            * RectangleFunction.apply((x - threshold) / bandwidth)
            * grad_output
        )
        return x_grad, threshold_grad, None


class StepFunction(autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float
    ) -> torch.Tensor:
        bandwidth_tensor = torch.tensor(bandwidth, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, threshold, bandwidth_tensor)
        return (x > threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold, bandwidth_tensor = ctx.saved_tensors
        bandwidth = float(bandwidth_tensor.item())
        x_grad = torch.zeros_like(x)
        threshold_grad = (
            -(1.0 / bandwidth)
            * RectangleFunction.apply((x - threshold) / bandwidth)
            * grad_output
        )
        return x_grad, threshold_grad, None


class JumpReLUSAE(BaseAutoencoder):
    """
    JumpReLU SAE with targeted L0 sparsity.
    
    Activation mechanism: Uses a differentiable approximation to a step function
    (JumpReLU) with learnable per-feature thresholds. The loss includes a penalty
    that drives L0 toward a target value rather than using a fixed sparsity penalty.
    
    This mirrors the dictionary_learning library's JumpReLU implementation.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        # Per-feature learnable threshold
        self.threshold = nn.Parameter(
            torch.ones(self.config["dict_size"], device=self.device)
            * float(self.config.get("init_threshold", 1e-3))
        )

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)

        pre_jump = x @ self.W_enc + self.b_enc
        acts = JumpReLUFunction.apply(
            pre_jump, self.threshold, float(self.config["bandwidth"])
        )
        x_reconstruct = acts @ self.W_dec + self.b_dec

        self.update_inactive_features(acts)
        output = self.get_loss_dict(x, x_reconstruct, acts, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        pre_jump = x @ self.W_enc + self.b_enc
        acts = JumpReLUFunction.apply(
            pre_jump, self.threshold, float(self.config["bandwidth"])
        )
        return acts

    def decode(self, acts):
        out = acts @ self.W_dec + self.b_dec
        return self.postprocess_output(out, self.x_mean, self.x_std)

    def get_loss_dict(self, x, x_reconstruct, acts, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()

        # Targeted L0 sparsity as in JumpReLUTrainer
        l0 = StepFunction.apply(
            acts, self.threshold, float(self.config["bandwidth"])
        ).sum(dim=-1).mean()
        target_l0 = float(self.config["target_l0"])
        l0_loss = self.config["l1_coeff"] * ((l0 / target_l0) - 1.0).pow(2)

        loss = l2_loss + l0_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()

        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l0_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0,
            "l1_norm": l0,
        }
        return output


class ReLUSAE(BaseAutoencoder):
    """
    ReLU SAE with targeted L0 sparsity.
    
    Activation mechanism: Standard ReLU with learnable per-feature thresholds.
    Features fire when pre-activation exceeds the threshold. Similar to JumpReLU
    but uses ReLU(x - threshold) instead of the jump function.
    
    Loss includes a penalty that drives L0 toward a target value.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        # Per-feature learnable threshold
        self.threshold = nn.Parameter(
            torch.ones(self.config["dict_size"], device=self.device)
            * float(self.config.get("init_threshold", 1e-3))
        )

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)

        pre = x @ self.W_enc + self.b_enc
        # Shifted ReLU: features fire when pre > threshold
        acts = F.relu(pre - self.threshold)
        x_reconstruct = acts @ self.W_dec + self.b_dec

        self.update_inactive_features(acts)
        output = self.get_loss_dict(x, x_reconstruct, acts, pre, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        pre = x @ self.W_enc + self.b_enc
        acts = F.relu(pre - self.threshold)
        return acts

    def decode(self, acts):
        out = acts @ self.W_dec + self.b_dec
        return self.postprocess_output(out, self.x_mean, self.x_std)

    def get_loss_dict(self, x, x_reconstruct, acts, pre, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()

        # Targeted L0 based on pre-activations and thresholds, similar to JumpReLU
        l0 = StepFunction.apply(
            pre, self.threshold, float(self.config["bandwidth"])
        ).sum(dim=-1).mean()
        target_l0 = float(self.config["target_l0"])
        l0_loss = self.config["l1_coeff"] * ((l0 / target_l0) - 1.0).pow(2)

        loss = l2_loss + l0_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()

        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l0_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0,
            "l1_norm": l0,
        }
        return output


class OrtSAE(BaseAutoencoder):
    """
    TopK SAE with orthogonality penalty on decoder weights.
    
    Combines per-sample top-k activation with an orthogonality penalty that
    encourages decoder weights to be orthogonal (cosine similarity close to 0).
    This promotes learning diverse, non-redundant features.
    
    Warning: The orthogonality penalty requires computing the full decoder
    cosine similarity matrix (dict_size x dict_size), which can be memory-intensive.
    For large dictionaries, use OrtNewSAE instead.
    """

    def __init__(self, cfg):
        super().__init__(cfg)

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)

        x_cent = x - self.b_dec
        acts = F.relu(x_cent @ self.W_enc)
        acts_topk = torch.topk(acts, self.config["top_k"], dim=-1)
        acts_topk = torch.zeros_like(acts).scatter(
            -1, acts_topk.indices, acts_topk.values
        )
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec

        self.update_inactive_features(acts_topk)
        output = self.get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        x_cent = x - self.b_dec
        acts = F.relu(x_cent @ self.W_enc)
        acts_topk = torch.topk(acts, self.config["top_k"], dim=-1)
        acts_topk = torch.zeros_like(acts).scatter(
            -1, acts_topk.indices, acts_topk.values
        )
        return acts_topk

    def decode(self, acts):
        out = acts @ self.W_dec + self.b_dec
        return self.postprocess_output(out, self.x_mean, self.x_std)

    def ort_loss(self, A):
        A = A - torch.eye(A.size(0), device=self.device)
        topk_values, _ = torch.topk(A, k=5, dim=1)
        total_loss = torch.mean(topk_values**2)
        return total_loss

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(-1).mean()
        l1_loss = self.config["l1_coeff"] * l1_norm
        l0_norm = (acts_topk > 0).float().sum(-1).mean()
        aux_loss = self.get_auxiliary_loss(x, x_reconstruct, acts)
        cossim = self.W_dec @ self.W_dec.T
        ort_loss = self.config["ort_coeff"] * self.ort_loss(cossim)
        loss = l2_loss + l1_loss + aux_loss + ort_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()
        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
            "ort_loss": ort_loss,
        }
        return output

    def get_auxiliary_loss(self, x, x_reconstruct, acts):
        dead_features = self.num_batches_not_active >= self.config["n_batches_to_dead"]
        if dead_features.sum() > 0:
            residual = x.float() - x_reconstruct.float()
            acts_topk_aux = torch.topk(
                acts[:, dead_features],
                min(self.config["top_k_aux"], dead_features.sum()),
                dim=-1,
            )
            acts_aux = torch.zeros_like(acts[:, dead_features]).scatter(
                -1, acts_topk_aux.indices, acts_topk_aux.values
            )
            x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]
            l2_loss_aux = (
                self.config["aux_penalty"]
                * (x_reconstruct_aux.float() - residual.float()).pow(2).mean()
            )
            return l2_loss_aux
        return torch.tensor(0, dtype=x.dtype, device=x.device)


class OrtNewSAE(BatchTopKSAE):
    """
    BatchTopK SAE with memory-efficient chunked orthogonality penalty.
    
    Combines batch-wise top-k activation with a chunked approximation to the
    orthogonality penalty, avoiding the O(dict_size²) memory cost of computing
    the full cosine similarity matrix.
    
    Chunked orthogonality approximation:
    1. Randomly permute features
    2. Split into ort_n_chunks groups
    3. Compute within-group cosine similarities only
    4. Penalize squared max off-diagonal cosine per row
    
    This provides a stochastic approximation to full orthogonality regularization
    while using only O(dict_size² / ort_n_chunks) memory.
    """

    @torch.no_grad()
    def _choose_group_count(self, desired: int) -> int:
        d = int(self.config["dict_size"])
        desired = int(desired)
        if d <= 1:
            return 1
        desired = max(1, min(desired, d))
        if d % desired == 0:
            return desired
        for g in range(desired, 0, -1):
            if d % g == 0:
                return g
        return 1

    def ort_loss_chunked(self) -> torch.Tensor:
        W = F.normalize(self.W_dec, p=2, dim=-1)  # (D, H)
        d, h = W.shape

        desired_groups = int(self.config.get("ort_n_chunks", 32))
        group_count = self._choose_group_count(desired_groups)
        group_size = d // group_count

        perm = torch.randperm(d, device=W.device)
        grouped = W[perm].view(group_count, group_size, h).contiguous()  # (G, S, H)

        cos_sims = torch.bmm(grouped, grouped.transpose(1, 2))  # (G, S, S)
        eye = torch.eye(group_size, device=cos_sims.device, dtype=torch.bool)
        cos_sims.masked_fill_(eye.unsqueeze(0), 0.0)

        max_values = cos_sims.max(dim=2).values  # (G, S)
        return max_values.pow(2).mean()

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        out = super().get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        ort_coeff = float(self.config.get("ort_coeff", 0.0))
        ort = ort_coeff * self.ort_loss_chunked()
        out["ort_loss"] = ort
        out["loss"] = out["loss"] + ort
        return out


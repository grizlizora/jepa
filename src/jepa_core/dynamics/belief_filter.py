"""POMDP LatentBeliefFilter: Unscented sigma-point prediction + diagonal Joseph Kalman update."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.registry import PREDICTORS


@dataclass(frozen=True)
class BeliefState:
    """Factorized Gaussian latent belief state (mu, log_var) in R^D."""

    mu: torch.Tensor
    log_var: torch.Tensor

    @property
    def var(self) -> torch.Tensor:
        return self.log_var.exp()

    def trace_var(self) -> torch.Tensor:
        """Total diagonal uncertainty tr(P) = sum_i var_i [...]."""
        return self.log_var.exp().sum(dim=-1)


@PREDICTORS.register("latent_belief_filter")
class LatentBeliefFilter(nn.Module):
    """Differentiable POMDP belief filter over arbitrary JEPA transition_fn(z, a) -> z'."""

    def __init__(
        self, latent_dim: int, init_q: float = 0.05, init_r: float = 0.02
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.raw_q = nn.Parameter(torch.full((latent_dim,), math.log(math.expm1(max(init_q, 1e-3)))))  # noqa: E501
        self.raw_r = nn.Parameter(torch.full((latent_dim,), math.log(math.expm1(max(init_r, 1e-3)))))  # noqa: E501

    def process_noise(self) -> torch.Tensor:
        return F.softplus(self.raw_q) + 1e-4

    def obs_noise(self) -> torch.Tensor:
        return F.softplus(self.raw_r) + 1e-4

    def predict(
        self,
        belief: BeliefState,
        action: torch.Tensor,
        transition_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> BeliefState:
        """Propagate (mu, var) via 2D+1 unscented sigma points + strictly positive process noise Q."""
        mu, var = belief.mu, belief.log_var.exp().clamp_min(1e-6)
        b, d = mu.shape
        scale = math.sqrt(float(d) + 1.0)
        std = var.sqrt()
        eye = torch.eye(d, device=mu.device, dtype=mu.dtype).unsqueeze(0)  # [1, D, D]
        offsets = scale * std.unsqueeze(1) * eye  # [B, D, D]
        sigmas = torch.cat([mu.unsqueeze(1), mu.unsqueeze(1) + offsets, mu.unsqueeze(1) - offsets], dim=1)  # noqa: E501
        n_sig = 2 * d + 1
        a_exp = action.unsqueeze(1).expand(b, n_sig, action.size(-1)).reshape(b * n_sig, -1)
        y_sig = transition_fn(sigmas.reshape(b * n_sig, d), a_exp).view(b, n_sig, d)
        w0 = 1.0 / (float(d) + 1.0)
        wi = 0.5 / (float(d) + 1.0)
        weights = torch.full((n_sig,), wi, device=mu.device, dtype=mu.dtype)
        weights[0] = w0
        mu_pred = torch.einsum("n,bnd->bd", weights, y_sig)
        diff = y_sig - mu_pred.unsqueeze(1)
        var_pred = torch.einsum("n,bnd->bd", weights, diff.square()) + self.process_noise()
        return BeliefState(mu=mu_pred, log_var=var_pred.clamp_min(1e-6).log())

    def update(
        self,
        belief: BeliefState,
        z_obs: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
    ) -> BeliefState:
        """Diagonal Kalman gain + Joseph-form variance update (identity where obs_mask == 0)."""
        mu, p_var = belief.mu, belief.log_var.exp().clamp_min(1e-6)
        r_var = self.obs_noise()
        k_gain = p_var / (p_var + r_var)
        if obs_mask is not None:
            m = obs_mask.to(device=mu.device, dtype=mu.dtype)
            while m.ndim < mu.ndim:
                m = m.unsqueeze(-1)
            k_eff = m * k_gain
        else:
            k_eff = k_gain
        mu_new = mu + k_eff * (z_obs - mu)
        p_new = (1.0 - k_eff).square() * p_var + k_eff.square() * r_var
        return BeliefState(mu=mu_new, log_var=p_new.clamp_min(1e-6).log())

"""POMDP LatentBeliefFilter: Unscented prediction + 2x2 (q,p) coupled Joseph Kalman update."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.registry import PREDICTORS

_LV_LO, _LV_HI = -14.0, 14.0


@dataclass(frozen=True)
class BeliefState:
    """Gaussian latent belief state (mu, log_var) with optional 2x2 (q, p) cross-covariance."""

    mu: torch.Tensor
    log_var: torch.Tensor
    cov_qp: torch.Tensor | None = None

    @property
    def var(self) -> torch.Tensor:
        return self.log_var.clamp(_LV_LO, _LV_HI).exp()

    def trace_var(self) -> torch.Tensor:
        """Total diagonal uncertainty tr(P) = sum_i var_i [...]."""
        return self.log_var.clamp(_LV_LO, _LV_HI).exp().sum(dim=-1)


@PREDICTORS.register("latent_belief_filter")
class LatentBeliefFilter(nn.Module):
    """Differentiable POMDP belief filter over arbitrary JEPA transition_fn(z, a) -> z'."""

    def __init__(self, latent_dim: int, init_q: float = 0.05, init_r: float = 0.02) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.raw_q = nn.Parameter(torch.full((latent_dim,), math.log(math.expm1(max(init_q, 1e-3)))))  # noqa: E501
        self.raw_r = nn.Parameter(torch.full((latent_dim,), math.log(math.expm1(max(init_r, 1e-3)))))  # noqa: E501

    def process_noise(self) -> torch.Tensor:
        return F.softplus(self.raw_q) + 1e-4

    def obs_noise(self) -> torch.Tensor:
        return F.softplus(self.raw_r) + 1e-4

    def predict(
        self, belief: BeliefState, action: torch.Tensor,
        transition_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> BeliefState:
        """Propagate (mu, var, cov_qp) via 2D+1 unscented sigma points + process noise Q."""
        mu, var = belief.mu, belief.log_var.clamp(_LV_LO, _LV_HI).exp().clamp_min(1e-6)
        b, d = mu.shape
        scale, std = math.sqrt(float(d) + 1.0), var.sqrt()
        eye = torch.eye(d, device=mu.device, dtype=mu.dtype).unsqueeze(0)
        offsets = scale * std.unsqueeze(1) * eye
        sigmas = torch.cat([mu.unsqueeze(1), mu.unsqueeze(1) + offsets, mu.unsqueeze(1) - offsets], 1)  # noqa: E501
        n_sig = 2 * d + 1
        a_exp = action.unsqueeze(1).expand(b, n_sig, action.size(-1)).reshape(b * n_sig, -1)
        y_sig = transition_fn(sigmas.reshape(b * n_sig, d), a_exp).view(b, n_sig, d)
        weights = torch.full((n_sig,), 0.5 / (float(d) + 1.0), device=mu.device, dtype=mu.dtype)
        weights[0] = 1.0 / (float(d) + 1.0)
        mu_pred = torch.einsum("n,bnd->bd", weights, y_sig)
        diff = y_sig - mu_pred.unsqueeze(1)
        var_pred = torch.einsum("n,bnd->bd", weights, diff.square()) + self.process_noise()
        cov_qp: torch.Tensor | None = None
        if d % 2 == 0:
            qd = d // 2
            c_raw = torch.einsum("n,bnk,bnk->bk", weights, diff[..., :qd], diff[..., qd:])
            c_lim = 0.99 * (var_pred[..., :qd] * var_pred[..., qd:]).clamp_min(1e-12).sqrt()
            cov_qp = c_raw.clamp(-c_lim, c_lim)
        lv = var_pred.clamp_min(1e-6).log().clamp(_LV_LO, _LV_HI)
        return BeliefState(mu=mu_pred, log_var=lv, cov_qp=cov_qp)

    def update(
        self, belief: BeliefState, z_obs: torch.Tensor, obs_mask: torch.Tensor | None = None,
    ) -> BeliefState:
        """2x2 (q,p) coupled Joseph-form Kalman update (identity where obs_mask == 0)."""
        mu, p_var = belief.mu, belief.log_var.clamp(_LV_LO, _LV_HI).exp().clamp_min(1e-6)
        r_var = self.obs_noise().to(device=mu.device, dtype=mu.dtype)
        if obs_mask is None:
            m = torch.ones_like(mu)
        else:
            m = obs_mask.to(device=mu.device, dtype=mu.dtype)
            while m.ndim < mu.ndim:
                m = m.unsqueeze(-1)
            m = m.expand_as(mu)
        d = mu.size(-1)
        if d % 2 == 0 and belief.cov_qp is not None:
            qd = d // 2
            mq, mp = m[..., :qd], m[..., qd:]
            pq, pp, c = p_var[..., :qd], p_var[..., qd:], belief.cov_qp.to(mu.device, mu.dtype)
            rq, rp = r_var[:qd], r_var[qd:]
            # 2x2 block S = H P H^T + R where H = diag(mq, mp)
            s11, s22, s12 = mq * mq * pq + rq, mp * mp * pp + rp, mq * mp * c
            det = (s11 * s22 - s12 * s12).clamp_min(1e-9)
            i11, i22, i12 = s22 / det, s11 / det, -s12 / det
            # K = P H^T S^-1 (2x2 entries per coordinate pair)
            k_qq, k_qp = (pq * mq) * i11 + (c * mp) * i12, (pq * mq) * i12 + (c * mp) * i22
            k_pq, k_pp = (c * mq) * i11 + (pp * mp) * i12, (c * mq) * i12 + (pp * mp) * i22
            dq, dp = mq * (z_obs[..., :qd] - mu[..., :qd]), mp * (z_obs[..., qd:] - mu[..., qd:])
            mu_q = mu[..., :qd] + k_qq * dq + k_qp * dp
            mu_p = mu[..., qd:] + k_pq * dq + k_pp * dp
            # Exact 2x2 Joseph form: P_new = A P A^T + K R K^T, A = I - K H
            a11, a12, a21, a22 = 1.0 - k_qq * mq, -k_qp * mp, -k_pq * mq, 1.0 - k_pp * mp
            pn_q = a11 * a11 * pq + 2.0 * a11 * a12 * c + a12 * a12 * pp + k_qq * k_qq * rq + k_qp * k_qp * rp  # noqa: E501
            pn_p = a21 * a21 * pq + 2.0 * a21 * a22 * c + a22 * a22 * pp + k_pq * k_pq * rq + k_pp * k_pp * rp  # noqa: E501
            cn = a11 * a21 * pq + (a11 * a22 + a12 * a21) * c + a12 * a22 * pp + k_qq * k_pq * rq + k_qp * k_pp * rp  # noqa: E501
            p_new = torch.cat([pn_q, pn_p], dim=-1)
            c_lim = 0.99 * (pn_q * pn_p).clamp_min(1e-12).sqrt()
            lv = p_new.clamp_min(1e-6).log().clamp(_LV_LO, _LV_HI)
            return BeliefState(mu=torch.cat([mu_q, mu_p], -1), log_var=lv, cov_qp=cn.clamp(-c_lim, c_lim))  # noqa: E501
        k_eff = m * (p_var / (p_var + r_var))
        mu_new = mu + k_eff * (z_obs - mu)
        p_new = (1.0 - k_eff).square() * p_var + k_eff.square() * r_var
        return BeliefState(mu=mu_new, log_var=p_new.clamp_min(1e-6).log().clamp(_LV_LO, _LV_HI))

"""Eikonal Viability State-SDF & fail-closed JEPA-Shield."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


class ViabilitySDF(nn.Module):
    """Smooth barrier w(s) = softplus(alpha * r(s)) - softplus(0); unsafe when w > tau_max."""

    def __init__(self, state_dim: int, alpha: float = 4.0, hidden_dim: int = 48) -> None:
        super().__init__()
        self.alpha, self._zero_offset = alpha, math.log(2.0)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )

    def raw_sdf(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.alpha * self.raw_sdf(s)) - self._zero_offset

    @staticmethod
    def is_safe(w: torch.Tensor, tau_max: float = 0.0) -> torch.Tensor:
        """Fail-closed viability check: True only when w <= tau_max."""
        return w <= tau_max


def _subsample_states(s: torch.Tensor, subsample: int) -> torch.Tensor:
    flat = s.reshape(-1, s.size(-1))
    if flat.size(0) > subsample:
        idx = torch.randperm(flat.size(0), device=flat.device)[:subsample]
        flat = flat[idx]
    return flat


def directional_eikonal_loss(
    sdf: ViabilitySDF, s: torch.Tensor, subsample: int = 32, eps: float = 1e-2, num_dirs: int = 4
) -> torch.Tensor:
    """First-order FD Eikonal probe on unbounded raw_sdf logits with unbiased norm target 1.0."""
    flat = _subsample_states(s.detach(), subsample)
    u = torch.randn(flat.size(0), num_dirs, flat.size(1), device=flat.device, dtype=flat.dtype)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    r0 = sdf.raw_sdf(flat).unsqueeze(1)
    r1 = sdf.raw_sdf(flat.unsqueeze(1) + eps * u)
    dir_deriv = (r1 - r0) / eps
    g_norm = (flat.size(-1) * dir_deriv.square().mean(dim=-1)).clamp_min(1e-8).sqrt()
    return (g_norm - 1.0).square().mean()


def eikonal_loss(
    sdf: ViabilitySDF, s: torch.Tensor, mode: str = "directional",
    subsample: int = 32, eps: float = 1e-2,
) -> torch.Tensor:
    """Lazy/Directional or Autograd Eikonal regularization."""
    if mode == "directional":
        return directional_eikonal_loss(sdf, s, subsample=subsample, eps=eps)
    if mode == "autograd":
        flat = _subsample_states(s.detach(), subsample)
        with torch.enable_grad():
            s_req = flat.requires_grad_(True)
            grad = torch.autograd.grad(sdf.raw_sdf(s_req).sum(), s_req, create_graph=True)[0]
        return (grad.norm(dim=-1) - 1.0).square().mean()
    raise ValueError(f"Unsupported Eikonal mode={mode!r}")


def _mad_z(x: torch.Tensor) -> torch.Tensor:
    med = x.median()
    mad = (x - med).abs().median().clamp_min(1e-6)
    return ((x - med) / (1.4826 * mad)).clamp_min(0.0)


@torch.no_grad()
def reversibility_margin(
    step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_prev: torch.Tensor,
    z_cur: torch.Tensor,
    cand_actions: torch.Tensor,
) -> torch.Tensor:
    """Minimum return distance back to z_prev over candidate actions; high = irreversible cliff."""
    lead, d = z_cur.shape[:-1], z_cur.size(-1)
    zp, zc = z_prev.reshape(-1, d), z_cur.reshape(-1, d)
    n, m = zc.size(0), cand_actions.size(0)
    z_back = step_fn(zc.repeat_interleave(m, dim=0), cand_actions.repeat(n, 1)).view(n, m, d)
    return (z_back - zp.unsqueeze(1)).norm(dim=-1).min(dim=1).values.view(lead)


def self_supervised_sdf_loss(
    sdf: ViabilitySDF,
    z_in: torch.Tensor,
    residuals: torch.Tensor,
    sigma: float = 0.6,
    eikonal_mode: str = "directional",
    lambda_eikonal: float = 0.1,
    mad_k: float = 2.0,
    irreversibility: torch.Tensor | None = None,
) -> torch.Tensor:
    """Train ViabilitySDF via MAD residuals + irreversibility score + std-scaled negatives."""
    flat_z = z_in.detach().reshape(-1, z_in.size(-1))
    z_r = _mad_z(residuals.detach().reshape(-1))
    if irreversibility is None:
        pos_lbl = (z_r > mad_k).float()
    else:
        score = 0.30 * torch.tanh(z_r / mad_k) + 0.70 * torch.tanh(
            _mad_z(irreversibility.detach().reshape(-1)) / mad_k
        )
        pos_lbl = (score > 0.5).float()
    scale = flat_z.std(dim=0, unbiased=False).clamp_min(1e-3)
    z_neg = flat_z + sigma * scale * torch.randn_like(flat_z)
    sdf_in = torch.cat([flat_z, z_neg], dim=0)
    bce = F.binary_cross_entropy_with_logits(
        sdf.raw_sdf(sdf_in), torch.cat([pos_lbl, torch.ones_like(z_r)], dim=0)
    )
    return bce + lambda_eikonal * eikonal_loss(sdf, sdf_in, mode=eikonal_mode)


@torch.no_grad()
def calibrate_conformal_tau(
    sdf: ViabilitySDF, z_val: torch.Tensor, alpha: float = 0.05
) -> float:
    """Finite-sample split-conformal viability threshold tau_max on val latents (L4)."""
    w = sdf(z_val.reshape(-1, z_val.size(-1)).float())
    n = w.numel()
    q = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / max(1, n)))
    return float(torch.quantile(w, q).item())

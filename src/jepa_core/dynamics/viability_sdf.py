"""Eikonal Viability State-SDF & fail-closed JEPA-Shield."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics.viability_ops import (
    calibrate_conformal_tau,
    hj_viability_loss,
    reversibility_margin,
    update_conformal_tau,
)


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
    sdf: ViabilitySDF, s: torch.Tensor, subsample: int = 32,
    eps: float | None = None, num_dirs: int = 9,
) -> torch.Tensor:
    """Central-difference 3-split unbiased U-statistic Eikonal loss with scale-covariant eps."""
    flat, k = _subsample_states(s.detach(), subsample), max(1, num_dirs // 3)
    eps_val: float | torch.Tensor = (
        1e-2 * flat.std(dim=0, unbiased=False).square().mean().sqrt().clamp_min(1e-3)
        if eps is None else eps
    )
    u = torch.randn(flat.size(0), 3 * k, flat.size(1), device=flat.device, dtype=flat.dtype)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dir_sq = ((sdf.raw_sdf(flat.unsqueeze(1) + eps_val * u) - sdf.raw_sdf(flat.unsqueeze(1) - eps_val * u)) / (2.0 * eps_val)).square()  # noqa: E501
    d = flat.size(-1)
    x_a, x_b = d * dir_sq[:, :k].mean(dim=-1), d * dir_sq[:, k : 2 * k].mean(dim=-1)
    x_c = d * dir_sq[:, 2 * k :].mean(dim=-1).detach()
    return (((x_a - 1.0) * (x_b - 1.0)) / (1.0 + x_c.clamp_min(0.0).sqrt()).square()).mean()


def eikonal_loss(
    sdf: ViabilitySDF, s: torch.Tensor, mode: str = "directional",
    subsample: int = 32, eps: float | None = None,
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


def self_supervised_sdf_loss(
    sdf: ViabilitySDF,
    z_in: torch.Tensor,
    residuals: torch.Tensor,
    sigma: float | None = None,
    eikonal_mode: str = "directional",
    lambda_eikonal: float = 0.1,
    mad_k: float = 2.0,
    irreversibility: torch.Tensor | None = None,
) -> torch.Tensor:
    """Train ViabilitySDF via SNR-weighted MAD + irreversibility & local k-NN negatives."""
    flat_z = z_in.detach().reshape(-1, z_in.size(-1))
    z_r = _mad_z(residuals.detach().reshape(-1))
    if irreversibility is None:
        pos_lbl = (z_r > mad_k).float()
    else:
        z_ir = _mad_z(irreversibility.detach().reshape(-1))
        snr_r = z_r.std(unbiased=False) / z_r.mean().clamp_min(1e-3)
        snr_i = z_ir.std(unbiased=False) / z_ir.mean().clamp_min(1e-3)
        w_i = (0.55 + 0.30 * (snr_i / (snr_r + snr_i + 1e-6))).clamp(0.55, 0.85)
        score = (1.0 - w_i) * torch.tanh(z_r / mad_k) + w_i * torch.tanh(z_ir / mad_k)
        pos_lbl = (score > 0.5).float()
    if sigma is None and flat_z.size(0) >= 4:
        sub = flat_z[: min(128, flat_z.size(0))].float()
        dm = torch.cdist(sub, sub)
        dm.fill_diagonal_(float("inf"))
        knn_r = dm.topk(min(3, sub.size(0) - 1), dim=-1, largest=False).values.median().clamp_min(1e-3)  # noqa: E501
        z_neg = flat_z + (knn_r / (flat_z.size(-1) ** 0.5)).to(flat_z.dtype) * torch.randn_like(flat_z)  # noqa: E501
    else:
        scale = flat_z.std(dim=0, unbiased=False).clamp_min(1e-3)
        z_neg = flat_z + (0.6 if sigma is None else sigma) * scale * torch.randn_like(flat_z)
    sdf_in = torch.cat([flat_z, z_neg], dim=0)
    bce = F.binary_cross_entropy_with_logits(
        sdf.raw_sdf(sdf_in), torch.cat([pos_lbl, torch.ones_like(z_r)], dim=0)
    )
    return bce + lambda_eikonal * eikonal_loss(sdf, sdf_in, mode=eikonal_mode)


__all__ = [
    "ViabilitySDF", "calibrate_conformal_tau", "directional_eikonal_loss", "eikonal_loss",
    "hj_viability_loss", "reversibility_margin", "self_supervised_sdf_loss",
    "update_conformal_tau",
]

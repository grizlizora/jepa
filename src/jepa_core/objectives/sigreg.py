"""Gauss-Hermite Sketched Isotropic Gaussian Regularization (SIGReg) & Kinetic Whitening."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from jepa_core.contracts import fp32_context
from jepa_core.registry import OBJECTIVES


@OBJECTIVES.register("sigreg")
class SIGReg(nn.Module):
    """Epps-Pulley 1D marginal Gaussianity test via exact Gauss-Hermite quadrature (no 3.0 cut)."""

    def __init__(self, knots: int = 17, num_proj: int = 256) -> None:
        super().__init__()
        self.num_proj = num_proj
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(knots)
        t = torch.tensor(nodes_np * math.sqrt(2.0), dtype=torch.float32)
        w = torch.tensor(weights_np * math.sqrt(2.0), dtype=torch.float32)
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w)
        self.t: torch.Tensor
        self.phi: torch.Tensor
        self.weights: torch.Tensor

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with fp32_context(z.device):
            x = z.reshape(-1, z.size(-1)).float()
            dirs = torch.randn(x.size(-1), self.num_proj, device=x.device, dtype=torch.float32)
            dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
            proj = x @ dirs  # [M, P]
            angles = proj.unsqueeze(-1) * self.t  # [M, P, K]
            ecf_real = angles.cos().mean(dim=0)
            ecf_imag = angles.sin().mean(dim=0)
            err = (ecf_real - self.phi).square() + ecf_imag.square()
            return (err @ self.weights).mean() * x.size(0)


def kinetic_whitened_sigreg(
    sigreg: SIGReg,
    q: torch.Tensor,
    p: torch.Tensor,
    inv_mass_fn: Callable[[torch.Tensor], torch.Tensor],
    gauge_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply SIGReg to Cholesky Gibbs-whitened momentum p_tilde = L^T (p - A(q)) ~ N(0, I)."""
    pi = p - gauge_fn(q) if gauge_fn is not None else p
    m_inv = inv_mass_fn(q)
    if m_inv.ndim == p.ndim + 1:
        eye = torch.eye(p.size(-1), device=q.device, dtype=torch.float32) * 1e-6
        l_mat = torch.linalg.cholesky(m_inv.float() + eye)
        p_tilde = torch.einsum("...ji,...j->...i", l_mat, pi.float()).to(p.dtype)
    else:
        p_tilde = m_inv.clamp_min(1e-8).sqrt() * pi
    return sigreg(p_tilde)

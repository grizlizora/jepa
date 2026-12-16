"""Sketched Isotropic Gaussian Regularization (SIGReg) in FP32."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.contracts import fp32_context
from jepa_core.registry import OBJECTIVES


@OBJECTIVES.register("sigreg")
class SIGReg(nn.Module):
    """Epps-Pulley 1D marginal Gaussianity test along random unit projections."""

    def __init__(self, knots: int = 17, num_proj: int = 256) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / max(knots - 1, 1)
        w = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        w[[0, -1]] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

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

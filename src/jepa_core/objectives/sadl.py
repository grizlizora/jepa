"""Supply And Demand Loss (SADL) preventing hidden backbone H collapse."""

from __future__ import annotations

import math

import torch
from torch import nn

from jepa_core.contracts import fp32_context
from jepa_core.registry import OBJECTIVES


def excitation_capacity(x: torch.Tensor, snr: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """Relative-excitation capacity C_exc(x) in [0, 1]."""
    c = x - x.mean(dim=0, keepdim=True)
    cov = c.T @ c / x.size(0)
    rel = cov / x.square().mean().clamp_min(eps)
    eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    logdet = torch.linalg.slogdet(eye + snr * rel)[1]
    return (logdet / (x.size(1) * math.log1p(snr))).clamp(0.0, 1.0)


def canonical_capacity(
    h: torch.Tensor, z: torch.Tensor, ridge: float = 1e-3, snr: float = 9.0, eps: float = 1e-6
) -> torch.Tensor:
    """Finite-SNR canonical-correlation capacity C_cca(h, z) in [0, 1]."""
    hc, zc = h - h.mean(dim=0, keepdim=True), z - z.mean(dim=0, keepdim=True)
    n = h.size(0)
    cov_h, cov_z, cov_hz = hc.T @ hc / n, zc.T @ zc / n, hc.T @ zc / n
    sh = cov_h.diagonal().mean().clamp_min(eps)
    sz = cov_z.diagonal().mean().clamp_min(eps)
    lh = torch.linalg.cholesky(cov_h + ridge * sh * torch.eye(h.size(1), device=h.device))
    lz = torch.linalg.cholesky(cov_z + ridge * sz * torch.eye(z.size(1), device=z.device))
    left = torch.linalg.solve_triangular(lh, cov_hz, upper=False)
    canon = torch.linalg.solve_triangular(lz, left.T, upper=False).T
    gram = canon @ canon.T if canon.size(0) <= canon.size(1) else canon.T @ canon
    eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    return (torch.linalg.slogdet(eye + snr * gram)[1] / (gram.size(0) * math.log1p(snr))).clamp(
        0.0, 1.0
    )


def _sketch(x: torch.Tensor, sketch_dim: int | None) -> torch.Tensor:
    """Johnson-Lindenstrauss random Gaussian sketch when D > sketch_dim (O(D) complexity)."""
    if sketch_dim is None or x.size(1) <= sketch_dim:
        return x
    with torch.no_grad():
        proj = torch.randn(x.size(1), sketch_dim, device=x.device, dtype=x.dtype) / math.sqrt(
            sketch_dim
        )
    return x @ proj


@OBJECTIVES.register("sadl")
class SADL(nn.Module):
    """One-sided capacity bridge: gradients flow into H only, never Z (L2)."""

    def __init__(
        self,
        snr: float = 9.0,
        ridge: float = 1e-3,
        alpha: float = 0.5,
        eps: float = 1e-6,
        sketch_dim: int | None = 64,
        num_sketches: int = 4,
    ) -> None:
        super().__init__()
        self.snr, self.ridge, self.alpha, self.eps = snr, ridge, alpha, eps
        self.sketch_dim, self.num_sketches = sketch_dim, max(1, num_sketches)

    def _gap_sq(self, hs: torch.Tensor, zs: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
        supply = torch.minimum(
            excitation_capacity(hs, self.snr, self.eps),
            canonical_capacity(hs, zs, self.ridge, self.snr, self.eps),
        )
        with torch.no_grad():
            c_z = excitation_capacity(zs, self.snr, self.eps)
            demand = ratio.clamp(0.0, 1.0).pow(1.0 - self.alpha) * c_z.pow(self.alpha)
        return torch.relu(torch.log(demand + self.eps) - torch.log(supply + self.eps)).square()

    def forward(
        self, h: torch.Tensor, z: torch.Tensor, d_z: torch.Tensor, d_zero: torch.Tensor
    ) -> torch.Tensor:
        with fp32_context(h.device):
            hf = h.reshape(-1, h.size(-1)).float()
            zf = z.detach().reshape(-1, z.size(-1)).float()
            with torch.no_grad():
                ratio = 1.0 - d_z.detach().float() / d_zero.detach().float().clamp_min(self.eps)
            eff_k = (
                min(self.sketch_dim, max(4, hf.size(0) // 2))
                if self.sketch_dim is not None
                else None
            )
            if eff_k is not None and hf.size(1) > eff_k:
                losses = [
                    self._gap_sq(_sketch(hf, eff_k), _sketch(zf, eff_k), ratio)
                    for _ in range(self.num_sketches)
                ]
                return torch.stack(losses).mean()
            return self._gap_sq(hf, _sketch(zf, eff_k), ratio)

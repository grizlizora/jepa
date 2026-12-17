"""Supply And Demand Loss (SADL) preventing hidden backbone H collapse."""

from __future__ import annotations

import math

import torch
from torch import nn

from jepa_core.contracts import fp32_context
from jepa_core.objectives.slq_capacity import slq_excitation_capacity
from jepa_core.registry import OBJECTIVES


def excitation_capacity(x: torch.Tensor, snr: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """Translation-invariant relative-excitation capacity C_exc(x) in [0, 1]."""
    c = x - x.mean(dim=0, keepdim=True)
    cov = c.T @ c / x.size(0)
    rel = cov / c.square().mean().clamp_min(eps)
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
        self, snr: float = 9.0, ridge: float = 1e-3, alpha: float = 0.5, eps: float = 1e-6,
        sketch_dim: int | None = 64, num_sketches: int = 4, queue_size: int = 0,
        use_slq: bool = False,
    ) -> None:
        super().__init__()
        self.snr, self.ridge, self.alpha, self.eps = snr, ridge, alpha, eps
        self.sketch_dim, self.num_sketches = sketch_dim, max(1, num_sketches)
        self.queue_size, self.use_slq = max(0, queue_size), use_slq
        self._q_h: torch.Tensor | None = None
        self._q_z: torch.Tensor | None = None

    @property
    def queue_len(self) -> int:
        return 0 if self._q_h is None else int(self._q_h.size(0))

    def _gap_sq(
        self, hs: torch.Tensor, zs: torch.Tensor, ratio: torch.Tensor,
        c_exc_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_exc = excitation_capacity(hs, self.snr, self.eps) if c_exc_override is None else c_exc_override  # noqa: E501
        supply = torch.minimum(c_exc, canonical_capacity(hs, zs, self.ridge, self.snr, self.eps))
        with torch.no_grad():
            c_z = excitation_capacity(zs, self.snr, self.eps)
            demand = ratio.clamp(0.0, 1.0).pow(1.0 - self.alpha) * c_z.pow(self.alpha)
        return torch.relu(torch.log(demand + self.eps) - torch.log(supply + self.eps)).square()

    def _enqueue(self, hf: torch.Tensor, zf: torch.Tensor) -> None:
        if self.queue_size <= 0:
            return
        with torch.no_grad():
            hd, zd = hf.detach(), zf.detach()
            if self._q_h is not None and self._q_z is not None and self._q_h.size(1) == hd.size(1):
                hd = torch.cat([self._q_h.to(hd.device), hd], dim=0)
                zd = torch.cat([self._q_z.to(zd.device), zd], dim=0)
            self._q_h, self._q_z = hd[-self.queue_size :], zd[-self.queue_size :]

    def forward(
        self, h: torch.Tensor, z: torch.Tensor, d_z: torch.Tensor, d_zero: torch.Tensor
    ) -> torch.Tensor:
        with fp32_context(h.device):
            hf = h.reshape(-1, h.size(-1)).float()
            zf = z.detach().reshape(-1, z.size(-1)).float()
            hf_full, zf_full = hf, zf
            if (
                self.queue_size > 0
                and self._q_h is not None
                and self._q_z is not None
                and self._q_h.size(1) == hf.size(1)
                and self._q_z.size(1) == zf.size(1)
            ):
                hf_full = torch.cat([hf, self._q_h.to(hf.device)], dim=0)
                zf_full = torch.cat([zf, self._q_z.to(zf.device)], dim=0)
            with torch.no_grad():
                ratio = 1.0 - d_z.detach().float() / d_zero.detach().float().clamp_min(self.eps)
            eff_k = (
                min(self.sketch_dim, max(4, hf_full.size(0) // 2))
                if self.sketch_dim is not None
                else None
            )
            c_slq = slq_excitation_capacity(hf_full, self.snr, eps=self.eps) if self.use_slq else None  # noqa: E501
            if eff_k is not None and hf_full.size(1) > eff_k:
                losses = [
                    self._gap_sq(_sketch(hf_full, eff_k), _sketch(zf_full, eff_k), ratio, c_slq)
                    for _ in range(self.num_sketches)
                ]
                out = torch.stack(losses).mean()
            else:
                out = self._gap_sq(hf_full, _sketch(zf_full, eff_k), ratio, c_slq)
            self._enqueue(hf, zf)
            return out

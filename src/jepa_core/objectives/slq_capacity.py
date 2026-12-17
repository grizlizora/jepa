"""Matrix-free Stochastic Lanczos Quadrature (SLQ) spectral capacity estimator O(N D m)."""

from __future__ import annotations

import math

import torch


def _lanczos_tridiag(
    xc: torch.Tensor, v0: torch.Tensor, scale: torch.Tensor, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run m steps of symmetric Lanczos with full reorthogonalization on A(v) = Xc^T(Xc v)/(N*s)."""
    n, d = xc.shape
    denom = n * scale
    q_list: list[torch.Tensor] = [v0]
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []
    q_cur = v0
    beta_prev = torch.zeros((), device=xc.device, dtype=xc.dtype)
    for j in range(steps):
        w = (xc.T @ (xc @ q_cur)) / denom
        if j > 0:
            w = w - beta_prev * q_list[j - 1]
        alpha = (q_cur * w).sum()
        w = w - alpha * q_cur
        # Reorthogonalize against small basis (m <= 16) for exact Ritz spectrum
        for q_prev in q_list:
            w = w - (q_prev * w).sum() * q_prev
        alphas.append(alpha)
        if j + 1 < steps:
            beta = w.norm()
            betas.append(beta)
            if float(beta.detach().item()) < 1e-7:
                break
            q_cur = w / beta
            q_list.append(q_cur)
            beta_prev = beta
    a_t = torch.stack(alphas)
    b_t = torch.stack(betas[: len(alphas) - 1]) if len(alphas) > 1 else a_t.new_zeros((0,))
    return a_t, b_t


def slq_excitation_capacity(
    x: torch.Tensor,
    snr: float = 9.0,
    num_probes: int = 8,
    lanczos_steps: int = 8,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Matrix-free full-D logdet capacity C_exc(X) via Stochastic Lanczos Quadrature."""
    xf = x.reshape(-1, x.size(-1)).float()
    n, d = xf.shape
    xc = xf - xf.mean(dim=0, keepdim=True)
    scale = xf.square().mean().clamp_min(eps)
    m = min(lanczos_steps, d, n)
    est_sum = torch.zeros((), device=xf.device, dtype=xf.dtype)
    with torch.no_grad():
        probes = torch.randint(0, 2, (num_probes, d), device=xf.device, dtype=xf.dtype) * 2.0 - 1.0
        probes = probes / math.sqrt(d)
    for i in range(num_probes):
        a_t, b_t = _lanczos_tridiag(xc, probes[i], scale, m)
        k = a_t.numel()
        t_mat = torch.diag(a_t)
        if k > 1:
            t_mat = t_mat + torch.diag(b_t, 1) + torch.diag(b_t, -1)
        eigvals, eigvecs = torch.linalg.eigh(t_mat)
        weights = eigvecs[0].square()
        est_sum = est_sum + (weights * torch.log1p(snr * eigvals.clamp_min(0.0))).sum()
    return ((est_sum / num_probes) / math.log1p(snr)).clamp(0.0, 1.0)

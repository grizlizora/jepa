"""Explicit Tao (2016) extended phase-space (4d) symplectic integrator with full SPD metric."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


class FullSPDMetricNet(nn.Module):
    """Full SPD inverse mass M_inv(q) = L(q) L(q)^T + eps * I via exponential Cholesky diagonal."""

    def __init__(self, q_dim: int, hidden_dim: int = 32, eps: float = 1e-4) -> None:
        super().__init__()
        self.q_dim, self.eps = q_dim, eps
        n_tril = q_dim * (q_dim + 1) // 2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x50D0 + q_dim)
            self.fc1 = nn.Linear(q_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, n_tril)
            nn.init.normal_(self.fc2.weight, std=0.01)
            nn.init.zeros_(self.fc2.bias)
        rows, cols = torch.tril_indices(q_dim, q_dim)
        self.register_buffer("_rows", rows)
        self.register_buffer("_cols", cols)
        self.register_buffer("_eye", torch.eye(q_dim))
        self._rows: torch.Tensor
        self._cols: torch.Tensor
        self._eye: torch.Tensor

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        raw = self.fc2(F.silu(self.fc1(q)))
        lead = q.shape[:-1]
        d = self.q_dim
        l_mat = torch.zeros(*lead, d, d, device=q.device, dtype=q.dtype)
        l_mat[..., self._rows, self._cols] = raw
        diag = torch.diagonal(l_mat, dim1=-2, dim2=-1)
        eye = self._eye.to(device=q.device, dtype=q.dtype)
        l_mat = l_mat - torch.diag_embed(diag) + torch.diag_embed(torch.exp(diag.clamp(-3.0, 3.0)))
        return l_mat @ l_mat.transpose(-1, -2) + self.eps * eye


def _mv(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...j->...i", mat, vec)


def _grad_h_q_nonsep(
    q: torch.Tensor,
    mom: torch.Tensor,
    a: torch.Tensor,
    pot_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inv_mass_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Partial derivative d/dq [0.5 * mom^T M_inv(q) mom + V(q, a)] compatible with jacrev."""
    def _h_sum(qq: torch.Tensor) -> torch.Tensor:
        ke = 0.5 * (mom * _mv(inv_mass_fn(qq), mom)).sum(dim=-1)
        return (ke + pot_fn(qq, a)).sum()

    return torch.func.grad(_h_sum)(q)


def _phi_a(
    q: torch.Tensor, p: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
    a: torch.Tensor, h: float,
    pot_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inv_mass_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_new = x + h * _mv(inv_mass_fn(q), y)
    p_new = p - h * _grad_h_q_nonsep(q, y, a, pot_fn, inv_mass_fn)
    return q, p_new, x_new, y


def _phi_b(
    q: torch.Tensor, p: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
    a: torch.Tensor, h: float,
    pot_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inv_mass_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_new = q + h * _mv(inv_mass_fn(x), p)
    y_new = y - h * _grad_h_q_nonsep(x, p, a, pot_fn, inv_mass_fn)
    return q_new, p, x, y_new


def _phi_c(
    q: torch.Tensor, p: torch.Tensor, x: torch.Tensor, y: torch.Tensor, h: float, omega: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ang = 2.0 * omega * h
    c, s = math.cos(ang), math.sin(ang)
    qp, qm = 0.5 * (q + x), 0.5 * (q - x)
    pp, pm = 0.5 * (p + y), 0.5 * (p - y)
    dq, dp = qm * c + pm * s, -qm * s + pm * c
    return qp + dq, pp + dp, qp - dq, pp - dp


def tao_step_4d(
    z4: torch.Tensor,
    a: torch.Tensor,
    dt: float,
    pot_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inv_mass_fn: Callable[[torch.Tensor], torch.Tensor],
    omega: float = 10.0,
) -> torch.Tensor:
    """Explicit symmetric 5-stage Tao (2016) splitting on extended phase space (q, p, x, y)."""
    d = z4.size(-1) // 4
    q, p, x, y = z4[..., :d], z4[..., d : 2 * d], z4[..., 2 * d : 3 * d], z4[..., 3 * d :]
    half = 0.5 * dt
    q, p, x, y = _phi_a(q, p, x, y, a, half, pot_fn, inv_mass_fn)
    q, p, x, y = _phi_b(q, p, x, y, a, half, pot_fn, inv_mass_fn)
    q, p, x, y = _phi_c(q, p, x, y, dt, omega)
    q, p, x, y = _phi_b(q, p, x, y, a, half, pot_fn, inv_mass_fn)
    q, p, x, y = _phi_a(q, p, x, y, a, half, pot_fn, inv_mass_fn)
    return torch.cat([q, p, x, y], dim=-1)

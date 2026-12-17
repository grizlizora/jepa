"""Non-Hamiltonian semantic channel c_sem transition & potential conditioning."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn


def ema_adaptive_depth(
    surprise: torch.Tensor | float | None,
    k_max: int,
    ema: torch.Tensor,
    var: torch.Tensor,
    init: torch.Tensor,
    update: bool = True,
) -> int:
    """Cold-start-safe Weber-Fechner EMA surprise -> adaptive depth k in [1, k_max]."""
    if surprise is None or k_max <= 1:
        return 1
    val = float(surprise) if isinstance(surprise, (int, float)) else float(surprise.detach().mean().item())  # noqa: E501
    if not bool(init.item()):
        if update:
            with torch.no_grad():
                ema.fill_(val)
                var.fill_(max(0.04 * val * val, 1e-12))
                init.fill_(True)
        return 1 if val <= 1e-12 else max(1, min(k_max, 1 + int(round(0.5 * (k_max - 1)))))
    mu = float(ema.item())
    v_floor = max((1e-3 * max(abs(mu), 1e-6)) ** 2, 1e-12)
    v = max(float(var.item()), v_floor)
    lvl = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 2.0 * (val - mu) / math.sqrt(v)))))
    if update:
        with torch.no_grad():
            ema.mul_(0.95).add_(0.05 * val)
            var.mul_(0.95).add_(0.05 * (val - mu) ** 2)
    return max(1, min(k_max, 1 + int(round(lvl * (k_max - 1)))))


def metric_midpoint_dissipate(
    q: torch.Tensor,
    p: torch.Tensor,
    m_inv: torch.Tensor,
    gamma: torch.Tensor,
    dt: float,
    gauge_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact implicit-midpoint metric dissipation on kinetic momentum pi = p - A(q) (FP32 solve)."""
    orig_dtype = p.dtype
    d = q.size(-1)
    a_q = gauge_fn(q).float() if gauge_fn is not None else None
    pi = p.float() - a_q if a_q is not None else p.float()
    rm = 0.5 * dt * (torch.diag_embed(gamma.float()) @ m_inv.float())
    eye = torch.eye(d, device=q.device, dtype=torch.float32).expand_as(rm)
    rhs = torch.einsum("...ij,...j->...i", eye - rm, pi).unsqueeze(-1)
    pi_new = torch.linalg.solve(eye + rm, rhs).squeeze(-1)
    out = pi_new + a_q if a_q is not None else pi_new
    return out.to(orig_dtype)


class SemanticTransitionNet(nn.Module):
    """Gated residual transition c' = c + gate * f_sem(c, a) + potential conditioning V_sem."""

    def __init__(self, sem_dim: int, q_dim: int, act_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.sem_dim = sem_dim
        self.gate = nn.Sequential(
            nn.Linear(sem_dim + act_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, sem_dim), nn.Sigmoid(),
        )
        self.delta = nn.Sequential(
            nn.Linear(sem_dim + act_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, sem_dim),
        )
        self.pot_mod = nn.Sequential(
            nn.Linear(q_dim + sem_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        with torch.no_grad():
            for head in (self.delta[-1], self.pot_mod[-1]):
                assert isinstance(head, nn.Linear)
                head.weight.mul_(0.1)
                head.bias.zero_()

    def step_sem(self, c_sem: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Advance non-mechanical semantics without forcing momentum p = M*q_dot."""
        ca = torch.cat([c_sem, a], dim=-1)
        return c_sem + self.gate(ca) * self.delta(ca)

    def pot_bias(self, q: torch.Tensor, c_sem: torch.Tensor) -> torch.Tensor:
        """Scalar semantic conditioning bias V_sem(q, c_sem) added to mechanical potential V."""
        return self.pot_mod(torch.cat([q, c_sem], dim=-1)).squeeze(-1)

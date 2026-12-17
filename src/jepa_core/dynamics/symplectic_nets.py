"""Neural building blocks for Port-Hamiltonian dynamics (potential, dissipation, jump)."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


class MassNet(nn.Module):
    """Scale-free positive diagonal inverse mass M_inv(q) = exp(clamp(fc(q), -4, 4)) > 0."""

    def __init__(self, q_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x4D41 + q_dim)
            self.fc1 = nn.Linear(q_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, q_dim)
            nn.init.normal_(self.fc2.weight, std=0.01)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.fc2(F.silu(self.fc1(q))).clamp(-4.0, 4.0))


class DissipationNet(nn.Module):
    """Passive Port-Hamiltonian damping gamma(q, p [, cond]) >= 0."""

    def __init__(self, q_dim: int, hidden_dim: int = 32, cond_dim: int = 0) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0xD155 + q_dim + cond_dim)
            self.fc1 = nn.Linear(2 * q_dim + cond_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, q_dim)
            nn.init.constant_(self.fc2.bias, -3.0)

    def forward(
        self, q: torch.Tensor, p: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        inp = torch.cat([q, p, cond], dim=-1) if (cond is not None and self.cond_dim > 0) else torch.cat([q, p], dim=-1)  # noqa: E501
        return F.softplus(self.fc2(F.silu(self.fc1(inp))))


class JumpGateNet(nn.Module):
    """Gated discrete-jump residual gate(q, p, a) * delta(q, p, a) for contact transitions."""

    def __init__(self, q_dim: int, act_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x4A55 + q_dim)
            self.fc = nn.Linear(2 * q_dim + act_dim, hidden_dim)
            self.gate = nn.Linear(hidden_dim, 2 * q_dim)
            self.jump = nn.Linear(hidden_dim, 2 * q_dim)
            nn.init.constant_(self.gate.bias, -4.0)
            nn.init.normal_(self.jump.weight, std=1e-2)
            nn.init.zeros_(self.jump.bias)

    def forward(self, q: torch.Tensor, p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc(torch.cat([q, p, a], dim=-1)))
        return torch.sigmoid(self.gate(h)) * self.jump(h)


class PotentialNet(nn.Module):
    """Control-affine potential V(q, a) = V_int(q) - g(q)^T F(a), yielding force J_g(q)^T F(a)."""

    def __init__(self, q_dim: int, act_dim: int, hidden_dim: int = 48, nonlinear_act: bool = False) -> None:  # noqa: E501
        super().__init__()
        self.v_int = nn.Sequential(
            nn.Linear(q_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x51A7 + q_dim)
            w_last = nn.Linear(24, q_dim)
            nn.init.normal_(w_last.weight, std=0.02)
            nn.init.zeros_(w_last.bias)
            self.q_warp = nn.Sequential(nn.Linear(q_dim, 24), nn.Tanh(), w_last)
        if nonlinear_act:
            self.force: nn.Module = nn.Sequential(nn.Linear(act_dim, 32), nn.SiLU(), nn.Linear(32, q_dim))  # noqa: E501
        else:
            self.force = nn.Linear(act_dim, q_dim, bias=False)
            nn.init.normal_(self.force.weight, std=0.05)

    def _state_map(self, q: torch.Tensor) -> torch.Tensor:
        return q + 0.25 * self.q_warp(q)

    def forward(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.v_int(q).squeeze(-1) - (self._state_map(q) * self.force(a)).sum(dim=-1)


def verlet_grad_h_q(pot: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], mass: MassNet | None, q: torch.Tensor, p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:  # noqa: E501
    """Partial derivative dH/dq = d/dq [0.5 * sum(M_inv(q)*p^2) + V(q, a)]."""
    need_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        q_req = q if q.requires_grad else q.detach().requires_grad_(True)
        h_val = pot(q_req, a).sum()
        if mass is not None:
            h_val = h_val + 0.5 * (mass(q_req) * p.square()).sum()
        grad = torch.autograd.grad(h_val, q_req, create_graph=need_graph)[0]
    return grad if need_graph else grad.detach()


def verlet_coriolis_half(
    pot: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    mass: MassNet | None, q: torch.Tensor, p: torch.Tensor, a: torch.Tensor, sub_dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-iteration symmetric midpoint p_half and reused M_inv(q) on shared q graph."""
    need_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        q_req = q if q.requires_grad else q.detach().requires_grad_(True)
        v_sum = pot(q_req, a).sum()
        m_q = mass(q_req) if mass is not None else None
        if m_q is None:
            g0 = torch.autograd.grad(v_sum, q_req, create_graph=need_graph)[0]
            p_half, m_out = p - 0.5 * sub_dt * g0, torch.ones_like(q)
        else:
            p2 = p.detach().square()
            g0 = torch.autograd.grad(
                v_sum + 0.5 * (m_q * p2).sum(), q_req, create_graph=need_graph, retain_graph=True
            )[0]
            p_half = p - 0.5 * sub_dt * g0
            dp2 = (0.5 * (p + p_half)).detach().square() - p2
            dg = torch.autograd.grad(
                0.5 * (m_q * dp2).sum(), q_req, create_graph=need_graph, retain_graph=need_graph
            )[0]
            p_half = p - 0.5 * sub_dt * (g0 + dg)
            m_out = m_q if need_graph else m_q.detach()
    return (p_half if need_graph else p_half.detach()), m_out

"""Neural building blocks for Port-Hamiltonian dynamics (potential, dissipation, jump)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MassNet(nn.Module):
    """Positive diagonal inverse mass M_inv(q) = 0.2 + softplus(fc(q)) > 0."""

    def __init__(self, q_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x4D41 + q_dim)
            self.fc1 = nn.Linear(q_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, q_dim)
            nn.init.normal_(self.fc2.weight, std=0.01)
            nn.init.constant_(self.fc2.bias, 0.203)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return 0.2 + F.softplus(self.fc2(F.silu(self.fc1(q))))


class DissipationNet(nn.Module):
    """Passive Port-Hamiltonian damping gamma(q, p) >= 0."""

    def __init__(self, q_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0xD155 + q_dim)
            self.fc1 = nn.Linear(2 * q_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, q_dim)
            nn.init.constant_(self.fc2.bias, -3.0)

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.fc2(F.silu(self.fc1(torch.cat([q, p], dim=-1)))))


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

    def __init__(
        self, q_dim: int, act_dim: int, hidden_dim: int = 48, nonlinear_act: bool = False
    ) -> None:
        super().__init__()
        self.v_int = nn.Sequential(
            nn.Linear(q_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x51A7 + q_dim)
            w_last = nn.Linear(24, q_dim)
            nn.init.normal_(w_last.weight, std=0.02)
            nn.init.zeros_(w_last.bias)
            self.q_warp = nn.Sequential(nn.Linear(q_dim, 24), nn.Tanh(), w_last)
        if nonlinear_act:
            self.force: nn.Module = nn.Sequential(
                nn.Linear(act_dim, 32), nn.SiLU(), nn.Linear(32, q_dim)
            )
        else:
            self.force = nn.Linear(act_dim, q_dim, bias=False)
            nn.init.normal_(self.force.weight, std=0.05)

    def _state_map(self, q: torch.Tensor) -> torch.Tensor:
        return q + 0.25 * self.q_warp(q)

    def forward(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.v_int(q).squeeze(-1) - (self._state_map(q) * self.force(a)).sum(dim=-1)

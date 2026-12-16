"""Symplectic Phase-Space Dynamics (HamJEPA) with adaptive Leapfrog depth K(tau)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.registry import PREDICTORS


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


class PotentialNet(nn.Module):
    """Control-affine potential V(q, a) = V_int(q) - q^T F(a) so action drives -grad_q V."""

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
        if nonlinear_act:
            self.force: nn.Module = nn.Sequential(
                nn.Linear(act_dim, 32), nn.SiLU(), nn.Linear(32, q_dim)
            )
        else:
            self.force = nn.Linear(act_dim, q_dim, bias=False)
            nn.init.normal_(self.force.weight, std=0.05)

    def forward(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.v_int(q).squeeze(-1) - (q * self.force(a)).sum(dim=-1)


@PREDICTORS.register("symplectic")
class SymplecticPredictor(nn.Module):
    """Velocity Verlet Leapfrog integrator with adaptive step depth K(tau) in [1, k_max]."""

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        dt: float = 0.1,
        k_max: int = 4,
        hidden_dim: int = 48,
        nonlinear_act: bool = False,
        dissipative: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even, got {latent_dim}")
        self.q_dim, self.dt, self.k_max, self.dissipative = latent_dim // 2, dt, k_max, dissipative
        self.potential = PotentialNet(
            self.q_dim, act_dim, hidden_dim=hidden_dim, nonlinear_act=nonlinear_act
        )
        self.dissipation = DissipationNet(self.q_dim) if dissipative else None

    def dissipation_rate(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Return non-negative damping rate gamma(q, p) >= 0 (zeros when conservative)."""
        if not self.dissipative or self.dissipation is None:
            return torch.zeros_like(p)
        return self.dissipation(q, p)

    def _grad_v(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        need_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            q_req = q if q.requires_grad else q.detach().requires_grad_(True)
            v = self.potential(q_req, a).sum()
            grad = torch.autograd.grad(v, q_req, create_graph=need_graph)[0]
        return grad if need_graph else grad.detach()

    def adaptive_steps(self, surprise: torch.Tensor | None) -> int:
        """Choose Leapfrog sub-steps K(tau) in [1, k_max] from scalar surprise."""
        if surprise is None or self.k_max <= 1:
            return 1
        level = float(surprise.detach().mean().clamp(0.0, 1.0).item())
        return max(1, min(self.k_max, 1 + int(round(level * (self.k_max - 1)))))

    def step(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        surprise: torch.Tensor | None = None,
        apply_dissipation: bool = True,
    ) -> torch.Tensor:
        """Single macro-step decomposed into K(tau) Port-Hamiltonian Strang sub-steps."""
        q, p = z[..., : self.q_dim], z[..., self.q_dim :]
        k = self.adaptive_steps(surprise)
        sub_dt = self.dt / k
        for _ in range(k):
            p_half = p - 0.5 * sub_dt * self._grad_v(q, a)
            if self.dissipative and apply_dissipation:
                p_half = p_half * torch.exp(-self.dissipation_rate(q, p_half) * sub_dt)
            q = q + sub_dt * p_half
            p = p_half - 0.5 * sub_dt * self._grad_v(q, a)
        return torch.cat([q, p], dim=-1)

    def cycle_residual(
        self, z: torch.Tensor, a: torch.Tensor, surprise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward-backward conservative cycle consistency ||rev_step(step(z, a)) - z||^2."""
        z_fwd = self.step(z, a, surprise=surprise, apply_dissipation=False)
        z_rev_in = torch.cat([z_fwd[..., : self.q_dim], -z_fwd[..., self.q_dim :]], dim=-1)
        z_back = self.step(z_rev_in, a, surprise=surprise, apply_dissipation=False)
        z_rec = torch.cat([z_back[..., : self.q_dim], -z_back[..., self.q_dim :]], dim=-1)
        return (z_rec - z).square().mean(dim=-1)

    def rollout(
        self, z0: torch.Tensor, actions: torch.Tensor, surprise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Rollout [B, T, D] trajectory from z0 [B, D] and actions [B, T, A]."""
        zs = []
        z = z0
        for t in range(actions.size(1)):
            z = self.step(z, actions[:, t], surprise=surprise)
            zs.append(z)
        return torch.stack(zs, dim=1)

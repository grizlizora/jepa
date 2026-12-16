"""Symplectic Phase-Space Dynamics (HamJEPA) with adaptive Leapfrog depth K(tau)."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.dynamics.symplectic_nets import DissipationNet, JumpGateNet, MassNet, PotentialNet
from jepa_core.registry import PREDICTORS


@PREDICTORS.register("symplectic")
class SymplecticPredictor(nn.Module):
    """Port-Hamiltonian Leapfrog integrator with adaptive step depth K(tau) in [1, k_max]."""

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        dt: float = 0.1,
        k_max: int = 4,
        hidden_dim: int = 48,
        nonlinear_act: bool = False,
        dissipative: bool = True,
        jump_gate: bool = False,
        anisotropic_mass: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even, got {latent_dim}")
        self.q_dim, self.dt, self.k_max = latent_dim // 2, dt, k_max
        self.dissipative, self.anisotropic_mass = dissipative, anisotropic_mass
        self.potential = PotentialNet(
            self.q_dim, act_dim, hidden_dim=hidden_dim, nonlinear_act=nonlinear_act
        )
        self.mass = MassNet(self.q_dim) if anisotropic_mass else None
        self.dissipation = DissipationNet(self.q_dim) if dissipative else None
        self.jump = JumpGateNet(self.q_dim, act_dim) if jump_gate else None

    def _grad_v(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        need_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            q_req = q if q.requires_grad else q.detach().requires_grad_(True)
            v = self.potential(q_req, a).sum()
            grad = torch.autograd.grad(v, q_req, create_graph=need_graph)[0]
        return grad if need_graph else grad.detach()

    def inv_mass(self, q: torch.Tensor) -> torch.Tensor:
        """Return positive diagonal inverse mass M_inv(q) > 0 (ones when isotropic)."""
        if not self.anisotropic_mass or self.mass is None:
            return torch.ones_like(q)
        return self.mass(q)

    def dissipation_rate(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Return non-negative damping rate gamma(q, p) >= 0 (zeros when conservative)."""
        if not self.dissipative or self.dissipation is None:
            return torch.zeros_like(p)
        return self.dissipation(q, p)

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
            q = q + sub_dt * self.inv_mass(q) * p_half
            p = p_half - 0.5 * sub_dt * self._grad_v(q, a)
        out = torch.cat([q, p], dim=-1)
        if self.jump is not None and apply_dissipation:
            out = out + self.jump(q, p, a)
        return out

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

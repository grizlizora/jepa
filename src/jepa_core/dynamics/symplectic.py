"""Symplectic Phase-Space Dynamics (HamJEPA) with Verlet and Tao-4d integrators."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.dynamics import symplectic_nets as sn
from jepa_core.dynamics.symplectic_nets import PotentialNet
from jepa_core.dynamics.tao_symplectic import FullSPDMetricNet, tao_step_4d
from jepa_core.registry import PREDICTORS


@PREDICTORS.register("symplectic")
class SymplecticPredictor(nn.Module):
    """Port-Hamiltonian Leapfrog / Tao-4d integrator with adaptive depth K(tau)."""

    def __init__(
        self, latent_dim: int, act_dim: int, dt: float = 0.1, k_max: int = 4,
        hidden_dim: int = 48, nonlinear_act: bool = False, dissipative: bool = True,
        jump_gate: bool = False, anisotropic_mass: bool = True,
        integrator: str = "verlet", tao_omega: float = 10.0,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even, got {latent_dim}")
        if integrator not in ("verlet", "tao"):
            raise ValueError(f"Unsupported integrator: {integrator}")
        self.q_dim, self.dt, self.k_max = latent_dim // 2, dt, k_max
        self.dissipative, self.anisotropic_mass = dissipative, anisotropic_mass
        self.integrator, self.tao_omega = integrator, tao_omega
        self.potential = PotentialNet(
            self.q_dim, act_dim, hidden_dim=hidden_dim, nonlinear_act=nonlinear_act
        )
        use_m = anisotropic_mass and integrator == "verlet"
        self.mass = sn.MassNet(self.q_dim) if use_m else None
        self.full_mass = FullSPDMetricNet(self.q_dim) if integrator == "tao" else None
        self.dissipation = sn.DissipationNet(self.q_dim) if dissipative else None
        self.jump = sn.JumpGateNet(self.q_dim, act_dim) if jump_gate else None

    def _grad_h_q(self, q: torch.Tensor, p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        m = self.mass if self.anisotropic_mass else None
        return sn.verlet_grad_h_q(self.potential, m, q, p, a)

    def inv_mass(self, q: torch.Tensor) -> torch.Tensor:
        """Return positive diagonal inverse mass M_inv(q) > 0 (ones when isotropic)."""
        if self.integrator == "tao" and self.full_mass is not None:
            return torch.diagonal(self.full_mass(q), dim1=-2, dim2=-1)
        if not self.anisotropic_mass or self.mass is None:
            return torch.ones_like(q)
        return self.mass(q)

    def dissipation_rate(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if not self.dissipative or self.dissipation is None:
            return torch.zeros_like(p)
        return self.dissipation(q, p)

    def adaptive_steps(self, surprise: torch.Tensor | float | None) -> int:
        if surprise is None or self.k_max <= 1:
            return 1
        if isinstance(surprise, (int, float)):
            level = max(0.0, min(1.0, float(surprise)))
        else:
            level = float(surprise.detach().mean().clamp(0.0, 1.0).item())
        return max(1, min(self.k_max, 1 + int(round(level * (self.k_max - 1)))))

    def step_4d(
        self, z4: torch.Tensor, a: torch.Tensor, sub_dt: float | None = None
    ) -> torch.Tensor:
        """Explicit Tao (2016) 4d step on (q, p, x, y) using FullSPDMetricNet."""
        assert self.full_mass is not None
        return tao_step_4d(
            z4, a, self.dt if sub_dt is None else sub_dt,
            self.potential, self.full_mass, self.tao_omega,
        )

    def step(
        self, z: torch.Tensor, a: torch.Tensor,
        surprise: torch.Tensor | float | None = None, apply_dissipation: bool = True,
        dt_override: float | None = None,
    ) -> torch.Tensor:
        """Single macro-step decomposed into K(tau) Verlet or Tao-4d sub-steps."""
        q, p = z[..., : self.q_dim], z[..., self.q_dim :]
        dt_eff = self.dt if dt_override is None else dt_override
        k = 1 if (surprise is None or self.k_max <= 1) else self.adaptive_steps(surprise)
        sub_dt = dt_eff / k
        if self.integrator == "tao":
            z4 = torch.cat([q, p, q, p], dim=-1)
            for _ in range(k):
                z4 = self.step_4d(z4, a, sub_dt=sub_dt)
            q, p = z4[..., : self.q_dim], z4[..., self.q_dim : 2 * self.q_dim]
            if self.dissipative and apply_dissipation:
                p = p * torch.exp(-self.dissipation_rate(q, p) * dt_eff)
            out = torch.cat([q, p], dim=-1)
            return out + self.jump(q, p, a) if (self.jump and apply_dissipation) else out
        mass_net = self.mass if self.anisotropic_mass else None
        for _ in range(k):
            p_half, m_q = sn.verlet_coriolis_half(self.potential, mass_net, q, p, a, sub_dt)
            if self.dissipative and apply_dissipation:
                p_half = p_half * torch.exp(-self.dissipation_rate(q, p_half) * sub_dt)
            q_mid = q + 0.5 * sub_dt * m_q * p_half
            q = q + sub_dt * self.inv_mass(q_mid) * p_half
            p = p_half - 0.5 * sub_dt * self._grad_h_q(q, p_half, a)
        out = torch.cat([q, p], dim=-1)
        return out + self.jump(q, p, a) if (self.jump and apply_dissipation) else out

    def cycle_residual(
        self, z: torch.Tensor, a: torch.Tensor, surprise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward-backward conservative cycle consistency ||rev_step(step(z, a)) - z||^2."""
        d = self.q_dim
        if self.integrator == "tao":
            q, p = z[..., :d], z[..., d:]
            z4 = torch.cat([q, p, q, p], dim=-1)
            zf = self.step_4d(z4, a)
            z_rev = torch.cat([zf[..., :d], -zf[..., d : 2 * d], zf[..., 2 * d : 3 * d], -zf[..., 3 * d :]], -1)  # noqa: E501
            zb = self.step_4d(z_rev, a)
            z_rec = torch.cat([zb[..., :d], -zb[..., d : 2 * d]], dim=-1)
            return (z_rec - z).square().mean(dim=-1)
        z_fwd = self.step(z, a, surprise=surprise, apply_dissipation=False)
        z_rev_in = torch.cat([z_fwd[..., :d], -z_fwd[..., d:]], dim=-1)
        z_back = self.step(z_rev_in, a, surprise=surprise, apply_dissipation=False)
        z_rec = torch.cat([z_back[..., :d], -z_back[..., d:]], dim=-1)
        return (z_rec - z).square().mean(dim=-1)

    def rollout(
        self, z0: torch.Tensor, actions: torch.Tensor, surprise: torch.Tensor | None = None
    ) -> torch.Tensor:
        zs, z = [], z0
        for t in range(actions.size(1)):
            z = self.step(z, actions[:, t], surprise=surprise)
            zs.append(z)
        return torch.stack(zs, dim=1)

"""GENERIC Metriplectic Entropy coordinate s (1st & 2nd Laws of Thermodynamics)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics.symplectic import SymplecticPredictor
from jepa_core.dynamics.symplectic_nets import DissipationNet


class GenericEntropyStep(nn.Module):
    """Metriplectic step on (q, p, s) in R^{2d+1}: dE = 0 unforced, ds = -dK / T >= 0."""

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        dt: float = 0.05,
        integrator: str = "tao",
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even, got {latent_dim}")
        self.q_dim, self.act_dim, self.dt = latent_dim // 2, act_dim, dt
        self.symp = SymplecticPredictor(
            latent_dim, act_dim, dt=dt, k_max=1, hidden_dim=hidden_dim,
            dissipative=False, integrator=integrator,
        )
        self.dissipation = DissipationNet(self.q_dim, hidden_dim=hidden_dim)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def temperature(self) -> torch.Tensor:
        return F.softplus(self.log_temp) + 0.5

    def kinetic_energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.symp.integrator == "tao" and self.symp.full_mass is not None:
            mp = torch.einsum("...ij,...j->...i", self.symp.full_mass(q), p)
            return 0.5 * (p * mp).sum(dim=-1)
        return 0.5 * (self.symp.inv_mass(q) * p.square()).sum(dim=-1)

    def energy(self, z_ent: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
        """Total unforced metriplectic energy E(q, p, s) = K(q, p) + V(q, a) + T * s."""
        d = self.q_dim
        q, p, s = z_ent[..., :d], z_ent[..., d : 2 * d], z_ent[..., 2 * d]
        act = torch.zeros(*q.shape[:-1], self.act_dim, device=q.device, dtype=q.dtype)
        if a is not None:
            act = a
        return self.kinetic_energy(q, p) + self.symp.potential(q, act) + self.temperature() * s

    def step(
        self,
        z_ent: torch.Tensor,
        a: torch.Tensor,
        apply_dissipation: bool = True,
        sub_steps: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance (q, p, s) preserving E (1st law) and producing ds >= 0 (2nd law)."""
        d = self.q_dim
        z_qp, s = z_ent[..., : 2 * d], z_ent[..., 2 * d :]
        n_sub = max(1, sub_steps)
        sub_dt = self.dt / n_sub
        for _ in range(n_sub):
            z_qp = self.symp.step(z_qp, a, apply_dissipation=False, dt_override=sub_dt)
        q, p = z_qp[..., :d], z_qp[..., d:]
        if apply_dissipation:
            k_before = self.kinetic_energy(q, p)
            gamma = self.dissipation(q, p)
            p = p * torch.exp(-gamma * self.dt)
            k_after = self.kinetic_energy(q, p)
            ds = (k_before - k_after).clamp_min(0.0) / self.temperature()
            s = s + ds.unsqueeze(-1)
        else:
            ds = torch.zeros_like(s.squeeze(-1))
        return torch.cat([q, p, s], dim=-1), ds

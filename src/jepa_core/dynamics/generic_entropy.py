"""GENERIC Metriplectic Entropy coordinate s with convex U(s), feedback gamma(q,pi,s) & 1st law."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics.semantic_channel import metric_midpoint_dissipate
from jepa_core.dynamics.symplectic import SymplecticPredictor
from jepa_core.dynamics.symplectic_nets import DissipationNet


class GenericEntropyStep(nn.Module):
    """Metriplectic step on (q, p, s [, c_sem]): U(s)=c0*s+c1*softplus(s), T(s)=U'(s), dE=0."""

    def __init__(
        self, latent_dim: int, act_dim: int, dt: float = 0.05,
        integrator: str = "tao", hidden_dim: int = 32, use_gauge: bool = False, sem_dim: int = 0,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even, got {latent_dim}")
        self.q_dim, self.act_dim, self.dt, self.sem_dim = latent_dim // 2, act_dim, dt, sem_dim
        self.symp = SymplecticPredictor(
            latent_dim, act_dim, dt=dt, k_max=1, hidden_dim=hidden_dim,
            dissipative=False, integrator=integrator, use_gauge=use_gauge, sem_dim=sem_dim,
        )
        self.dissipation = DissipationNet(self.q_dim, hidden_dim=hidden_dim, cond_dim=1)
        self.raw_c0, self.raw_c1 = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))

    def _coeffs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return F.softplus(self.raw_c0) + 0.5, F.softplus(self.raw_c1) + 0.25
    def internal_energy(self, s: torch.Tensor) -> torch.Tensor:
        c0, c1 = self._coeffs()
        return c0 * s + c1 * F.softplus(s)
    def temperature(self, s: torch.Tensor | None = None) -> torch.Tensor:
        c0, c1 = self._coeffs()
        return (c0 + 0.5 * c1) if s is None else (c0 + c1 * torch.sigmoid(s))
    def _inv_mass_matrix(self, q: torch.Tensor) -> torch.Tensor:
        return self.symp.full_mass(q) if (self.symp.integrator == "tao" and self.symp.full_mass is not None) else torch.diag_embed(self.symp.inv_mass(q))  # noqa: E501
    def _kin_mom(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return p - self.symp.gauge(q) if self.symp.gauge is not None else p
    def kinetic_energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        pi = self._kin_mom(q, p)
        return 0.5 * (pi * torch.einsum("...ij,...j->...i", self._inv_mass_matrix(q), pi)).sum(-1)

    def energy(self, z_ent: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
        """Total unforced metriplectic energy E(q, p, s [, c_sem]) = K + V(q, a, c_sem) + U(s)."""
        d = self.q_dim
        q, p, s = z_ent[..., :d], z_ent[..., d : 2 * d], z_ent[..., 2 * d]
        c_sem = z_ent[..., 2 * d + 1 :] if self.sem_dim > 0 else None
        act = a if a is not None else torch.zeros(*q.shape[:-1], self.act_dim, device=q.device, dtype=q.dtype)  # noqa: E501
        v_tot = self.symp.potential(q, act)
        if c_sem is not None and self.symp.sem is not None:
            v_tot = v_tot + self.symp.sem.pot_bias(q, c_sem)
        return self.kinetic_energy(q, p) + v_tot + self.internal_energy(s)

    def _metric_dissipate(self, q: torch.Tensor, p: torch.Tensor, dt: float, s: torch.Tensor | None = None) -> torch.Tensor:  # noqa: E501
        s_in = torch.zeros_like(q[..., :1]) if s is None else (s.unsqueeze(-1) if s.ndim == q.ndim - 1 else s)  # noqa: E501
        gamma = self.dissipation(q, self._kin_mom(q, p), cond=s_in)
        return metric_midpoint_dissipate(q, p, self._inv_mass_matrix(q), gamma, dt, self.symp.gauge)

    def _solve_ds(self, s_cur: torch.Tensor, heat: torch.Tensor) -> torch.Tensor:
        u0 = self.internal_energy(s_cur)
        ds = heat / self.temperature(s_cur)
        for _ in range(2):
            res = self.internal_energy(s_cur + ds) - u0 - heat
            ds = (ds - res / self.temperature(s_cur + ds)).clamp_min(0.0)
        return ds

    def _dissipate_and_pack(
        self, q: torch.Tensor, p: torch.Tensor, s: torch.Tensor, a: torch.Tensor,
        c_sem: torch.Tensor | None, apply_dissipation: bool, evolve_sem: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if apply_dissipation:
            k0 = self.kinetic_energy(q, p)
            p = self._metric_dissipate(q, p, self.dt, s)
            ds = self._solve_ds(s.squeeze(-1), (k0 - self.kinetic_energy(q, p)).clamp_min(0.0))
            s = s + ds.unsqueeze(-1)
        else:
            ds = torch.zeros_like(s.squeeze(-1))
        ev = bool((a.abs().max() > 0).item()) if evolve_sem is None else evolve_sem
        c_out = self.symp.sem.step_sem(c_sem, a) if (c_sem is not None and self.symp.sem is not None and ev) else c_sem  # noqa: E501
        return q, p, s, ds, c_out

    def step(
        self, z_ent: torch.Tensor, a: torch.Tensor, apply_dissipation: bool = True,
        sub_steps: int = 4, evolve_sem: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance (q, p, s [, c_sem]) preserving exact First Law dE=0 for autonomous steps."""
        d, n_sub = self.q_dim, max(1, sub_steps)
        z_qp, s = z_ent[..., : 2 * d], z_ent[..., 2 * d : 2 * d + 1]
        c_sem = z_ent[..., 2 * d + 1 :] if self.sem_dim > 0 else None
        sub_dt = self.dt / n_sub
        if self.symp.integrator == "tao":
            z4 = torch.cat([z_qp, z_qp], dim=-1)
            for _ in range(n_sub):
                z4 = self.symp.step_4d(z4, a, sub_dt=sub_dt, c_sem=c_sem)
            q, p = z4[..., :d], z4[..., d : 2 * d]
        else:
            for _ in range(n_sub):
                z_in = torch.cat([z_qp, c_sem], -1) if c_sem is not None else z_qp
                z_qp = self.symp.step(z_in, a, apply_dissipation=False, dt_override=sub_dt)[..., : 2 * d]  # noqa: E501
            q, p = z_qp[..., :d], z_qp[..., d:]
        q, p, s, ds, c_out = self._dissipate_and_pack(q, p, s, a, c_sem, apply_dissipation, evolve_sem)  # noqa: E501
        return (torch.cat([q, p, s, c_out], -1) if c_out is not None else torch.cat([q, p, s], -1)), ds  # noqa: E501

    def rollout(
        self, z_ent0: torch.Tensor, actions: torch.Tensor, apply_dissipation: bool = True,
        sub_steps: int = 4, evolve_sem: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Multi-step rollout persisting Tao 4d shadow states (q, p, x, y) across all T steps."""
        d, n_sub, sub_dt = self.q_dim, max(1, sub_steps), self.dt / max(1, sub_steps)
        if self.symp.integrator != "tao":
            cur, zs, dss = z_ent0, [], []
            for t in range(actions.size(1)):
                cur, ds = self.step(cur, actions[:, t], apply_dissipation, n_sub, evolve_sem)
                zs.append(cur)
                dss.append(ds)
            return torch.stack(zs, dim=1), torch.stack(dss, dim=1)
        z4 = torch.cat([z_ent0[..., : 2 * d], z_ent0[..., : 2 * d]], dim=-1)
        s, c_sem = z_ent0[..., 2 * d : 2 * d + 1], (z_ent0[..., 2 * d + 1 :] if self.sem_dim > 0 else None)  # noqa: E501
        zs, dss = [], []
        for t in range(actions.size(1)):
            at = actions[:, t]
            for _ in range(n_sub):
                z4 = self.symp.step_4d(z4, at, sub_dt=sub_dt, c_sem=c_sem)
            q, p, x, y = z4[..., :d], z4[..., d : 2 * d], z4[..., 2 * d : 3 * d], z4[..., 3 * d :]
            q, p, s, ds, c_sem = self._dissipate_and_pack(q, p, s, at, c_sem, apply_dissipation, evolve_sem)  # noqa: E501
            y = self._metric_dissipate(x, y, self.dt, s) if apply_dissipation else y
            z4 = torch.cat([q, p, x, y], dim=-1)
            zs.append(torch.cat([q, p, s, c_sem], -1) if c_sem is not None else torch.cat([q, p, s], -1))  # noqa: E501
            dss.append(ds)
        return torch.stack(zs, dim=1), torch.stack(dss, dim=1)

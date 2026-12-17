"""Symplectic Phase-Space Dynamics (HamJEPA) with Verlet, Tao-4d, U(1) Gauge & c_sem."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from jepa_core.dynamics import semantic_channel as sc
from jepa_core.dynamics import symplectic_nets as sn
from jepa_core.dynamics.symplectic_nets import PotentialNet
from jepa_core.dynamics.tao_symplectic import FullSPDMetricNet, GaugeConnectionNet, tao_step_4d
from jepa_core.registry import PREDICTORS


@PREDICTORS.register("symplectic")
class SymplecticPredictor(nn.Module):
    """Port-Hamiltonian Leapfrog / Tao-4d integrator with c_sem channel & cold-start EMA depth."""

    def __init__(
        self, latent_dim: int, act_dim: int, dt: float = 0.1, k_max: int = 4,
        hidden_dim: int = 48, nonlinear_act: bool = False, dissipative: bool = True,
        jump_gate: bool = False, anisotropic_mass: bool = True, integrator: str = "verlet",
        tao_omega: float = 10.0, use_gauge: bool = False, sem_dim: int = 0,
    ) -> None:
        super().__init__()
        if latent_dim % 2 != 0 or integrator not in ("verlet", "tao"):
            raise ValueError(f"Invalid latent_dim={latent_dim} or integrator={integrator}")
        self.q_dim, self.dt, self.k_max, self.sem_dim = latent_dim // 2, dt, k_max, sem_dim
        self.dissipative, self.anisotropic_mass, self.integrator, self.tao_omega = dissipative, anisotropic_mass, integrator, tao_omega  # noqa: E501
        self.potential = PotentialNet(self.q_dim, act_dim, hidden_dim, nonlinear_act)
        self.mass = sn.MassNet(self.q_dim) if (anisotropic_mass and integrator == "verlet") else None  # noqa: E501
        self.full_mass = FullSPDMetricNet(self.q_dim) if integrator == "tao" else None
        self.gauge = GaugeConnectionNet(self.q_dim) if (use_gauge and integrator == "tao") else None
        self.dissipation = sn.DissipationNet(self.q_dim) if dissipative else None
        self.jump = sn.JumpGateNet(self.q_dim, act_dim) if jump_gate else None
        self.sem = sc.SemanticTransitionNet(sem_dim, self.q_dim, act_dim, hidden_dim) if sem_dim > 0 else None  # noqa: E501
        self._surp_ema: torch.Tensor
        self._surp_var: torch.Tensor
        self._surp_init: torch.Tensor
        self.register_buffer("_surp_ema", torch.tensor(0.0))
        self.register_buffer("_surp_var", torch.tensor(1e-2))
        self.register_buffer("_surp_init", torch.tensor(False))

    def _pot_fn(self, c: torch.Tensor | None) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:  # noqa: E501
        if c is None or self.sem is None:
            return self.potential
        sem_net = self.sem
        return lambda qq, aa: self.potential(qq, aa) + sem_net.pot_bias(qq, c)

    def _grad_h_q(self, q: torch.Tensor, p: torch.Tensor, a: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:  # noqa: E501
        return sn.verlet_grad_h_q(self._pot_fn(c), self.mass if self.anisotropic_mass else None, q, p, a)  # noqa: E501

    def inv_mass(self, q: torch.Tensor) -> torch.Tensor:
        if self.integrator == "tao" and self.full_mass is not None:
            return torch.diagonal(self.full_mass(q), dim1=-2, dim2=-1)
        return self.mass(q) if (self.anisotropic_mass and self.mass is not None) else torch.ones_like(q)  # noqa: E501

    def dissipation_rate(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.dissipation(q, p) if (self.dissipative and self.dissipation is not None) else torch.zeros_like(p)  # noqa: E501

    def _tao_damp(self, q: torch.Tensor, p: torch.Tensor, dt_eff: float) -> torch.Tensor:
        assert self.full_mass is not None
        pi = p - self.gauge(q) if self.gauge is not None else p
        return sc.metric_midpoint_dissipate(q, p, self.full_mass(q), self.dissipation_rate(q, pi), dt_eff, self.gauge)  # noqa: E501

    def adaptive_steps(self, surprise: torch.Tensor | float | None, update: bool | None = None) -> int:  # noqa: E501
        return sc.ema_adaptive_depth(surprise, self.k_max, self._surp_ema, self._surp_var, self._surp_init, update=self.training if update is None else update)  # noqa: E501

    def step_4d(self, z4: torch.Tensor, a: torch.Tensor, sub_dt: float | None = None, c_sem: torch.Tensor | None = None) -> torch.Tensor:  # noqa: E501
        assert self.full_mass is not None
        return tao_step_4d(z4, a, self.dt if sub_dt is None else sub_dt, self._pot_fn(c_sem), self.full_mass, self.tao_omega, gauge_fn=self.gauge)  # noqa: E501

    def _tao_advance(self, z4: torch.Tensor, a: torch.Tensor, dt_eff: float, k: int,
                     c: torch.Tensor | None, damp: bool) -> torch.Tensor:
        d = self.q_dim
        for _ in range(k):
            z4 = self.step_4d(z4, a, sub_dt=dt_eff / k, c_sem=c)
        if not (self.dissipative and damp):
            return z4
        q, p, x, y = z4[..., :d], z4[..., d : 2 * d], z4[..., 2 * d : 3 * d], z4[..., 3 * d :]
        return torch.cat([q, self._tao_damp(q, p, dt_eff), x, self._tao_damp(x, y, dt_eff)], -1)

    def step(self, z: torch.Tensor, a: torch.Tensor, surprise: torch.Tensor | float | None = None,
             apply_dissipation: bool = True, dt_override: float | None = None) -> torch.Tensor:
        d, dt_eff, k = self.q_dim, (self.dt if dt_override is None else dt_override), self.adaptive_steps(surprise)  # noqa: E501
        q, p = z[..., :d], z[..., d : 2 * d]
        c = z[..., 2 * d :] if (self.sem is not None and z.size(-1) > 2 * d) else None
        if self.integrator == "tao":
            z4 = self._tao_advance(torch.cat([q, p, q, p], -1), a, dt_eff, k, c, apply_dissipation)
            q, p = z4[..., :d], z4[..., d : 2 * d]
        else:
            mass_net, pfn, sub_dt = (self.mass if self.anisotropic_mass else None), self._pot_fn(c), dt_eff / k  # noqa: E501
            for _ in range(k):
                p_h, m_q = sn.verlet_coriolis_half(pfn, mass_net, q, p, a, sub_dt)
                p_h = p_h * torch.exp(-self.dissipation_rate(q, p_h) * sub_dt) if (self.dissipative and apply_dissipation) else p_h  # noqa: E501
                q = q + sub_dt * self.inv_mass(q + 0.5 * sub_dt * m_q * p_h) * p_h
                p = p_h - 0.5 * sub_dt * self._grad_h_q(q, p_h, a, c)
        out = torch.cat([q, p], -1)
        out = out + self.jump(q, p, a) if (self.jump and apply_dissipation) else out
        return torch.cat([out, self.sem.step_sem(c, a)], -1) if (c is not None and self.sem is not None) else out  # noqa: E501

    def cycle_residual(self, z: torch.Tensor, a: torch.Tensor, surprise: torch.Tensor | None = None) -> torch.Tensor:  # noqa: E501
        d, z_qp = self.q_dim, z[..., : 2 * self.q_dim]
        c = z[..., 2 * d :] if z.size(-1) > 2 * d else None
        if self.integrator == "tao":
            zf = self.step_4d(torch.cat([z_qp, z_qp], -1), a, c_sem=c)
            if self.gauge is not None:
                return (self.step_4d(zf, a, sub_dt=-self.dt, c_sem=c)[..., : 2 * d] - z_qp).square().mean(-1)  # noqa: E501
            zb = self.step_4d(torch.cat([zf[..., :d], -zf[..., d : 2 * d], zf[..., 2 * d : 3 * d], -zf[..., 3 * d :]], -1), a, c_sem=c)  # noqa: E501
            return (torch.cat([zb[..., :d], -zb[..., d : 2 * d]], -1) - z_qp).square().mean(-1)
        zf = self.step(z, a, surprise=surprise, apply_dissipation=False)
        zr = torch.cat([zf[..., :d], -zf[..., d : 2 * d]] + ([c] if c is not None else []), -1)
        zb = self.step(zr, a, surprise, False)
        return (torch.cat([zb[..., :d], -zb[..., d : 2 * d]], -1) - z_qp).square().mean(-1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor, surprise: torch.Tensor | None = None) -> torch.Tensor:  # noqa: E501
        d, zs = self.q_dim, []
        if self.integrator == "tao":
            c = z0[..., 2 * d :] if (self.sem is not None and z0.size(-1) > 2 * d) else None
            z4 = torch.cat([z0[..., : 2 * d], z0[..., : 2 * d]], -1)
            for t in range(actions.size(1)):
                z4 = self._tao_advance(z4, actions[:, t], self.dt, self.adaptive_steps(surprise), c, True)  # noqa: E501
                if self.jump is not None:
                    dz = self.jump(z4[..., :d], z4[..., d : 2 * d], actions[:, t])
                    z4 = z4 + torch.cat([dz, dz], dim=-1)
                c = self.sem.step_sem(c, actions[:, t]) if (c is not None and self.sem is not None) else None  # noqa: E501
                zs.append(torch.cat([z4[..., : 2 * d], c], -1) if c is not None else z4[..., : 2 * d])  # noqa: E501
            return torch.stack(zs, dim=1)
        z = z0
        for t in range(actions.size(1)):
            z = self.step(z, actions[:, t], surprise=surprise)
            zs.append(z)
        return torch.stack(zs, dim=1)

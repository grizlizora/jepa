"""Pure-PyTorch 7-DoF coupled robot arm + Hunt-Crossley compliant grasping world."""

from __future__ import annotations

import torch


def _rodrigues(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 Rodrigues rotation matrix for fixed unit axis [3] and angle [B]."""
    b = angle.size(0)
    c, s = angle.cos(), angle.sin()
    kx, ky, kz = axis[0], axis[1], axis[2]
    z = torch.zeros_like(c)
    k_mat = torch.stack([
        torch.stack([z, -kz * torch.ones_like(c), ky * torch.ones_like(c)], dim=-1),
        torch.stack([kz * torch.ones_like(c), z, -kx * torch.ones_like(c)], dim=-1),
        torch.stack([-ky * torch.ones_like(c), kx * torch.ones_like(c), z], dim=-1),
    ], dim=-2)
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype).expand(b, 3, 3)
    return eye + s[:, None, None] * k_mat + (1.0 - c)[:, None, None] * (k_mat @ k_mat)


class Arm7DoFGraspWorld:
    """7-DoF articulated manipulator with coupled M(q), gravity, Coriolis & Hunt-Crossley grasp."""

    def __init__(self, dt: float = 0.04) -> None:
        self.dt = dt
        self.lengths = (0.22, 0.25, 0.22, 0.20, 0.16, 0.12, 0.10)
        self.masses = (1.5, 1.4, 1.2, 1.0, 0.8, 0.6, 0.5)
        self.axes = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                     (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def fk_and_jacobians(
        self, q: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Return (link_pos [B,7,3], link_jacobians list of [B,3,7], ee_pos [B,3])."""
        b, dev, dt = q.size(0), q.device, q.dtype
        rot = torch.eye(3, device=dev, dtype=dt).expand(b, 3, 3)
        pos = torch.zeros(b, 3, device=dev, dtype=dt)
        pos[:, 2] = 0.35
        origins, w_axes, link_pos = [], [], []
        for i in range(7):
            loc_ax = torch.tensor(self.axes[i], device=dev, dtype=dt)
            w_ax = (rot @ loc_ax.view(3, 1)).squeeze(-1)
            origins.append(pos)
            w_axes.append(w_ax)
            rot = rot @ _rodrigues(loc_ax, q[:, i])
            offset = rot[:, :, 2] * self.lengths[i]
            link_pos.append(pos + 0.5 * offset)
            pos = pos + offset
        jacs: list[torch.Tensor] = []
        for i, pt in enumerate([*link_pos, pos]):
            lim = min(i, 6)
            cols = [
                torch.linalg.cross(w_axes[j], pt - origins[j], dim=-1)
                if j <= lim else torch.zeros(b, 3, device=dev, dtype=dt)
                for j in range(7)
            ]
            jacs.append(torch.stack(cols, dim=-1))
        return torch.stack(link_pos, dim=1), jacs, pos

    def mass_matrix(self, q: torch.Tensor, payload_mass: float = 0.5) -> torch.Tensor:
        """Coupled SPD joint inertia M(q) = sum_i m_i J_i^T J_i + payload J_ee^T J_ee + eps I."""
        _, jacs, _ = self.fk_and_jacobians(q)
        b, dev, dt = q.size(0), q.device, q.dtype
        m_mat = torch.eye(7, device=dev, dtype=dt).expand(b, 7, 7) * 0.65
        for i, m_i in enumerate(self.masses):
            m_mat = m_mat + m_i * (jacs[i].transpose(-1, -2) @ jacs[i])
        if payload_mass > 0.0:
            m_mat = m_mat + payload_mass * (jacs[-1].transpose(-1, -2) @ jacs[-1])
        return m_mat

    def _dynamics_rhs(
        self, q: torch.Tensor, dq: torch.Tensor, torque: torch.Tensor,
        friction: float, payload_mass: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, jacs, ee_pos = self.fk_and_jacobians(q)
        ee_jac = jacs[-1]
        m_mat = self.mass_matrix(q, payload_mass)
        g_trq = sum((m_i * 9.81) * jacs[i][:, 2, :] for i, m_i in enumerate(self.masses))
        g_trq = g_trq + (payload_mass * 9.81) * ee_jac[:, 2, :]
        # Full Euler-Lagrange Coriolis: C(q, dq)dq = M_dot(q)dq - 0.5 * grad_q(dq^T M(q) dq)
        eps, dq_n = 1e-3, dq.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        m_plus = self.mass_matrix(q + eps * dq / dq_n, payload_mass)
        mdot_dq = ((m_plus - m_mat) / eps @ dq.unsqueeze(-1)).squeeze(-1) * dq_n
        with torch.enable_grad():
            qr, dqd = q.detach().requires_grad_(True), dq.detach()
            k_e = 0.5 * torch.einsum("bi,bij,bj->b", dqd, self.mass_matrix(qr, payload_mass), dqd)
            coriolis = mdot_dq - torch.autograd.grad(k_e.sum(), qr)[0].detach()
        pen = (0.05 - ee_pos[:, 2]).clamp_min(0.0)
        ee_vel = (ee_jac @ dq.unsqueeze(-1)).squeeze(-1)
        f_n = 120.0 * pen.pow(1.5) * (1.0 + 2.0 * (-ee_vel[:, 2]).clamp_min(0.0))
        f_t = -friction * f_n.unsqueeze(-1) * torch.tanh(ee_vel[:, :2] / 0.05)
        c_trq = (ee_jac.transpose(-1, -2) @ torch.cat([f_t, f_n.unsqueeze(-1)], -1).unsqueeze(-1)).squeeze(-1)  # noqa: E501
        rhs = torque.clamp(-14.0, 14.0) - g_trq - coriolis + c_trq - (0.15 + 0.45 * friction) * dq
        return m_mat, rhs

    def step(
        self, state: torch.Tensor, torque: torch.Tensor,
        friction: float = 0.8, payload_mass: float = 0.5,
    ) -> torch.Tensor:
        """Advance 14D state [q(7), dq(7)] by dt using 2 semi-implicit sub-steps."""
        q, dq = state[..., :7], state[..., 7:14]
        h = 0.5 * self.dt
        for _ in range(2):
            m_mat, rhs = self._dynamics_rhs(q, dq, torque, friction, payload_mass)
            ddq = torch.linalg.solve(m_mat, rhs.unsqueeze(-1)).squeeze(-1).clamp(-25.0, 25.0)
            dq = dq + h * ddq
            q = q + h * dq
        return torch.cat([q, dq], dim=-1)

    def rollout(
        self, batch_size: int, horizon: int = 20, seed: int = 42,
        device: torch.device | None = None, fault_step: int | None = None,
        friction_fault: float = 0.08, payload_fault: float = 1.6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate continuous OU-noise torque rollouts [B, T+1, 14] and [B, T, 7]."""
        dev = device or torch.device("cpu")
        gen = torch.Generator("cpu").manual_seed(seed)
        q0 = (torch.rand(batch_size, 7, generator=gen) * 1.4 - 0.7).to(dev)
        dq0 = (torch.randn(batch_size, 7, generator=gen) * 0.25).to(dev)
        s = torch.cat([q0, dq0], dim=-1)
        ou = torch.zeros(batch_size, 7, device=dev)
        states, acts = [s], []
        for t in range(horizon):
            noise = torch.randn(batch_size, 7, generator=gen).to(dev)
            ou = (0.75 * ou + 2.2 * noise).clamp(-10.0, 10.0)
            fric = friction_fault if (fault_step is not None and t >= fault_step) else 0.8
            mass = payload_fault if (fault_step is not None and t >= fault_step) else 0.5
            s = self.step(s, ou, friction=fric, payload_mass=mass)
            states.append(s)
            acts.append(ou)
        return torch.stack(states, dim=1), torch.stack(acts, dim=1)

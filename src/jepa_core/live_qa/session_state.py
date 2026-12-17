"""Initial state, goal error, belief filter, ACI verdict & GENERIC helpers for WorldSession."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.dynamics import GenericEntropyStep, update_conformal_tau
from jepa_core.live_qa.session_ops import SessionBundle


def ridge_probe(z: torch.Tensor, target: torch.Tensor, reg: float = 1e-1) -> torch.Tensor:
    zf = z.detach().reshape(-1, z.size(-1)).float().cpu()
    zf1 = torch.cat([zf, torch.ones(zf.size(0), 1)], dim=-1)
    tf = target.detach().reshape(-1, target.size(-1)).float().cpu()
    return torch.linalg.solve(zf1.T @ zf1 + reg * torch.eye(zf1.size(1)), zf1.T @ tf).to(z.device)


def probe_raw_action_safety(
    b: SessionBundle, state: torch.Tensor, z0: torch.Tensor, act: torch.Tensor,
    fault_id: str | None, last_surp: float, c_sem: torch.Tensor | None,
) -> tuple[float, bool]:
    """Roll out raw action through Symplectic+CoW+SDF and shadow physics for telemetry."""
    from jepa_core.live_qa.session_ops import is_state_unsafe, step_world_phys, symp_step_mech

    zn, wmax, sim_st, phys_bad = z0, torch.tensor(-1e9, device=z0.device), state, False
    for _ in range(5):
        zn = symp_step_mech(b, zn, act, c_sem) + b.cow(torch.cat([zn, act], -1), last_surp)
        wmax = torch.maximum(wmax, b.sdf(zn).max())
        sim_st = step_world_phys(sim_st, act, fault_id, b)
        phys_bad = phys_bad or is_state_unsafe(sim_st, b)
    return float(wmax.item()), phys_bad


def train_entropy_step(ent: GenericEntropyStep, z_tr: torch.Tensor, acts: torch.Tensor) -> None:
    """Train GenericEntropyStep dynamics + dissipation + U(s) on encoded trajectories."""
    opt_e = torch.optim.Adam(ent.parameters(), lr=8e-3)
    s0 = torch.zeros_like(z_tr[:, :-1, :1])
    c0 = torch.zeros(*z_tr[:, :-1].shape[:-1], ent.sem_dim, device=z_tr.device, dtype=z_tr.dtype)
    z_in = torch.cat([z_tr[:, :-1], s0, c0], dim=-1) if ent.sem_dim > 0 else torch.cat([z_tr[:, :-1], s0], dim=-1)  # noqa: E501
    lat = z_tr.size(-1)
    for _ in range(25):
        opt_e.zero_grad()
        z_out, _ = ent.step(z_in, acts, sub_steps=2)
        F.mse_loss(z_out[..., :lat], z_tr[:, 1:]).backward()
        opt_e.step()


def initial_world_state(world_name: str, b: SessionBundle, dev: torch.device) -> torch.Tensor:
    if b.arm is not None:
        st = torch.zeros(1, 14, device=dev)
        st[0, :7] = torch.tensor([0.2, -0.3, 0.1, -0.4, 0.1, 0.2, 0.0], device=dev)
        return st
    if b.c3d is not None:
        st = torch.zeros(1, 13, device=dev)
        st[0, :4] = torch.tensor([-0.35, -0.30, b.c3d.half, 1.0], device=dev)
        return st
    if b.vis is not None:
        return torch.tensor([[0.10, 0.0, 0.0, 0.0]], device=dev)
    return torch.tensor([[0.38 if world_name == "two_room" else 0.15, -0.35, 0.0, 0.0]], device=dev)


def compute_goal_err(
    st: torch.Tensor, b: SessionBundle, goal_xy: list[float] | None,
    goal_xyz: list[float] | None, goal_q: list[float] | None,
) -> float:
    dev = st.device
    if b.arm is not None and goal_q is not None:
        return float((st[:, :7] - torch.tensor([goal_q[:7]], device=dev)).norm().item())
    if b.arm is not None and goal_xyz is not None:
        return float((b.arm.fk_and_jacobians(st[:, :7])[2] - torch.tensor([goal_xyz[:3]], device=dev)).norm().item())  # noqa: E501
    return float((st[:, :2] - torch.tensor([(goal_xy or [0.4, 0.4])[:2]], device=dev)).norm().item())  # noqa: E501


def advance_entropy(
    b: SessionBundle, zt: torch.Tensor, act: torch.Tensor,
    entropy_s: float, e0: float | None, c_sem: torch.Tensor | None = None,
) -> tuple[float, float, float, float | None]:
    """Step GENERIC entropy coordinate s at exact index 2*q_dim (safe with sem_dim > 0)."""
    if b.entropy_step is None:
        return entropy_s, 0.0, 0.0, e0
    s_idx = 2 * b.symp.q_dim
    parts = [zt[..., :s_idx], torch.tensor([[entropy_s]], device=zt.device, dtype=zt.dtype)]
    if b.entropy_step.sem_dim > 0:
        parts.append(c_sem if c_sem is not None else torch.zeros(1, b.entropy_step.sem_dim, device=zt.device, dtype=zt.dtype))  # noqa: E501
    z_e = torch.cat(parts, dim=-1)
    ref_e0 = float(b.entropy_step.energy(z_e, act).item()) if e0 is None else e0
    z_e1, ds = b.entropy_step.step(z_e, act)
    drift = abs(float(b.entropy_step.energy(z_e1, act).item()) - ref_e0)
    return float(z_e1[0, s_idx].item()), float(ds.item()), drift, ref_e0


def encode_session_obs(
    b: SessionBundle, st: torch.Tensor, hist: list[torch.Tensor],
    fault_id: str | None, prev_st: torch.Tensor | None = None,
) -> torch.Tensor:
    if b.vis is None:
        return b.enc(st.unsqueeze(1))[1][:, 0]
    occ = (0, 1) if fault_id == "OCCLUSION" else None
    use_p2 = prev_st is None and len(hist) >= 2 and torch.equal(st, hist[-1])
    prv = (hist[-2] if use_p2 else hist[-1]) if prev_st is None else prev_st
    imgs = b.vis.render(torch.cat([prv, st], 0).unsqueeze(0), occlusion_frames=occ)
    return b.enc(torch.cat([imgs[:, 0], imgs[:, 1]], 1).unsqueeze(1))[1][:, 0]


def apply_strict_cow_aci(
    b: SessionBundle, zt: torch.Tensor, act: torch.Tensor, zp: torch.Tensor, zr: torch.Tensor,
    step_idx: int, last_surp: float, step_viol: bool, init_tau: float,
) -> tuple[float, float]:
    za, base_surp = torch.cat([zt, act], -1), float((zr - zp).norm().item())
    new_surp = max(base_surp, 0.7 * last_surp) if step_idx > 0 else base_surp
    if base_surp <= b.cow.tau_enter:
        b.cow.record_anchor(za, zr - zp)
    cow_err, _ = b.cow.guarded_adapt_step(za, zr - zp, new_surp, lr=0.08)
    new_tau = update_conformal_tau(b.tau_max, violated=step_viol, alpha=0.05, gamma=0.02)
    b.tau_max = max(init_tau - 0.35, min(init_tau + 0.35, new_tau))
    return new_surp, cow_err


def arm_ik_goal(arm: object, goal_xyz: list[float], dev: torch.device) -> torch.Tensor:
    """Solve 12-step damped-Jacobian IK from target EE xyz -> 7-DoF joint angles q."""
    from jepa_core.worlds import Arm7DoFGraspWorld

    assert isinstance(arm, Arm7DoFGraspWorld)
    tgt = torch.tensor([(goal_xyz + [0.6, 0.0, 0.7])[:3]], device=dev, dtype=torch.float32)
    q = torch.tensor([[0.2, -0.3, 0.1, -0.4, 0.1, 0.2, 0.0]], device=dev, dtype=torch.float32)
    eye3 = 0.05 * torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)
    for _ in range(12):
        _, jacs, ee = arm.fk_and_jacobians(q)
        j_ee = jacs[-1]
        dq = torch.linalg.solve(j_ee @ j_ee.transpose(-1, -2) + eye3, (tgt - ee).unsqueeze(-1))
        q = (q + 0.65 * (j_ee.transpose(-1, -2) @ dq).squeeze(-1)).clamp(-1.8, 1.8)
    return q[0]

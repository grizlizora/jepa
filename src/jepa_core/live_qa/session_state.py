"""Initial state, goal error, and GENERIC entropy tracking helpers for WorldSession."""

from __future__ import annotations

import torch

from jepa_core.live_qa.session_ops import SessionBundle


def initial_world_state(world_name: str, b: SessionBundle, dev: torch.device) -> torch.Tensor:
    """Return canonical initial physical state tensor for the selected world."""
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
    x0 = 0.38 if world_name == "two_room" else 0.15
    return torch.tensor([[x0, -0.35, 0.0, 0.0]], device=dev)


def compute_goal_err(
    st: torch.Tensor, b: SessionBundle, goal_xy: list[float] | None,
    goal_xyz: list[float] | None, goal_q: list[float] | None,
) -> float:
    """Compute world-appropriate physical goal error."""
    dev = st.device
    if b.arm is not None and goal_q is not None:
        return float((st[:, :7] - torch.tensor([goal_q[:7]], device=dev)).norm().item())
    if b.arm is not None and goal_xyz is not None:
        ee = b.arm.fk_and_jacobians(st[:, :7])[2]
        return float((ee - torch.tensor([goal_xyz[:3]], device=dev)).norm().item())
    g2 = (goal_xy or [0.4, 0.4])[:2]
    return float((st[:, :2] - torch.tensor([g2], device=dev)).norm().item())


def advance_entropy(
    b: SessionBundle, zt: torch.Tensor, act: torch.Tensor,
    entropy_s: float, e0: float | None,
) -> tuple[float, float, float, float | None]:
    """Step GENERIC entropy coordinate s and return (entropy_s, last_ds, energy_drift, e0)."""
    if b.entropy_step is None:
        return entropy_s, 0.0, 0.0, e0
    z_e = torch.cat([zt, torch.tensor([[entropy_s]], device=zt.device)], dim=-1)
    ref_e0 = float(b.entropy_step.energy(z_e, act).item()) if e0 is None else e0
    z_e1, ds = b.entropy_step.step(z_e, act)
    drift = abs(float(b.entropy_step.energy(z_e1, act).item()) - ref_e0)
    return float(z_e1[0, -1].item()), float(ds.item()), drift, ref_e0

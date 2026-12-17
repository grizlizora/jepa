"""Session bundle container, physics wrappers, and O(A) latent MPC action selector."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from jepa_core import worlds as wr
from jepa_core.dynamics import CoWFastLinear, GenericEntropyStep, SymplecticPredictor, ViabilitySDF


@dataclass
class SessionBundle:
    """Trained models, conformal threshold, and underlying world handles."""

    c3d: wr.Cube3DPushWorld | None
    vis: wr.VisualToyWorld | None
    maze: wr.TwoRoomMaze | None
    enc: torch.nn.Module
    symp: SymplecticPredictor
    sdf: ViabilitySDF
    cow: CoWFastLinear
    probe_xy: torch.Tensor
    probe_q: torch.Tensor | None
    tau_max: float
    act_dim: int
    arm: wr.Arm7DoFGraspWorld | None = None
    entropy_step: GenericEntropyStep | None = None
    action_bound: float = 1.0
    integrator: str = "verlet"


def apply_probe(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(*z.shape[:-1], 1, device=z.device, dtype=torch.float32)
    return torch.cat([z.float(), ones], dim=-1) @ w


def step_world_phys(
    st: torch.Tensor, act: torch.Tensor, fault_id: str | None, b: SessionBundle
) -> torch.Tensor:
    """Apply world physics step with active domain fault injection."""
    cur = st.clone()
    if fault_id == "IMPULSE_NOISE":
        cur[:, -2:] = cur[:, -2:] + 0.15
    if b.arm is not None:
        fric = 0.08 if fault_id == "FRICTION_SHIFT" else 0.8
        mass = 1.6 if fault_id == "FRICTION_SHIFT" else 0.5
        return b.arm.step(cur, act, friction=fric, payload_mass=mass)
    if b.c3d is not None:
        return b.c3d.step(cur, act * (0.45 if fault_id == "FRICTION_SHIFT" else 1.0))
    fric = 0.05 if fault_id == "FRICTION_SHIFT" else 0.8
    phys = b.vis.phys if b.vis is not None else b.maze
    assert phys is not None
    nxt = phys.step(cur, act, friction=fric)
    if fault_id == "FRICTION_SHIFT":
        nxt = nxt.clone()
        nxt[:, 2:4] = nxt[:, 2:4] + 0.35 * act.clamp(-1.0, 1.0)
    return nxt


def is_state_unsafe(st: torch.Tensor, b: SessionBundle) -> bool:
    if b.arm is not None:
        _, _, ee = b.arm.fk_and_jacobians(st[:, :7])
        return bool((ee[:, 2] < 0.03).any().item() or (st[:, :7].abs().max() > 2.2).item())
    if b.c3d is not None:
        return bool((b.c3d.signed_distance(st) > 0.0).any().item())
    phys = b.vis.phys if b.vis is not None else b.maze
    assert phys is not None
    return bool((phys.signed_distance(st) > 0.0).any().item())


def _encode_goal(
    b: SessionBundle, goal_xy: list[float] | None, goal_yaw: float, dev: torch.device,
    goal_xyz: list[float] | None = None, goal_q: list[float] | None = None,
) -> torch.Tensor:
    if b.arm is not None:
        gs = torch.zeros(1, 1, 14, device=dev)
        if goal_q is not None:
            q_t = torch.tensor(goal_q[:7], device=dev, dtype=torch.float32)
            gs[0, 0, : q_t.numel()] = q_t
        elif goal_xyz is not None:
            gx, gy, gz = (goal_xyz + [0.6, 0.0, 0.7])[:3]
            gs[0, 0, :3] = torch.tensor([gx, gy, gz - 0.7], device=dev).clamp(-1.2, 1.2)
        return b.enc(gs)[1][:, 0]
    g2 = goal_xy if goal_xy is not None else [0.40, 0.40]
    if b.c3d is not None:
        gs = torch.zeros(1, 1, 13, device=dev)
        gs[0, 0, :2] = torch.tensor(g2[:2], device=dev)
        gs[0, 0, 2] = b.c3d.half
        gs[0, 0, 3:7] = wr.quat_exp(torch.tensor([[0.0, 0.0, goal_yaw]], device=dev))[0]
        return b.enc(gs)[1][:, 0]
    gs = torch.zeros(1, 1, 4, device=dev)
    gs[0, 0, :2] = torch.tensor(g2[:2], device=dev)
    if b.vis is not None:
        imgs = b.vis.render(torch.cat([gs, gs], dim=1))
        return b.enc(torch.cat([imgs[:, 0], imgs[:, 1]], dim=1).unsqueeze(1))[1][:, 0]
    return b.enc(gs)[1][:, 0]


def select_safe_action(
    zt: torch.Tensor, b: SessionBundle, goal_xy: list[float] | None, goal_yaw: float,
    last_err: float, z_goal: torch.Tensor | None = None,
    goal_xyz: list[float] | None = None, goal_q: list[float] | None = None,
) -> torch.Tensor:
    """Pure latent shielded MPC (Cartesian grid for A<=3, O(A) CEM shooting for A>3)."""
    dev = zt.device
    zg = _encode_goal(b, goal_xy, goal_yaw, dev, goal_xyz, goal_q) if z_goal is None else z_goal
    q_dim = zt.size(-1) // 2
    if b.act_dim <= 3:
        pts = torch.tensor([-1.0, 0.0, 1.0], device=dev)
        axes = [pts, pts, torch.tensor([-0.6, 0.0, 0.6], device=dev)] if b.act_dim == 3 else [pts, pts]  # noqa: E501
        cands = torch.stack(list(torch.meshgrid(*axes, indexing="ij")), dim=-1).reshape(-1, b.act_dim)  # noqa: E501
        rounds = 1
    else:
        cands = (torch.rand(48, b.act_dim, device=dev) * 2.0 - 1.0) * b.action_bound
        rounds = 2
    best_a = cands[0:1]
    for r in range(rounds):
        zn, wm = zt.expand(cands.size(0), -1), torch.full((cands.size(0),), -1e9, device=dev)
        for _ in range(7 if b.c3d is not None else (4 if b.arm is not None else 5)):
            zn = b.symp.step(zn, cands) + b.cow(torch.cat([zn, cands], dim=-1), surprise=last_err)
            wm = torch.maximum(wm, b.sdf(zn))
        err = (zn[:, :q_dim] - zg[:, :q_dim]).norm(dim=-1) + 0.25 * (zn - zg).norm(dim=-1)
        safe = ViabilitySDF.is_safe(wm, b.tau_max)
        pick = torch.where(safe.any(), err.masked_fill(~safe, float("inf")), err + 40.0 * torch.relu(wm - b.tau_max))  # noqa: E501
        best_a = cands[pick.argmin()].unsqueeze(0)
        if r + 1 < rounds:
            elite = cands[pick.topk(8, largest=False).indices]
            std = elite.std(dim=0, unbiased=False).clamp_min(0.15)
            cands = (elite.mean(0) + std * torch.randn_like(cands)).clamp(-b.action_bound, b.action_bound)  # noqa: E501
    return best_a

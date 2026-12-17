"""Session bundle container, physics wrappers, IK goal encoder & O(A) latent MPC selector."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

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
    return torch.cat([z.float(), torch.ones(*z.shape[:-1], 1, device=z.device)], dim=-1) @ w
def step_world_phys(st: torch.Tensor, act: torch.Tensor, fault_id: str | None, b: SessionBundle) -> torch.Tensor:  # noqa: E501
    cur = st.clone()
    if fault_id == "IMPULSE_NOISE":
        cur[:, -2:] = cur[:, -2:] + 0.15
    if b.arm is not None:
        return b.arm.step(cur, act, friction=0.08 if fault_id == "FRICTION_SHIFT" else 0.8, payload_mass=1.6 if fault_id == "FRICTION_SHIFT" else 0.5)  # noqa: E501
    if b.c3d is not None:
        return b.c3d.step(cur, act * (0.45 if fault_id == "FRICTION_SHIFT" else 1.0))
    phys = b.vis.phys if b.vis is not None else b.maze
    assert phys is not None
    nxt = phys.step(cur, act, friction=0.05 if fault_id == "FRICTION_SHIFT" else 0.8)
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
    from jepa_core.live_qa.session_state import arm_ik_goal
    if b.arm is not None:
        gs = torch.zeros(1, 1, 14, device=dev)
        if goal_q is not None:
            q_t = torch.tensor(goal_q[:7], device=dev, dtype=torch.float32)
            gs[0, 0, : q_t.numel()] = q_t
        elif goal_xyz is not None:
            gs[0, 0, :7] = arm_ik_goal(b.arm, goal_xyz, dev)
        return b.enc(gs)[1][:, 0]
    g2 = goal_xy if goal_xy is not None else [0.40, 0.40]
    if b.c3d is not None:
        gs = torch.zeros(1, 1, 13, device=dev)
        gs[0, 0, :2], gs[0, 0, 2] = torch.tensor(g2[:2], device=dev), b.c3d.half
        gs[0, 0, 3:7] = wr.quat_exp(torch.tensor([[0.0, 0.0, goal_yaw]], device=dev))[0]
        return b.enc(gs)[1][:, 0]
    gs = torch.zeros(1, 1, 4, device=dev)
    gs[0, 0, :2] = torch.tensor(g2[:2], device=dev)
    if b.vis is not None:
        imgs = b.vis.render(torch.cat([gs, gs], dim=1))
        return b.enc(torch.cat([imgs[:, 0], imgs[:, 1]], dim=1).unsqueeze(1))[1][:, 0]
    return b.enc(gs)[1][:, 0]

def symp_step_mech(b: SessionBundle, zn: torch.Tensor, act: torch.Tensor, c_sem: torch.Tensor | None) -> torch.Tensor:  # noqa: E501
    lat = 2 * b.symp.q_dim
    if c_sem is not None and b.symp.sem is not None:
        ce = c_sem.expand(zn.size(0), -1) if zn.ndim == 2 else c_sem.view(1, 1, -1).expand(zn.size(0), zn.size(1), -1)  # noqa: E501
        return b.symp.step(torch.cat([zn, ce], dim=-1), act)[..., :lat]
    return b.symp.step(zn, act)

def select_safe_action(zt: torch.Tensor, b: SessionBundle, goal_xy: list[float] | None, goal_yaw: float, last_err: float, z_goal: torch.Tensor | None = None, goal_xyz: list[float] | None = None, goal_q: list[float] | None = None, c_sem: torch.Tensor | None = None, tau_override: float | None = None) -> torch.Tensor:  # noqa: E501
    """Pure latent shielded MPC scaled by action_bound & dt with CoW + SDF barrier fallback."""
    dev, ab, lat, q_dim = zt.device, b.action_bound, 2 * b.symp.q_dim, b.symp.q_dim
    tau_eff = b.tau_max if tau_override is None else tau_override
    zg = _encode_goal(b, goal_xy, goal_yaw, dev, goal_xyz, goal_q) if z_goal is None else z_goal
    horizon = max(4, min(8, int(round(0.50 / max(b.symp.dt, 0.01)))))
    if b.act_dim <= 3:
        pts = torch.tensor([-1.0, 0.0, 1.0], device=dev) * ab
        axes = [pts, pts, torch.tensor([-0.6, 0.0, 0.6], device=dev) * ab] if b.act_dim == 3 else [pts, pts]  # noqa: E501
        cands = torch.stack(list(torch.meshgrid(*axes, indexing="ij")), dim=-1).reshape(-1, b.act_dim)  # noqa: E501
        zn, wm = zt.expand(cands.size(0), -1), torch.full((cands.size(0),), -1e9, device=dev)
        for _ in range(horizon):
            zn = symp_step_mech(b, zn, cands, c_sem) + b.cow(torch.cat([zn, cands], -1), surprise=last_err)  # noqa: E501
            wm = torch.maximum(wm, b.sdf(zn))
        err = (zn[:, :q_dim] - zg[:, :q_dim]).norm(dim=-1) + 0.25 * (zn - zg).norm(dim=-1)
        safe = ViabilitySDF.is_safe(wm, tau_eff)
        near_min = wm <= wm.min() + 0.05 * (wm.max() - wm.min()).clamp_min(1e-3)
        return cands[err.masked_fill(~(safe if safe.any() else near_min), float("inf")).argmin()].unsqueeze(0)  # noqa: E501
    a_seq = torch.zeros(1, horizon, b.act_dim, device=dev, requires_grad=True)
    a_opt, zt_d, zg_d = torch.optim.Adam([a_seq], lr=0.14 * ab), zt.detach(), zg.detach()
    best_a, best_obj = torch.zeros(1, b.act_dim, device=dev), float("inf")
    def _roll_cow(a_cl: torch.Tensor) -> torch.Tensor:
        zn, out = zt_d, []
        for k in range(horizon):
            zn = symp_step_mech(b, zn, a_cl[:, k], c_sem) + b.cow(torch.cat([zn, a_cl[:, k]], -1), surprise=last_err)  # noqa: E501
            out.append(zn)
        return torch.stack(out, dim=1)
    with torch.enable_grad():
        for _ in range(12):
            a_opt.zero_grad()
            zr = _roll_cow(a_seq.clamp(-ab, ab))
            (6.0 * (zr[:, :, :q_dim] - zg_d[:, None, :q_dim]).square().mean() + 0.35 * (zr[:, :, q_dim:] - zg_d[:, None, q_dim:]).square().mean() + 4.0 * F.relu(b.sdf(zr.reshape(-1, lat)) - tau_eff).square().mean()).backward()  # noqa: E501
            a_opt.step()
            with torch.no_grad():
                a_n = a_seq.clamp(-ab, ab)
                zr_n = _roll_cow(a_n)
                sc = float((6.0 * (zr_n[:, :, :q_dim] - zg_d[:, None, :q_dim]).square().mean() + 0.35 * (zr_n[:, :, q_dim:] - zg_d[:, None, q_dim:]).square().mean()).item())  # noqa: E501
                if float(b.sdf(zr_n.reshape(-1, lat)).max().item()) <= tau_eff and sc < best_obj:
                    best_obj, best_a = sc, a_n[:, 0].clone()
    return best_a if best_obj < float("inf") else a_seq[:, 0].detach().clamp(-ab, ab) * 0.5

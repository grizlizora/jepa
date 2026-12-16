"""Session bundle container, physics wrappers, and MPC action selector."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor, ViabilitySDF
from jepa_core.worlds import Cube3DPushWorld, TwoRoomMaze, VisualToyWorld, geodesic_angle, quat_exp
from jepa_core.worlds.so3_math import quat_normalize


@dataclass
class SessionBundle:
    """Trained models, conformal threshold, and underlying world handles."""

    c3d: Cube3DPushWorld | None
    vis: VisualToyWorld | None
    maze: TwoRoomMaze | None
    enc: torch.nn.Module
    symp: SymplecticPredictor
    sdf: ViabilitySDF
    cow: CoWFastLinear
    probe_xy: torch.Tensor
    probe_q: torch.Tensor | None
    tau_max: float
    act_dim: int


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
    if b.c3d is not None:
        return bool((b.c3d.signed_distance(st) > 0.0).any().item())
    phys = b.vis.phys if b.vis is not None else b.maze
    assert phys is not None
    return bool((phys.signed_distance(st) > 0.0).any().item())


def select_safe_action(
    zt: torch.Tensor, b: SessionBundle, goal_xy: list[float], goal_yaw: float, last_err: float
) -> torch.Tensor:
    """5-step shielded MPC selection over candidate discrete actions."""
    dev = zt.device
    pts = torch.tensor([-1.0, 0.0, 1.0], device=dev)
    axes = [pts, pts, torch.tensor([-0.6, 0.0, 0.6], device=dev)] if b.act_dim == 3 else [pts, pts]
    cands = torch.stack(list(torch.meshgrid(*axes, indexing="ij")), dim=-1).reshape(-1, b.act_dim)
    g_xy = torch.tensor([goal_xy[:2]], device=dev)
    zn, wm = zt.expand(cands.size(0), -1), torch.full((cands.size(0),), -1e9, device=dev)
    for _ in range(7 if b.c3d is not None else 5):
        zn = b.symp.step(zn, cands) + b.cow(torch.cat([zn, cands], dim=-1), surprise=last_err)
        wm = torch.maximum(wm, b.sdf(zn))
    err = (apply_probe(zn, b.probe_xy) - g_xy).norm(dim=-1)
    if b.probe_q is not None:
        g_q = quat_exp(torch.tensor([[0.0, 0.0, goal_yaw]], device=dev)).expand(cands.size(0), -1)
        err = err + 0.6 * geodesic_angle(quat_normalize(apply_probe(zn, b.probe_q)), g_q)
    safe = ViabilitySDF.is_safe(wm, b.tau_max)
    penalized = err + 40.0 * torch.relu(wm - b.tau_max)
    pick = torch.where(safe.any(), err.masked_fill(~safe, float("inf")), penalized)
    return cands[pick.argmin()].unsqueeze(0)

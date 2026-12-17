"""Lightweight session trainer and probe utilities for live QA WorldSession."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import dynamics as dyn
from jepa_core.contracts import check_finite
from jepa_core.live_qa.session_ops import SessionBundle
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import SIGReg
from jepa_core.worlds import Arm7DoFGraspWorld, Cube3DPushWorld, TwoRoomMaze, VisualToyWorld


def ridge_probe(z: torch.Tensor, target: torch.Tensor, reg: float = 1e-1) -> torch.Tensor:
    """Fit closed-form ridge regression weights [D+1, K] from latent z to target."""
    zf = z.detach().reshape(-1, z.size(-1)).float().cpu()
    zf1 = torch.cat([zf, torch.ones(zf.size(0), 1)], dim=-1)
    tf = target.detach().reshape(-1, target.size(-1)).float().cpu()
    return torch.linalg.solve(zf1.T @ zf1 + reg * torch.eye(zf1.size(1)), zf1.T @ tf).to(z.device)


class MlpEnc(nn.Module):
    """Compact residual encoder preserving phase-space skip geometry."""

    def __init__(self, obs_dim: int, hid: int, lat: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU())
        self.proj, self.skip = nn.Linear(hid, lat), nn.Linear(obs_dim, lat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return h, 0.35 * self.proj(h) + self.skip(x)


def train_session_models(
    world_name: str, seed: int, dev: torch.device,
    integrator: str = "verlet", track_entropy: bool = False,
) -> SessionBundle:
    """Build world and fast-train encoder, SymplecticPredictor, ViabilitySDF, CoW & entropy."""
    arm = Arm7DoFGraspWorld(dt=0.04) if world_name == "arm_7dof" else None
    c3d = Cube3DPushWorld(dt=0.08) if world_name == "cube3d" else None
    vis = VisualToyWorld(dt=0.1) if world_name == "visual" else None
    maze = TwoRoomMaze(dt=0.1) if world_name in ("two_room", "swm_two_room") else None
    integ = "tao" if (arm is not None and integrator == "verlet") else integrator
    lat, act_dim = (14, 7) if arm is not None else ((16, 3) if c3d is not None else (12, 2))
    dt, act_bound = (0.04, 3.5) if arm is not None else ((0.08, 1.0) if c3d is not None else (0.1, 1.0))  # noqa: E501
    if arm is not None:
        traj, acts = arm.rollout(20, horizon=10, seed=seed, device=dev)
        enc: nn.Module = MlpEnc(14, 48, lat).to(dev)
        obs_in = traj
    elif vis is not None:
        obs_in, acts, traj, _ = vis.rollout_visual(
            24, horizon=10, frame_stack=2, occlusion_frames=(3, 5), seed=seed, device=dev
        )
        enc = VisualConvEncoder(in_channels=6, latent_dim=lat).to(dev)
    elif c3d is not None:
        traj, acts, _ = c3d.rollout(48, horizon=20, seed=seed, device=dev)
        enc, obs_in = MlpEnc(13, 48, lat).to(dev), traj
    else:
        assert maze is not None
        traj, acts, _ = maze.rollout(32, horizon=14, seed=seed, device=dev)
        enc, obs_in = MlpEnc(4, 32, lat).to(dev), traj
    symp = dyn.SymplecticPredictor(
        lat, act_dim, dt=dt, k_max=1 if arm else 2, nonlinear_act=bool(c3d),
        anisotropic_mass=bool(c3d or arm), integrator=integ,
    ).to(dev)
    sdf = dyn.ViabilitySDF(lat, alpha=4.0).to(dev)
    cow = dyn.CoWFastLinear(lat + act_dim, lat, rank=8 if arm else 4).to(dev)
    with torch.no_grad():
        cow.base.weight.zero_()
        if cow.base.bias is not None:
            cow.base.bias.zero_()
    sig, q_dim = SIGReg(knots=17, num_proj=96).to(dev), lat // 2
    n_dyn = 40 if arm is not None else (95 if c3d is not None else 55)
    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()), lr=6e-3)
    for _ in range(n_dyn):
        opt.zero_grad()
        _, z = enc(obs_in)
        q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / dt
        p_vel = symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:]
        l_dyn = 0.03 * sig(z[:, 0]) + 1.5 * F.mse_loss(q_dot, p_vel)
        l_dyn = l_dyn + 4.0 * F.mse_loss(symp.step(z[:, :-1], acts), z[:, 1:].detach())
        check_finite(l_dyn, "live_qa_train").backward()
        opt.step()
    with torch.no_grad():
        z_tr = enc(obs_in)[1]
        pxy = ridge_probe(z_tr, traj[..., :2])
        pq = ridge_probe(z_tr, traj[..., 3:7]) if c3d is not None else None
        same = (acts[:, 1:] - acts[:, :-1]).abs().max(-1).values < 1e-4
        cos = F.cosine_similarity(z_tr[:, 1:-1] - z_tr[:, :-2], z_tr[:, 2:] - z_tr[:, 1:-1], -1)
        rev = torch.where(same, 1.0 - cos, torch.zeros_like(cos))
        step_err = (symp.step(z_tr[:, :-1], acts)[:, :-1] - z_tr[:, 1:-1]).norm(dim=-1)
        if not same.any():
            med = step_err.median()
            mad = (step_err - med).abs().median().clamp_min(1e-6)
            cln_mask = step_err <= med + 1.5 * 1.4826 * mad
            hm = (step_err > med + 1.5 * 1.4826 * mad).reshape(-1)
        else:
            cln_mask = ~((rev > 0.08).cumsum(dim=1) > 0)
            has_rev = bool((rev > 0.25).any().item())
            hm = ((rev > 0.25) if has_rev else (rev >= torch.quantile(rev[same], 0.90))).reshape(-1)
        cow.calibrate_gate(step_err[cln_mask] if cln_mask.any() else step_err, k_std=1.2)
        z_hit = torch.cat([z_tr[:, 1:-1].reshape(-1, lat)[hm], z_tr[:, 2:].reshape(-1, lat)[hm]], 0)
        if z_hit.size(0) == 0:
            z_hit = z_tr[:, 1:-1].reshape(-1, lat) + 0.6 * z_tr.std(dim=(0, 1)).clamp_min(1e-2)
        z_cln = z_tr[:, 1:-1][cln_mask]
        sx, ones = torch.cat([z_cln, z_hit], 0), torch.ones(z_hit.size(0), device=dev)
        lbl = torch.cat([torch.zeros(z_cln.size(0), device=dev), ones])
        wp = ((1.0 - lbl).sum() / lbl.sum().clamp_min(1.0)).clamp(max=4.0)
    sopt = torch.optim.Adam(sdf.parameters(), lr=3e-2)
    for _ in range(70 if arm is not None else (135 if c3d is not None else (120 if vis else 85))):
        sopt.zero_grad()
        wt = torch.where(lbl > 0.5, wp, 1.0)
        (F.binary_cross_entropy_with_logits(sdf.raw_sdf(sx), lbl, weight=wt) + 0.01 * dyn.directional_eikonal_loss(sdf, sx)).backward()  # noqa: E501
        sopt.step()
    with torch.no_grad():
        alpha = 0.10 if arm is not None else (0.15 if c3d is not None else (0.35 if vis else 0.20))
        tau_max = dyn.calibrate_conformal_tau(sdf, z_cln, alpha=alpha)
    ent = dyn.GenericEntropyStep(lat, act_dim, dt=dt, integrator=integ).to(dev) if track_entropy else None  # noqa: E501
    return SessionBundle(
        c3d=c3d, vis=vis, maze=maze, enc=enc, symp=symp, sdf=sdf, cow=cow, probe_xy=pxy,
        probe_q=pq, tau_max=tau_max, act_dim=act_dim, arm=arm, entropy_step=ent,
        action_bound=act_bound, integrator=integ,
    )

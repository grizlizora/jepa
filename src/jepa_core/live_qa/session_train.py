"""Lightweight session trainer and probe utilities for live QA WorldSession."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import dynamics as dyn
from jepa_core.contracts import check_finite
from jepa_core.live_qa.session_ops import SessionBundle
from jepa_core.live_qa.session_state import ridge_probe, train_entropy_step
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import SIGReg, kinetic_whitened_sigreg
from jepa_core.worlds import Arm7DoFGraspWorld, Cube3DPushWorld, TwoRoomMaze, VisualToyWorld


class MlpEnc(nn.Module):
    """Compact residual encoder (cotangent-bundle fiber preserving when phase_split=True)."""

    def __init__(self, obs_dim: int, hid: int, lat: int, phase_split: bool = False) -> None:
        super().__init__()
        self.phase_split, self.d = phase_split, lat // 2
        self.net: nn.Module
        self.proj: nn.Module
        self.skip: nn.Module
        if phase_split:
            n_q, n_p = nn.Sequential(nn.Linear(self.d, hid), nn.SiLU(), nn.Linear(hid, self.d)), nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, self.d))  # noqa: E501
            with torch.no_grad():
                for layer in (n_q[-1], n_p[-1]):
                    assert isinstance(layer, nn.Linear)
                    layer.weight.mul_(0.1), layer.bias.zero_()
            self.net, self.proj, self.skip = n_q, n_p, nn.Identity()
        else:
            self.net, self.proj, self.skip = nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU()), nn.Linear(hid, lat), nn.Linear(obs_dim, lat)  # noqa: E501

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.phase_split:
            q, dq = x[..., : self.d], x[..., self.d :]
            return x, torch.cat([q + 0.15 * torch.tanh(self.net(q)), dq + 0.15 * torch.tanh(self.proj(x))], -1)  # noqa: E501
        h = self.net(x)
        return h, 0.35 * self.proj(h) + self.skip(x)


def train_session_models(world_name: str, seed: int, dev: torch.device, integrator: str = "verlet", track_entropy: bool = False) -> SessionBundle:  # noqa: E501
    arm = Arm7DoFGraspWorld(dt=0.04) if world_name == "arm_7dof" else None
    c3d = Cube3DPushWorld(dt=0.08) if world_name == "cube3d" else None
    vis = VisualToyWorld(dt=0.1) if world_name == "visual" else None
    maze = TwoRoomMaze(dt=0.1) if world_name in ("two_room", "swm_two_room") else None
    integ = "tao" if (arm is not None and integrator == "verlet") else integrator
    lat, act_dim, sem_dim = ((14, 7, 8) if arm else ((16, 3, 8) if c3d else (12, 2, 8)))
    dt, act_bound = (0.04, 12.0) if arm else ((0.08, 1.0) if c3d else (0.1, 1.0))
    if arm is not None:
        traj, acts = arm.rollout(48, horizon=10, seed=seed, device=dev)
        obs_in = traj
    elif vis is not None:
        obs_in, acts, traj, _ = vis.rollout_visual(24, horizon=10, frame_stack=2, occlusion_frames=(3, 5), seed=seed, device=dev)  # noqa: E501
    elif c3d is not None:
        traj, acts, _ = c3d.rollout(48, horizon=20, seed=seed, device=dev)
        obs_in = traj
    else:
        assert maze is not None
        traj, acts, _ = maze.rollout(32, horizon=14, seed=seed, device=dev)
        obs_in = traj
    is_phase_obs = (obs_in.ndim == 3 and obs_in.size(-1) == lat and 2 * act_dim == lat)
    enc: nn.Module = (VisualConvEncoder(in_channels=6, latent_dim=lat).to(dev) if vis is not None
                      else MlpEnc(obs_in.size(-1), 48 if obs_in.size(-1) > 4 else 32, lat, phase_split=is_phase_obs).to(dev))  # noqa: E501
    symp = dyn.SymplecticPredictor(lat, act_dim, dt=dt, k_max=1 if is_phase_obs else 2,
                                   nonlinear_act=act_dim == 3, anisotropic_mass=act_dim >= 3,
                                   integrator=integ, sem_dim=sem_dim).to(dev)
    sdf = dyn.ViabilitySDF(lat, alpha=4.0).to(dev)
    cow = dyn.CoWFastLinear(lat + act_dim, lat, rank=max(4, min(8, act_dim + 1))).to(dev)
    with torch.no_grad():
        cow.base.weight.zero_()
        if cow.base.bias is not None:
            cow.base.bias.zero_()
    sig, q_dim = SIGReg(knots=17, num_proj=96).to(dev), lat // 2
    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()), lr=1e-2 if is_phase_obs else 6e-3)  # noqa: E501
    for step_i in range(100):
        opt.zero_grad()
        _, z = enc(obs_in)
        dz = kinetic_whitened_sigreg(sig, z[..., :q_dim], z[..., q_dim:], symp.inv_mass, symp.gauge) / z.size(1)  # noqa: E501
        m_anchor = 0.1 * symp.inv_mass(z[..., :q_dim]).log().square().mean() if symp.anisotropic_mass else 0.0  # noqa: E501
        q_norm = z[..., :q_dim].norm(dim=-1)
        q_reg = (0.05 * ((q_norm - 1.0).square().mean() + z[..., :q_dim].mean((0, 1)).square().mean()) if vis is not None else 0.0) + m_anchor  # noqa: E501
        q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / dt
        p_vel = (torch.einsum("...ij,...j->...i", symp.full_mass(z[:, :-1, :q_dim]).detach(), z[:, 1:, q_dim:]) if (symp.integrator == "tao" and symp.full_mass is not None) else symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:])  # noqa: E501
        step_mse = F.mse_loss(symp.step(z[:, :-1], acts), z[:, 1:].detach())
        l_dyn = 0.03 * dz + q_reg + (0.0 if is_phase_obs else 1.5) * F.mse_loss(q_dot, p_vel) + 4.0 * step_mse  # noqa: E501
        check_finite(l_dyn, "live_qa_train").backward()
        opt.step()
        if step_i >= 54 and float(step_mse.item()) < 2e-3:
            break
    with torch.no_grad():
        z_tr = enc(obs_in)[1]
        pxy, pq = ridge_probe(z_tr, traj[..., :2]), (ridge_probe(z_tr, traj[..., 3:7]) if c3d else None)  # noqa: E501
        same = (acts[:, 1:] - acts[:, :-1]).abs().max(-1).values < 1e-4
        cos = F.cosine_similarity(z_tr[:, 1:-1] - z_tr[:, :-2], z_tr[:, 2:] - z_tr[:, 1:-1], -1)
        rev = torch.where(same, 1.0 - cos, torch.zeros_like(cos))
        step_err = (symp.step(z_tr[:, :-1], acts)[:, :-1] - z_tr[:, 1:-1]).norm(dim=-1)
    sopt = torch.optim.Adam(sdf.parameters(), lr=3e-2)
    if is_phase_obs:
        cow.calibrate_gate(step_err, k_std=1.2)
        for _ in range(60):
            sopt.zero_grad()
            dyn.self_supervised_sdf_loss(sdf, z_tr[:, 1:-1], step_err, sigma=None, lambda_eikonal=0.01).backward()  # noqa: E501
            sopt.step()
        with torch.no_grad():
            tau_max = dyn.calibrate_conformal_tau(sdf, z_tr.reshape(-1, lat), alpha=0.01)
    else:
        if not same.any():
            med = step_err.median()
            cln_mask = step_err <= med + 1.5 * 1.4826 * (step_err - med).abs().median().clamp_min(1e-6)  # noqa: E501
            hm = (~cln_mask).reshape(-1)
        else:
            rv = rev[same]
            r_med = rv.median()
            r_mad = (rv - r_med).abs().median().clamp_min(1e-6)
            cln_mask = ~((rev > r_med + 3.0 * 1.4826 * r_mad).cumsum(dim=1) > 0)
            hi = rev > r_med + 6.0 * 1.4826 * r_mad
            hm = (hi if int(hi.sum().item()) >= 4 else (rev >= torch.quantile(rv, 0.90))).reshape(-1)  # noqa: E501
        cow.calibrate_gate(step_err[cln_mask] if cln_mask.any() else step_err, k_std=1.2)
        z_hit = torch.cat([z_tr[:, 1:-1].reshape(-1, lat)[hm], z_tr[:, 2:].reshape(-1, lat)[hm]], 0)
        z_cln = z_tr[:, 1:-1][cln_mask]
        sx, lbl = torch.cat([z_cln, z_hit], 0), torch.cat([torch.zeros(z_cln.size(0), device=dev), torch.ones(z_hit.size(0), device=dev)])  # noqa: E501
        wp = ((1.0 - lbl).sum() / lbl.sum().clamp_min(1.0)).clamp(max=4.0)
        for _ in range(110):
            sopt.zero_grad()
            wt = torch.where(lbl > 0.5, wp, 1.0)
            (F.binary_cross_entropy_with_logits(sdf.raw_sdf(sx), lbl, weight=wt) + 0.01 * dyn.directional_eikonal_loss(sdf, sx)).backward()  # noqa: E501
            sopt.step()
        with torch.no_grad():
            tau_max = dyn.calibrate_conformal_tau(sdf, z_cln, alpha=0.15 if c3d else (0.35 if vis else 0.20))  # noqa: E501
    ent = dyn.GenericEntropyStep(lat, act_dim, dt=dt, integrator=integ, sem_dim=sem_dim).to(dev) if track_entropy else None  # noqa: E501
    if ent is not None:
        train_entropy_step(ent, z_tr, acts)
    return SessionBundle(c3d=c3d, vis=vis, maze=maze, enc=enc, symp=symp, sdf=sdf, cow=cow, probe_xy=pxy, probe_q=pq, tau_max=tau_max, act_dim=act_dim, arm=arm, entropy_step=ent, action_bound=act_bound, integrator=integ)  # noqa: E501

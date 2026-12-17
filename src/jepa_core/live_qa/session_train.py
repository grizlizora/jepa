"""Lightweight session trainer with LRU + disk zero-retrain checkpoint support."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from jepa_core import dynamics as dyn
from jepa_core.contracts import check_finite
from jepa_core.live_qa.session_cache import (
    MlpEnc,
    build_bundle_shells,
    cache_get,
    cache_put,
    load_bundle_checkpoint,
    save_bundle_checkpoint,
)
from jepa_core.live_qa.session_ops import SessionBundle
from jepa_core.live_qa.session_state import ridge_probe, train_entropy_step
from jepa_core.objectives import SIGReg, kinetic_whitened_sigreg

__all__ = ["MlpEnc", "get_or_train_session_models", "train_session_models"]


def train_session_models(
    world_name: str, seed: int, dev: torch.device,
    integrator: str = "verlet", track_entropy: bool = False,
) -> SessionBundle:
    """Train JEPA dynamics, self-supervised SDF, CoW gate & optional GENERIC entropy."""
    b, is_phase_obs = build_bundle_shells(world_name, dev, integrator, track_entropy)
    enc, symp, sdf, cow = b.enc, b.symp, b.sdf, b.cow
    lat, dt = 2 * symp.q_dim, symp.dt
    if b.arm is not None:
        traj, acts = b.arm.rollout(48, horizon=10, seed=seed, device=dev)
        obs_in = traj
    elif b.vis is not None:
        obs_in, acts, traj, _ = b.vis.rollout_visual(24, horizon=10, frame_stack=2, occlusion_frames=(3, 5), seed=seed, device=dev)  # noqa: E501
    elif b.c3d is not None:
        traj, acts, _ = b.c3d.rollout(48, horizon=20, seed=seed, device=dev)
        obs_in = traj
    else:
        assert b.maze is not None
        traj, acts, _ = b.maze.rollout(32, horizon=14, seed=seed, device=dev)
        obs_in = traj
    sig, q_dim = SIGReg(knots=17, num_proj=96).to(dev), symp.q_dim
    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()), lr=1e-2 if is_phase_obs else 6e-3)  # noqa: E501
    mass_fn = symp.full_mass if (symp.integrator == "tao" and symp.full_mass is not None) else symp.inv_mass  # noqa: E501
    for step_i in range(100):
        opt.zero_grad()
        _, z = enc(obs_in)
        dz = kinetic_whitened_sigreg(sig, z[..., :q_dim], z[..., q_dim:], mass_fn, symp.gauge) / z.size(1)  # noqa: E501
        m_anchor = 0.1 * symp.inv_mass(z[..., :q_dim]).log().square().mean() if symp.anisotropic_mass else 0.0  # noqa: E501
        q_norm = z[..., :q_dim].norm(dim=-1)
        q_reg = (0.05 * ((q_norm - 1.0).square().mean() + z[..., :q_dim].mean((0, 1)).square().mean()) if b.vis is not None else 0.0) + m_anchor  # noqa: E501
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
        b.probe_xy = ridge_probe(z_tr, traj[..., :2])
        b.probe_q = ridge_probe(z_tr, traj[..., 3:7]) if b.c3d else None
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
            b.tau_max = dyn.calibrate_conformal_tau(sdf, z_tr.reshape(-1, lat), alpha=0.01)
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
            b.tau_max = dyn.calibrate_conformal_tau(sdf, z_cln, alpha=0.15 if b.c3d else (0.35 if b.vis else 0.20))  # noqa: E501
    if b.entropy_step is not None:
        train_entropy_step(b.entropy_step, z_tr, acts)
    return b


def get_or_train_session_models(
    world_name: str, seed: int, dev: torch.device, integrator: str = "verlet",
    track_entropy: bool = False, checkpoint_path: str | None = None, zero_retrain: bool = False,
) -> tuple[SessionBundle, bool]:
    """Resolve SessionBundle from disk checkpoint or LRU cache; train & cache on miss."""
    integ = "tao" if (world_name == "arm_7dof" and integrator == "verlet") else integrator
    key = (world_name, seed, integ, track_entropy, str(dev))
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        b = load_bundle_checkpoint(checkpoint_path, world_name, dev, integ, track_entropy)
        cache_put(key, b)
        return b, True
    if zero_retrain:
        cached = cache_get(key)
        if cached is not None:
            return cached, True
    b = train_session_models(world_name, seed, dev, integrator=integ, track_entropy=track_entropy)
    cache_put(key, b)
    if checkpoint_path is not None:
        save_bundle_checkpoint(b, checkpoint_path, world_name, seed)
    return b, False

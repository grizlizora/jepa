"""3D SO(3) Quaternion Rotation & Contact-Push Ablation: Baseline MLP vs Hybrid JEPA."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import dynamics as dyn
from jepa_core.contracts import ToyConfig, check_finite, get_device, seed_everything
from jepa_core.objectives import (
    SADL,
    ConditionalFlowField,
    SIGReg,
    cfm_loss,
    kinetic_whitened_sigreg,
)
from jepa_core.worlds import Cube3DPushWorld
from recipes.push3d_eval import ResidualEncoder3D, eval_3d_push


def _reversal_score(z: torch.Tensor, acts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    same_a = (acts[:, 1:] - acts[:, :-1]).abs().max(-1).values < 1e-4
    cos = F.cosine_similarity(z[:, 1:-1] - z[:, :-2], z[:, 2:] - z[:, 1:-1], dim=-1)
    return torch.where(same_a, 1.0 - cos, torch.zeros_like(cos)), same_a


def _train_baseline_3d(
    world: Cube3DPushWorld, cfg: ToyConfig, traj: torch.Tensor,
    acts: torch.Tensor, dev: torch.device,
) -> dict[str, float]:
    enc = ResidualEncoder3D(13, cfg.hidden_dim, cfg.latent_dim).to(dev)
    mlp = nn.Sequential(
        nn.Linear(cfg.latent_dim + 3, 64), nn.SiLU(), nn.Linear(64, cfg.latent_dim)
    ).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(mlp.parameters()), lr=cfg.lr)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        _, z = enc(traj)
        zt_d = z[:, 1:].detach()
        z_pred = z[:, :-1] + mlp(torch.cat([z[:, :-1], acts], dim=-1))
        cur, preds = z[:, 0], []
        for t in range(cfg.horizon):
            cur = cur + mlp(torch.cat([cur, acts[:, t]], dim=-1))
            preds.append(cur)
        l_base = 4.0 * (F.mse_loss(z_pred, zt_d) + F.mse_loss(torch.stack(preds, 1), zt_d))
        sig_loss = cfg.lambda_sigreg * (sigreg(z.reshape(-1, cfg.latent_dim)) / z.size(1))
        check_finite(l_base + sig_loss, "base_3d_loss").backward()
        opt.step()
    with torch.no_grad():
        z_tr = enc(traj)[1]
    return eval_3d_push(world, enc, mlp, z_tr, traj, sdf=None, dev=dev)


def _train_hybrid_3d(
    world: Cube3DPushWorld,
    cfg: ToyConfig,
    traj: torch.Tensor,
    acts: torch.Tensor,
    dev: torch.device,
) -> dict[str, float]:
    enc = ResidualEncoder3D(13, cfg.hidden_dim, cfg.latent_dim).to(dev)
    symp = dyn.SymplecticPredictor(
        cfg.latent_dim, 3, cfg.dt, cfg.k_max, nonlinear_act=True
    ).to(dev)
    flow = ConditionalFlowField(cfg.latent_dim, 3, hidden_dim=48).to(dev)
    sdf = dyn.ViabilitySDF(cfg.latent_dim, cfg.sdf_alpha).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    sadl = SADL(cfg.snr, cfg.ridge, cfg.sadl_alpha).to(dev)
    q_dim = cfg.latent_dim // 2
    with torch.no_grad():
        d_zero = sigreg(torch.zeros(cfg.batch_size, q_dim, device=dev))
    opt = torch.optim.Adam([p for m in (enc, symp, flow) for p in m.parameters()], lr=cfg.lr)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        h, z = enc(traj)
        dz = kinetic_whitened_sigreg(
            sigreg, z[..., :q_dim], z[..., q_dim:], symp.inv_mass, gauge_fn=symp.gauge
        ) / z.size(1)
        l_anti = 0.03 * dz + 0.015 * sadl(h, z, dz, d_zero)
        q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / cfg.dt
        p_vel = symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:]
        l_eff = 1.5 * F.mse_loss(q_dot, p_vel)
        l_symp = 4.0 * F.mse_loss(symp.step(z[:, :-1], acts), z[:, 1:].detach())
        l_symp = l_symp + 4.0 * F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
        l_flow = 0.3 * cfm_loss(flow, z[:, :-1], acts, z[:, 1:].detach())
        check_finite(l_anti + l_eff + l_symp + l_flow, "hybrid_3d_loss").backward()
        opt.step()
    sdf_opt = torch.optim.Adam(sdf.parameters(), lr=3e-2)
    with torch.no_grad():
        z_tr = enc(traj)[1]
        rev, same_a = _reversal_score(z_tr, acts)
        hm = (rev >= torch.quantile(rev[same_a], 0.86)).reshape(-1)
        z1, z2 = z_tr[:, 1:-1].reshape(-1, cfg.latent_dim)[hm], z_tr[:, 2:]
        z_hit = torch.cat([z1, z2.reshape(-1, cfg.latent_dim)[hm]], dim=0)
        z_cln = z_tr[:, 1:-1][~((rev > 0.08).cumsum(dim=1) > 0)]
        sdf_x = torch.cat([z_cln, z_hit], dim=0)
        lbl = torch.cat([torch.zeros_like(z_cln[:, 0]), torch.ones_like(z_hit[:, 0])], dim=0)
        w_pos = ((1.0 - lbl).sum() / lbl.sum().clamp_min(1.0)).clamp(max=4.0)
    for _ in range(150):
        sdf_opt.zero_grad()
        wt = torch.where(lbl > 0.5, w_pos, 1.0)
        bce = F.binary_cross_entropy_with_logits(sdf.raw_sdf(sdf_x), lbl, weight=wt)
        (bce + 0.01 * dyn.directional_eikonal_loss(sdf, sdf_x)).backward()
        sdf_opt.step()
    v_traj, v_acts, _ = world.rollout(24, horizon=20, seed=2000, device=dev)
    with torch.no_grad():
        zv = enc(v_traj)[1]
        v_rev, _ = _reversal_score(zv, v_acts)
        clean_zv = zv[:, 1:-1][~((v_rev > 0.08).cumsum(dim=1) > 0)]
        tau_max = dyn.calibrate_conformal_tau(sdf, clean_zv, alpha=0.20)
    return eval_3d_push(world, enc, symp, z_tr, traj, sdf=sdf, tau_max=tau_max, dev=dev)


def run_3d_push_ablation(
    steps: int = 110, batch_size: int = 64, prefer_device: str | None = None
) -> dict[str, dict[str, float]]:
    """Run deterministic 3D SO(3) & contact-push Baseline vs Hybrid ablation."""
    cfg = ToyConfig(
        obs_dim=13, act_dim=3, hidden_dim=48, batch_size=batch_size,
        horizon=20, train_steps=steps, dt=0.08, lr=5e-3,
    )
    dev, t0 = get_device(prefer_device), time.perf_counter()
    seed_everything(cfg.seed)
    world = Cube3DPushWorld(dt=cfg.dt)
    traj, acts, _ = world.rollout(cfg.batch_size, horizon=cfg.horizon, seed=1000, device=dev)
    seed_everything(cfg.seed)
    base = _train_baseline_3d(world, cfg, traj, acts, dev)
    seed_everything(cfg.seed)
    hyb = _train_hybrid_3d(world, cfg, traj, acts, dev)
    hyb["elapsed_sec"] = time.perf_counter() - t0
    return {"baseline": base, "hybrid": hyb}


if __name__ == "__main__":
    for name, m in run_3d_push_ablation().items():
        print(name, {k: round(v, 4) for k, v in m.items()})

"""TwoRoom 75-step long-horizon ablation: Greedy/1-Step Baseline vs ExAbs + Hybrid."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from jepa_core.contracts import ToyConfig, check_finite, get_device, seed_everything
from jepa_core.dynamics import (
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    directional_eikonal_loss,
)
from jepa_core.objectives import SADL, SIGReg, kinetic_whitened_sigreg
from jepa_core.planners import ExAbsHierarchicalPlanner, IntentActionActor, intact_nll_loss
from jepa_core.planners.exabs_graph import mask_momentum
from jepa_core.worlds import TwoRoomMaze
from recipes.two_room_eval import ResidualEncoder, eval_two_room


def run_two_room_ablation(
    steps: int = 120, batch_size: int = 96, prefer_device: str | None = None
) -> dict[str, dict[str, float]]:
    """Train JEPA + slow-q + self-supervised State-SDF and compare Baseline vs ExAbs + Hybrid."""
    cfg = ToyConfig(batch_size=batch_size, horizon=30, train_steps=steps, lr=6e-3, dt=0.1)
    dev, t0 = get_device(prefer_device), time.perf_counter()
    seed_everything(cfg.seed)
    maze, q_dim = TwoRoomMaze(dt=0.1), cfg.latent_dim // 2
    enc = ResidualEncoder(4, 64, cfg.latent_dim).to(dev)
    symp = SymplecticPredictor(cfg.latent_dim, 2, cfg.dt, cfg.k_max).to(dev)
    sdf = ViabilitySDF(cfg.latent_dim, cfg.sdf_alpha).to(dev)
    actor = IntentActionActor(cfg.latent_dim, 2).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    sadl = SADL(cfg.snr, cfg.ridge, cfg.sadl_alpha).to(dev)
    traj, acts, _ = maze.rollout(cfg.batch_size, horizon=cfg.horizon, seed=1000, device=dev)
    with torch.no_grad():
        d_zero = sigreg(torch.zeros(cfg.batch_size, q_dim, device=dev))
    opt = torch.optim.Adam([p for m in (enc, symp, actor) for p in m.parameters()], lr=cfg.lr)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        h, z = enc(traj)
        tv = traj.clone()
        tv[..., 2:] = torch.randn_like(tv[..., 2:]) * 0.5
        dz = kinetic_whitened_sigreg(
            sigreg, z[..., :q_dim], z[..., q_dim:], symp.inv_mass, gauge_fn=symp.gauge
        ) / z.size(1)
        q_flat = z[..., :q_dim].reshape(-1, q_dim)
        q_c = q_flat - q_flat.mean(dim=0, keepdim=True)
        q_cov = (q_c.T @ q_c) / max(1, q_c.size(0))
        q_var = F.relu(1.0 - q_flat.std(dim=0, unbiased=False)).mean()
        q_dec = (q_cov - torch.diag(torch.diag(q_cov))).square().mean()
        l_anti = 0.05 * dz + 0.5 * q_var + 0.5 * q_dec + 0.03 * sadl(h, z, dz, d_zero)
        l_qinv = 2.0 * F.mse_loss(z[..., :q_dim], enc(tv)[1][..., :q_dim])
        dq = z[:, 1:, :q_dim] - z[:, :-1, :q_dim]
        p_vel = symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:]
        l_eff = 1.0 * dq.square().mean() + 1.5 * F.mse_loss(dq / cfg.dt, p_vel)
        l_symp = 3.0 * F.mse_loss(symp.step(z[:, :-1], acts), z[:, 1:].detach())
        l_symp = l_symp + 3.0 * F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
        prev_a = torch.cat([torch.zeros_like(acts[:, :1]), acts[:, :-1]], dim=1)
        l_act = cfg.lambda_intact * intact_nll_loss(
            actor, z[:, :-1], z[:, 1:], z[:, -1:], acts, prev_a
        )
        check_finite(l_anti + l_qinv + l_eff + l_symp + l_act, "two_room_dyn").backward()
        opt.step()
    sdf_opt = torch.optim.Adam(sdf.parameters(), lr=2e-2)
    with torch.no_grad():
        z_tr = enc(traj)[1]
        same_a = (acts[:, 1:] - acts[:, :-1]).abs().max(-1).values < 1e-4
        cos = F.cosine_similarity(z_tr[:, 1:-1] - z_tr[:, :-2], z_tr[:, 2:] - z_tr[:, 1:-1], -1)
        rev = torch.where(same_a, 1.0 - cos, torch.zeros_like(cos))
        hma = (rev > 0.30).reshape(-1)
        z_pre = z_tr[:, 1:-1].reshape(-1, cfg.latent_dim)
        z_fwd = symp.step(z_tr[:, 1:-1], acts[:, 1:]).reshape(-1, cfg.latent_dim)
        q_mid = mask_momentum(0.5 * (z_pre[hma] + z_fwd[hma]), q_dim)
        q_hit = torch.cat([q_mid, mask_momentum(z_fwd[hma], q_dim)], dim=0)
        q_cln = mask_momentum(z_tr[:, 1:-1][~((rev > 0.20).cumsum(dim=1) > 0)], q_dim)
        sdf_x = torch.cat([q_cln, q_hit], dim=0)
        lbl = torch.cat(
            [torch.zeros(q_cln.size(0), device=dev), torch.ones(q_hit.size(0), device=dev)]
        )
        w_pos = ((1.0 - lbl).sum() / lbl.sum().clamp_min(1.0)).clamp(max=4.0)
    for _ in range(120):
        sdf_opt.zero_grad()
        wt = torch.where(lbl > 0.5, w_pos, 1.0)
        bce = F.binary_cross_entropy_with_logits(sdf.raw_sdf(sdf_x), lbl, weight=wt)
        (bce + 0.05 * directional_eikonal_loss(sdf, sdf_x)).backward()
        sdf_opt.step()
    v_traj, v_acts, _ = maze.rollout(32, horizon=30, seed=2000, device=dev)
    with torch.no_grad():
        zv = enc(v_traj)[1]
        vs = (v_acts[:, 1:] - v_acts[:, :-1]).abs().max(-1).values < 1e-4
        vcos = F.cosine_similarity(zv[:, 1:-1] - zv[:, :-2], zv[:, 2:] - zv[:, 1:-1], -1)
        vrev = torch.where(vs, 1.0 - vcos, torch.zeros_like(vcos))
        clean_zv = mask_momentum(zv[:, 1:-1][vs & ~((vrev > 0.20).cumsum(dim=1) > 0)], q_dim)
        tau_max = calibrate_conformal_tau(sdf, clean_zv, alpha=0.05)
        bank = z_tr[:, ::2]
    seed_everything(cfg.seed)
    base = eval_two_room(maze, enc, symp, None, None, dev, horizon=75)
    exabs = ExAbsHierarchicalPlanner(actor, sdf, symp.step, tau_max=tau_max, lookahead=4)
    seed_everything(cfg.seed)
    hyb = eval_two_room(maze, enc, symp, exabs, bank, dev, horizon=75)
    hyb["elapsed_sec"] = time.perf_counter() - t0
    return {"baseline": base, "hybrid": hyb}


if __name__ == "__main__":
    for name, m in run_two_room_ablation().items():
        print(name, {k: round(v, 4) for k, v in m.items()})

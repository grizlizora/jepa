"""Baseline (LeJEPA+MLP) vs Hybrid JEPA ablation on Stochastic Toy-World (< 10s)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from jepa_core import dynamics as dyn
from jepa_core.contracts import ToyConfig, check_finite, get_device, seed_everything
from jepa_core.eval import grad_norm_by_term, rankme, rollout_drift
from jepa_core.objectives import (
    SADL,
    ConditionalFlowField,
    SIGReg,
    kinetic_whitened_sigreg,
    residual_cfm_loss,
)
from jepa_core.planners import IntentActionActor, ShieldedPlanner, intact_nll_loss
from jepa_core.worlds import StochasticToyWorld
from recipes import ablation_eval as ev
from recipes.ablation_eval import Encoder, ResStep


def _train_baseline(
    cfg: ToyConfig, world: StochasticToyWorld, dev: torch.device
) -> dict[str, float]:
    enc = Encoder(cfg.obs_dim, cfg.hidden_dim, cfg.latent_dim).to(dev)
    mlp = ResStep(cfg.latent_dim, cfg.act_dim).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(mlp.parameters()), lr=cfg.lr)
    traj, acts, _ = world.split_batch("train", cfg.batch_size, cfg.horizon, dev)
    bt, ba = ev.bimodal_batch(world, cfg.batch_size, dev)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        _, z = enc(traj)
        with torch.no_grad():
            bz = enc(bt)[1]
        bp = mlp(torch.cat([bz[:, 0], ba[:, 0]], dim=-1))
        l_mse = 5.0 * F.mse_loss(mlp.rollout(z[:, 0], acts), z[:, 1:].detach())
        l_mse = l_mse + 0.5 * F.mse_loss(bp, bz[:, 1])
        loss = l_mse + cfg.lambda_sigreg * (sigreg(z.reshape(-1, cfg.latent_dim)) / z.size(1))
        check_finite(loss, "baseline_loss").backward()
        opt.step()
    val_traj, val_acts, _ = world.split_batch("val", cfg.batch_size, cfg.horizon, dev)
    with torch.no_grad():
        h_v, z_v = enc(val_traj)
        drift = rollout_drift(mlp.rollout(z_v[:, 0], val_acts), z_v[:, 1:])
    return {
        "rankme_h": rankme(h_v), "rankme_z": rankme(z_v), "drift_20": drift,
        "ice_mse": ev.eval_ice_adaptation(world, enc, mlp, dev),
        "violation": ev.eval_planning_violation(world, enc, dev, base_pred=mlp),
        "bimodal_err": ev.eval_bimodal_branching(world, enc, mlp, dev),
    }


def _train_hybrid(cfg: ToyConfig, world: StochasticToyWorld, dev: torch.device) -> dict[str, float]:
    enc = Encoder(cfg.obs_dim, cfg.hidden_dim, cfg.latent_dim).to(dev)
    symp = dyn.SymplecticPredictor(cfg.latent_dim, cfg.act_dim, cfg.dt, cfg.k_max).to(dev)
    flow = ConditionalFlowField(cfg.latent_dim, cfg.act_dim, residual=True).to(dev)
    sdf = dyn.ViabilitySDF(cfg.latent_dim, cfg.sdf_alpha).to(dev)
    actor = IntentActionActor(cfg.latent_dim, cfg.act_dim).to(dev)
    cow = dyn.CoWFastLinear(cfg.latent_dim + cfg.act_dim, cfg.latent_dim, 8, cfg.tau_gate).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    sadl = SADL(cfg.snr, cfg.ridge, cfg.sadl_alpha).to(dev)
    traj, acts, _ = world.split_batch("train", cfg.batch_size, cfg.horizon, dev)
    bt, ba = ev.bimodal_batch(world, cfg.batch_size, dev)
    q_dim = cfg.latent_dim // 2
    with torch.no_grad():
        cow.base.weight.zero_(), cow.base.bias.zero_()
        d_zero = sigreg(torch.zeros(cfg.batch_size, q_dim, device=dev))
    base_p = [p for m in (enc, symp, actor) for p in m.parameters()]
    fast_p = list(flow.parameters()) + list(sdf.parameters())
    params, norms = base_p + fast_p, {}
    opt = torch.optim.Adam([{"params": base_p, "lr": cfg.lr}, {"params": fast_p, "lr": 1e-2}])
    pts = torch.tensor([-1.0, 0.0, 1.0], device=dev)
    cand_ret = torch.stack(torch.meshgrid(pts, pts, indexing="ij"), -1).reshape(-1, 2)
    for step in range(cfg.train_steps):
        opt.zero_grad()
        h, z = enc(traj)
        d_z = kinetic_whitened_sigreg(
            sigreg, z[..., :q_dim], z[..., q_dim:], symp.inv_mass, gauge_fn=symp.gauge
        ) / z.size(1)
        l_sig, l_sadl = cfg.lambda_sigreg * d_z, cfg.lambda_sadl * sadl(h, z, d_z, d_zero)
        _, bz = enc(bt)
        z_drift = symp.step(z[:, :-1], acts)
        bz_drift = symp.step(bz[:, 0], ba[:, 0])
        l_cfm = residual_cfm_loss(flow, z[:, :-1], acts, z[:, 1:], z_drift)
        l_flow = 0.35 * cfg.lambda_flow * (l_cfm + residual_cfm_loss(flow, bz[:, 0], ba[:, 0], bz[:, 1], bz_drift))  # noqa: E501
        q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / cfg.dt
        p_vel = symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:]
        l_symp = (
            5.0 * F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
            + 3.0 * F.mse_loss(z_drift, z[:, 1:].detach())
            + 0.5 * F.mse_loss(q_dot, p_vel)
        )
        zi = z[:, :-1].detach()
        res = (z_drift.detach() - z[:, 1:].detach()).square().mean(-1)
        irrev = dyn.reversibility_margin(symp.step, zi, z[:, 1:].detach(), cand_ret)
        lr_sum = res + 0.1 * symp.cycle_residual(zi, acts).detach()
        l_eik = cfg.lambda_eikonal * dyn.self_supervised_sdf_loss(
            sdf, zi, lr_sum, mad_k=1.5, irreversibility=irrev
        )
        pa = torch.cat([torch.zeros_like(acts[:, :1]), acts[:, :-1]], dim=1)
        l_int = cfg.lambda_intact * intact_nll_loss(actor, z[:, :-1], z[:, 1:], z[:, -1:], acts, pa)
        if step == cfg.train_steps - 1:
            t = {"flow": l_flow, "sigreg": l_sig, "sadl": l_sadl, "eikonal": l_eik, "intact": l_int}
            norms = grad_norm_by_term(t, params)
        check_finite(l_sig + l_sadl + l_flow + l_symp + l_eik + l_int, "hybrid_loss").backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    val_traj, val_acts, _ = world.split_batch("val", cfg.batch_size, cfg.horizon, dev)
    with torch.no_grad():
        h_v, z_v = enc(val_traj)
        drift = rollout_drift(symp.rollout(z_v[:, 0], val_acts), z_v[:, 1:])
        val_errs = (symp.step(z_v[:, :-1], val_acts) - z_v[:, 1:]).square().mean(dim=-1)
        cow.calibrate_gate(val_errs, k_std=2.0)
        tau_max = dyn.calibrate_conformal_tau(sdf, z_v, alpha=0.20)
    planner = ShieldedPlanner(actor, sdf, tau_max)
    return {
        "rankme_h": rankme(h_v), "rankme_z": rankme(z_v), "drift_20": drift,
        "ice_mse": ev.eval_ice_adaptation(world, enc, symp, dev, cow=cow, is_symp=True),
        "violation": ev.eval_planning_violation(world, enc, dev, planner, symp, flow_field=flow),
        "bimodal_err": ev.eval_bimodal_branching(world, enc, flow, dev, drift_pred=symp),
        **{f"gn_{k}": v for k, v in norms.items()},
    }

def run_ablation(
    cfg: ToyConfig | None = None, prefer_device: str | None = None
) -> dict[str, dict[str, float]]:
    cfg = cfg or ToyConfig()
    dev = get_device(prefer_device)
    seed_everything(cfg.seed)
    t0 = time.perf_counter()
    world = StochasticToyWorld(dt=cfg.dt)
    base = _train_baseline(cfg, world, dev)
    seed_everything(cfg.seed)
    hyb = _train_hybrid(cfg, world, dev)
    hyb["elapsed_sec"] = time.perf_counter() - t0
    return {"baseline": base, "hybrid": hyb}


if __name__ == "__main__":
    for name, metrics in run_ablation().items():
        print(name, {k: round(v, 4) for k, v in metrics.items()})

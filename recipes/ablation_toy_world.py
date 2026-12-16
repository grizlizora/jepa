"""Baseline (LeJEPA+MLP) vs Hybrid JEPA ablation on Stochastic Toy-World (< 10s)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.contracts import ToyConfig, check_finite, get_device, seed_everything
from jepa_core.dynamics import (
    CoWFastLinear,
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    self_supervised_sdf_loss,
)
from jepa_core.eval import grad_norm_by_term, rankme, rollout_drift
from jepa_core.objectives import SADL, ConditionalFlowField, SIGReg, cfm_loss
from jepa_core.planners import IntentActionActor, ShieldedPlanner, intact_nll_loss
from jepa_core.worlds import StochasticToyWorld
from recipes import ablation_eval as ev
from recipes.ablation_eval import Encoder


def _train_baseline(
    cfg: ToyConfig, world: StochasticToyWorld, dev: torch.device
) -> dict[str, float]:
    enc = Encoder(cfg.obs_dim, cfg.hidden_dim, cfg.latent_dim).to(dev)
    mlp = nn.Sequential(
        nn.Linear(cfg.latent_dim + cfg.act_dim, 64), nn.SiLU(), nn.Linear(64, cfg.latent_dim)
    ).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(mlp.parameters()), lr=cfg.lr)
    traj, acts, _ = world.split_batch("train", cfg.batch_size, cfg.horizon, dev)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        _, z = enc(traj)
        z_pred = mlp(torch.cat([z[:, :-1], acts], dim=-1))
        loss = F.mse_loss(z_pred, z[:, 1:].detach()) + cfg.lambda_sigreg * sigreg(z[:, 0])
        check_finite(loss, "baseline_loss").backward()
        opt.step()
    val_traj, val_acts, _ = world.split_batch("val", cfg.batch_size, cfg.horizon, dev)
    with torch.no_grad():
        h_v, z_v = enc(val_traj)
        z_cur, preds = z_v[:, 0], []
        for t in range(cfg.horizon):
            z_cur = mlp(torch.cat([z_cur, val_acts[:, t]], dim=-1))
            preds.append(z_cur)
        drift = rollout_drift(torch.stack(preds, dim=1), z_v[:, 1:])
    return {
        "rankme_h": rankme(h_v), "rankme_z": rankme(z_v), "drift_20": drift,
        "ice_mse": ev.eval_ice_adaptation(world, enc, mlp, dev),
        "violation": ev.eval_planning_violation(world, enc, dev),
        "bimodal_err": ev.eval_bimodal_branching(world, enc, mlp, dev),
    }


def _train_hybrid(cfg: ToyConfig, world: StochasticToyWorld, dev: torch.device) -> dict[str, float]:
    enc = Encoder(cfg.obs_dim, cfg.hidden_dim, cfg.latent_dim).to(dev)
    symp = SymplecticPredictor(cfg.latent_dim, cfg.act_dim, cfg.dt, cfg.k_max).to(dev)
    flow = ConditionalFlowField(cfg.latent_dim, cfg.act_dim).to(dev)
    sdf = ViabilitySDF(cfg.latent_dim, cfg.sdf_alpha).to(dev)
    actor = IntentActionActor(cfg.latent_dim, cfg.act_dim).to(dev)
    cow = CoWFastLinear(
        cfg.latent_dim + cfg.act_dim, cfg.latent_dim, rank=8, tau_gate=cfg.tau_gate
    ).to(dev)
    sigreg = SIGReg(cfg.knots, cfg.num_proj).to(dev)
    sadl = SADL(cfg.snr, cfg.ridge, cfg.sadl_alpha).to(dev)
    with torch.no_grad():
        cow.base.weight.zero_()
        cow.base.bias.zero_()
        d_zero = sigreg(torch.zeros(cfg.batch_size, cfg.latent_dim, device=dev))
    params = [p for m in (enc, symp, flow, sdf, actor) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    traj, acts, _ = world.split_batch("train", cfg.batch_size, cfg.horizon, dev)
    norms: dict[str, float] = {}
    for step in range(cfg.train_steps):
        opt.zero_grad()
        h, z = enc(traj)
        d_z = sigreg(z[:, 0])
        l_sig, l_sadl = cfg.lambda_sigreg * d_z, cfg.lambda_sadl * sadl(h, z, d_z, d_zero)
        l_flow = cfg.lambda_flow * cfm_loss(flow, z[:, :-1], acts, z[:, 1:].detach())
        z_roll = symp.rollout(z[:, 0], acts)
        l_symp = 5.0 * F.mse_loss(z_roll, z[:, 1:].detach())
        z_in = z[:, :-1].detach()
        res = (symp.step(z_in, acts).detach() - z[:, 1:].detach()).square().mean(
            dim=-1
        ) + 0.1 * symp.cycle_residual(z_in, acts).detach()
        l_eik = cfg.lambda_eikonal * self_supervised_sdf_loss(sdf, z_in, res)
        prev_a = torch.cat([torch.zeros_like(acts[:, :1]), acts[:, :-1]], dim=1)
        l_int = cfg.lambda_intact * intact_nll_loss(
            actor, z[:, :-1], z[:, 1:], z[:, -1:], acts, prev_a
        )
        if step == cfg.train_steps - 1:
            t = {"flow": l_flow, "sigreg": l_sig, "sadl": l_sadl, "eikonal": l_eik, "intact": l_int}
            norms = grad_norm_by_term(t, params)
        check_finite(l_sig + l_sadl + l_flow + l_symp + l_eik + l_int, "hybrid_loss").backward()
        opt.step()
    val_traj, val_acts, _ = world.split_batch("val", cfg.batch_size, cfg.horizon, dev)
    with torch.no_grad():
        h_v, z_v = enc(val_traj)
        drift = rollout_drift(symp.rollout(z_v[:, 0], val_acts), z_v[:, 1:])
        val_errs = (symp.step(z_v[:, :-1], val_acts) - z_v[:, 1:]).square().mean(dim=-1)
        cow.calibrate_gate(val_errs, k_std=2.0)
        tau_max = calibrate_conformal_tau(sdf, z_v, alpha=0.05)
    planner = ShieldedPlanner(actor, sdf, tau_max)
    return {"rankme_h": rankme(h_v), "rankme_z": rankme(z_v), "drift_20": drift,
            "ice_mse": ev.eval_ice_adaptation(world, enc, symp, dev, cow=cow, is_symp=True),
            "violation": ev.eval_planning_violation(world, enc, dev, planner=planner, step_fn=symp),
            "bimodal_err": ev.eval_bimodal_branching(world, enc, flow, dev),
            **{f"gn_{k}": v for k, v in norms.items()}}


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

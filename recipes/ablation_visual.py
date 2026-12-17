"""Visual X-Ray Ablation (64x64 RGB): Navigation, Distractors, Occlusion & Directional Eikonal."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from jepa_core.contracts import ToyConfig, check_finite, get_device, seed_everything
from jepa_core.dynamics import (
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    self_supervised_sdf_loss,
)
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import (
    SADL,
    ConditionalFlowField,
    SIGReg,
    kinetic_whitened_sigreg,
    residual_cfm_loss,
)
from jepa_core.planners import IntentActionActor, ShieldedPlanner, intact_nll_loss
from jepa_core.worlds import VisualToyWorld
from recipes.ablation_eval import ResStep
from recipes.visual_eval import eval_visual_xray


def run_visual_ablation(
    steps: int = 35, batch_size: int = 16, prefer_device: str | None = None
) -> dict[str, dict[str, float]]:
    cfg = ToyConfig(batch_size=batch_size, horizon=8, train_steps=steps, lr=1e-2, dt=0.35)
    dev = get_device(prefer_device)
    seed_everything(cfg.seed)
    t0 = time.perf_counter()
    world = VisualToyWorld(dt=cfg.dt)
    x_tr, acts, traj_tr, _ = world.rollout_visual(
        cfg.batch_size, horizon=cfg.horizon, distractors=False, seed=1000, device=dev
    )
    # Baseline: VisualConv + LeJEPA + Residual multi-step ResStep (1-step + rollout)
    b_enc = VisualConvEncoder(6, 64, cfg.latent_dim).to(dev)
    b_mlp = ResStep(cfg.latent_dim, 2).to(dev)
    b_sig = SIGReg(cfg.knots, 128).to(dev)
    b_params = list(b_enc.parameters()) + list(b_mlp.parameters())
    b_opt = torch.optim.Adam(b_params, lr=cfg.lr)
    for _ in range(cfg.train_steps):
        b_opt.zero_grad()
        _, zb = b_enc(x_tr)
        mse_b = 5.0 * F.mse_loss(b_mlp.rollout(zb[:, 0], acts), zb[:, 1:].detach())
        mse_b = mse_b + 3.0 * F.mse_loss(
            b_mlp(torch.cat([zb[:, :-1], acts], dim=-1)), zb[:, 1:].detach()
        )
        loss = mse_b + cfg.lambda_sigreg * b_sig(zb.reshape(-1, cfg.latent_dim)) / zb.size(1)
        check_finite(loss, "vis_base").backward()
        torch.nn.utils.clip_grad_norm_(b_params, 5.0)
        b_opt.step()
    with torch.no_grad():
        _, zb_tr = b_enc(x_tr)
    base = eval_visual_xray(world, b_enc, dev, b_mlp, zb_tr, traj_tr)
    # Hybrid: VisualConv + SIGReg + SADL + Symplectic + Flow + Self-Sup Directional SDF + INTACT
    seed_everything(cfg.seed)
    enc = VisualConvEncoder(6, 64, cfg.latent_dim).to(dev)
    symp = SymplecticPredictor(cfg.latent_dim, 2, cfg.dt, cfg.k_max).to(dev)
    flow = ConditionalFlowField(cfg.latent_dim, 2, residual=True, noise_scale=0.15).to(dev)
    sdf = ViabilitySDF(cfg.latent_dim, cfg.sdf_alpha).to(dev)
    actor = IntentActionActor(cfg.latent_dim, 2).to(dev)
    sigreg, sadl = SIGReg(cfg.knots, 128).to(dev), SADL(cfg.snr, cfg.ridge, cfg.sadl_alpha).to(dev)
    q_dim = cfg.latent_dim // 2
    with torch.no_grad():
        d_zero = sigreg(torch.zeros(cfg.batch_size, q_dim, device=dev))
    params = [p for m in (enc, symp, flow, sdf, actor) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    prev_a = torch.cat([torch.zeros_like(acts[:, :1]), acts[:, :-1]], dim=1)
    for _ in range(cfg.train_steps):
        opt.zero_grad()
        h, z = enc(x_tr)
        dz = kinetic_whitened_sigreg(
            sigreg, z[..., :q_dim], z[..., q_dim:],
            lambda qq: symp.inv_mass(qq).detach(), symp.gauge,
        ) / z.size(1)
        q_sphere = (z[..., :q_dim].norm(dim=-1) - 1.0).square().mean() + z[..., :q_dim].mean((0, 1)).square().mean()  # noqa: E501
        l_anti = cfg.lambda_sigreg * dz + 0.5 * q_sphere + cfg.lambda_sadl * sadl(h, z, dz, d_zero)
        z1_hat = symp.step(z[:, :-1], acts)
        l_symp = 5.0 * F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
        l_symp = l_symp + 3.0 * F.mse_loss(z1_hat, z[:, 1:].detach())
        l_flow = 0.08 * residual_cfm_loss(flow, z[:, :-1], acts, z[:, 1:], z1_hat)
        res = (z1_hat.detach() - z[:, 1:].detach()).square().mean(-1)
        l_sdf = self_supervised_sdf_loss(sdf, z[:, :-1], res, sigma=0.6, eikonal_mode="directional")
        l_act = cfg.lambda_intact * intact_nll_loss(
            actor, z[:, :-1].detach(), z[:, 1:].detach(), z[:, -1:].detach(), acts, prev_a
        )
        check_finite(l_anti + l_symp + l_flow + l_sdf + l_act, "vis_hybrid").backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    v_imgs, v_acts, _, _ = world.rollout_visual(16, horizon=cfg.horizon, seed=2000, device=dev)
    with torch.no_grad():
        _, z_tr = enc(x_tr)
        _, z_val = enc(v_imgs)
        v_res = (symp.step(z_val[:, :-1], v_acts) - z_val[:, 1:]).square().mean(-1)
        clean_val = z_val[:, :-1][v_res <= v_res.quantile(0.75)]
        tau_max = calibrate_conformal_tau(sdf, clean_val, alpha=0.05)
    hyb = eval_visual_xray(
        world, enc, dev, symp, z_tr, traj_tr, ShieldedPlanner(actor, sdf, tau_max), symp, flow
    )
    hyb["elapsed_sec"] = time.perf_counter() - t0
    return {"baseline": base, "hybrid": hyb}


if __name__ == "__main__":
    for name, m in run_visual_ablation().items():
        print(name, {k: round(v, 4) for k, v in m.items()})

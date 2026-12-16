"""Tests for adaptive thresholds: scale-invariant SDF, conformal tau_max, CoW hysteresis."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.dynamics import (
    CoWFastLinear,
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    reversibility_margin,
    self_supervised_sdf_loss,
)
from jepa_core.planners import IntentActionActor, ShieldedPlanner
from jepa_core.worlds import StochasticToyWorld
from recipes.ablation_eval import Encoder, adapt_and_predict_ice


def test_self_supervised_sdf_scale_invariance() -> None:
    torch.manual_seed(17)
    base_z = torch.randn(64, 8)
    residuals = torch.rand(64)
    losses: list[float] = []
    for scale in (0.05, 10.0):
        sdf = ViabilitySDF(state_dim=8)
        z_scaled = base_z * scale
        loss = self_supervised_sdf_loss(sdf, z_scaled, residuals)
        assert torch.isfinite(loss)
        grads = torch.autograd.grad(loss, list(sdf.parameters()))
        gnorm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt().item())
        assert 1e-3 < gnorm < 100.0
        losses.append(float(loss.item()))
    # Loss stays bounded across 200x scale jump and handles all-safe uniform residuals via MAD
    assert max(losses) < 5.0
    uniform_loss = self_supervised_sdf_loss(ViabilitySDF(state_dim=8), base_z, torch.zeros(64))
    assert torch.isfinite(uniform_loss)


def test_conformal_tau_bounds_false_rejections() -> None:
    torch.manual_seed(23)
    sdf = ViabilitySDF(state_dim=6)
    z_cal = torch.randn(200, 6)
    z_test = torch.randn(2000, 6)
    tau = calibrate_conformal_tau(sdf, z_cal, alpha=0.05)
    with torch.no_grad():
        cal_rej = float((~ViabilitySDF.is_safe(sdf(z_cal), tau)).float().mean().item())
        test_rej = float((~ViabilitySDF.is_safe(sdf(z_test), tau)).float().mean().item())
    assert cal_rej <= 0.05 + 1e-6
    assert test_rej <= 0.05 + 0.03


def test_cow_zero_churn_hysteresis_and_damped_rejection() -> None:
    torch.manual_seed(31)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=2)
    tau_enter = cow.calibrate_gate(torch.tensor([0.1, 0.2, 0.3]), k_std=2.0)
    tau_exit = cow.tau_exit
    assert tau_exit < tau_enter
    mid_hi, mid_lo = 0.9 * tau_enter, 1.05 * tau_exit
    # Starts inactive: oscillating inside deadband stays 0.0 (zero churn)
    assert float(cow.gate(mid_hi).item()) == 0.0
    assert float(cow.gate(mid_lo).item()) == 0.0
    # Crosses tau_enter -> active, stays 1.0 inside deadband
    assert float(cow.gate(tau_enter * 1.1).item()) == 1.0
    assert float(cow.gate(mid_lo).item()) == 1.0
    assert float(cow.gate(mid_hi).item()) == 1.0
    # Drops below tau_exit -> deactivates
    assert float(cow.gate(tau_exit * 0.9).item()) == 0.0
    # Damped counter-action on ShieldedPlanner rejection
    sdf = ViabilitySDF(state_dim=4)
    with torch.no_grad():
        last = sdf.net[-1]
        assert isinstance(last, nn.Linear) and last.bias is not None
        last.bias.fill_(5.0)
    planner = ShieldedPlanner(IntentActionActor(4, 2), sdf, tau_max=0.0)
    prev = torch.tensor([[0.8, -0.4]])
    step_fn = SymplecticPredictor(4, 2).step
    act, rej = planner.plan(torch.zeros(1, 4), torch.ones(1, 4), prev, step_fn)
    assert rej is True and torch.allclose(act, -0.5 * prev)


def test_held_out_cow_prediction_invariance_to_z1_v() -> None:
    torch.manual_seed(41)
    world, enc = StochasticToyWorld(), Encoder(4, 24, 6)
    symp = SymplecticPredictor(6, 2, dt=0.1, k_max=1)
    cow = CoWFastLinear(8, 6, rank=4, tau_gate=0.01)
    ad_t, ad_a, _ = world.rollout(8, horizon=3, friction=0.05)
    va_t, va_a, _ = world.rollout(8, horizon=3, friction=0.05)
    va_pert = va_t.clone()
    va_pert[:, 1:] = va_pert[:, 1:] + 50.0
    snap = cow.snapshot_point_a()
    pred1, z1_a = adapt_and_predict_ice(enc, symp, cow, ad_t, ad_a, va_t, va_a)
    cow.rollback_point_a(snap)
    pred2, z1_b = adapt_and_predict_ice(enc, symp, cow, ad_t, ad_a, va_pert, va_a)
    assert not torch.allclose(z1_a, z1_b)
    assert torch.allclose(pred1, pred2, atol=1e-6)


def test_reversibility_aware_sdf_flags_smooth_cliff_and_keeps_reversible_jump_safe() -> None:
    torch.manual_seed(43)
    step_fn = lambda z, a: z + 0.5 * a  # noqa: E731
    cands = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    z_rev = torch.tensor([[0.5, 0.0], [0.0, 0.5]])
    m_rev = reversibility_margin(step_fn, torch.zeros(2, 2), z_rev, cands)
    m_irr = reversibility_margin(step_fn, torch.zeros(1, 2), torch.tensor([[3.0, 0.0]]), cands)
    assert float(m_irr.item()) > float(m_rev.max().item()) + 2.0

    z = (torch.rand(64, 4) * 2.0 - 1.0)
    z[-2] = torch.tensor([0.7, 0.7, 0.0, 0.0])  # smooth cliff: low residual, high irreversibility
    z[-1] = torch.tensor([-0.7, -0.7, 0.0, 0.0])  # reversible high-residual jump (in-manifold)
    res, irrev = torch.full((64,), 0.05), torch.full((64,), 0.05)
    irrev[-2], res[-1] = 2.5, 2.5
    sdf = ViabilitySDF(state_dim=4, alpha=4.0)
    opt = torch.optim.Adam(sdf.parameters(), lr=5e-2)
    for _ in range(80):
        opt.zero_grad()
        self_supervised_sdf_loss(sdf, z, res, irreversibility=irrev, lambda_eikonal=0.02).backward()
        opt.step()
    with torch.no_grad():
        assert float(sdf(z[-2:-1]).item()) > float(sdf(z[-1:]).item()) + 0.5
        assert float(sdf(z[-2:-1]).item()) > 0.0 and float(sdf(z[-1:]).item()) <= 0.0


def test_cow_vector_gate_and_nonlinear_sin_adaptation() -> None:
    torch.manual_seed(53)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=16, tau_gate=0.15, nonlinear=True)
    sha0 = cow.base_sha256()
    vg = cow.gate(torch.tensor([0.01, 0.90]))
    assert vg.shape == (2, 1) and torch.allclose(vg.squeeze(-1), torch.tensor([0.0, 1.0]))
    assert cow._active is False
    x = torch.linspace(-2.5, 2.5, 64).unsqueeze(-1).repeat(1, 4)
    target = cow.base(x) + 1.5 * torch.sin(1.8 * x)
    with torch.no_grad():
        x2 = x[:2]
        out_clean = cow(x2, surprise=torch.tensor([0.01, 0.90]))
        assert torch.allclose(out_clean[0], cow.base(x2)[0])
        loss0 = float(torch.nn.functional.mse_loss(cow(x, surprise=0.90), target).item())
    for _ in range(120):
        cow.guarded_adapt_step(x, target, surprise=0.90, lr=0.15)
    with torch.no_grad():
        loss1 = float(torch.nn.functional.mse_loss(cow(x, surprise=0.90), target).item())
    assert loss1 < loss0 * 0.25
    assert cow.base_sha256() == sha0

"""Tests for adaptive thresholds: scale-invariant SDF, conformal tau_max, CoW hysteresis."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.dynamics import (
    CoWFastLinear,
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    self_supervised_sdf_loss,
)
from jepa_core.planners import IntentActionActor, ShieldedPlanner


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

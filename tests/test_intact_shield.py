"""GS-3: INTACT + iterative JEPA-Shield & CoW Point-A/B rollback tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor, ViabilitySDF, eikonal_loss
from jepa_core.objectives import ConditionalFlowField
from jepa_core.planners import IntentActionActor, ShieldedPlanner


def test_shield_rejects_unsafe_plans_fail_closed() -> None:
    torch.manual_seed(3)
    sdf = ViabilitySDF(state_dim=4, alpha=4.0)
    with torch.no_grad():
        last = sdf.net[-1]
        assert isinstance(last, nn.Linear) and last.bias is not None
        last.bias.fill_(5.0)
    actor = IntentActionActor(latent_dim=4, act_dim=2)
    symp = SymplecticPredictor(latent_dim=4, act_dim=2)
    planner = ShieldedPlanner(actor, sdf, tau_max=0.0)
    z = torch.zeros(4, 4)
    act, rejected = planner.plan(z, z + 1.0, torch.zeros(4, 2), symp.step, num_samples=16)
    assert rejected is True
    assert torch.allclose(act, torch.zeros_like(act))
    assert torch.isfinite(eikonal_loss(sdf, z, mode="directional"))
    assert torch.isfinite(eikonal_loss(sdf, z, mode="autograd"))


def test_iterative_shield_rescues_corridor_where_oneshot_fails() -> None:
    torch.manual_seed(9)
    # Linear SDF: raw_sdf(s) = s[..., 0] > 0 is unsafe (so s[..., 0] <= -0.05 is safe)
    sdf = ViabilitySDF(state_dim=2, alpha=4.0)
    sdf.net = nn.Sequential(nn.Linear(2, 1))
    with torch.no_grad():
        lin = sdf.net[0]
        assert isinstance(lin, nn.Linear)
        lin.weight.copy_(torch.tensor([[2.0, 0.0]]))
        lin.bias.fill_(0.1)
    actor = IntentActionActor(latent_dim=2, act_dim=2)
    with torch.no_grad():
        actor.mean_head.bias.copy_(torch.tensor([3.0, 0.0]))
        actor.log_std_head.bias.fill_(-4.5)  # tight std around +0.995 -> unsafe in 1-shot
    step_fn = lambda z, a: z + 0.5 * a  # noqa: E731
    planner = ShieldedPlanner(actor, sdf, tau_max=0.0)
    z = torch.zeros(2, 2)
    _, rej_1 = planner.plan(z, z + 1.0, torch.zeros(2, 2), step_fn, num_samples=16, rounds=1)
    act_3, rej_3 = planner.plan(z, z + 1.0, torch.zeros(2, 2), step_fn, num_samples=16, rounds=3)
    assert rej_1 is True
    assert rej_3 is False
    assert bool(ViabilitySDF.is_safe(sdf(step_fn(z, act_3)), 0.0).all())


def test_cow_point_ab_rollback_and_base_sha256_invariance() -> None:
    torch.manual_seed(5)
    cow = CoWFastLinear(in_features=6, out_features=4, rank=4, tau_gate=0.15)
    sha_before = cow.base_sha256()
    x = torch.randn(32, 6)
    target = x[:, :4] * 2.0 - 0.5
    loss_before = float(F.mse_loss(cow(x, surprise=0.0), target).item())
    for _ in range(40):
        loss_b, rolled = cow.guarded_adapt_step(x, target, surprise=0.8, lr=0.2)
        assert rolled is False
    assert cow.base_sha256() == sha_before
    assert loss_b < loss_before * 0.25
    # Poisoned step (huge lr overshoots -> Point-A/B rollback preserves Point-A & base SHA)
    snap_a = cow.snapshot_point_a()
    _, rolled_bad = cow.guarded_adapt_step(x, target, surprise=0.8, lr=100.0)
    assert rolled_bad is True
    assert torch.equal(cow.fast_b, snap_a[1])
    assert cow.base_sha256() == sha_before


def test_flow_coupled_cvar_shield_rejects_unsafe_branch() -> None:
    torch.manual_seed(13)
    sdf = ViabilitySDF(state_dim=2, alpha=4.0)
    sdf.net = nn.Sequential(nn.Linear(2, 1))
    with torch.no_grad():
        lin = sdf.net[0]
        assert isinstance(lin, nn.Linear)
        lin.weight.copy_(torch.tensor([[2.0, 0.0]]))
        lin.bias.fill_(-1.0)  # safe at x <= 0.5, unsafe for x > 0.5
    flow = ConditionalFlowField(latent_dim=2, act_dim=2, hidden_dim=8)
    for p in flow.parameters():
        nn.init.zeros_(p)  # Euler keeps initial N(0, I) noise; P(x > 0.5) ~ 0.31 per branch
    planner = ShieldedPlanner(IntentActionActor(2, 2), sdf, tau_max=0.0)
    safe_step = lambda z, _a: z  # noqa: E731
    z0 = torch.zeros(2, 2)
    _, rej_det = planner.plan(z0, torch.ones(2, 2), torch.zeros(2, 2), safe_step, num_samples=8)
    _, rej_flow = planner.plan(
        z0, torch.ones(2, 2), torch.zeros(2, 2), safe_step,
        num_samples=8, rounds=1, flow_field=flow, flow_branches=16,
    )
    assert rej_det is False and rej_flow is True

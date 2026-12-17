"""Tests for POMDP LatentBeliefFilter, true GENERIC feedback, and v0.6.0 core fixes."""

from __future__ import annotations

import pytest
import torch

from jepa_core.contracts import PhaseSpaceLayout
from jepa_core.dynamics import (
    BeliefState,
    CoWFastLinear,
    GenericEntropyStep,
    LatentBeliefFilter,
    SymplecticPredictor,
)


def test_pomdp_belief_filter_10_step_occlusion_and_recovery() -> None:
    torch.manual_seed(60)
    bf = LatentBeliefFilter(latent_dim=4, init_q=0.005, init_r=0.003)
    dt = 0.1

    def transition(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q, p = z[..., :2], z[..., 2:]
        p_next = p + dt * a
        q_next = q + dt * p_next
        return torch.cat([q_next, p_next], dim=-1)

    z_true = torch.tensor([[0.0, 0.0, 0.6, -0.4]])
    belief = BeliefState(mu=z_true.clone(), log_var=torch.full_like(z_true, -6.0))
    act = torch.tensor([[0.15, -0.1]])

    tr_vars: list[float] = []
    errs: list[float] = []
    for step in range(15):
        z_true = transition(z_true, act)
        belief = bf.predict(belief, act, transition)
        occluded = 3 <= step <= 12
        mask = torch.tensor([[0.0 if occluded else 1.0]])
        z_obs = z_true + (0.0 if occluded else 0.01) * torch.randn_like(z_true)
        if occluded:
            pre_mu, pre_lv = belief.mu.clone(), belief.log_var.clone()
            belief = bf.update(belief, z_obs + 99.0, obs_mask=mask)
            assert torch.allclose(belief.mu, pre_mu) and torch.allclose(belief.log_var, pre_lv)
        else:
            belief = bf.update(belief, z_obs, obs_mask=mask)
        tr_vars.append(float(belief.var.sum(dim=-1).item()))
        errs.append(float((belief.mu - z_true).norm(dim=-1).item()))

    # Strict monotonic tr(var) growth throughout steps 3..12 occlusion
    for k in range(4, 13):
        assert tr_vars[k] > tr_vars[k - 1]
    # Sharp uncertainty collapse on re-observation at step 13 + tracking recovery
    assert tr_vars[13] < 0.5 * tr_vars[12]
    assert errs[13] < errs[12] + 0.05 and errs[14] < 0.15


def test_true_generic_convex_internal_energy_and_entropy_dissipation_feedback() -> None:
    torch.manual_seed(61)
    gen = GenericEntropyStep(latent_dim=4, act_dim=2, dt=0.05, integrator="tao", hidden_dim=16)
    q = torch.randn(12, 2) * 0.5
    p = torch.randn(12, 2) * 0.8 + 0.3
    a = torch.zeros(12, 2)

    # Temperature T(s) = U'(s) strictly positive and state-dependent
    s_lo, s_hi = torch.full((12, 1), -2.0), torch.full((12, 1), 3.0)
    t_lo, t_hi = gen.temperature(s_lo), gen.temperature(s_hi)
    assert float(t_lo.min().item()) > 0.0 and float((t_hi - t_lo).min().item()) > 0.0
    # DissipationNet genuinely depends on entropy s
    g_lo = gen.dissipation(q, p, cond=s_lo)
    g_hi = gen.dissipation(q, p, cond=s_hi)
    assert float((g_hi - g_lo).abs().max().item()) > 1e-4

    # Exact First Law U(s+ds) - U(s) = -dK across 10 multi-step rollouts
    z = torch.cat([q, p, torch.zeros(12, 1)], dim=-1)
    e_prev = gen.energy(z, a)
    for _ in range(10):
        z_next, ds = gen.step(z, a)
        e_next = gen.energy(z_next, a)
        assert float(ds.min().item()) >= -1e-6
        assert float((e_next - e_prev).abs().max().item()) < 5e-3
        z, e_prev = z_next, e_next


def test_gauge_cycle_residual_cold_start_ema_layout_and_cow_precision() -> None:
    torch.manual_seed(62)
    # 1. Tao + U(1) gauge cycle_residual uses exact sub_dt=-dt reverse step
    symp = SymplecticPredictor(
        latent_dim=4, act_dim=2, dt=0.05, integrator="tao", use_gauge=True, dissipative=True
    )
    z = torch.randn(8, 4) * 0.4
    a = torch.randn(8, 2) * 0.3
    res = symp.cycle_residual(z, a)
    assert float(res.max().item()) < 1e-5

    # 2. Cold-start EMA initializes cleanly from first observation
    symp_k = SymplecticPredictor(latent_dim=4, act_dim=2, dt=0.05, k_max=4)
    assert not bool(symp_k._surp_init.item())
    k0 = symp_k.adaptive_steps(12.5)
    assert bool(symp_k._surp_init.item()) and abs(float(symp_k._surp_ema.item()) - 12.5) < 1e-5
    assert 1 <= k0 <= 4

    # 3. PhaseSpaceLayout.unpack validates exact total_dim
    layout = PhaseSpaceLayout(q_dim=4, has_entropy=True, sem_dim=8)
    with pytest.raises(ValueError, match="expected last dim"):
        layout.unpack(torch.zeros(2, 8))

    # 4. CoWFastLinear uses calibrated _precision by default
    cow = CoWFastLinear(in_features=4, out_features=4, rank=6, tau_gate=0.1)
    errs = torch.randn(32, 4) * torch.tensor([0.05, 0.05, 5.0, 5.0])
    cow.calibrate_gate(errs)
    assert cow._prec_calibrated
    assert float(cow._precision[:2].mean().item()) > float(cow._precision[2:].mean().item()) * 10.0
    x = torch.randn(16, 4)
    tgt = cow.base(x) + 0.5 * x
    loss_val = cow.adapt_step(x, tgt, surprise=float(cow.tau_enter) + 1.0, lr=0.05)
    assert loss_val > 0.0

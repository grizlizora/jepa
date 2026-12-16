"""Regression tests for 14-DoF continuous reversibility, ACI tau, and CoW anchor replay."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.dynamics import CoWFastLinear, reversibility_margin, update_conformal_tau


def test_continuous_14dof_reversibility_and_aci_tau() -> None:
    torch.manual_seed(61)
    step14 = lambda z, a: z + 0.4 * a  # noqa: E731
    zp = torch.zeros(6, 14)
    m_rev = reversibility_margin(step14, zp, torch.full((6, 14), 0.2), act_dim=14, num_samples=16)
    m_irr = reversibility_margin(step14, zp, torch.full((6, 14), 3.0), act_dim=14, num_samples=16)
    assert torch.isfinite(m_rev).all() and m_rev.shape == (6,)
    assert float(m_rev.mean()) < 0.35 and float(m_irr.mean()) > 3.0

    tau = 0.8
    assert update_conformal_tau(tau, violated=True, alpha=0.05, gamma=0.05) < tau
    assert update_conformal_tau(tau, violated=False, alpha=0.05, gamma=0.05) > tau
    # Shield miss happens when an unsafe score (> 0.3) slips below tau; ACI tightens tau cleanly
    viol_count = 0
    for t in range(60):
        w_t = 0.5 + 0.1 * float(torch.sin(torch.tensor(float(t))))
        violated = (w_t > 0.3) and (w_t <= tau)
        viol_count += int(violated)
        tau = update_conformal_tau(tau, violated=violated, alpha=0.10, gamma=0.15)
    assert viol_count / 60 <= 0.20 and 0.30 <= tau <= 0.65


def test_cow_anchor_replay_blocks_impulse_noise_forgetting() -> None:
    torch.manual_seed(67)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=4, tau_gate=0.15)
    sha0, ax = cow.base_sha256(), torch.randn(16, 4)
    at = cow.base(ax) + 0.5 * ax
    for _ in range(15):
        cow.guarded_adapt_step(ax, at, surprise=0.9, lr=0.1)
    cow.record_anchor(ax, at)
    with torch.no_grad():
        anc_before = float(F.mse_loss(cow(ax, surprise=0.9), at).item())
    _, rolled = cow.guarded_adapt_step(
        ax + 2.0, at + 40.0, surprise=0.9, lr=0.05, max_anchor_drift=1.15
    )
    with torch.no_grad():
        anc_after = float(F.mse_loss(cow(ax, surprise=0.9), at).item())
    assert rolled is True and cow.base_sha256() == sha0 and abs(anc_after - anc_before) < 1e-6

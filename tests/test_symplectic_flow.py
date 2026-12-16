"""GS-2: Symplectic Leapfrog drift bound & Flow-JEPA bimodal branching tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.dynamics import SymplecticPredictor
from jepa_core.objectives import ConditionalFlowField, cfm_loss


def test_symplectic_adaptive_depth_and_20_step_bounded_drift() -> None:
    torch.manual_seed(7)
    pred = SymplecticPredictor(latent_dim=8, act_dim=2, dt=0.1, k_max=4)
    assert pred.adaptive_steps(torch.tensor(0.0)) == 1
    assert pred.adaptive_steps(torch.tensor(1.0)) == 4
    z0 = torch.randn(16, 8)
    acts = torch.zeros(16, 20, 2)
    with torch.no_grad():
        no_grad_step = pred.step(z0, acts[:, 0])
    assert no_grad_step.grad_fn is None
    traj = pred.rollout(z0, acts, surprise=torch.tensor(0.5))
    assert traj.shape == (16, 20, 8)
    assert torch.isfinite(traj).all()
    # Energy / norm stays bounded over 20 steps
    assert float(traj.norm(dim=-1).max().item()) < float(z0.norm(dim=-1).max().item()) * 3.0 + 2.0


def test_flow_matching_captures_bimodal_futures_without_averaging() -> None:
    torch.manual_seed(11)
    field = ConditionalFlowField(latent_dim=2, act_dim=2, hidden_dim=64)
    opt = torch.optim.Adam(field.parameters(), lr=5e-3)
    z_t = torch.zeros(128, 2)
    a_t = torch.zeros(128, 2)
    # Bimodal targets at (0, +2) and (0, -2)
    signs = (torch.randint(0, 2, (128, 1)).float() * 2.0 - 1.0)
    z_next = torch.cat([torch.zeros(128, 1), signs * 2.0], dim=-1)
    for _ in range(120):
        opt.zero_grad()
        loss = cfm_loss(field, z_t, a_t, z_next)
        loss.backward()
        opt.step()
    samples = field.sample(torch.zeros(64, 2), torch.zeros(64, 2), steps=12)
    # Samples should capture BOTH +2 and -2 modes, never collapse or average to (0, 0)
    assert (samples[:, 1] > 1.0).any() and (samples[:, 1] < -1.0).any()
    assert float(samples[:, 1].abs().mean().item()) > 1.0
    assert float(F.mse_loss(samples[:, 0], torch.zeros(64)).item()) < 0.5

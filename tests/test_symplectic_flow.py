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


def test_port_hamiltonian_dissipation_learns_friction_and_stays_passive() -> None:
    torch.manual_seed(21)
    dt, steps = 0.2, 12
    q, p = torch.randn(32, 2), torch.randn(32, 2)
    traj_list = [torch.cat([q, p], dim=-1)]
    for _ in range(steps):
        p = 0.85 * p - dt * q
        q = q + dt * p
        traj_list.append(torch.cat([q, p], dim=-1))
    traj = torch.stack(traj_list, dim=1)
    acts = torch.zeros(32, steps, 2)

    losses: dict[bool, float] = {}
    for diss in (False, True):
        model = SymplecticPredictor(latent_dim=4, act_dim=2, dt=dt, k_max=1, dissipative=diss)
        assert (model.dissipation_rate(traj[:, 0, :2], traj[:, 0, 2:]) >= 0.0).all()
        opt = torch.optim.Adam(model.parameters(), lr=2e-2)
        for _ in range(80):
            opt.zero_grad()
            pred = model.rollout(traj[:, 0], acts)
            F.mse_loss(pred, traj[:, 1:]).backward()
            opt.step()
        with torch.no_grad():
            pred = model.rollout(traj[:, 0], acts)
            losses[diss] = float(F.mse_loss(pred, traj[:, 1:]).item())
            if diss:
                assert (model.dissipation_rate(traj[:, 0, :2], traj[:, 0, 2:]) >= 0.0).all()
                ke = pred[..., 2:].square().sum(dim=-1)
                assert float(ke[:, -1].mean().item()) < float(ke[:, 0].mean().item())
    assert losses[True] < losses[False] * 0.5


def test_state_dependent_force_and_jump_gate() -> None:
    torch.manual_seed(29)
    symp = SymplecticPredictor(latent_dim=6, act_dim=2, dt=0.1, k_max=2, jump_gate=True)
    q1 = torch.tensor([[0.8, -0.3, 0.2]], requires_grad=True)
    q2 = torch.tensor([[-0.7, 0.9, -0.5]], requires_grad=True)
    a = torch.tensor([[0.9, -0.6]])
    a0 = torch.zeros_like(a)
    f1 = torch.autograd.grad((symp.potential(q1, a) - symp.potential(q1, a0)).sum(), q1)[0]
    f2 = torch.autograd.grad((symp.potential(q2, a) - symp.potential(q2, a0)).sum(), q2)[0]
    assert float((f1 - f2).norm().item()) > 1e-4
    out = symp.step(torch.randn(4, 6), torch.randn(4, 2))
    assert out.shape == (4, 6) and torch.isfinite(out).all()


def test_anisotropic_mass_varies_with_q_and_learns_variable_inertia() -> None:
    torch.manual_seed(37)
    dt, steps = 0.2, 10
    q = torch.rand(48, 2) * 3.0 - 1.5
    p = torch.randn(48, 2) * 1.5
    traj_list = [torch.cat([q, p], dim=-1)]
    for _ in range(steps):
        p = p - dt * 0.5 * q
        q = q + dt * (0.4 + 0.6 * torch.cos(q)) * p
        traj_list.append(torch.cat([q, p], dim=-1))
    traj = torch.stack(traj_list, dim=1)
    acts = torch.zeros(48, steps, 2)

    losses: dict[bool, float] = {}
    for aniso in (False, True):
        m = SymplecticPredictor(
            latent_dim=4, act_dim=2, dt=dt, k_max=1, dissipative=False, anisotropic_mass=aniso
        )
        m1, m2 = m.inv_mass(torch.zeros(1, 2)), m.inv_mass(torch.full((1, 2), 2.5))
        assert (m1 > 0.0).all() and (m2 > 0.0).all()
        if aniso:
            assert float((m1 - m2).norm().item()) > 1e-3
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        for _ in range(100):
            opt.zero_grad()
            F.mse_loss(m.rollout(traj[:, 0], acts), traj[:, 1:]).backward()
            opt.step()
        with torch.no_grad():
            losses[aniso] = float(F.mse_loss(m.rollout(traj[:, 0], acts), traj[:, 1:]).item())
    assert losses[True] < losses[False] * 0.5


def test_non_separable_coriolis_grad_h_q_depends_on_p() -> None:
    torch.manual_seed(41)
    q, a = torch.randn(4, 3), torch.randn(4, 2)
    p0, p1 = torch.zeros(4, 3), torch.full((4, 3), 2.5)
    symp_aniso = SymplecticPredictor(6, 2, anisotropic_mass=True)
    diff = symp_aniso._grad_h_q(q, p1, a) - symp_aniso._grad_h_q(q, p0, a)
    assert float(diff.norm().item()) > 1e-4
    assert torch.isfinite(symp_aniso._grad_h_q(q, p1, a)).all()
    symp_iso = SymplecticPredictor(6, 2, anisotropic_mass=False)
    assert torch.allclose(symp_iso._grad_h_q(q, p1, a), symp_iso._grad_h_q(q, p0, a))
    cyc = symp_aniso.cycle_residual(torch.cat([q, p1], dim=-1), a)
    assert torch.isfinite(cyc).all() and float(cyc.max().item()) < 1e-2


def test_flow_rollout_branches_shape_and_diversity() -> None:
    torch.manual_seed(43)
    flow = ConditionalFlowField(latent_dim=6, act_dim=2, hidden_dim=16)
    branches = flow.rollout_branches(torch.zeros(3, 6), torch.randn(3, 5, 2), num_branches=4)
    assert branches.shape == (3, 4, 5, 6) and torch.isfinite(branches).all()
    assert float(branches.std(dim=1).mean().item()) > 1e-3

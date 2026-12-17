"""Pillar 2A tests: Tao 4d extended phase-space symplecticity & GENERIC metriplectic entropy."""

from __future__ import annotations

import torch

from jepa_core.dynamics import GenericEntropyStep, SymplecticPredictor, tao_step_4d


def test_tao_4d_symplecticity_reversibility_and_200_step_energy() -> None:
    torch.manual_seed(7)
    d = 2
    symp = SymplecticPredictor(2 * d, 2, dt=0.05, k_max=1, dissipative=False, integrator="tao")
    z0, a0 = torch.tensor([[0.6, -0.4, 0.3, 0.5]]), torch.zeros(1, 2)
    assert float(symp.cycle_residual(z0, a0).max().item()) < 1e-6

    z4 = torch.tensor([0.5, -0.3, 0.4, 0.2, 0.5, -0.3, 0.4, 0.2], dtype=torch.float64)
    a64 = torch.zeros(2, dtype=torch.float64)

    def _pot(q: torch.Tensor, _a: torch.Tensor) -> torch.Tensor:
        return 0.5 * (q.square().sum(dim=-1)) + 0.2 * (q[..., 0] * q[..., 1])

    def _minv(q: torch.Tensor) -> torch.Tensor:
        c = 0.25 * torch.sin(q[..., 0] + q[..., 1])
        r0 = torch.stack([1.0 + 0.3 * q[..., 0].square(), c], dim=-1)
        r1 = torch.stack([c, 1.0 + 0.3 * q[..., 1].square()], dim=-1)
        return torch.stack([r0, r1], dim=-2)

    jac = torch.func.jacrev(lambda zz: tao_step_4d(zz, a64, 0.03, _pot, _minv, omega=10.0))(z4)
    eye2 = torch.eye(d, dtype=torch.float64)
    j1 = torch.cat([
        torch.cat([torch.zeros_like(eye2), eye2], 1),
        torch.cat([-eye2, torch.zeros_like(eye2)], 1),
    ], 0)
    j4 = torch.block_diag(j1, j1)
    assert float((jac.T @ j4 @ jac - j4).norm().item()) < 1e-4

    def _energy(zz: torch.Tensor) -> float:
        q, p = zz[:d], zz[d : 2 * d]
        return float((0.5 * (p * (_minv(q) @ p)).sum() + _pot(q, a64)).item())

    e0, cur, max_err = _energy(z4), z4, 0.0
    for _ in range(200):
        cur = tao_step_4d(cur, a64, 0.02, _pot, _minv, omega=15.0)
        max_err = max(max_err, abs(_energy(cur) - e0))
    assert max_err < 1e-2

    # Direct 200-step SymplecticPredictor.rollout(..., integrator="tao") stability check
    symp64 = SymplecticPredictor(2 * d, 2, dt=0.02, k_max=1, dissipative=False, integrator="tao").double()  # noqa: E501
    with torch.no_grad():
        z0_64 = torch.tensor([[0.4, -0.3, 0.3, 0.2]], dtype=torch.float64)
        acts_200 = torch.zeros(1, 200, 2, dtype=torch.float64)
        roll = symp64.rollout(z0_64, acts_200)
        assert roll.shape == (1, 200, 4) and torch.isfinite(roll).all()
        assert symp64.full_mass is not None
        q_r, p_r = roll[0, :, :d], roll[0, :, d:]
        k_r = 0.5 * torch.einsum("ti,tij,tj->t", p_r, symp64.full_mass(q_r), p_r)
        v_r = symp64.potential(q_r, acts_200[0])
        e_traj = k_r + v_r
        assert float((e_traj - e_traj[0]).abs().max().item()) < 5e-2


def test_generic_entropy_first_and_second_law_separation() -> None:
    torch.manual_seed(11)
    gen = GenericEntropyStep(latent_dim=4, act_dim=2, dt=0.04, integrator="tao").double()
    z0 = torch.tensor([[0.4, -0.3, 0.9, -0.7, 0.0]], dtype=torch.float64)
    a0 = torch.zeros(1, 2, dtype=torch.float64)
    with torch.no_grad():
        e0 = gen.energy(z0, a0)
        zc, ds_cons = gen.step(z0, a0, apply_dissipation=False, sub_steps=6)
        zd, ds_diss = gen.step(z0, a0, apply_dissipation=True, sub_steps=6)
        assert float(ds_cons.abs().max().item()) == 0.0
        assert float(ds_diss.min().item()) > 1e-4
        assert float((gen.energy(zd, a0) - e0).abs().max().item()) < 1e-4
        assert float((gen.energy(zc, a0) - e0).abs().max().item()) < 1e-4
        # Multi-step GENERIC rollout: monotonic entropy production + exact 1st Law conservation
        cur, ds_tot = z0, 0.0
        for _ in range(15):
            cur, ds_k = gen.step(cur, a0, apply_dissipation=True, sub_steps=6)
            assert float(ds_k.min().item()) >= 0.0
            ds_tot += float(ds_k.item())
        assert ds_tot > 1e-3
        assert float((gen.energy(cur, a0) - e0).abs().max().item()) < 2e-3

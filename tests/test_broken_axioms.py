"""Pillar 2B tests: Whitened SIGReg, SLQ SADL, Unbiased Eikonal U-stat, HJ, Null-Space CoW."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import (
    CoWFastLinear,
    ViabilitySDF,
    directional_eikonal_loss,
    hj_viability_loss,
)
from jepa_core.eval import check_grad_isolation
from jepa_core.objectives import (
    SADL,
    SIGReg,
    excitation_capacity,
    kinetic_whitened_sigreg,
    slq_excitation_capacity,
)


def test_gauss_hermite_and_kinetic_whitened_sigreg_bimodal_double_well() -> None:
    torch.manual_seed(19)
    n = 1024
    signs = torch.randint(0, 2, (n, 1)).float() * 2.0 - 1.0
    q = signs + 0.15 * torch.randn(n, 1)  # bimodal double-well V(q) = (q^2 - 1)^2
    inv_mass = lambda qq: 0.5 + qq.square()  # noqa: E731
    p = torch.randn(n, 1) / inv_mass(q).sqrt()  # Gibbs p ~ N(0, M(q))
    sigreg = SIGReg(knots=17, num_proj=128)
    l_iso = float(sigreg(torch.cat([q, p], dim=-1)).item()) / n
    l_white = float(kinetic_whitened_sigreg(sigreg, q, p, inv_mass).item()) / n
    assert l_white < 0.05 and l_iso > l_white * 5.0

    # Full SPD Cholesky branch: M_inv(q) [N, d, d] with off-diagonal coupling + U(1) gauge A(q)
    torch.manual_seed(21)
    q2 = torch.randn(1024, 2)
    l_true = torch.tensor([[1.5, 0.0], [0.8, 1.2]]).expand(1024, 2, 2)
    m_inv_spd = l_true @ l_true.transpose(-1, -2)
    gauge = lambda qq: 0.7 * torch.stack([-qq[:, 1], qq[:, 0]], dim=-1)  # noqa: E731
    eps = torch.randn(1024, 2)
    # p - A(q) = L^{-T} eps so L^T (p - A(q)) = eps ~ N(0, I)
    pi = torch.linalg.solve_triangular(l_true.transpose(-1, -2), eps.unsqueeze(-1), upper=True).squeeze(-1)  # noqa: E501
    p2 = pi + gauge(q2)
    l_spd = float(kinetic_whitened_sigreg(sigreg, q2, p2, lambda _: m_inv_spd, gauge).item()) / 1024
    l_raw_p = float(sigreg(p2).item()) / 1024
    assert l_spd < 0.05 and l_raw_p > l_spd * 3.0


def test_slq_detects_rank64_collapse_where_64d_jl_sketch_misses() -> None:
    torch.manual_seed(23)
    h_rank64 = ((torch.randn(256, 64) @ torch.randn(64, 256)) / 8.0).requires_grad_(True)
    h_iso = torch.randn(256, 256)
    exact_c = float(excitation_capacity(h_rank64.detach(), snr=9.0).item())
    slq_t = slq_excitation_capacity(h_rank64, snr=9.0, num_probes=12, lanczos_steps=12)
    slq_c = float(slq_t.detach().item())
    proj = torch.randn(256, 64) / 8.0
    jl64_c = float(excitation_capacity(h_rank64.detach() @ proj, snr=9.0).item())
    assert abs(slq_c - exact_c) < 0.05
    assert jl64_c - slq_c > 0.25

    z_iso = h_iso[:, :32].detach().clone().requires_grad_(True)
    z_col = h_rank64[:, :32].detach().clone().requires_grad_(True)
    sig = SIGReg(knots=17, num_proj=64)
    sadl = SADL(sketch_dim=64, num_sketches=2, use_slq=True)
    d0 = sig(torch.zeros_like(z_iso))
    l_iso = sadl(h_iso, z_iso, sig(z_iso), d0)
    l_col = sadl(h_rank64, z_col, sig(z_col), d0)
    assert check_grad_isolation(l_col, z_col) and float(l_col.item()) > float(l_iso.item()) * 3.0


def test_unbiased_eikonal_ustat_and_hj_viability_doomed_states() -> None:
    torch.manual_seed(31)
    sdf = ViabilitySDF(state_dim=4, alpha=4.0)
    lin = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[0.5, 0.0, 0.0, 0.0]]))
    sdf.net = nn.Sequential(lin)
    opt = torch.optim.Adam(sdf.parameters(), lr=3e-2)
    s_data = torch.randn(128, 4)
    for _ in range(120):
        opt.zero_grad()
        directional_eikonal_loss(sdf, s_data, subsample=64, num_dirs=8).backward()
        opt.step()
    wnorm = float(lin.weight.norm().item())
    assert 0.96 <= wnorm <= 1.04

    torch.manual_seed(32)
    sdf_hj = ViabilitySDF(state_dim=2, alpha=4.0, hidden_dim=32)
    step_1d = lambda z, a: torch.stack([z[:, 0] + 0.25 * z[:, 1], z[:, 1] + 0.25 * a[:, 0]], -1)  # noqa: E501, E731
    xs = torch.rand(256) * 1.4 - 0.2
    vs = torch.rand(256) * 3.0 - 1.0
    z_grid = torch.stack([xs, vs], dim=-1)
    unsafe_lbl = torch.where(z_grid[:, 0] >= 1.0, 1.0, -1.0)
    opt_hj = torch.optim.Adam(sdf_hj.parameters(), lr=2e-2)
    for _ in range(140):
        opt_hj.zero_grad()
        hj_viability_loss(sdf_hj, step_1d, z_grid, unsafe_lbl, act_dim=1, gamma=0.95).backward()
        opt_hj.step()
    with torch.no_grad():
        doomed = sdf_hj.raw_sdf(torch.tensor([[0.80, 1.8]]))
        safe = sdf_hj.raw_sdf(torch.tensor([[0.80, -0.8]]))
    assert float(doomed.item()) > 0.2 and float(safe.item()) < 0.0


def test_cow_nullspace_projection_adapts_with_zero_anchor_forgetting() -> None:
    torch.manual_seed(37)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=16, tau_gate=0.15)
    ax = torch.randn(4, 4)
    at = cow.base(ax) + 0.3 * ax
    cow.record_anchor(ax, at)
    with torch.no_grad():
        y_anc_before = cow(ax, surprise=0.9).clone()
    x_new = torch.randn(16, 4) + 2.0
    t_new = cow.base(x_new) - 1.5 * x_new
    loss0 = float(F.mse_loss(cow(x_new, surprise=0.9), t_new).item())
    rollbacks = 0
    for _ in range(25):
        loss_cur, rolled = cow.guarded_adapt_step(
            x_new, t_new, surprise=0.9, lr=0.15, nullspace_project=True
        )
        rollbacks += int(rolled)
    with torch.no_grad():
        y_anc_after = cow(ax, surprise=0.9)
    assert rollbacks == 0 and loss_cur < loss0 * 0.5
    assert float((y_anc_after - y_anc_before).abs().max().item()) < 1e-4

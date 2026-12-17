"""GS-1: Dual Anti-Collapse (SIGReg + SADL) & target gradient isolation tests."""

from __future__ import annotations

import torch

from jepa_core.eval import check_grad_isolation, rankme
from jepa_core.objectives import SADL, SIGReg, excitation_capacity, slq_excitation_capacity


def test_sigreg_and_sadl_gradient_isolation() -> None:
    torch.manual_seed(0)
    h = torch.randn(64, 32, requires_grad=True)
    z = torch.randn(64, 16, requires_grad=True)
    sigreg = SIGReg(knots=17, num_proj=256)
    sadl = SADL(snr=9.0, ridge=1e-3, alpha=0.5)
    d_zero = sigreg(torch.zeros_like(z))
    d_z = sigreg(z)
    loss_sadl = sadl(h, z, d_z, d_zero)
    assert check_grad_isolation(loss_sadl, z), "SADL must NOT leak gradients into Z (L2)"
    g_h = torch.autograd.grad(loss_sadl, h, retain_graph=True)[0]
    assert torch.isfinite(g_h).all()


def test_sadl_penalizes_collapsed_h_even_when_z_is_gaussian() -> None:
    torch.manual_seed(1)
    z_gauss = torch.randn(64, 16, requires_grad=True)
    h_healthy = torch.randn(64, 32, requires_grad=True)
    # Collapsed H: rank-1 constant + tiny noise
    base = torch.randn(64, 1)
    h_collapsed = (base @ torch.ones(1, 32) + 1e-4 * torch.randn(64, 32)).requires_grad_(True)
    sigreg = SIGReg(knots=17, num_proj=256)
    sadl = SADL(snr=9.0, ridge=1e-3, alpha=0.5)
    d_zero = sigreg(torch.zeros_like(z_gauss))
    d_z = sigreg(z_gauss)
    l_healthy = sadl(h_healthy, z_gauss, d_z, d_zero)
    l_collapsed = sadl(h_collapsed, z_gauss, d_z, d_zero)
    assert float(l_collapsed.item()) > float(l_healthy.item()) * 10.0
    assert rankme(h_healthy) > rankme(h_collapsed) * 5.0


def test_sketched_sadl_high_dim_4096_linear_and_detects_collapse() -> None:
    torch.manual_seed(3)
    h_healthy = torch.randn(32, 4096, requires_grad=True)
    h_collapsed = (
        torch.randn(32, 1) @ torch.ones(1, 4096) + 1e-4 * torch.randn(32, 4096)
    ).requires_grad_(True)
    z = torch.randn(32, 64, requires_grad=True)
    sigreg = SIGReg(knots=17, num_proj=128)
    sadl = SADL(snr=9.0, ridge=1e-3, alpha=0.5, sketch_dim=64)
    d_zero, d_z = sigreg(torch.zeros_like(z)), sigreg(z)

    l_healthy = sadl(h_healthy, z, d_z, d_zero)
    l_collapsed = sadl(h_collapsed, z, d_z, d_zero)
    assert torch.isfinite(l_healthy) and torch.isfinite(l_collapsed)
    assert check_grad_isolation(l_collapsed, z)
    g_h = torch.autograd.grad(l_healthy, h_healthy, retain_graph=True)[0]
    assert torch.isfinite(g_h).all()
    assert float(l_collapsed.item()) > float(l_healthy.item()) * 10.0


def test_multi_sketch_sadl_b16_d4096_ensemble() -> None:
    torch.manual_seed(19)
    h_iso = torch.randn(16, 4096, requires_grad=True)
    h_rank2 = (
        torch.randn(16, 2) @ torch.ones(2, 4096) + 1e-4 * torch.randn(16, 4096)
    ).requires_grad_(True)
    z = torch.randn(16, 32, requires_grad=True)
    sigreg = SIGReg(knots=17, num_proj=128)
    sadl = SADL(snr=9.0, ridge=1e-3, alpha=0.5, sketch_dim=64, num_sketches=4)
    d_zero, d_z = sigreg(torch.zeros_like(z)), sigreg(z)

    l_iso = sadl(h_iso, z, d_z, d_zero)
    l_col = sadl(h_rank2, z, d_z, d_zero)
    assert torch.isfinite(l_iso) and torch.isfinite(l_col)
    assert check_grad_isolation(l_col, z)
    assert float(l_col.item()) > float(l_iso.item()) * 5.0


def test_sadl_fifo_queue_populates_and_isolates_gradients() -> None:
    torch.manual_seed(29)
    sadl_iso = SADL(snr=9.0, ridge=1e-3, alpha=0.5, sketch_dim=64, num_sketches=4, queue_size=128)
    sadl_col = SADL(snr=9.0, ridge=1e-3, alpha=0.5, sketch_dim=64, num_sketches=4, queue_size=128)
    sigreg = SIGReg(knots=17, num_proj=64)
    for _ in range(5):
        z_p = torch.randn(16, 32)
        dz_p, d0_p = sigreg(z_p), sigreg(torch.zeros_like(z_p))
        _ = sadl_iso(torch.randn(16, 4096), z_p, dz_p, d0_p)
        h_c = torch.randn(16, 1) @ torch.ones(1, 4096) + 1e-4 * torch.randn(16, 4096)
        _ = sadl_col(h_c, z_p, dz_p, d0_p)
    assert sadl_iso.queue_len == 80 and sadl_col.queue_len == 80
    assert min(sadl_iso.sketch_dim or 0, max(4, (16 + sadl_iso.queue_len) // 2)) >= 32
    h_cur = torch.randn(16, 4096, requires_grad=True)
    h_col = (torch.randn(16, 1) @ torch.ones(1, 4096) + 1e-4 * torch.randn(16, 4096))
    z_cur = torch.randn(16, 32, requires_grad=True)
    d_zero, d_z = sigreg(torch.zeros_like(z_cur)), sigreg(z_cur)
    l_iso = sadl_iso(h_cur, z_cur, d_z, d_zero)
    l_col = sadl_col(h_col.requires_grad_(True), z_cur, d_z, d_zero)
    assert check_grad_isolation(l_iso, z_cur) and check_grad_isolation(l_col, z_cur)
    assert float(l_col.item()) > float(l_iso.item()) * 5.0


def test_sadl_and_slq_translation_invariance_and_point_collapse() -> None:
    torch.manual_seed(41)
    # Uniform square around (-1 +/- 1) shifted to (10 +/- 1) must yield identical capacity
    base = (torch.rand(64, 16) * 2.0 - 1.0) - 1.0
    shifted = base + 11.0
    c_base = float(excitation_capacity(base, snr=9.0).item())
    c_shift = float(excitation_capacity(shifted, snr=9.0).item())
    assert abs(c_base - c_shift) < 1e-5 and c_base > 0.7

    torch.manual_seed(42)
    s_base = float(slq_excitation_capacity(base, snr=9.0, num_probes=12, lanczos_steps=10).item())
    torch.manual_seed(42)
    s_shift = float(slq_excitation_capacity(shifted, snr=9.0, num_probes=12, lanczos_steps=10).item())  # noqa: E501
    assert abs(s_base - s_shift) < 1e-5 and s_base > 0.7

    # Exact point collapse (constant non-zero point) must return 0.0 for both exact and SLQ
    collapsed = torch.full((64, 16), 7.5)
    assert float(excitation_capacity(collapsed, snr=9.0).item()) == 0.0
    assert float(slq_excitation_capacity(collapsed, snr=9.0, num_probes=8, lanczos_steps=8).item()) == 0.0  # noqa: E501

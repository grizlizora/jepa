"""Tests for U(1) gauge holonomy, metric-consistent GENERIC, Slot/Masked/CrossModal JEPA."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.contracts import assert_btnd, seed_everything
from jepa_core.dynamics import (
    GenericEntropyStep,
    SlotSymplecticPredictor,
    SymplecticPredictor,
)
from jepa_core.dynamics.cow_anchor import AnchorBuffer
from jepa_core.models import CrossModalJEPA, SlotVisualEncoder
from jepa_core.objectives import MaskedTokenPredictor, masked_jepa_loss, sample_block_mask


def test_u1_gauge_holonomy_beats_zero_gauge_on_cyclotron() -> None:
    """2D charged particle in uniform B-field: gauge A(q) captures Lorentz rotation, A=0 fails."""
    seed_everything(7)
    dt, b_field, n_pts = 0.1, 2.0, 128
    q0 = torch.randn(n_pts, 2) * 0.5
    v0 = torch.randn(n_pts, 2) * 0.8
    # Canonical momentum p = v + A(q), A(q) = 0.5 * B * (-q_y, q_x)
    a0 = 0.5 * b_field * torch.stack([-q0[:, 1], q0[:, 0]], dim=-1)
    p0 = v0 + a0
    ang = b_field * dt
    ca, sa = math.cos(ang), math.sin(ang)
    v1 = torch.stack([ca * v0[:, 0] + sa * v0[:, 1], -sa * v0[:, 0] + ca * v0[:, 1]], dim=-1)
    q1 = q0 + 0.5 * dt * (v0 + v1)
    a1 = 0.5 * b_field * torch.stack([-q1[:, 1], q1[:, 0]], dim=-1)
    p1 = v1 + a1
    z0, z1 = torch.cat([q0, p0], dim=-1), torch.cat([q1, p1], dim=-1)
    act = torch.zeros(n_pts, 1)

    def _fit(use_gauge: bool) -> float:
        seed_everything(11)
        symp = SymplecticPredictor(
            latent_dim=4, act_dim=1, hidden_dim=32, dt=dt,
            dissipative=False, integrator="tao", use_gauge=use_gauge,
        )
        opt = torch.optim.Adam(symp.parameters(), lr=1e-2)
        for _ in range(140):
            opt.zero_grad(set_to_none=True)
            z_pred = symp.step(symp.step(z0, act, dt_override=dt / 2), act, dt_override=dt / 2)
            loss = F.mse_loss(z_pred, z1)
            loss.backward()
            opt.step()
        with torch.no_grad():
            zp = symp.step(symp.step(z0, act, dt_override=dt / 2), act, dt_override=dt / 2)
            return float(F.mse_loss(zp, z1).item())

    err_no_gauge = _fit(False)
    err_gauge = _fit(True)
    assert err_gauge < 0.35 * err_no_gauge, f"gauge={err_gauge:.5f} vs no_gauge={err_no_gauge:.5f}"


def test_generic_metric_consistent_dissipation_nondiagonal_spd() -> None:
    """Implicit midpoint dissipation guarantees K(p') <= K(p) & dE=0 for non-diagonal SPD M^-1."""
    seed_everything(23)
    gen = GenericEntropyStep(latent_dim=4, act_dim=1, dt=0.1, integrator="tao", hidden_dim=16)
    m_fixed = torch.tensor([[3.0, 2.4], [2.4, 2.2]], dtype=torch.float32)

    class _StrongM(nn.Module):
        def forward(self, q: torch.Tensor) -> torch.Tensor:
            return m_fixed.to(q.device, q.dtype).expand(q.size(0), 2, 2)

    gen.symp.full_mass = _StrongM()  # type: ignore[assignment]
    q, p = torch.randn(32, 2), torch.randn(32, 2)
    k_before = gen.kinetic_energy(q, p)
    p_after = gen._metric_dissipate(q, p, dt=0.2)
    k_after = gen.kinetic_energy(q, p_after)
    assert float((k_after - k_before).max().item()) <= 1e-6

    z_ent = torch.cat([q, p, torch.zeros(32, 1)], dim=-1)
    act = torch.zeros(32, 1)
    e0 = gen.energy(z_ent, act)
    z1, ds = gen.step(z_ent, act, apply_dissipation=True, sub_steps=4)
    e1 = gen.energy(z1, act)
    assert z1.shape == z_ent.shape and float(ds.min().item()) >= -1e-6
    assert float((e1 - e0).abs().mean().item()) < 5e-2


def test_slot_encoder_and_symplectic_permutation_equivariance() -> None:
    """SlotSymplecticPredictor is strictly permutation-equivariant over [B, T, K, D] slots."""
    seed_everything(31)
    enc = SlotVisualEncoder(in_channels=3, num_slots=4, hidden_dim=16, latent_dim=8, iters=3)
    imgs = torch.randn(2, 3, 3, 32, 32)
    h_slots, z_slots = enc(imgs)
    assert_btnd(h_slots, "h_slots", dim=16)
    assert_btnd(z_slots, "z_slots", dim=8)
    patches = enc.encode_patches(imgs[:, 0])
    assert patches.ndim == 3 and patches.size(0) == 2

    pred = SlotSymplecticPredictor(slot_dim=8, act_dim=2, hidden_dim=16, dt=0.05)
    z0 = z_slots[:, 0]
    act = torch.randn(2, 2)
    perm = torch.tensor([2, 0, 3, 1])
    out_orig = pred.step_slots(z0, act)
    out_perm = pred.step_slots(z0[:, perm], act)
    assert torch.allclose(out_orig[:, perm], out_perm, atol=1e-5)
    roll = pred.rollout_slots(z0, torch.randn(2, 3, 2))
    assert_btnd(roll, "roll", dim=8)


def test_masked_jepa_and_cross_modal_and_anchor_diversity() -> None:
    """Masked JEPA loss, CrossModalJEPA dropout, and AnchorBuffer diversity eviction."""
    seed_everything(41)
    mask = sample_block_mask(4, 4, 4, mask_ratio=0.5)
    assert mask.shape == (4, 16) and mask.any() and (~mask).any()
    pred = MaskedTokenPredictor(dim=16, num_heads=2, max_tokens=16)
    tokens = torch.randn(4, 16, 16, requires_grad=True)
    loss = masked_jepa_loss(pred, tokens, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert tokens.grad is not None

    cm = CrossModalJEPA(latent_dim=12, hidden_dim=24)
    mods = {"vision": torch.randn(8, 12), "audio": torch.randn(8, 12), "text": torch.randn(8, 12)}
    cm_loss = cm.cross_modal_loss(mods, dropout_p=0.25)
    assert torch.isfinite(cm_loss)
    desync = cm.cross_modal_desync(mods["vision"].unsqueeze(1), mods["audio"].unsqueeze(1))
    assert desync.shape == (8, 1) and torch.isfinite(desync).all()

    buf = AnchorBuffer(max_size=4)
    for _ in range(3):
        buf.record(torch.randn(1, 4) * 0.01, torch.zeros(1, 2), max_size=4)
    outlier = torch.full((1, 4), 10.0)
    buf.record(outlier, torch.ones(1, 2), max_size=4)
    for _ in range(5):
        buf.record(torch.randn(1, 4) * 0.01, torch.zeros(1, 2), max_size=4)
    g = buf.gather(None, None, torch.device("cpu"), torch.float32)
    assert g is not None and g[0].size(0) == 4
    assert float((g[0] - outlier).norm(dim=-1).min().item()) < 1e-4

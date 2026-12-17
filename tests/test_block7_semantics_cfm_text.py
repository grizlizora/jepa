"""Tests for Block 7: semantic channel c_sem, composite Residual-CFM, and order-aware text."""

from __future__ import annotations

import torch

from jepa_core.contracts import PhaseSpaceLayout, seed_everything
from jepa_core.dynamics import GenericEntropyStep, SymplecticPredictor
from jepa_core.models import TextCommandEncoder
from jepa_core.objectives import ConditionalFlowField, residual_cfm_loss


def test_semantic_channel_layout_and_conditioned_mechanics() -> None:
    """[q, p, c_sem] evolves [q, p] mechanically and c_sem via gated residual, conditioning V."""
    seed_everything(71)
    layout = PhaseSpaceLayout(q_dim=4, has_tao=True, has_entropy=True, sem_dim=3)
    assert layout.total_dim == 4 * 4 + 1 + 3
    q, p, s, c = torch.randn(4, 4), torch.randn(4, 4), torch.zeros(4, 1), torch.randn(4, 3)
    packed = layout.pack(q, p, s=s, c_sem=c)
    assert packed.shape == (4, 20)
    up = layout.unpack(packed)
    assert torch.allclose(up["c_sem"], c) and torch.allclose(up["q"], q)

    symp = SymplecticPredictor(8, 2, dt=0.1, k_max=1, integrator="tao", sem_dim=3)
    a = torch.randn(4, 2)
    z1 = torch.cat([q, p, c], dim=-1)
    z2 = torch.cat([q, p, c + 2.5], dim=-1)
    out1, out2 = symp.step(z1, a), symp.step(z2, a)
    assert out1.shape == (4, 11)
    # c_sem must genuinely condition PotentialNet -> mechanical momenta differ when c_sem changes
    assert float((out1[:, :8] - out2[:, :8]).norm().item()) > 1e-4
    roll = symp.rollout(z1, torch.randn(4, 3, 2))
    assert roll.shape == (4, 3, 11) and torch.isfinite(roll).all()

    gen = GenericEntropyStep(8, 2, dt=0.05, integrator="tao", sem_dim=3)
    z_ent = torch.cat([q, p, s, c], dim=-1)
    z_next, ds = gen.step(z_ent, a, apply_dissipation=True, sub_steps=2)
    assert z_next.shape == (4, 12) and float(ds.min().item()) >= -1e-6


def test_composite_residual_cfm_flows_gradients_and_models_bimodal_residual() -> None:
    """Residual-CFM backpropagates into z_t & symplectic drift and recovers both bimodal modes."""
    seed_everything(72)
    symp = SymplecticPredictor(8, 2, dt=0.1, k_max=1)
    flow = ConditionalFlowField(8, 2, hidden_dim=48, residual=True, noise_scale=0.25)
    z_t = torch.randn(32, 8, requires_grad=True)
    a_t = torch.randn(32, 2)
    z_drift = symp.step(z_t, a_t)
    z_next = z_drift.detach() + (torch.randint(0, 2, (32, 1)).float() * 2.0 - 1.0) * 0.6
    loss = residual_cfm_loss(flow, z_t, a_t, z_next, z_drift)
    loss.backward()
    assert z_t.grad is not None and float(z_t.grad.norm().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.norm().item()) > 0.0 for p in symp.parameters())

    # Fit Residual-CFM on bimodal +/-1.5 residual along dim 0 and verify both modes are recovered
    flow_bi = ConditionalFlowField(4, 2, hidden_dim=64, residual=True, noise_scale=0.5)
    opt = torch.optim.Adam(flow_bi.parameters(), lr=1e-2)
    z0_fix, a0_fix = torch.zeros(128, 4), torch.zeros(128, 2)
    zd_fix = torch.zeros(128, 4)
    offset = torch.zeros(128, 4)
    for _ in range(300):
        opt.zero_grad()
        signs = torch.randint(0, 2, (128,)).float() * 2.0 - 1.0
        offset.zero_()
        offset[:, 0] = 1.5 * signs
        residual_cfm_loss(flow_bi, z0_fix, a0_fix, zd_fix + offset, zd_fix).backward()
        opt.step()

    with torch.no_grad():
        samp = flow_bi.sample_composite(z0_fix, a0_fix, zd_fix, steps=20)
        res0 = (samp - zd_fix)[:, 0]
        pos_frac = float((res0 > 0.8).float().mean().item())
        neg_frac = float((res0 < -0.8).float().mean().item())
        mode_err = float(torch.minimum((res0 - 1.5).abs(), (res0 + 1.5).abs()).mean().item())
    assert samp.shape == z0_fix.shape and torch.isfinite(samp).all()
    assert pos_frac >= 0.30 and neg_frac >= 0.30 and mode_err < 0.35


def test_text_command_encoder_order_sensitivity_and_external_embed() -> None:
    """Order-aware bigrams distinguish word order; external text_embed projects cleanly."""
    seed_everything(73)
    dev = torch.device("cpu")
    enc = TextCommandEncoder(vocab_dim=96, latent_dim=16, embed_dim=32)
    z_a = enc.encode_text("push red left", dev)
    z_b = enc.encode_text("push left red", dev)
    z_c = enc.encode_text("push red left", dev)
    assert torch.allclose(z_a, z_c, atol=1e-6)
    assert float((z_a - z_b).norm().item()) > 1e-3, "Word-order permutation collapsed!"

    ext = torch.randn(2, 32)
    z_ext = enc.encode_text("", dev, text_embed=ext)
    assert z_ext.shape == (2, 16) and torch.isfinite(z_ext).all()


def test_top_level_package_exports_and_populated_registries() -> None:
    """import jepa_core auto-populates registries and exports all core PyTorch modules."""
    import jepa_core

    for cls_name in (
        "SymplecticPredictor", "SlotVisualEncoder", "SlotSymplecticPredictor",
        "CrossModalJEPA", "GenericEntropyStep", "ViabilitySDF", "CoWFastLinear",
        "SIGReg", "SADL", "ConditionalFlowField", "ShieldedPlanner", "ExAbsHierarchicalPlanner",
    ):
        assert hasattr(jepa_core, cls_name), f"Missing export {cls_name}"
    assert "slot_visual" in jepa_core.ENCODERS.keys()
    assert "symplectic" in jepa_core.PREDICTORS.keys()
    assert "slot_symplectic" in jepa_core.PREDICTORS.keys()
    assert "cross_modal_jepa" in jepa_core.PREDICTORS.keys()
    assert "masked_jepa" in jepa_core.OBJECTIVES.keys()
    assert "residual_cfm" in jepa_core.OBJECTIVES.keys()
    assert "shielded_planner" in jepa_core.PLANNERS.keys()


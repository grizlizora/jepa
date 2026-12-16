"""Level-2 Visual X-Ray tests (64x64 RGB, Distractors, Occlusion, Directional Eikonal)."""

from __future__ import annotations

import torch

from jepa_core.dynamics import ViabilitySDF, directional_eikonal_loss
from jepa_core.models import VisualConvEncoder
from jepa_core.worlds import VisualToyWorld
from recipes.ablation_visual import run_visual_ablation


def test_visual_renderer_and_encoder_determinism() -> None:
    world = VisualToyWorld()
    imgs1, acts1, _, _ = world.rollout_visual(
        4, horizon=6, distractors=True, occlusion_frames=(2, 5), seed=42
    )
    imgs2, acts2, _, _ = world.rollout_visual(
        4, horizon=6, distractors=True, occlusion_frames=(2, 5), seed=42
    )
    assert imgs1.shape == (4, 7, 6, 64, 64)
    assert acts1.shape == (4, 6, 2)
    assert torch.equal(imgs1, imgs2) and torch.equal(acts1, acts2)
    enc = VisualConvEncoder(in_channels=6, hidden_dim=32, latent_dim=16)
    h, z = enc(imgs1)
    assert h.shape == (4, 7, 32) and z.shape == (4, 7, 16)
    for res_hw in (32, 96):
        h_r, z_r = enc(torch.randn(2, 3, 6, res_hw, res_hw))
        assert h_r.shape == (2, 3, 32) and z_r.shape == (2, 3, 16)


def test_directional_eikonal_has_zero_second_order_graph() -> None:
    sdf = ViabilitySDF(state_dim=8)
    s = torch.randn(16, 8)
    loss = directional_eikonal_loss(sdf, s)
    assert torch.isfinite(loss)
    grads = torch.autograd.grad(loss, list(sdf.parameters()), create_graph=False)
    assert all(torch.isfinite(g).all() for g in grads)


def test_visual_xray_hybrid_beats_baseline() -> None:
    res = run_visual_ablation(steps=35, batch_size=16, prefer_device="cpu")
    base, hyb = res["baseline"], res["hybrid"]
    assert hyb["elapsed_sec"] < 20.0
    assert hyb["rankme_h"] >= 4.0
    assert hyb["violation"] < base["violation"] and hyb["violation"] <= 0.1
    assert hyb["drift"] < base["drift"]
    assert hyb["distractor_mse"] < base["distractor_mse"]
    assert hyb["occlusion_mse"] < base["occlusion_mse"]


def test_visual_mps_parity_if_available() -> None:
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return
    res = run_visual_ablation(steps=10, batch_size=8, prefer_device="mps")
    assert torch.isfinite(torch.tensor(res["hybrid"]["distractor_mse"]))

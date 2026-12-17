"""Tests for Zero-Template Centered Tangent Alignment, Procrustes Oracle & mixed-rank CM-JEPA."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.eval import orthogonal_procrustes_align
from jepa_core.models import CrossModalJEPA, TextCommandEncoder


def test_cross_modal_mixed_rank_3d_to_2d_and_random_dropout() -> None:
    torch.manual_seed(70)
    cm = CrossModalJEPA(latent_dim=8, hidden_dim=16)
    z_vis = torch.randn(4, 5, 8)
    z_aud = torch.randn(4, 5, 8)
    z_txt = torch.randn(4, 8)
    # 3D sources predicting 2D target (previously crashed/broadcast silently!)
    pred_txt = cm.predict_target({"vision": z_vis, "audio": z_aud, "text": z_txt}, "text")
    assert pred_txt.shape == (4, 8) and torch.isfinite(pred_txt).all()
    # 2D + 3D sources predicting 3D target
    pred_vis = cm.predict_target({"vision": z_vis, "audio": z_aud, "text": z_txt}, "vision")
    assert pred_vis.shape == (4, 5, 8)
    # Full dropout_p=1.0 randomly picks among all sources (not always index 0)
    cm.train()
    seen = {
        round(float(cm.predict_target({"vision": z_vis, "audio": z_aud, "text": z_txt}, "text", dropout_p=1.0)[0, 0].item()), 4)  # noqa: E501
        for _ in range(16)
    }
    assert len(seen) >= 2


def test_zero_template_centered_tangent_alignment_and_procrustes_cross_view() -> None:
    torch.manual_seed(71)
    dev = torch.device("cpu")
    txt_enc = TextCommandEncoder(vocab_dim=64, latent_dim=8).to(dev)
    cm = CrossModalJEPA(latent_dim=8, hidden_dim=32).to(dev)
    cmds = [
        "push block right", "push block left", "lift cube up", "drop cube down",
        "slide cup right", "slide cup left", "raise ball up", "lower ball down",
    ]
    # Physical state transitions delta_z corresponding to right/left/up/down
    dirs = torch.tensor([
        [1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0],
    ], device=dev)
    opt = torch.optim.Adam(list(txt_enc.parameters()) + list(cm.parameters()), lr=2e-2)
    for _ in range(80):
        opt.zero_grad()
        zt = txt_enc.encode_centered_batch(cmds, dev)
        cm.tangent_alignment_loss(dirs, zt, temp=0.15).backward()
        opt.step()
    with torch.no_grad():
        zt_eval = txt_enc.encode_centered_batch(cmds, dev)
        assert float(zt_eval.mean(dim=0).abs().max().item()) < 1e-5
        p_t = F.normalize(cm.tangent_proj(zt_eval), dim=-1)
        p_d = F.normalize(dirs - dirs.mean(0, keepdim=True), dim=-1)
        sim = p_t @ p_d.T
        # Direction-swap diagonal strictly dominates opposite-direction off-diagonals
        assert float(sim[0, 0].item()) > float(sim[0, 1].item()) + 0.5
        assert float(sim[2, 2].item()) > float(sim[2, 3].item()) + 0.5

    # Held-out cross-view Orthogonal Procrustes (video, photo, audio views of same 3D scene)
    torch.manual_seed(72)
    n_tr, n_te, d = 64, 32, 8
    scene = torch.randn(n_tr + n_te, d)
    # Random orthogonal camera/audio basis rotations + translations + small sensor noise
    q_vid, _ = torch.linalg.qr(torch.randn(d, d))
    q_aud, _ = torch.linalg.qr(torch.randn(d, d))
    z_vid = scene @ q_vid + 1.7 + 0.05 * torch.randn(n_tr + n_te, d)
    z_aud = scene @ q_aud - 0.9 + 0.05 * torch.randn(n_tr + n_te, d)
    r_mat, rel_err, tr_cos = orthogonal_procrustes_align(z_aud[:n_tr], z_vid[:n_tr])
    eye_err = float((r_mat.T @ r_mat - torch.eye(d)).abs().max().item())
    assert eye_err < 1e-5 and rel_err < 0.25 and tr_cos > 0.9
    # Evaluate on held-out split
    xa = z_aud[n_tr:] - z_aud[:n_tr].mean(0, keepdim=True)
    xv = z_vid[n_tr:] - z_vid[:n_tr].mean(0, keepdim=True)
    aligned = xa @ r_mat
    cos_matched = float(F.cosine_similarity(aligned, xv, dim=-1).mean().item())
    cos_unaligned = float(F.cosine_similarity(xa, xv, dim=-1).mean().item())
    perm = torch.roll(torch.arange(n_te), shifts=1)
    cos_shuffled = float(F.cosine_similarity(aligned, xv[perm], dim=-1).mean().item())
    assert cos_matched > cos_unaligned + 0.2 and cos_matched > cos_shuffled + 0.3

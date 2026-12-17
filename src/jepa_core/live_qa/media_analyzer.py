"""Online Hybrid JEPA media analyzer with LOO anomaly detection & native frame mapping."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.contracts import check_finite, get_device, seed_everything
from jepa_core.dynamics import (
    CoWFastLinear,
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    self_supervised_sdf_loss,
)
from jepa_core.eval import rankme, rollout_drift
from jepa_core.live_qa.media_features import (
    DinoTemporalNeck,
    causal_innovation,
    extract_dinov2_features,
    loo_inliers,
)
from jepa_core.live_qa.media_loader import load_media_frames_meta
from jepa_core.live_qa.media_multimodal import run_multimodal_media
from jepa_core.live_qa.symbiotic_bridge import (
    build_physics_telemetry,
    effective_tau,
    encode_physics_prior,
)
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import SADL, SIGReg
from jepa_core.worlds import stack_frames


def analyze_media(
    paths: list[str], backbone: str = "auto", offline: bool = True,
    prefer_device: str | None = "cpu", seed: int = 42, audio_path: str | None = None,
    extract_video_audio: bool = False, text_command: str | None = None, use_slq: bool = False,
    physics_prior: str | dict[str, Any] | None = None, align_steps: int = 16,
) -> dict[str, Any]:
    """Run Hybrid JEPA on local photos/videos with native frame index preservation."""
    if backbone not in ("auto", "dinov2", "visual_conv"):
        raise ValueError(f"Unsupported backbone: {backbone}")
    dev = get_device(prefer_device)
    seed_everything(seed)
    _, resolved_prior = encode_physics_prior(physics_prior, sem_dim=8, device=dev)
    frames, orig_hw, src_n, samp_idx, frames_224 = load_media_frames_meta(paths, dev)
    num_frames = int(frames.size(1))

    dino_feats = None
    if backbone in ("auto", "dinov2"):
        dino_feats = extract_dinov2_features(frames_224, offline=offline)
        if backbone == "dinov2" and dino_feats is None:
            raise RuntimeError("DINOv2-small unavailable offline; pass backbone='visual_conv'")

    lat, dt = 12, 0.1
    if dino_feats is not None:
        backbone_used = "dinov2-small"
        raw_feat = dino_feats[0]
        prev = torch.cat([dino_feats[:, :1], dino_feats[:, :-1]], dim=1)
        obs_in = torch.cat([prev, dino_feats], dim=-1)
        enc: torch.nn.Module = DinoTemporalNeck(in_dim=obs_in.size(-1), hid=48, lat=lat).to(dev)
    else:
        backbone_used = "visual_conv"
        raw_feat = F.avg_pool2d(frames[0], 8).flatten(1)
        obs_in = stack_frames(frames, k=2)
        enc = VisualConvEncoder(in_channels=6, hidden_dim=48, latent_dim=lat).to(dev)

    symp = SymplecticPredictor(lat, act_dim=2, dt=dt, k_max=2).to(dev)
    sdf, cow = ViabilitySDF(lat, alpha=4.0).to(dev), CoWFastLinear(lat + 2, lat, rank=4).to(dev)
    with torch.no_grad():
        cow.base.weight.zero_()
        if cow.base.bias is not None:
            cow.base.bias.zero_()
    sigreg = SIGReg(knots=17, num_proj=96).to(dev)
    sadl = SADL(snr=9.0, ridge=1e-3, alpha=0.5, use_slq=use_slq).to(dev)
    with torch.no_grad():
        d_zero = sigreg(torch.zeros(num_frames, lat, device=dev))
    acts, q_dim = torch.zeros(1, num_frames - 1, 2, device=dev), lat // 2

    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()), lr=4e-3)
    for _ in range(20):
        opt.zero_grad()
        h, z = enc(obs_in)
        zf, hf = z.reshape(num_frames, lat), h.reshape(num_frames, h.size(-1))
        dz = sigreg(zf)
        l_anti = 0.5 * dz + 0.1 * sadl(hf, zf, dz, d_zero)
        p_vel = symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:]
        l_eff = 1.0 * F.mse_loss((z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / dt, p_vel)
        l_symp = 2.0 * F.smooth_l1_loss(symp.step(z[:, :-1], acts), z[:, 1:].detach(), beta=0.25)
        check_finite(l_anti + l_eff + l_symp, "media_dyn_loss").backward()
        opt.step()

    with torch.no_grad():
        h_fin, z_fin = enc(obs_in)
        pred_err = (symp.step(z_fin[:, :-1], acts) - z_fin[:, 1:]).norm(dim=-1)[0]
        s = causal_innovation(raw_feat, z_fin, pred_err)
        inliers = loo_inliers(s)
        cln = z_fin[:, 1:][:, inliers] if inliers.any() else z_fin[:, 1:]
        cow.calibrate_gate(s[inliers] if inliers.any() else s, k_std=1.5)

    sdf_opt = torch.optim.Adam(sdf.parameters(), lr=2e-2)
    for _ in range(55):
        sdf_opt.zero_grad()
        loss_s = self_supervised_sdf_loss(sdf, z_fin[:, 1:], s.unsqueeze(0), lambda_eikonal=0.05)
        check_finite(loss_s, "media_sdf_loss").backward()
        sdf_opt.step()

    with torch.no_grad():
        tau_max = effective_tau(calibrate_conformal_tau(sdf, cln, alpha=0.02), resolved_prior)
        w_scores = sdf(z_fin[0, 1:])
        anoms = [t + 1 for t in range(num_frames - 1) if (not inliers[t]) or w_scores[t] > tau_max]
        drift = rollout_drift(symp.rollout(z_fin[:, 0], acts), z_fin[:, 1:])
    max_w, surp_pk = float(w_scores.max().item()), float(s.max().item())
    telem = build_physics_telemetry(max_w, tau_max, 0.0, 0.0, surp_pk, cow.tau_enter)
    out: dict[str, Any] = {
        "backbone_used": backbone_used, "num_frames": num_frames,
        "source_num_frames": src_n, "sampled_frame_indices": samp_idx,
        "resolution": orig_hw, "rankme_h": rankme(h_fin), "rankme_z": rankme(z_fin),
        "rollout_drift": drift, "anomaly_frames": anoms,
        "source_anomaly_frames": [samp_idx[min(i, len(samp_idx) - 1)] for i in anoms],
        "max_sdf_score": max_w, "tau_max": tau_max, "cow_surprise_peak": surp_pk,
        "resolved_prior": resolved_prior, "physics_telemetry": telem,
    }
    if audio_path is not None or extract_video_audio or text_command is not None:
        out.update(run_multimodal_media(z_fin, paths, audio_path, extract_video_audio, text_command, dev, samp_idx, align_steps=align_steps))  # noqa: E501
    return out

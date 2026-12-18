"""Online Hybrid JEPA media analyzer: 4-modality coarse-to-fine, BeliefFilter & telemetry."""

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
from jepa_core.live_qa import media_coarse_fine as mcf
from jepa_core.live_qa import media_features as mf
from jepa_core.live_qa.media_loader import load_media_frames_meta
from jepa_core.live_qa.media_multimodal import run_multimodal_media
from jepa_core.live_qa.spatial_tracker import SpatialTracker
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
    text_embed: list[float] | None = None, max_frames: int = 32,
) -> dict[str, Any]:
    """Run 4-modality coarse-to-fine Hybrid JEPA on local photos/videos/audio/text."""
    if backbone not in ("auto", "dinov2", "visual_conv"):
        raise ValueError(f"Unsupported backbone: {backbone}")
    dev = get_device(prefer_device)
    seed_everything(seed)
    _, resolved_prior = encode_physics_prior(physics_prior, sem_dim=8, device=dev, text_embed=text_embed)  # noqa: E501
    frames, orig_hw, src_n, samp_idx, frames_224 = load_media_frames_meta(paths, dev, max_frames=max_frames, allow_single=True)  # noqa: E501
    if src_n == 1:
        res_p = mcf.analyze_photo_spatial(frames, frames_224, orig_hw, backbone, offline, dev, resolved_prior)  # noqa: E501
        if audio_path is not None or text_command is not None or text_embed is not None:
            z_p = F.adaptive_avg_pool2d(frames[0], (2, 2)).reshape(1, 1, 12)
            res_p.update(run_multimodal_media(z_p, paths, audio_path, False, text_command, dev, [0], align_steps=min(align_steps, 8), text_embed=text_embed, zones=resolved_prior.get("zones")))  # noqa: E501
        return res_p
    num_frames = int(frames.size(1))
    dino_feats = mf.extract_dinov2_features(frames_224, offline=offline) if backbone in ("auto", "dinov2") else None  # noqa: E501
    if backbone == "dinov2" and dino_feats is None:
        raise RuntimeError("DINOv2-small unavailable offline; pass backbone='visual_conv'")

    lat, dt = 12, 0.1
    if dino_feats is not None:
        backbone_used, raw_feat = "dinov2-small", dino_feats[0]
        obs_in = torch.cat([torch.cat([dino_feats[:, :1], dino_feats[:, :-1]], 1), dino_feats], -1)
        enc: torch.nn.Module = mf.DinoTemporalNeck(in_dim=obs_in.size(-1), hid=48, lat=lat).to(dev)
    else:
        backbone_used, raw_feat, obs_in = "visual_conv", F.avg_pool2d(frames[0], 8).flatten(1), stack_frames(frames, k=2)  # noqa: E501
        enc = VisualConvEncoder(in_channels=6, hidden_dim=48, latent_dim=lat).to(dev)

    symp, sdf = SymplecticPredictor(lat, act_dim=2, dt=dt, k_max=2).to(dev), ViabilitySDF(lat, alpha=4.0).to(dev)  # noqa: E501
    cow = CoWFastLinear(lat + 2, lat, rank=4).to(dev)
    with torch.no_grad():
        cow.base.weight.zero_()
        if cow.base.bias is not None:
            cow.base.bias.zero_()
    sigreg, sadl = SIGReg(knots=17, num_proj=96).to(dev), SADL(snr=9.0, ridge=1e-3, alpha=0.5, use_slq=use_slq).to(dev)  # noqa: E501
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
        s = mf.causal_innovation(raw_feat, z_fin, pred_err)
        inliers = mf.loo_inliers(s)
        cln = z_fin[:, 1:][:, inliers] if inliers.any() else z_fin[:, 1:]
        cow.calibrate_gate(s[inliers] if inliers.any() else s, k_std=1.5)
    sdf_opt = torch.optim.Adam(sdf.parameters(), lr=2e-2)
    for _ in range(55):
        sdf_opt.zero_grad()
        check_finite(self_supervised_sdf_loss(sdf, z_fin[:, 1:], s.unsqueeze(0), lambda_eikonal=0.05), "media_sdf_loss").backward()  # noqa: E501
        sdf_opt.step()
    with torch.no_grad():
        tau_max = effective_tau(calibrate_conformal_tau(sdf, cln, alpha=0.02), resolved_prior)
        w_scores = sdf(z_fin[0, 1:])
        anoms = [t + 1 for t in range(num_frames - 1) if (not inliers[t]) or w_scores[t] > tau_max]
        src_anoms = [samp_idx[min(i, len(samp_idx) - 1)] for i in anoms]
        drift = rollout_drift(symp.rollout(z_fin[:, 0], acts), z_fin[:, 1:])
    bel_var, bel_base = mcf.compute_media_belief_var(z_fin, symp, acts, inliers)
    focus, uniform_shift = mcf.localize_slot_anomaly(frames, dev, resolved_prior.get("zones"), samp_idx)  # noqa: E501
    sp_tr, diffs_v = SpatialTracker(), (frames[0, 1:] - frames[0, :-1]).abs().mean(dim=1)
    sp_3d = sp_tr.last_state
    for t_i in range(num_frames - 1):
        sp_3d = sp_tr.update(diffs_v[t_i], resolved_prior, dt_sec=1.0 / 30.0, occluded=((t_i + 1) in anoms) or uniform_shift)  # noqa: E501
    focus["spatial_3d"] = sp_3d
    fine_zoom = mcf.fine_zoom_video_window(paths, src_anoms[0], src_n, dev) if (src_anoms and src_n > num_frames) else None  # noqa: E501
    if fine_zoom is not None:
        focus["frame_window"], focus["refined_anomaly_frame"] = fine_zoom["window"], fine_zoom["refined_anomaly_frame"]  # noqa: E501
    max_w, surp_pk = float(w_scores.max().item()), float(s.max().item())
    if float(sp_3d["looming_risk"]) > 0.0 and not uniform_shift:
        max_w = max(max_w + float(sp_3d["looming_risk"]) * max(abs(tau_max), 0.25), tau_max * (0.85 + 0.5 * float(sp_3d["looming_risk"])))  # noqa: E501
    telem = build_physics_telemetry(max_w, tau_max, 0.0, 0.0, surp_pk, cow.tau_enter, False, bel_var, bel_base, focus, uniform_shift)  # noqa: E501
    out: dict[str, Any] = {
        "mode": "video_temporal", "backbone_used": backbone_used, "num_frames": num_frames,
        "source_num_frames": src_n, "sampled_frame_indices": samp_idx, "resolution": orig_hw,
        "rankme_h": rankme(h_fin), "rankme_z": rankme(z_fin), "rollout_drift": drift,
        "anomaly_frames": anoms, "source_anomaly_frames": src_anoms, "fine_zoom": fine_zoom,
        "uniform_camera_shift": uniform_shift, "belief_trace_var": bel_var, "spatial_3d": sp_3d,
        "max_sdf_score": max_w, "tau_max": tau_max, "cow_surprise_peak": surp_pk,
        "resolved_prior": resolved_prior, "physics_telemetry": telem,
    }
    if audio_path is not None or extract_video_audio or text_command is not None or text_embed is not None:  # noqa: E501
        out.update(run_multimodal_media(z_fin, paths, audio_path, extract_video_audio, text_command, dev, samp_idx, align_steps=align_steps, text_embed=text_embed, zones=resolved_prior.get("zones")))  # noqa: E501
    return out

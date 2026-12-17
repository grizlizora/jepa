"""4-Modality Coarse-to-Fine helpers: Photo spatial ROI, Video slot/fine-zoom & Audio STFT."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.dynamics import BeliefState, LatentBeliefFilter, SlotSymplecticPredictor
from jepa_core.eval import rankme
from jepa_core.live_qa.audio_features import load_audio_waveform
from jepa_core.live_qa.media_features import extract_dinov2_features
from jepa_core.live_qa.media_loader import load_media_window
from jepa_core.live_qa.prior_zones import zone_audio_weights, zone_patch_weights
from jepa_core.live_qa.symbiotic_bridge import build_physics_telemetry
from jepa_core.models import SlotVisualEncoder
from jepa_core.objectives import MaskedTokenPredictor


def _grid_bbox(idx: int, side: int) -> list[float]:
    r, c, s = *divmod(max(0, min(idx, side * side - 1)), side), float(max(1, side))
    return [round(c / s, 4), round(r / s, 4), round((c + 1) / s, 4), round((r + 1) / s, 4)]

def analyze_photo_spatial(frames: torch.Tensor, frames_224: torch.Tensor, orig_hw: list[int], backbone: str, offline: bool, dev: torch.device, resolved_prior: dict[str, Any]) -> dict[str, Any]:  # noqa: E501
    """Single-frame (src_n==1) spatial patch/slot consistency without 3-frame duplication."""
    patches = extract_dinov2_features(frames_224, offline=offline, return_patches=True) if backbone in ("auto", "dinov2") else None  # noqa: E501
    if patches is not None:
        backbone_used, toks, h_mat, z_mat = "dinov2-small", patches[0, 0], patches[0, 0], patches[0, 0, :, :12]  # noqa: E501
    else:
        if backbone == "dinov2":
            raise RuntimeError("DINOv2-small unavailable offline; pass backbone='visual_conv'")
        backbone_used, s_enc = "slot_visual", SlotVisualEncoder(3, 4, 24, 12).to(dev)
        with torch.no_grad():
            toks, (h_mat, z_mat) = s_enc.encode_patches(frames[:, 0])[0], s_enc(frames[:, 0])
    n_tok, side = int(toks.size(0)), max(1, int(round(math.sqrt(int(toks.size(0))))))
    pred = MaskedTokenPredictor(dim=toks.size(-1), num_heads=4, max_tokens=max(64, n_tok)).to(dev)
    with torch.no_grad():
        bg, m_mask = toks.median(dim=0, keepdim=True).values, torch.zeros(1, n_tok, dtype=torch.bool, device=dev)  # noqa: E501
        m_mask[0, ::4] = True
        score = 0.65 * (toks - bg).norm(dim=-1) + 0.35 * (pred(toks.unsqueeze(0), m_mask)[0] - toks).norm(dim=-1)  # noqa: E501
        zones = list(resolved_prior.get("zones") or [])
        if zones and side * side == n_tok:
            score = score * zone_patch_weights(side, zones, dev, frame_idx=0)
        peak_idx, med_s = int(score.argmax().item()), float(score.median().item())
        peak_z = float((score[peak_idx].item() - med_s) / (1.4826 * float((score - med_s).abs().median().clamp_min(1e-4).item())))  # noqa: E501
    roi_bbox, slot_id = _grid_bbox(peak_idx, side), int(peak_idx % 4)
    focus = {"roi_bbox": roi_bbox, "slot_id": slot_id, "patch_index": peak_idx, "spatial_peak_z": round(peak_z, 4)}  # noqa: E501
    telem = build_physics_telemetry(peak_z, 2.5, 0.0, 0.0, peak_z, 2.5, False, 0.0, 0.0, focus)
    return {"mode": "photo_spatial", "backbone_used": backbone_used, "num_frames": 1, "source_num_frames": 1, "sampled_frame_indices": [0], "resolution": orig_hw, "rankme_h": rankme(h_mat), "rankme_z": rankme(z_mat), "rollout_drift": 0.0, "anomaly_frames": [], "source_anomaly_frames": [], "roi_bbox": roi_bbox, "slot_id": slot_id, "max_sdf_score": peak_z, "tau_max": 2.5, "cow_surprise_peak": peak_z, "resolved_prior": resolved_prior, "physics_telemetry": telem}  # noqa: E501


def localize_slot_anomaly(
    frames: torch.Tensor, dev: torch.device, zones: list[dict[str, Any]] | None = None,
    samp_idx: list[int] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Pass-1 SlotVisualEncoder + SlotSymplectic localization separating pan vs object jump."""
    s_enc = SlotVisualEncoder(in_channels=3, num_slots=4, hidden_dim=24, latent_dim=12).to(dev)
    s_symp = SlotSymplecticPredictor(slot_dim=12, act_dim=2, dt=0.1).to(dev)
    with torch.no_grad():
        _, zs = s_enc(frames)  # [1, T, 4, 12]
        a0 = torch.zeros(1, max(1, frames.size(1) - 1), 2, device=dev)
        z_pred = torch.stack([s_symp.step_slots(zs[:, t], a0[:, t]) for t in range(frames.size(1) - 1)], 1)  # noqa: E501
        slot_peak_t = (z_pred - zs[:, 1:]).norm(dim=-1)[0].max(dim=0).values  # [4]
        slot_id = int(slot_peak_t.argmax().item())
        diff = (frames[0, 1:] - frames[0, :-1]).abs().mean(dim=1)  # [T-1, 64, 64]
        grid8 = F.avg_pool2d(diff.unsqueeze(1), 8).squeeze(1).flatten(1)  # [T-1, 64]
        z_list = zones or []
        if z_list:
            w_all = torch.stack([
                zone_patch_weights(8, z_list, dev, frame_idx=(samp_idx[min(t + 1, len(samp_idx) - 1)] if samp_idx else t + 1))  # noqa: E501
                for t in range(grid8.size(0))
            ], dim=0)
            grid8 = grid8 * w_all
        peak_t = int(grid8.amax(dim=-1).argmax().item())
        p_map = grid8[peak_t]
        roi_bbox = _grid_bbox(int(p_map.argmax().item()), 8)
        active_frac = float((p_map > 0.35 * p_map.max().clamp_min(1e-6)).float().mean().item())
        slot_ratio = float(slot_peak_t.max().item() / slot_peak_t.median().clamp_min(1e-6).item())
        uniform_shift = (active_frac > 0.45) and (slot_ratio < 1.8)
    return {"slot_id": slot_id, "roi_bbox": roi_bbox, "active_patch_frac": round(active_frac, 4)}, uniform_shift  # noqa: E501


def fine_zoom_video_window(
    paths: list[str], peak_src: int, src_n: int, dev: torch.device, half_win: int = 4,
) -> dict[str, Any]:
    """Pass-2 native-frame zoom strictly in [peak_src - k, peak_src + k] around coarse peak."""
    start, end = max(0, peak_src - half_win), min(src_n - 1, peak_src + half_win)
    win = load_media_window(paths, start, end, dev)
    with torch.no_grad():
        feat = F.avg_pool2d(win[0], 8).flatten(1)
        f_n = F.normalize(feat, dim=-1)
        jumps = 1.0 - (f_n[1:] * f_n[:-1]).sum(dim=-1)
        rel_pk = int(jumps.argmax().item()) + 1 if jumps.numel() > 0 else 0
    return {"window": [start, end], "refined_anomaly_frame": int(start + rel_pk)}


def compute_media_belief_var(z_fin: torch.Tensor, symp: Any, acts: torch.Tensor) -> tuple[float, float]:  # noqa: E501
    """Run LatentBeliefFilter along encoded video trajectory returning (peak_var, base_var)."""
    bf = LatentBeliefFilter(z_fin.size(-1)).to(z_fin.device)
    bel = BeliefState(mu=z_fin[:, 0].clone(), log_var=torch.full_like(z_fin[:, 0], -5.0))
    base_v = float(bel.var.sum(dim=-1).mean().item())
    peak_v = base_v
    with torch.no_grad():
        for t in range(acts.size(1)):
            bel = bf.predict(bel, acts[:, t], symp.step)
            bel = bf.update(bel, z_fin[:, t + 1])
            peak_v = max(peak_v, float(bel.var.sum(dim=-1).mean().item()))
    return peak_v, base_v


def refine_audio_desync_sec(
    audio_path: str, peak_frame: int, num_frames: int, sr: int = 16000,
    zones: list[dict[str, Any]] | None = None,
) -> float:
    """Short-hop local STFT (hop=64) in +/-0.5s window (with optional time/freq zone focus)."""
    wav = load_audio_waveform(audio_path, target_sr=sr)
    n_samp = max(256, int(wav.numel()))
    t_center = (float(peak_frame) / float(max(1, num_frames))) * (n_samp / float(sr))
    s0, s1 = max(0, int((t_center - 0.5) * sr)), min(n_samp, int((t_center + 0.5) * sr))
    for z in zones or []:
        if "time_range_sec" in z:
            s0, s1 = min(s0, max(0, int(z["time_range_sec"][0] * sr))), max(s1, min(n_samp, int(z["time_range_sec"][1] * sr)))  # noqa: E501
    seg = wav[s0:s1]
    seg = F.pad(seg, (0, 256 - seg.numel())) if seg.numel() < 256 else seg
    spec = torch.stft(seg, n_fft=256, hop_length=64, window=torch.hann_window(256), return_complex=True)  # noqa: E501
    pw = spec.abs().square()
    f_w, t_w = zone_audio_weights(zones or [], sr, 256, s0, 64, pw.size(1), pw.device)
    energy = (pw * f_w.unsqueeze(1)).mean(dim=0) * t_w
    flux = torch.relu(energy[1:] - energy[:-1]) if energy.numel() > 1 else energy
    idx = int(flux.argmax().item()) + (1 if energy.numel() > 1 else 0)
    return round(float(s0 + idx * 64) / float(sr), 4)

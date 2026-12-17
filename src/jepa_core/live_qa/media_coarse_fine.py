"""4-Modality Coarse-to-Fine helpers: deterministic Photo ROI, Video zoom & Audio STFT."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.dynamics import BeliefState, LatentBeliefFilter
from jepa_core.eval import rankme
from jepa_core.live_qa.audio_features import (
    refine_audio_desync_sec as refine_audio_desync_sec,
)
from jepa_core.live_qa.media_features import extract_dinov2_features
from jepa_core.live_qa.media_loader import load_media_window
from jepa_core.live_qa.prior_zones import zone_patch_weights
from jepa_core.live_qa.symbiotic_bridge import build_physics_telemetry, effective_tau


def _grid_bbox(idx: int, side: int) -> list[float]:
    r, c, s = *divmod(max(0, min(idx, side * side - 1)), side), float(max(1, side))
    return [round(c / s, 4), round(r / s, 4), round((c + 1) / s, 4), round((r + 1) / s, 4)]


def _det_image_patches(img: torch.Tensor, side: int = 8) -> torch.Tensor:
    """Deterministic [side*side, 9] spatial patch descriptors (mean, std, gradient energy)."""
    p_mean = F.adaptive_avg_pool2d(img, (side, side))  # [1, 3, S, S]
    p_sq = F.adaptive_avg_pool2d(img.square(), (side, side))
    p_std = (p_sq - p_mean.square()).clamp_min(0.0).sqrt()
    gx = (img[..., :, 1:] - img[..., :, :-1]).abs()
    gy = (img[..., 1:, :] - img[..., :-1, :]).abs()
    p_edge = 0.5 * (F.adaptive_avg_pool2d(gx, (side, side)) + F.adaptive_avg_pool2d(gy, (side, side)))  # noqa: E501
    return torch.cat([p_mean, p_std, p_edge], dim=1)[0].flatten(1).transpose(0, 1)  # [S*S, 9]


def analyze_photo_spatial(
    frames: torch.Tensor, frames_224: torch.Tensor, orig_hw: list[int], backbone: str,
    offline: bool, dev: torch.device, resolved_prior: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic single-frame spatial patch scoring with EVT tau_max & localized zones."""
    patches = extract_dinov2_features(frames_224, offline=offline, return_patches=True) if backbone in ("auto", "dinov2") else None  # noqa: E501
    if patches is not None:
        backbone_used, toks = "dinov2-small", patches[0, 0]
    else:
        if backbone == "dinov2":
            raise RuntimeError("DINOv2-small unavailable offline; pass backbone='visual_conv'")
        backbone_used, toks = "spatial_patches", _det_image_patches(frames[:, 0], side=8)
    n_tok = int(toks.size(0))
    side = max(1, int(round(math.sqrt(n_tok))))
    with torch.no_grad():
        bg = toks.median(dim=0, keepdim=True).values
        score = (toks - bg).norm(dim=-1)
        zones = list(resolved_prior.get("zones") or [])
        if zones and side * side == n_tok:
            score = score * zone_patch_weights(side, zones, dev, frame_idx=0)
        peak_idx, med_s = int(score.argmax().item()), float(score.median().item())
        mad_s = float((score - med_s).abs().median().clamp_min(1e-4).item())
        peak_z = float((score[peak_idx].item() - med_s) / (1.4826 * mad_s))
    r, c = divmod(peak_idx, side)
    slot_id = int((r >= side // 2) * 2 + (c >= side // 2))
    roi_bbox = _grid_bbox(peak_idx, side)
    tau_evt = effective_tau(math.sqrt(2.0 * math.log(max(n_tok, 2))), resolved_prior)
    focus = {"roi_bbox": roi_bbox, "slot_id": slot_id, "patch_index": peak_idx, "spatial_peak_z": round(peak_z, 4)}  # noqa: E501
    telem = build_physics_telemetry(peak_z, tau_evt, 0.0, 0.0, peak_z, tau_evt, False, 0.0, 0.0, focus)  # noqa: E501
    return {
        "mode": "photo_spatial", "backbone_used": backbone_used, "num_frames": 1,
        "source_num_frames": 1, "sampled_frame_indices": [0], "resolution": orig_hw,
        "rankme_h": rankme(toks), "rankme_z": rankme(toks), "rollout_drift": 0.0,
        "anomaly_frames": [], "source_anomaly_frames": [], "roi_bbox": roi_bbox, "slot_id": slot_id,
        "max_sdf_score": peak_z, "tau_max": tau_evt, "cow_surprise_peak": peak_z,
        "resolved_prior": resolved_prior, "physics_telemetry": telem,
    }


def localize_slot_anomaly(
    frames: torch.Tensor, dev: torch.device, zones: list[dict[str, Any]] | None = None,
    samp_idx: list[int] | None = None, grid_side: int = 8,
) -> tuple[dict[str, Any], bool]:
    """Resolution-agnostic deterministic spatial/quadrant localization (pan vs object jump)."""
    with torch.no_grad():
        diff = (frames[0, 1:] - frames[0, :-1]).abs().mean(dim=1)  # [T-1, H, W]
        grid = F.adaptive_avg_pool2d(diff.unsqueeze(1), (grid_side, grid_side)).squeeze(1).flatten(1)  # noqa: E501
        z_list = zones or []
        if z_list:
            w_all = torch.stack([
                zone_patch_weights(grid_side, z_list, dev, frame_idx=(samp_idx[min(t + 1, len(samp_idx) - 1)] if samp_idx else t + 1))  # noqa: E501
                for t in range(grid.size(0))
            ], dim=0)
            grid = grid * w_all
        peak_t = int(grid.amax(dim=-1).argmax().item())
        p_map = grid[peak_t]
        quad = F.adaptive_avg_pool2d(p_map.view(1, 1, grid_side, grid_side), (2, 2)).flatten()
        slot_id = int(quad.argmax().item())
        roi_bbox = _grid_bbox(int(p_map.argmax().item()), grid_side)
        active_frac = float((p_map > 0.35 * p_map.max().clamp_min(1e-6)).float().mean().item())
        slot_ratio = float(quad.max().item() / quad.median().clamp_min(1e-6).item())
        uniform_shift = (active_frac > 0.45) and (slot_ratio < 1.8)
    return {"slot_id": slot_id, "roi_bbox": roi_bbox, "active_patch_frac": round(active_frac, 4)}, uniform_shift  # noqa: E501


def fine_zoom_video_window(
    paths: list[str], peak_src: int, src_n: int, dev: torch.device, half_win: int = 4,
) -> dict[str, Any]:
    """Pass-2 native-frame zoom strictly in [peak_src - k, peak_src + k] around coarse peak."""
    start, end = max(0, peak_src - half_win), min(src_n - 1, peak_src + half_win)
    win = load_media_window(paths, start, end, dev)
    with torch.no_grad():
        f_n = F.normalize(F.adaptive_avg_pool2d(win[0], (8, 8)).flatten(1), dim=-1)
        jumps = 1.0 - (f_n[1:] * f_n[:-1]).sum(dim=-1)
        rel_pk = int(jumps.argmax().item()) + 1 if jumps.numel() > 0 else 0
    return {"window": [start, end], "refined_anomaly_frame": int(start + rel_pk)}


def compute_media_belief_var(
    z_fin: torch.Tensor, symp: Any, acts: torch.Tensor, inliers: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Run LatentBeliefFilter calibrated at stationary Kalman variance (no static FP)."""
    bf = LatentBeliefFilter(z_fin.size(-1)).to(z_fin.device)
    with torch.no_grad():
        qv, rv = bf.process_noise(), bf.obs_noise()
        p_ss = 0.5 * (-qv + (qv * qv + 4.0 * qv * rv).sqrt()).clamp_min(1e-5)
        bel = BeliefState(mu=z_fin[:, 0].clone(), log_var=p_ss.log().unsqueeze(0).expand_as(z_fin[:, 0]).clone())  # noqa: E501
        bel = bf.update(bf.predict(bel, acts[:, 0], symp.step), z_fin[:, 1]) if acts.size(1) > 0 else bel  # noqa: E501
        base_v = float(bel.var.sum(dim=-1).mean().item())
        peak_v = base_v
        for t in range(1, acts.size(1)):
            bel = bf.predict(bel, acts[:, t], symp.step)
            occ = inliers is not None and t < inliers.numel() and not bool(inliers[t].item())
            m = torch.zeros(1, 1, device=z_fin.device) if occ else torch.ones(1, 1, device=z_fin.device)  # noqa: E501
            bel = bf.update(bel, z_fin[:, t + 1], obs_mask=m)
            peak_v = max(peak_v, float(bel.var.sum(dim=-1).mean().item()))
    return peak_v, base_v

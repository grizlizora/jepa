"""Subpixel ROI extraction, biological tau-divergence TTC, and LLM-anchored 3D tracker."""

from __future__ import annotations

import math
from typing import Any

import torch

from jepa_core.dynamics.spatial_particle_filter import Spatial3DParticleFilter


def extract_subpixel_roi(
    energy_hw: torch.Tensor, zone_bbox: list[float] | None = None,
) -> tuple[list[float], float, list[float]]:
    """Intensity-weighted subpixel center (cx, cy), effective radius r_norm & tight bbox."""
    e = torch.nan_to_num(energy_hw.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    while e.ndim > 2:
        e = e[0]
    h, w = int(e.size(0)), int(e.size(1))
    ys = (torch.arange(h, device=e.device, dtype=torch.float32) + 0.5) / float(max(1, h))
    xs = (torch.arange(w, device=e.device, dtype=torch.float32) + 0.5) / float(max(1, w))
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    e_use = e
    if zone_bbox is not None and len(zone_bbox) == 4:
        x0, y0, x1, y1 = (float(v) for v in zone_bbox)
        zmask = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        e_sub = torch.where(zmask, e, torch.zeros_like(e))
        if float(e_sub.max().item()) > 1e-6:
            e_use = e_sub
    peak = float(e_use.max().item())
    if peak <= 1e-6:
        return [0.5, 0.5], 0.5, [0.0, 0.0, 1.0, 1.0]
    mask = e_use >= 0.35 * peak
    if float(mask.float().mean().item()) > 0.75:
        # Uniform energy: localize around peak in a 5x5 local window
        flat_idx = int(e_use.argmax().item())
        py, px = divmod(flat_idx, w)
        wy, wx = max(2, h // 8), max(2, w // 8)
        loc = torch.zeros_like(mask)
        loc[max(0, py - wy) : min(h, py + wy + 1), max(0, px - wx) : min(w, px + wx + 1)] = True
        mask = loc
    wts = torch.where(mask, e_use, torch.zeros_like(e_use))
    w_sum = float(wts.sum().item())
    if w_sum <= 1e-8:
        return [0.5, 0.5], 0.5, [0.0, 0.0, 1.0, 1.0]
    wn = wts / w_sum
    cx = float((wn * gx).sum().item())
    cy = float((wn * gy).sum().item())
    var_x = float((wn * (gx - cx).square()).sum().item())
    var_y = float((wn * (gy - cy).square()).sum().item())
    r_min = 1.0 / float(max(h, w, 1))
    r_norm = max(r_min, min(0.75, math.sqrt(max(2.0 * (var_x + var_y), 0.0))))
    bbox = [
        round(max(0.0, cx - r_norm), 5), round(max(0.0, cy - r_norm), 5),
        round(min(1.0, cx + r_norm), 5), round(min(1.0, cy + r_norm), 5),
    ]
    return [round(cx, 5), round(cy, 5)], round(r_norm, 5), bbox


def compute_tau_divergence(
    r_prev: float | None, r_curr: float, dt_sec: float, fragility: float = 0.0,
) -> dict[str, Any]:
    """Scale-free Lee's biological tau-divergence Time-to-Contact from apparent radius growth."""
    dr = (float(r_curr) - float(r_prev)) if r_prev is not None else 0.0
    div = dr / max(float(r_curr), 1e-4)
    if dr > 2e-3:
        tau_frames = min(float(r_curr) / dr, 1e4)
        tau_sec = (tau_frames * float(dt_sec)) if dt_sec > 0.0 else None
        tau_warn = 8.0 + 4.0 * max(0.0, min(1.0, float(fragility)))
        risk = max(0.0, min(1.0, (tau_warn - tau_frames) / tau_warn))
        return {
            "tau_ttc_frames": round(tau_frames, 3),
            "tau_ttc_sec": round(tau_sec, 4) if tau_sec is not None else None,
            "expansion_rate": round(div, 5),
            "depth_trend": "approaching",
            "looming_risk": round(risk, 4),
        }
    trend = "receding" if dr < -2e-3 else "steady"
    return {
        "tau_ttc_frames": None, "tau_ttc_sec": None,
        "expansion_rate": round(div, 5), "depth_trend": trend, "looming_risk": 0.0,
    }


def _uncalibrated_meta(fov_deg: float = 60.0) -> dict[str, Any]:
    return {
        "metric_calibrated": False, "anchor_label": None, "fov_deg": round(float(fov_deg), 2),
        "pos_3d_m": None, "vel_3d_mps": None, "depth_std_m": None,
        "fisher_precision": 0.0, "ess": 0.0,
    }


class SpatialTracker:
    """Unified subpixel 2D ROI + biological tau-divergence + optional LLM-anchored 3D PF."""

    def __init__(self, num_particles: int = 32, seed: int = 42) -> None:
        self.prev_r: float | None = None
        self.pf = Spatial3DParticleFilter(num_particles=num_particles, seed=seed)
        self._last_roi: tuple[list[float], float, list[float]] = ([0.5, 0.5], 0.1, [0.4, 0.4, 0.6, 0.6])  # noqa: E501
        self.last_state: dict[str, Any] = {
            "center_norm": [0.5, 0.5], "radius_norm": 0.1, "roi_bbox": [0.4, 0.4, 0.6, 0.6],
            **compute_tau_divergence(None, 0.1, 1.0 / 30.0), **_uncalibrated_meta(),
        }

    def update(
        self, energy_hw: torch.Tensor, resolved_prior: dict[str, Any],
        dt_sec: float = 1.0 / 30.0, occluded: bool = False,
    ) -> dict[str, Any]:
        zones: list[dict[str, Any]] = list(resolved_prior.get("zones") or [])
        anchor = next((z for z in zones if z.get("metric_size_m") is not None), None)
        anchor_bbox = anchor.get("bbox") if anchor is not None else None
        eff_frag = float(anchor.get("fragility", resolved_prior.get("fragility", 0.0))) if anchor is not None else float(resolved_prior.get("fragility", 0.0))  # noqa: E501
        e_clean = torch.nan_to_num(energy_hw.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)  # noqa: E501
        if occluded or float(e_clean.max().item()) <= 1e-6:
            center, r_norm, bbox = self._last_roi
            tau_d = compute_tau_divergence(None, r_norm, dt_sec, fragility=eff_frag)
        else:
            center, r_norm, bbox = extract_subpixel_roi(e_clean, zone_bbox=anchor_bbox)
            tau_d = compute_tau_divergence(self.prev_r, r_norm, dt_sec, fragility=eff_frag)
            self._last_roi, self.prev_r = (center, r_norm, bbox), r_norm
        if anchor is not None:
            fov = float(anchor.get("fov_deg", 60.0))
            m_out = self.pf.update_metric(
                center[0], center[1], r_norm, float(anchor["metric_size_m"]),
                fov_deg=fov, dt_sec=dt_sec, occluded=occluded,
            )
            m_out["anchor_label"] = anchor.get("label")
        else:
            m_out = _uncalibrated_meta(60.0)
        self.last_state = {"center_norm": center, "radius_norm": r_norm, "roi_bbox": bbox, **tau_d, **m_out}  # noqa: E501
        return dict(self.last_state)

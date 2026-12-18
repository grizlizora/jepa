"""Resolution-agnostic per-frame streaming JEPA step (MAD, slots, BeliefFilter & 3D spatial)."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.dynamics import BeliefState, LatentBeliefFilter
from jepa_core.live_qa.media_coarse_fine import _grid_bbox
from jepa_core.live_qa.media_features import extract_dinov2_features
from jepa_core.live_qa.prior_zones import zone_patch_weights
from jepa_core.live_qa.spatial_tracker import SpatialTracker
from jepa_core.live_qa.symbiotic_bridge import build_physics_telemetry, effective_tau


def _kinematic_step(z: torch.Tensor, _a: torch.Tensor) -> torch.Tensor:
    q_dim = z.size(-1) // 2
    return torch.cat([z[:, :q_dim] + z[:, q_dim:], z[:, q_dim:]], dim=-1)


def _extract_q6(f64: torch.Tensor, backbone: str, offline: bool) -> tuple[torch.Tensor, str]:
    """Extract deterministic 6D spatial geometry vector q_t (or DINOv2 projection if requested)."""
    if backbone in ("auto", "dinov2"):
        f224 = F.interpolate(f64, size=(224, 224), mode="bilinear", align_corners=False)[:, None]
        feat = extract_dinov2_features(f224, offline=offline, return_patches=False)
        if feat is not None:
            return feat[0, 0].view(6, -1).mean(dim=-1).unsqueeze(0), "dinov2-small"
        if backbone == "dinov2":
            raise RuntimeError("DINOv2-small unavailable offline; pass backbone='visual_conv'")
    quad = F.adaptive_avg_pool2d(f64.mean(dim=1, keepdim=True), (2, 2)).flatten(1)
    rg = (f64[:, 0] - f64[:, 1]).mean(dim=(-2, -1)).unsqueeze(-1)
    by = (f64[:, 2] - 0.5 * (f64[:, 0] + f64[:, 1])).mean(dim=(-2, -1)).unsqueeze(-1)
    return torch.cat([quad, rg, by], dim=-1), "visual_conv"


class StreamFilterState:
    """Stateful online visual JEPA processor (12D phase-space + MAD + 2x2 Belief + 3D spatial)."""

    def __init__(self, dev: torch.device, backbone: str = "visual_conv", offline: bool = True) -> None:  # noqa: E501
        self.dev, self.backbone, self.offline = dev, backbone, offline
        self.bf = LatentBeliefFilter(12, init_q=0.02, init_r=0.02).to(dev)
        self.bel: BeliefState | None = None
        self.base_v, self.backbone_used = 0.0, backbone
        self.prev_f64: torch.Tensor | None = None
        self.prev_q: torch.Tensor | None = None
        self.prev_p: torch.Tensor | None = None
        self.hist: deque[float] = deque(maxlen=64)
        self.spatial = SpatialTracker()
        self.last_spatial: dict[str, Any] = dict(self.spatial.last_state)
        self.last_w, self.last_tau, self.last_z, self.last_slot = 0.0, 2.0, 0.0, 0
        self.last_bbox: list[float] = [0.0, 0.0, 1.0, 1.0]
        self.last_uniform = False
        self.last_focus: dict[str, Any] = {"slot_id": 0, "roi_bbox": [0.0, 0.0, 1.0, 1.0], "spatial_3d": dict(self.last_spatial)}  # noqa: E501

    @torch.no_grad()
    def process(
        self, frame_3hw: torch.Tensor, frame_idx: int, resolved_prior: dict[str, Any],
        dt_sec: float = 1.0 / 30.0,
    ) -> dict[str, Any]:
        f64 = F.adaptive_avg_pool2d(frame_3hw.unsqueeze(0).to(self.dev), (64, 64))
        q_t, self.backbone_used = _extract_q6(f64, self.backbone, self.offline)
        zero_a = torch.zeros(1, 1, device=self.dev)
        if self.prev_f64 is None or self.prev_q is None or self.prev_p is None or self.bel is None:
            p_t, z_t = torch.zeros_like(q_t), torch.cat([q_t, torch.zeros_like(q_t)], dim=-1)
            qv, rv = self.bf.process_noise(), self.bf.obs_noise()
            p_ss = 0.5 * (-qv + (qv * qv + 4.0 * qv * rv).sqrt()).clamp_min(1e-5)
            bel0 = BeliefState(mu=z_t.clone(), log_var=p_ss.log().unsqueeze(0).expand_as(z_t).clone())  # noqa: E501
            self.bel = self.bf.update(self.bf.predict(bel0, zero_a, _kinematic_step), z_t)
            self.base_v, self.prev_f64, self.prev_q, self.prev_p = float(self.bel.var.sum().item()), f64, q_t, p_t  # noqa: E501
            sp = self.spatial.update(f64.mean(dim=1)[0], resolved_prior, dt_sec=dt_sec, occluded=False)  # noqa: E501
            self.spatial.prev_r, self.last_spatial = None, sp
            self.last_tau = effective_tau(math.sqrt(2.0 * math.log(8.0)), resolved_prior)
            self.last_w, self.last_z, self.last_slot, self.last_uniform = 0.0, 0.0, 0, False
            self.last_bbox = list(sp["roi_bbox"])
            self.last_focus = {"slot_id": 0, "roi_bbox": list(self.last_bbox), "active_patch_frac": 0.0, "spatial_3d": sp}  # noqa: E501
            return self.make_telemetry(resolved_prior)
        p_t, z_t = q_t - self.prev_q, torch.cat([q_t, q_t - self.prev_q], dim=-1)
        z_pred = torch.cat([self.prev_q + self.prev_p, self.prev_p], dim=-1)
        diff = (f64 - self.prev_f64).abs().mean(dim=1)
        grid = F.adaptive_avg_pool2d(diff.unsqueeze(1), (8, 8)).squeeze(1).flatten(1)
        zones = list(resolved_prior.get("zones") or [])
        if zones:
            grid = grid * zone_patch_weights(8, zones, self.dev, frame_idx=frame_idx).unsqueeze(0)
        p_map = grid[0]
        quad = F.adaptive_avg_pool2d(p_map.view(1, 1, 8, 8), (2, 2)).flatten()
        slot_id, roi_bbox = int(quad.argmax().item()), _grid_bbox(int(p_map.argmax().item()), 8)
        p_peak = float(p_map.max().item())
        active_frac = float((p_map > 0.35 * max(p_peak, 1e-6)).float().mean().item())
        slot_ratio = float(quad.max().item() / quad.median().clamp_min(1e-6).item())
        uniform_shift = (p_peak > 1e-4) and (active_frac > 0.45) and (slot_ratio < 1.8)
        delta = p_peak + 0.5 * float((z_t - z_pred).norm().item())
        tau_eff = effective_tau(math.sqrt(2.0 * math.log(max(len(self.hist), 8))), resolved_prior)
        if len(self.hist) < 3:
            self.hist.append(delta)
            z_score = 0.0
        else:
            vals = sorted(self.hist)
            med = vals[len(vals) // 2]
            mad = sorted(abs(v - med) for v in vals)[len(vals) // 2]
            scale = max(1.4826 * mad, 0.15 * abs(med), 1e-3)
            z_score = max(0.0, (delta - med) / scale)
            self.hist.append(delta if z_score <= tau_eff else min(delta, med + 0.5 * scale))
        is_anomaly = (z_score > tau_eff) and not uniform_shift
        bel_pred = self.bf.predict(self.bel, zero_a, _kinematic_step)
        obs_mask = torch.zeros(1, 12, device=self.dev) if is_anomaly else torch.ones(1, 12, device=self.dev)  # noqa: E501
        self.bel = self.bf.update(bel_pred, z_t, obs_mask=obs_mask)
        if frame_idx <= 2 and not is_anomaly:
            self.base_v = max(self.base_v, float(self.bel.var.sum().item()))
        sp = self.spatial.update(diff[0], resolved_prior, dt_sec=dt_sec, occluded=uniform_shift or (is_anomaly and active_frac > 0.55))  # noqa: E501
        w_eff = min(z_score, tau_eff) if uniform_shift else z_score
        if float(sp["looming_risk"]) > 0.0 and not uniform_shift:
            w_eff = max(w_eff + float(sp["looming_risk"]) * tau_eff, tau_eff * (0.85 + 0.5 * float(sp["looming_risk"])))  # noqa: E501
        self.prev_f64, self.prev_q, self.prev_p = f64, q_t, p_t
        self.last_w, self.last_tau, self.last_z, self.last_slot, self.last_bbox, self.last_uniform, self.last_spatial = (  # noqa: E501
            w_eff, tau_eff, w_eff, slot_id, roi_bbox, uniform_shift, sp,
        )
        self.last_focus = {"slot_id": slot_id, "roi_bbox": list(roi_bbox), "active_patch_frac": round(active_frac, 4), "spatial_3d": sp}  # noqa: E501
        return self.make_telemetry(resolved_prior)

    def make_telemetry(self, resolved_prior: dict[str, Any]) -> dict[str, Any]:
        bvar = float(self.bel.var.sum().item()) if self.bel is not None else 0.0
        tau_eff = effective_tau(math.sqrt(2.0 * math.log(max(len(self.hist), 8))), resolved_prior)
        w_val = min(self.last_z, tau_eff) if self.last_uniform else self.last_z
        return build_physics_telemetry(
            w_val, tau_eff, 0.0, 0.0, w_val, tau_eff, False, bvar, self.base_v,
            self.last_focus, uniform_shift=self.last_uniform,
        )

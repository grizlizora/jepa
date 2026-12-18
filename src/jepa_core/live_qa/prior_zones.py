"""Cross-modality localized & geometric physics_prior zones (3D/control, photo/video, audio)."""

from __future__ import annotations

import math
from typing import Any

import torch

_ZONE_KEYS = {
    "label", "bbox", "center", "radius", "frame_range", "time_range_sec",
    "freq_band_hz", "geometry", "friction", "mass_scale", "restitution", "fragility",
    "metric_size_m", "fov_deg",
}
_GEOM_KEYS = ("indent", "tilt", "curvature", "asymmetry")


def _num(v: Any, field: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"INVALID_ARG:physics_prior:zones:{field}")
    return float(v)
def _num_list(v: Any, lengths: tuple[int, ...], field: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) not in lengths:
        raise ValueError(f"INVALID_ARG:physics_prior:zones:{field}")
    return [_num(x, field) for x in v]
def parse_prior_zones(raw: Any) -> list[dict[str, Any]]:
    """Validate optional physics_prior.zones list fail-closed."""
    if not isinstance(raw, list):
        raise ValueError("INVALID_ARG:physics_prior:zones")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("INVALID_ARG:physics_prior:zones")
        z: dict[str, Any] = {}
        for k, v in item.items():
            if k not in _ZONE_KEYS:
                raise ValueError(f"INVALID_ARG:physics_prior:zones:unknown_key:{k}")
            if k == "label":
                if not isinstance(v, str):
                    raise ValueError("INVALID_ARG:physics_prior:zones:label")
                z[k] = v.strip()[:64]
            elif k == "bbox":
                b = _num_list(v, (4,), k)
                if not (0.0 <= b[0] < b[2] <= 1.0 and 0.0 <= b[1] < b[3] <= 1.0):
                    raise ValueError("INVALID_ARG:physics_prior:zones:bbox")
                z[k] = b
            elif k == "center":
                z[k] = _num_list(v, (2, 3), k)
            elif k in ("radius", "metric_size_m", "fov_deg"):
                val = _num(v, k)
                ok = (val > 0.0) if k == "radius" else ((0.0 < val <= 1000.0) if k == "metric_size_m" else (1.0 < val < 179.0))  # noqa: E501
                if not ok:
                    raise ValueError(f"INVALID_ARG:physics_prior:zones:{k}")
                z[k] = val
            elif k in ("frame_range", "time_range_sec", "freq_band_hz"):
                pair = _num_list(v, (2,), k)
                if pair[0] > pair[1] or pair[0] < 0.0:
                    raise ValueError(f"INVALID_ARG:physics_prior:zones:{k}")
                z[k] = pair
            elif k == "geometry":
                if not isinstance(v, dict) or any(gk not in _GEOM_KEYS for gk in v):
                    raise ValueError("INVALID_ARG:physics_prior:zones:geometry")
                z[k] = {gk: max(-1.0, min(1.0, _num(gv, f"geometry.{gk}"))) for gk, gv in v.items()}
            else:
                lo, hi = (0.1, 5.0) if k == "mass_scale" else (0.0, 1.0)
                z[k] = max(lo, min(hi, _num(v, k)))
        out.append(z)
    return out
def eval_spatial_zones(
    pos: torch.Tensor, base_prior: dict[str, Any], sem_dim: int, device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Gaussian local kernel exp(-||q - c||^2 / (2r^2)) over 2D/3D zones -> local (c_sem, prior)."""
    zones: list[dict[str, Any]] = sorted(list(base_prior.get("zones") or []), key=lambda z: -float(z.get("radius", 1.0)))  # noqa: E501
    eff: dict[str, Any] = {k: base_prior.get(k, dv) for k, dv in (("friction", 0.5), ("mass_scale", 1.0), ("restitution", 0.5), ("fragility", 0.0), ("region", ""))}  # noqa: E501
    geom, p_flat = {gk: 0.0 for gk in _GEOM_KEYS}, pos.detach().reshape(-1).float().cpu()
    for z in zones:
        if "center" not in z:
            continue
        c, r = z["center"], float(z.get("radius", 0.25))
        dist2 = sum((float(p_flat[i].item()) - c[i]) ** 2 for i in range(min(len(c), p_flat.numel())))  # noqa: E501
        w = math.exp(-dist2 / max(2.0 * r * r, 1e-6))
        for k in ("friction", "mass_scale", "restitution", "fragility"):
            if k in z:
                eff[k] = (1.0 - w) * float(eff[k]) + w * float(z[k])
        for gk, gv in (z.get("geometry") or {}).items():
            geom[gk] = max(-1.0, min(1.0, geom[gk] + w * float(gv)))
    vec = torch.zeros(1, sem_dim, device=device, dtype=torch.float32)
    vals = [2.0 * float(eff["friction"]) - 1.0, max(-1.0, min(1.0, math.log(max(float(eff["mass_scale"]), 0.1)) / 1.6)), 2.0 * float(eff["restitution"]) - 1.0, 2.0 * float(eff["fragility"]) - 1.0, geom["indent"], geom["tilt"], geom["curvature"], geom["asymmetry"]]  # noqa: E501
    for i, val in enumerate(vals[:sem_dim]):
        vec[0, i] = val
    eff["geometry"], eff["zones"] = geom, zones
    return vec.clamp(-1.0, 1.0), eff
def zone_patch_weights(
    side: int, zones: list[dict[str, Any]], device: torch.device, frame_idx: int | None = None,
) -> torch.Tensor:
    """Per-patch spatial weights [side*side] boosted inside active bbox & frame_range zones."""
    w = torch.ones(side * side, device=device, dtype=torch.float32)
    if not zones:
        return w
    cs = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / float(max(1, side))
    half = 0.5 / float(max(1, side))
    gy, gx = torch.meshgrid(cs, cs, indexing="ij")
    fx, fy = gx.flatten(), gy.flatten()
    for z in zones:
        fr = z.get("frame_range")
        if "bbox" not in z or (fr is not None and frame_idx is not None and not (fr[0] <= frame_idx <= fr[1])):  # noqa: E501
            continue
        x0, y0, x1, y1 = z["bbox"]
        inside = (fx + half >= x0) & (fx - half <= x1) & (fy + half >= y0) & (fy - half <= y1)
        boost = 1.5 + 2.0 * float(z.get("fragility", 0.0)) + sum(abs(v) for v in (z.get("geometry") or {}).values())  # noqa: E501
        w = torch.where(inside, w * boost, w)
    return w
def zone_audio_weights(
    zones: list[dict[str, Any]], sr: int, n_fft: int, s0: int, hop: int, n_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frequency-bin [n_fft//2+1] and frame-time [n_steps] focus weights for local audio STFT."""
    n_bins = n_fft // 2 + 1
    f_w, t_w = torch.ones(n_bins, device=device), torch.ones(n_steps, device=device)
    freqs = torch.linspace(0.0, sr / 2.0, n_bins, device=device)
    times = (s0 + torch.arange(n_steps, device=device, dtype=torch.float32) * hop) / float(sr)
    if any("freq_band_hz" in z for z in zones):
        f_w.fill_(0.15)
        for z in zones:
            if "freq_band_hz" in z:
                f_w = torch.where((freqs >= z["freq_band_hz"][0]) & (freqs <= z["freq_band_hz"][1]), torch.ones_like(f_w), f_w)  # noqa: E501
    if any("time_range_sec" in z for z in zones):
        t_w.fill_(0.15)
        for z in zones:
            if "time_range_sec" in z:
                t_w = torch.where((times >= z["time_range_sec"][0]) & (times <= z["time_range_sec"][1]), torch.ones_like(t_w), t_w)  # noqa: E501
    return f_w, t_w

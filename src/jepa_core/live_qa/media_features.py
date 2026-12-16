"""DINOv2 feature extraction, temporal neck, causal innovation & LOO outlier scoring."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_dinov2_features(frames: torch.Tensor, offline: bool) -> torch.Tensor | None:
    """Optionally extract L2-normalized [1, T, 384] DINOv2-small CLS features."""
    try:
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = mod.to(frames.device).eval()
        imgs = [f.clamp(0.0, 1.0).cpu() for f in frames[0]]
        inp = proc(images=imgs, return_tensors="pt", do_rescale=False)
        with torch.no_grad():
            cls = mod(pixel_values=inp["pixel_values"].to(frames.device)).last_hidden_state[:, 0]
        return F.normalize(cls, dim=-1).unsqueeze(0)
    except Exception:
        return None


class DinoTemporalNeck(nn.Module):
    """Project paired 2-frame DINOv2 features [1, T, 768] into (h, z=[q, p])."""

    def __init__(self, in_dim: int = 768, hid: int = 48, lat: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU())
        self.proj = nn.Linear(hid, lat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return h, self.proj(h)


def causal_innovation(
    raw_feat: torch.Tensor, z_fin: torch.Tensor, pred_err: torch.Tensor
) -> torch.Tensor:
    """Combine frozen L2-feature cosine jump + scaled symplectic residual per transition."""
    f = F.normalize(raw_feat, dim=-1)
    cos_jump = 1.0 - (f[1:] * f[:-1]).sum(dim=-1)
    z_scale = z_fin.std().clamp_min(0.25)
    return cos_jump + 0.35 * (pred_err / z_scale)


def loo_inliers(s: torch.Tensor, k_thr: float = 3.5, weber_ratio: float = 4.0) -> torch.Tensor:
    """Return boolean mask of clean transitions via scale-free Weber-Fechner + LOO median/MAD."""
    n = s.numel()
    if n < 2:
        return torch.ones_like(s, dtype=torch.bool)
    inliers = torch.ones(n, dtype=torch.bool, device=s.device)
    for t in range(n):
        others = torch.cat([s[:t], s[t + 1 :]])
        med_t = float(others.median().item())
        mad_t = float((others - med_t).abs().median().item())
        scale_t = max(1.4826 * mad_t, 0.35 * med_t, 1e-6)
        st = float(s[t].item())
        if st > med_t + k_thr * scale_t and st > weber_ratio * max(med_t, 1e-6):
            inliers[t] = False
    return inliers

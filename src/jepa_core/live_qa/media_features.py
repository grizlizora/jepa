"""DINOv2 feature extraction, temporal neck, causal innovation & LOO outlier scoring."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_dinov2_features(
    frames: torch.Tensor, offline: bool, return_patches: bool = False
) -> torch.Tensor | None:
    """Optionally extract L2-normalized DINOv2-small CLS [1,T,384] or patches [1,T,N,384]."""
    try:
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = mod.to(frames.device).eval()
        imgs = [f.clamp(0.0, 1.0).cpu() for f in frames[0]]
        inp = proc(images=imgs, return_tensors="pt", do_rescale=False)
        with torch.no_grad():
            hidden = mod(pixel_values=inp["pixel_values"].to(frames.device)).last_hidden_state
            feat = hidden[:, 1:] if return_patches else hidden[:, 0]
        return F.normalize(feat, dim=-1).unsqueeze(0)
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
    """Combine frozen L2-feature cosine jump + MAD/SNR-weighted relative symplectic residual."""
    f = F.normalize(raw_feat, dim=-1)
    cos_jump = 1.0 - (f[1:] * f[:-1]).sum(dim=-1)
    c_mad = (cos_jump - cos_jump.median()).abs().median().clamp_min(1e-4)
    p_mad = (pred_err - pred_err.median()).abs().median().clamp_min(1e-4)
    c_snr = (cos_jump.max() - cos_jump.median()) / c_mad
    p_snr = (pred_err.max() - pred_err.median()) / p_mad
    w_p = (p_snr / (c_snr + p_snr + 1e-6)).clamp(0.05, 0.35)
    z_rms = z_fin.norm(dim=-1).mean().clamp_min(1e-3)
    return cos_jump + w_p * (pred_err / z_rms)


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

"""Temporal Conv2d + SpatialSoftmax encoder for 64x64 RGB frames (no LayerNorm before z)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.contracts import assert_btd
from jepa_core.registry import ENCODERS


@ENCODERS.register("visual_conv")
class VisualConvEncoder(nn.Module):
    """Strided Conv2d + SpatialSoftmax mapping [B, C, 64, 64] or [B, T, C, 64, 64] -> (h, z)."""

    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 64,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        grid_1d = torch.linspace(-1.0, 1.0, 8)
        gy, gx = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
        self.grid: torch.Tensor
        self.register_buffer("grid", torch.stack([gx, gy], dim=-1).reshape(64, 2))
        self.fc_h = nn.Sequential(nn.Linear(32 * 2, hidden_dim), nn.SiLU())
        self.proj = nn.Linear(hidden_dim, latent_dim)

    def _encode_flat(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)  # [N, 32, 8, 8]
        prob = F.softmax(feat.reshape(feat.size(0), 32, 64), dim=-1)
        xy = (prob @ self.grid).reshape(feat.size(0), 64)
        h = self.fc_h(xy)
        return h, self.proj(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 4D [B, C, H, W] or 5D [B, T, C, H, W] frames into (h, z)."""
        if x.ndim == 4:
            return self._encode_flat(x)
        if x.ndim == 5:
            b, t, c, hh, ww = x.shape
            h_f, z_f = self._encode_flat(x.reshape(b * t, c, hh, ww))
            h = assert_btd(h_f.view(b, t, self.hidden_dim), "h", dim=self.hidden_dim)
            z = assert_btd(z_f.view(b, t, self.latent_dim), "z", dim=self.latent_dim)
            return h, z
        raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")

"""Multi-object Slot Attention Visual Encoder ([B, T, K, D]) registered as 'slot_visual'."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.contracts import assert_btnd
from jepa_core.registry import ENCODERS


def _pos_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).reshape(1, h * w, 2)


@ENCODERS.register("slot_visual")
class SlotVisualEncoder(nn.Module):
    """Lightweight Conv patch stem + 3-iteration Slot Attention -> (h, z) [B, T, K, D]."""

    def __init__(
        self,
        in_channels: int = 3,
        num_slots: int = 4,
        hidden_dim: int = 32,
        latent_dim: int = 12,
        iters: int = 3,
    ) -> None:
        super().__init__()
        self.num_slots, self.hidden_dim, self.latent_dim, self.iters = (
            num_slots, hidden_dim, latent_dim, iters,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.pos_proj = nn.Linear(2, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)
        self.norm_slots = nn.LayerNorm(hidden_dim)
        self.norm_mlp = nn.LayerNorm(hidden_dim)
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mass_proj = nn.Linear(2, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.slot_init = nn.Parameter(torch.randn(1, num_slots, hidden_dim) * 0.2)
        self.proj = nn.Linear(hidden_dim, latent_dim)
        self.scale = hidden_dim ** -0.5

    def encode_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Return position-embedded spatial patch tokens [B, N, hidden_dim]."""
        feat = self.stem(x)
        b, c, fh, fw = feat.shape
        toks = feat.flatten(2).transpose(1, 2)
        return self.norm_in(toks + self.pos_proj(_pos_grid(fh, fw, feat.device, feat.dtype)))

    def _encode_flat(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        toks = self.encode_patches(x)
        b = toks.size(0)
        k_tok, v_tok = self.to_k(toks), self.to_v(toks)
        slots = self.slot_init.expand(b, -1, -1)
        for _ in range(self.iters):
            s_prev = slots
            q_s = self.to_q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q_s, k_tok) * self.scale
            attn_raw = F.softmax(logits, dim=1)
            occ = torch.cat([attn_raw.mean(dim=-1, keepdim=True), attn_raw.amax(dim=-1, keepdim=True)], dim=-1)  # noqa: E501
            attn = attn_raw / attn_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            updates = torch.einsum("bkn,bnd->bkd", attn, v_tok) + self.mass_proj(occ)
            slots = self.gru(
                updates.reshape(-1, self.hidden_dim), s_prev.reshape(-1, self.hidden_dim)
            ).view(b, self.num_slots, self.hidden_dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, self.proj(slots)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 4D [B, C, H, W] -> [B, K, D] or 5D [B, T, C, H, W] -> [B, T, K, D]."""
        if x.ndim == 4:
            return self._encode_flat(x)
        if x.ndim == 5:
            b, t, c, hh, ww = x.shape
            hf, zf = self._encode_flat(x.reshape(b * t, c, hh, ww))
            h = assert_btnd(hf.view(b, t, self.num_slots, self.hidden_dim), "h", self.hidden_dim)
            z = assert_btnd(zf.view(b, t, self.num_slots, self.latent_dim), "z", self.latent_dim)
            return h, z
        raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")

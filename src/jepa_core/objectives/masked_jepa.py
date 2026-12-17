"""2D block-masked patch JEPA objective with cross-attention predictor + SIGReg."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.objectives.sigreg import SIGReg
from jepa_core.registry import OBJECTIVES


def sample_block_mask(
    batch_size: int, h: int, w: int, mask_ratio: float = 0.5, device: torch.device | None = None
) -> torch.Tensor:
    """Sample contiguous 2D rectangular block mask [B, H*W] (True = masked target patch)."""
    dev = device or torch.device("cpu")
    mask = torch.zeros(batch_size, h, w, dtype=torch.bool, device=dev)
    bh = max(1, min(h - 1, int(round(h * (mask_ratio ** 0.5)))))
    bw = max(1, min(w - 1, int(round(w * (mask_ratio ** 0.5)))))
    for i in range(batch_size):
        y0 = int(torch.randint(0, max(1, h - bh + 1), (1,)).item())
        x0 = int(torch.randint(0, max(1, w - bw + 1), (1,)).item())
        mask[i, y0 : y0 + bh, x0 : x0 + bw] = True
    return mask.reshape(batch_size, h * w)


class MaskedTokenPredictor(nn.Module):
    """Cross-attention predictor mapping visible context tokens -> masked target patch latents."""

    def __init__(self, dim: int, num_heads: int = 4, max_tokens: int = 256) -> None:
        super().__init__()
        self.dim = dim
        self.mask_tok = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predict all token positions [B, N, D] using only unmasked (~mask) context tokens."""
        b, n, d = tokens.shape
        pos = (
            self.pos_emb
            if n == self.pos_emb.size(1)
            else F.interpolate(self.pos_emb.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)  # noqa: E501
        )
        kv = tokens + pos
        q = self.mask_tok.expand(b, n, d) + pos
        # key_padding_mask=True hides masked target patches from attending keys/values
        h, _ = self.attn(self.norm1(q), kv, kv, key_padding_mask=mask, need_weights=False)
        h = q + h
        return h + self.mlp(self.norm2(h))


@OBJECTIVES.register("masked_jepa")
def masked_jepa_loss(
    predictor: MaskedTokenPredictor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    sigreg: SIGReg | None = None,
    lambda_sigreg: float = 0.03,
) -> torch.Tensor:
    """Block-masked latent prediction loss on masked tokens (detached target) + SIGReg."""
    pred = predictor(tokens, mask)
    target = tokens.detach()
    m = mask.unsqueeze(-1).float()
    loss_pred = (F.smooth_l1_loss(pred, target, reduction="none") * m).sum() / (
        m.sum().clamp_min(1.0) * tokens.size(-1)
    )
    if sigreg is not None:
        return loss_pred + lambda_sigreg * sigreg(tokens.reshape(-1, tokens.size(-1))) / tokens.size(1)  # noqa: E501
    return loss_pred

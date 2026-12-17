"""Audio log-Mel, Text Command, and Multimodal JEPA fusion encoders."""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from jepa_core.registry import ENCODERS


@ENCODERS.register("audio_spec")
class AudioSpecEncoder(nn.Module):
    """2-frame temporal audio log-Mel encoder returning (h_a, z_a)."""

    def __init__(self, n_mels: int = 32, hidden_dim: int = 48, latent_dim: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_mels * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([torch.cat([mel[:, :1], mel[:, :-1]], dim=1), mel], dim=-1))
        return h, self.proj(h)


@ENCODERS.register("text_command")
class TextCommandEncoder(nn.Module):
    """Order-aware unigram+bigram text encoder with optional external LLM embedding projection."""

    def __init__(
        self, vocab_dim: int = 64, latent_dim: int = 12, embed_dim: int | None = None
    ) -> None:
        super().__init__()
        self.vocab_dim, self.latent_dim = vocab_dim, latent_dim
        self.net = nn.Sequential(nn.Linear(vocab_dim, 32), nn.SiLU(), nn.Linear(32, latent_dim))
        self.bi_proj = nn.Linear(vocab_dim, latent_dim, bias=False)
        self.ext_proj: nn.Linear | None = (
            nn.Linear(embed_dim, latent_dim) if embed_dim is not None else None
        )

    def _hash_idx(self, key: str) -> int:
        return int(hashlib.blake2b(key.encode(), digest_size=4).hexdigest(), 16) % self.vocab_dim

    def encode_text(
        self,
        command: str,
        device: torch.device,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if text_embed is not None:
            emb = text_embed.to(device=device, dtype=torch.float32)
            if emb.ndim == 1:
                emb = emb.unsqueeze(0)
            if self.ext_proj is None or self.ext_proj.in_features != emb.size(-1):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0x517C + emb.size(-1))
                    self.ext_proj = nn.Linear(emb.size(-1), self.latent_dim).to(device)
            return self.ext_proj(emb)
        uni = torch.zeros(1, self.vocab_dim, device=device)
        bi = torch.zeros(1, self.vocab_dim, device=device)
        toks = command.lower().split()
        for i, tok in enumerate(toks):
            uni[0, self._hash_idx(tok)] += 1.0
            if i + 1 < len(toks):
                bi[0, self._hash_idx(f"bi:{tok}_{toks[i + 1]}")] += 1.0
        return self.net(uni / uni.norm().clamp_min(1.0)) + 0.15 * self.bi_proj(bi / bi.norm().clamp_min(1.0))  # noqa: E501

    def encode_centered_batch(
        self,
        commands: list[str],
        device: torch.device,
        text_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of commands and subtract batch mean (zero-template tangent vector)."""
        if text_embeds is not None:
            z = self.encode_text("", device, text_embed=text_embeds)
        else:
            z = torch.cat([self.encode_text(c, device) for c in commands], dim=0)
        return z - z.mean(dim=0, keepdim=True)


class MultimodalJepaFusion(nn.Module):
    """Gated multimodal fusion of (z_vis, z_aud, z_txt) with cross-modal desync score."""

    def __init__(self, latent_dim: int = 12) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(latent_dim * 3, latent_dim), nn.Sigmoid())
        self.fuse = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim * 2), nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(
        self, z_vis: torch.Tensor, z_aud: torch.Tensor, z_txt: torch.Tensor
    ) -> torch.Tensor:
        zt = z_txt.unsqueeze(1).expand_as(z_vis) if z_txt.ndim == 2 else z_txt
        cat = torch.cat([z_vis, z_aud, zt], dim=-1)
        g = self.gate(cat)
        return g * z_vis + (1.0 - g) * z_aud + 0.25 * self.fuse(cat)

    @staticmethod
    def desync_scores(z_vis: torch.Tensor, z_aud: torch.Tensor) -> torch.Tensor:
        """Per-step audiovisual innovation mismatch |dv_norm - da_norm| [B, T-1]."""
        dv = (z_vis[:, 1:] - z_vis[:, :-1]).norm(dim=-1)
        da = (z_aud[:, 1:] - z_aud[:, :-1]).norm(dim=-1)
        dv_n = dv / dv.median(dim=-1, keepdim=True).values.clamp_min(1e-4)
        da_n = da / da.median(dim=-1, keepdim=True).values.clamp_min(1e-4)
        return (da_n - dv_n).abs()

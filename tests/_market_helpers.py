"""Procedural generators & metrics for the 5-Modality Market Protocol Suite."""

from __future__ import annotations

import math

import torch


def render_clevr_scenes(
    n: int, seed: int, size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render procedural 1..6 colored disc scenes -> (imgs [N,3,H,W], count [N,1], dist [N,1])."""
    gen = torch.Generator("cpu").manual_seed(seed)
    coords = torch.linspace(-1.0, 1.0, size)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1)
    imgs = torch.full((n, 3, size, size), 0.05)
    counts = torch.zeros(n, 1)
    dists = torch.zeros(n, 1)
    palette = ((0.95, 0.2, 0.2), (0.2, 0.95, 0.3), (0.2, 0.4, 0.95), (0.95, 0.9, 0.2))
    for i in range(n):
        k = int(torch.randint(1, 7, (1,), generator=gen).item())
        counts[i, 0] = float(k)
        pts = torch.rand(k, 2, generator=gen) * 1.4 - 0.7
        dists[i, 0] = float(pts.norm(dim=-1).mean().item())
        for j in range(k):
            mask = (grid - pts[j]).norm(dim=-1) <= 0.11
            r, g, b = palette[j % len(palette)]
            imgs[i, 0] = torch.where(mask, r, imgs[i, 0])
            imgs[i, 1] = torch.where(mask, g, imgs[i, 1])
            imgs[i, 2] = torch.where(mask, b, imgs[i, 2])
    return imgs, counts, dists


def ridge_fit_predict(
    x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, reg: float = 1e-1
) -> torch.Tensor:
    """Closed-form Ridge probe fit on x_tr and evaluated strictly on held-out x_te."""
    x1 = torch.cat([x_tr.float(), torch.ones(x_tr.size(0), 1)], dim=-1)
    w = torch.linalg.solve(x1.T @ x1 + reg * torch.eye(x1.size(1)), x1.T @ y_tr.float())
    return torch.cat([x_te.float(), torch.ones(x_te.size(0), 1)], dim=-1) @ w


def roc_auc_binary(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based ROC-AUC for binary anomaly/desync detection."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / max(1, len(pos) * len(neg))


def synth_tone_mel_batch(
    n: int, t_len: int, seed: int, sr: int = 8000, burst_prob: float = 0.0
) -> tuple[torch.Tensor, list[int]]:
    """Synthesize smooth or broadband-impact audio log-Mel batch [N, T, 32]."""
    from jepa_core.live_qa import frame_aligned_log_mel

    gen = torch.Generator("cpu").manual_seed(seed)
    t_ax = torch.arange(256, dtype=torch.float32) / sr
    mels, flags = [], []
    for _ in range(n):
        f0 = 350.0 + 350.0 * float(torch.rand(1, generator=gen).item())
        has_b = float(torch.rand(1, generator=gen).item()) < burst_prob
        flags.append(int(has_b))
        segs = []
        for t in range(t_len):
            s = 0.12 * torch.sin(2.0 * math.pi * (f0 + 30.0 * t) * t_ax)
            if has_b and t == t_len // 2:
                s = s + 0.95 * torch.randn(256, generator=gen)
            segs.append(s)
        wav = torch.cat(segs, dim=0) + 0.005 * torch.randn(t_len * 256, generator=gen)
        mels.append(frame_aligned_log_mel(wav, num_frames=t_len, sr=sr, n_mels=32)[0])
    return torch.stack(mels, dim=0), flags

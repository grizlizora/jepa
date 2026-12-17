"""Procedural generators & honest metrics for the 5-Modality Market Protocol Suite."""

from __future__ import annotations

import math

import torch


def render_occluded_ball(
    pos: torch.Tensor,
    colors: torch.Tensor,
    occluder_x: tuple[float, float] = (-0.18, 0.18),
    wall_x: float | None = None,
    size: int = 48,
    radius: float = 0.22,
) -> torch.Tensor:
    """Render [B, T, 3, H, W] moving colored ball with spatial occluder & optional solid block."""
    b, t_len, _ = pos.shape
    coords = torch.linspace(-1.0, 1.0, size, device=pos.device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, size, size, 2)
    imgs = torch.full((b, t_len, 3, size, size), 0.04, device=pos.device)
    dist = (grid - pos[:, :, None, None, :]).norm(dim=-1)
    ball = dist <= radius
    for c in range(3):
        col = colors[:, :, c, None, None]
        imgs[:, :, c] = torch.where(ball, col, imgs[:, :, c])
    if wall_x is not None:
        solid = (gx >= wall_x) & (gx <= wall_x + 0.14) & (gy.abs() <= 0.55)
        imgs[:, :, 0] = torch.where(solid[None, None], 0.35, imgs[:, :, 0])
        imgs[:, :, 1] = torch.where(solid[None, None], 0.35, imgs[:, :, 1])
        imgs[:, :, 2] = torch.where(solid[None, None], 0.40, imgs[:, :, 2])
    occ = (gx >= occluder_x[0]) & (gx <= occluder_x[1]) & (gy.abs() <= 0.85)
    imgs[:, :, 0] = torch.where(occ[None, None], 0.18, imgs[:, :, 0])
    imgs[:, :, 1] = torch.where(occ[None, None], 0.20, imgs[:, :, 1])
    imgs[:, :, 2] = torch.where(occ[None, None], 0.24, imgs[:, :, 2])
    return imgs


def render_clevr_relational(
    n: int, seed: int, size: int = 32
) -> dict[str, torch.Tensor]:
    """Render 2..5 distinct-color varied-radius discs with relational & count targets."""
    gen = torch.Generator("cpu").manual_seed(seed)
    coords = torch.linspace(-1.0, 1.0, size)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1)
    imgs = torch.full((n, 3, size, size), 0.05)
    counts, warm_cnt = torch.zeros(n, 1), torch.zeros(n, 1)
    pair_dist, left_of, above = torch.zeros(n, 1), torch.zeros(n, 1), torch.zeros(n, 1)
    # 0:red(warm), 1:blue(cool), 2:yellow(warm), 3:cyan(cool), 4:green(cool)
    palette = ((0.95, 0.15, 0.15), (0.15, 0.30, 0.95), (0.95, 0.85, 0.15), (0.15, 0.90, 0.90), (0.20, 0.90, 0.25))  # noqa: E501
    warm_idx = {0, 2}
    for i in range(n):
        k = int(torch.randint(2, 6, (1,), generator=gen).item())
        counts[i, 0] = float(k)
        # Ensure well-separated positions for red (0) and blue (1)
        pts = torch.rand(k, 2, generator=gen) * 1.4 - 0.7
        while float((pts[0] - pts[1]).abs().min().item()) < 0.22:
            pts[:2] = torch.rand(2, 2, generator=gen) * 1.4 - 0.7
        radii = 0.06 + 0.13 * torch.rand(k, generator=gen)  # ~10x area variance breaks pixel-sum
        pair_dist[i, 0] = float((pts[0] - pts[1]).norm().item())
        left_of[i, 0] = 1.0 if float(pts[0, 0]) < float(pts[1, 0]) else 0.0
        above[i, 0] = 1.0 if float(pts[0, 1]) < float(pts[1, 1]) else 0.0
        # Shuffle extra object colors (keep 0=red, 1=blue fixed for relational target binding)
        extra_cols = [int(torch.randint(2, len(palette), (1,), generator=gen).item()) for _ in range(k - 2)]  # noqa: E501
        col_ids = [0, 1] + extra_cols
        warm_cnt[i, 0] = float(sum(1 for cid in col_ids if cid in warm_idx))
        for j, cid in enumerate(col_ids):
            mask = (grid - pts[j]).norm(dim=-1) <= float(radii[j])
            r, g, b = palette[cid]
            imgs[i, 0] = torch.where(mask, r, imgs[i, 0])
            imgs[i, 1] = torch.where(mask, g, imgs[i, 1])
            imgs[i, 2] = torch.where(mask, b, imgs[i, 2])
    return {
        "imgs": imgs, "count": counts, "warm": warm_cnt,
        "dist": pair_dist, "left_of": left_of, "above": above,
    }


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


def synth_coupled_av_impacts_pos(
    n: int, t_len: int = 10, seed: int = 31, sr: int = 8000, size: int = 48
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate physics-coupled bouncing-ball RGB, log-Mel, hit_t, and physical pos [N,T,2]."""
    from jepa_core.live_qa import frame_aligned_log_mel

    gen = torch.Generator("cpu").manual_seed(seed)
    t_ax = torch.arange(256, dtype=torch.float32) / sr
    pos = torch.zeros(n, t_len, 2)
    cols = torch.tensor([0.95, 0.25, 0.20]).view(1, 1, 3).expand(n, t_len, 3)
    hit_ts = torch.zeros(n, dtype=torch.long)
    mels = []
    for i in range(n):
        t_hit = int(torch.randint(3, t_len - 3, (1,), generator=gen).item())
        hit_ts[i] = t_hit
        y0 = float(torch.rand(1, generator=gen).item()) * 0.8 - 0.4
        vx = 0.22 + 0.05 * float(torch.rand(1, generator=gen).item())
        for t in range(t_len):
            x = 0.55 - abs(t - t_hit) * vx
            pos[i, t, 0], pos[i, t, 1] = max(-0.85, min(0.55, x)), y0
        f0 = 400.0 + 30.0 * float(torch.rand(1, generator=gen).item())
        segs = []
        for t in range(t_len):
            freq = f0 * (1.0 + 0.7 * (pos[i, t, 0].item() + 0.85))
            sig = 0.22 * torch.sin(2.0 * math.pi * freq * t_ax)
            if t == t_hit:
                env = torch.exp(-torch.linspace(0.0, 4.0, 256))
                sig = sig + 0.85 * env * torch.sin(2.0 * math.pi * (2.6 * f0) * t_ax)
            segs.append(sig)
        wav = torch.cat(segs, dim=0) + 0.004 * torch.randn(t_len * 256, generator=gen)
        mels.append(frame_aligned_log_mel(wav, num_frames=t_len, sr=sr, n_mels=32)[0])
    imgs = render_occluded_ball(pos, cols, occluder_x=(2.0, 2.5), wall_x=0.62, size=size)
    return imgs, torch.stack(mels, dim=0), hit_ts, pos


def synth_coupled_av_impacts(
    n: int, t_len: int = 10, seed: int = 31, sr: int = 8000, size: int = 48
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs, mels, hit_ts, _ = synth_coupled_av_impacts_pos(n, t_len, seed, sr, size)
    return imgs, mels, hit_ts

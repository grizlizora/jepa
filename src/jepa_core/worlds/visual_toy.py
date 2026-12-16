"""Vectorized pure-PyTorch 64x64 RGB renderer over StochasticToyWorld."""

from __future__ import annotations

import torch

from jepa_core.worlds.stochastic_toy import StochasticToyWorld


def stack_frames(imgs: torch.Tensor, k: int = 2) -> torch.Tensor:
    """Stack k recent frames channel-wise: [B, T, C, H, W] -> [B, T, k*C, H, W]."""
    if imgs.ndim != 5:
        raise ValueError(f"Expected [B, T, C, H, W], got {tuple(imgs.shape)}")
    if k <= 1:
        return imgs
    b, t, c, h, w = imgs.shape
    pad = imgs[:, :1].expand(b, k - 1, c, h, w)
    padded = torch.cat([pad, imgs], dim=1)
    windows = [padded[:, i : i + t] for i in range(k)]
    return torch.cat(windows, dim=2)


class VisualToyWorld:
    """64x64 RGB visual wrapper around StochasticToyWorld with distractors & occlusion."""

    def __init__(self, dt: float = 0.1, img_size: int = 64, bound: float = 1.4) -> None:
        self.phys = StochasticToyWorld(dt=dt)
        self.img_size = img_size
        self.bound = bound
        coords = torch.linspace(-bound, bound, img_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self._grid = torch.stack([gx, gy], dim=-1)  # [H, W, 2]

    def render(
        self,
        traj: torch.Tensor,
        distractors: bool = False,
        occlusion_frames: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Render [B, T, 4] states into [B, T, 3, 64, 64] float32 RGB in [0, 1]."""
        b, t, _ = traj.shape
        dev = traj.device
        sz = self.img_size
        grid = self._grid.to(device=dev, dtype=traj.dtype).view(1, 1, sz, sz, 2)
        img = torch.full((b, t, 3, sz, sz), 0.06, device=dev, dtype=traj.dtype)
        # Red obstacle at (0.5, 0.0), radius 0.25
        obs_c = torch.tensor(self.phys.obs_center, device=dev, dtype=traj.dtype).view(1, 1, 1, 1, 2)
        obs_mask = (grid - obs_c).norm(dim=-1) <= self.phys.obs_radius
        img[:, :, 0] = torch.where(obs_mask, 0.85, img[:, :, 0])
        # Bright cyan/green agent disc at (x, y)
        pos = traj[..., :2].view(b, t, 1, 1, 2)
        agent_mask = (grid - pos).norm(dim=-1) <= 0.12
        if occlusion_frames is not None:
            lo, hi = occlusion_frames
            t_idx = torch.arange(t, device=dev).view(1, t, 1, 1)
            occluded = (t_idx >= lo) & (t_idx < hi)
            agent_mask = agent_mask & (~occluded)
            # Draw blue-grey occluder curtain during occluded frames
            curtain = occluded.expand(b, t, self.img_size, self.img_size)
            img[:, :, 2] = torch.where(curtain, 0.45, img[:, :, 2])
        img[:, :, 1] = torch.where(agent_mask, 0.95, img[:, :, 1])
        img[:, :, 2] = torch.where(agent_mask, 0.70, img[:, :, 2])
        if distractors:
            ts = torch.arange(t, device=dev, dtype=traj.dtype).view(1, t, 1, 1, 1)
            phase = torch.linspace(0.0, 6.28, b, device=dev, dtype=traj.dtype).view(b, 1, 1, 1, 1)
            d1 = torch.cat(
                [-0.8 + 0.5 * torch.sin(0.6 * ts + phase), 0.8 * torch.cos(0.4 * ts + phase)],
                dim=-1,
            )
            d2 = torch.cat(
                [0.8 * torch.cos(0.5 * ts - phase), -0.8 + 0.4 * torch.sin(0.7 * ts + phase)],
                dim=-1,
            )
            m1 = (grid - d1).norm(dim=-1) <= 0.16
            m2 = (grid - d2).norm(dim=-1) <= 0.14
            img[:, :, 0] = torch.where(m1 | m2, 0.95, img[:, :, 0])
            img[:, :, 1] = torch.where(m1, 0.90, img[:, :, 1])
            img[:, :, 2] = torch.where(m2, 0.95, img[:, :, 2])
        return img.clamp(0.0, 1.0)

    def rollout_visual(
        self,
        batch_size: int,
        horizon: int = 12,
        frame_stack: int = 2,
        distractors: bool = False,
        occlusion_frames: tuple[int, int] | None = None,
        seed: int = 1000,
        device: torch.device | None = None,
        friction: float = 0.8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (stacked_imgs [B,T+1,3k,64,64], acts [B,T,2], traj [B,T+1,4], unsafe)."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        traj, acts, unsafe = self.phys.rollout(
            batch_size, horizon=horizon, friction=friction, gen=gen, device=device
        )
        imgs = self.render(traj, distractors=distractors, occlusion_frames=occlusion_frames)
        return stack_frames(imgs, frame_stack), acts, traj, unsafe

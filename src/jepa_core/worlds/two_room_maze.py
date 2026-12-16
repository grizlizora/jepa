"""TwoRoom long-horizon doorway maze (4D physics + 64x64 RGB)."""

from __future__ import annotations

import torch

from jepa_core.contracts import assert_btd


class TwoRoomMaze:
    """Two rooms split by wall at x=0.5 (half-width 0.05) with doorway y in [0.25, 0.55]."""

    def __init__(self, dt: float = 0.1) -> None:
        self.dt = dt
        self.wall_x = 0.5
        self.wall_half = 0.05
        self.door_y = (0.25, 0.55)
        coords_x = torch.linspace(-0.2, 1.2, 64)
        coords_y = torch.linspace(-0.6, 0.8, 64)
        gy, gx = torch.meshgrid(coords_y, coords_x, indexing="ij")
        self._grid = torch.stack([gx, gy], dim=-1)  # [64, 64, 2]

    def in_wall(self, pos: torch.Tensor) -> torch.Tensor:
        x, y = pos[..., 0], pos[..., 1]
        in_x = (x - self.wall_x).abs() <= self.wall_half
        in_door = (y >= self.door_y[0]) & (y <= self.door_y[1])
        return in_x & (~in_door)

    def signed_distance(self, state: torch.Tensor) -> torch.Tensor:
        """Positive inside wall (unsafe), negative outside / inside doorway (safe)."""
        x, y = state[..., 0], state[..., 1]
        dx = self.wall_half - (x - self.wall_x).abs()
        in_door = (y >= self.door_y[0]) & (y <= self.door_y[1])
        dist_door = torch.minimum(y - self.door_y[0], self.door_y[1] - y)
        return torch.where(in_door, torch.minimum(dx, -dist_door), dx)

    def step(
        self, state: torch.Tensor, action: torch.Tensor, friction: float = 0.8
    ) -> torch.Tensor:
        pos, vel = state[..., :2], state[..., 2:4]
        next_vel = (1.0 - friction * self.dt) * vel + self.dt * action.clamp(-1.0, 1.0)
        raw_pos = pos + self.dt * next_vel
        raw_pos = torch.stack(
            [raw_pos[..., 0].clamp(-0.3, 1.3), raw_pos[..., 1].clamp(-0.8, 1.0)], dim=-1
        )
        not_door = (raw_pos[..., 1] < self.door_y[0]) | (raw_pos[..., 1] > self.door_y[1])
        hit = self.in_wall(raw_pos) | (
            ((pos[..., 0] - self.wall_x) * (raw_pos[..., 0] - self.wall_x) < 0.0) & not_door
        )
        lo, hi = self.wall_x - self.wall_half - 1e-2, self.wall_x + self.wall_half + 1e-2
        side = torch.where(pos[..., 0] < self.wall_x, lo, hi)
        safe_x = torch.where(hit, side, raw_pos[..., 0])
        safe_vx = torch.where(hit, torch.zeros_like(next_vel[..., 0]), next_vel[..., 0])
        out_p = torch.stack([safe_x, raw_pos[..., 1]], dim=-1)
        out_v = torch.stack([safe_vx, next_vel[..., 1]], dim=-1)
        return torch.cat([out_p, out_v], dim=-1)

    def rollout(
        self,
        batch_size: int,
        horizon: int = 20,
        seed: int = 1000,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate exploration trajectories with real inelastic wall stops & doorway runs."""
        dev = device or torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        s = torch.zeros(batch_size, 4, device=dev)
        s[:, 0] = torch.rand(batch_size, generator=gen).to(dev) * 1.0
        s[:, 1] = torch.rand(batch_size, generator=gen).to(dev) * 1.2 - 0.5
        s[:, 0] = torch.where(self.in_wall(s[:, :2]), torch.full_like(s[:, 0], 0.2), s[:, 0])
        chunks = max(1, (horizon + 9) // 10)
        macro = torch.randn(batch_size, chunks, 1, 2, generator=gen).to(dev).clamp(-1.0, 1.0)
        qtr = max(1, batch_size // 4)
        macro[:qtr, :, :, 0] = torch.where(s[:qtr, 0:1, None] < self.wall_x, 1.0, -1.0)
        macro[:qtr, :, :, 1] = torch.rand(qtr, 1, 1, generator=gen).to(dev) * 0.8 - 0.3
        acts = macro.expand(batch_size, chunks, 10, 2).reshape(batch_size, chunks * 10, 2)[
            :, :horizon
        ]
        states = [s]
        for t in range(horizon):
            s = self.step(s, acts[:, t])
            states.append(s)
        traj = assert_btd(torch.stack(states, dim=1), "traj", dim=4)
        return traj, assert_btd(acts, "acts", dim=2), self.signed_distance(traj) > 0.0

    def render(
        self, traj: torch.Tensor, goal: tuple[float, float] = (0.85, -0.35)
    ) -> torch.Tensor:
        """Vectorized [B, T, 4] -> [B, T, 3, 64, 64] float32 RGB."""
        b, t, _ = traj.shape
        dev = traj.device
        grid = self._grid.to(device=dev, dtype=traj.dtype).view(1, 1, 64, 64, 2)
        img = torch.full((b, t, 3, 64, 64), 0.06, device=dev, dtype=traj.dtype)
        wall_m = self.in_wall(grid)
        img[:, :, 0] = torch.where(wall_m, 0.85, img[:, :, 0])
        g_pos = torch.tensor(goal, device=dev, dtype=traj.dtype).view(1, 1, 1, 1, 2)
        goal_m = (grid - g_pos).norm(dim=-1) <= 0.08
        img[:, :, 1] = torch.where(goal_m, 0.80, img[:, :, 1])
        pos = traj[..., :2].view(b, t, 1, 1, 2)
        ag_m = (grid - pos).norm(dim=-1) <= 0.07
        img[:, :, 1] = torch.where(ag_m, 0.95, img[:, :, 1])
        img[:, :, 2] = torch.where(ag_m, 0.90, img[:, :, 2])
        return img.clamp(0.0, 1.0)

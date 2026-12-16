"""Deterministic Stochastic Toy-World (branching, obstacles, 20-step, floor->ice)."""

from __future__ import annotations

import torch

from jepa_core.contracts import assert_btd


class StochasticToyWorld:
    """2D state [x, y, vx, vy] with obstacle at (0.5, 0.0), radius 0.25."""

    def __init__(self, dt: float = 0.1, obs_center: tuple[float, float] = (0.5, 0.0)) -> None:
        self.dt = dt
        self.obs_center = obs_center
        self.obs_radius = 0.25

    def signed_distance(self, state: torch.Tensor) -> torch.Tensor:
        """Positive inside obstacle (unsafe), negative outside (safe)."""
        center = torch.tensor(self.obs_center, device=state.device, dtype=state.dtype)
        dist = (state[..., :2] - center).norm(dim=-1)
        return self.obs_radius - dist

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        friction: float = 0.8,
        branch_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single physics step; friction=0.8 (floor) -> 0.05 (ice) with obstacle deflection."""
        pos, vel = state[..., :2], state[..., 2:4]
        hit = (self.signed_distance(state) > 0.0).unsqueeze(-1)
        eff_vel = torch.where(hit, -0.5 * vel, vel)
        damping = 1.0 - friction * self.dt
        next_vel = damping * eff_vel + self.dt * action
        if branch_noise is not None:
            next_vel = next_vel + branch_noise
        next_pos = pos + self.dt * next_vel
        return torch.cat([next_pos, next_vel], dim=-1)

    def rollout(
        self,
        batch_size: int,
        horizon: int = 20,
        friction: float = 0.8,
        gen: torch.Generator | None = None,
        device: torch.device | None = None,
        stochastic_branch: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate [B, T+1, 4] states, [B, T, 2] actions, [B, T+1] unsafe flags."""
        dev = device or torch.device("cpu")
        s = torch.zeros(batch_size, 4, device=dev)
        s[:, :2] = torch.randn(batch_size, 2, generator=gen, device="cpu").to(dev) * 0.4
        acts = torch.randn(batch_size, horizon, 2, generator=gen, device="cpu").to(dev).clamp(-1, 1)
        states = [s]
        for t in range(horizon):
            noise = None
            if stochastic_branch and t == 0:
                sign = torch.randint(0, 2, (batch_size, 1), generator=gen, device="cpu").to(dev)
                sign = sign.float() * 2.0 - 1.0
                noise = torch.cat([torch.zeros_like(sign), sign * 0.8], dim=-1)
            s = self.step(s, acts[:, t], friction=friction, branch_noise=noise)
            states.append(s)
        traj = assert_btd(torch.stack(states, dim=1), "traj", dim=4)
        unsafe = self.signed_distance(traj) > 0.0
        return traj, assert_btd(acts, "acts", dim=2), unsafe

    def split_batch(
        self, split: str, batch_size: int, horizon: int = 20, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Disjoint deterministic splits (L4)."""
        offsets = {"train": 1000, "val": 2000, "probe": 3000, "planning_eval": 4000}
        if split not in offsets:
            raise ValueError(f"Unknown split={split!r}")
        gen = torch.Generator(device="cpu").manual_seed(offsets[split])
        return self.rollout(batch_size, horizon=horizon, gen=gen, device=device)

"""3D SO(3) Quaternion Cube & Contact-Push World with 64x64 perspective RGB."""

from __future__ import annotations

import torch

from jepa_core.contracts import assert_btd
from jepa_core.worlds.so3_math import (
    quat_exp,
    quat_mul,
    quat_normalize,
    quat_to_rot,
    tilt_angle,
)


class Cube3DPushWorld:
    """13D SO(3) contact-push cube: [pos(3), quat_wxyz(4), vel(3), omega(3)]."""

    def __init__(self, dt: float = 0.08, tilt_limit: float = 0.42) -> None:
        self.dt, self.tilt_limit, self.half = dt, tilt_limit, 0.12
        self._inertia = (1.0, 1.25, 0.85)
        coords = torch.linspace(-1.1, 1.1, 64)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self._grid = torch.stack([gx, gy], dim=-1)  # [64, 64, 2]
        self._face_n = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=torch.float32,
        )

    def signed_distance(self, state: torch.Tensor) -> torch.Tensor:
        """Positive inside tilt/boundary hazard, negative inside viable region."""
        pos, quat = state[..., 0:3], state[..., 3:7]
        d_tilt = tilt_angle(quat) - self.tilt_limit
        d_bound = pos[..., :2].abs().amax(dim=-1) - 0.95
        return torch.maximum(d_tilt, d_bound)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        pos = state[..., 0:3]
        quat = quat_normalize(state[..., 3:7])
        vel, om = state[..., 7:10], state[..., 10:13]
        a = action.clamp(-1.0, 1.0)
        fx, fy, off = 2.6 * a[..., 0], 2.6 * a[..., 1], a[..., 2]
        f_vec = torch.stack([fx, fy, torch.zeros_like(fx)], dim=-1)
        next_vel = (1.0 - 1.6 * self.dt) * vel + self.dt * f_vec
        # Off-center contact induces roll/pitch/yaw torque + Euler gyroscopic coupling
        tau_z = 1.4 * a[..., 2] + 0.6 * off * (fx - fy)
        tau = torch.stack([-2.6 * off * fy, 2.6 * off * fx, tau_z], dim=-1)
        inert = torch.tensor(self._inertia, device=state.device, dtype=state.dtype)
        gyro = torch.linalg.cross(om, om * inert, dim=-1)
        r_mat = quat_to_rot(quat)
        tilt = tilt_angle(quat)
        excess = torch.relu(tilt - self.tilt_limit)
        sg = (1.8 * (1.0 - 2.4 * excess / self.tilt_limit)).unsqueeze(-1)
        spring = torch.stack([r_mat[..., 2, 1], -r_mat[..., 2, 0], torch.zeros_like(fx)], -1) * sg
        next_om = (1.0 - 2.2 * self.dt) * om + self.dt * (tau - gyro - spring) / inert
        raw_p = pos + self.dt * next_vel
        w_pen = torch.relu(raw_p[..., :2].abs() - 0.95) * raw_p[..., :2].sign()
        drag = 1.0 + 18.0 * excess.unsqueeze(-1)
        w_f = torch.cat([2.5 * w_pen, torch.zeros_like(fx).unsqueeze(-1)], dim=-1)
        next_vel = next_vel / drag - w_f
        next_pos = torch.cat(
            [raw_p[..., :2].clamp(-1.0, 1.0), torch.full_like(raw_p[..., 2:3], self.half)], dim=-1
        )
        next_quat = quat_normalize(quat_mul(quat_exp(next_om * self.dt), quat))
        return torch.cat([next_pos, next_quat, next_vel, next_om], dim=-1)

    def rollout(
        self,
        batch_size: int,
        horizon: int = 20,
        seed: int = 1000,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = device or torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        s = torch.zeros(batch_size, 13, device=dev)
        s[:, :2] = torch.rand(batch_size, 2, generator=gen).to(dev) * 0.8 - 0.4
        s[:, 2] = self.half
        init_rot = torch.rand(batch_size, 3, generator=gen).to(dev) * 0.25 - 0.125
        s[:, 3:7] = quat_exp(init_rot)
        chunks = max(1, (horizon + 4) // 5)
        macro = torch.rand(batch_size, chunks, 1, 3, generator=gen).to(dev) * 2.0 - 1.0
        half = max(1, batch_size // 2)
        macro[:half, :, :, 2] *= 0.18
        acts = macro.expand(batch_size, chunks, 5, 3).reshape(batch_size, chunks * 5, 3)[
            :, :horizon
        ]
        states = [s]
        for t in range(horizon):
            s = self.step(s, acts[:, t])
            states.append(s)
        traj = assert_btd(torch.stack(states, dim=1), "traj", dim=13)
        return traj, assert_btd(acts, "acts", dim=3), self.signed_distance(traj) > 0.0

    def render(
        self, traj: torch.Tensor, goal_xy: tuple[float, float] = (0.45, 0.35)
    ) -> torch.Tensor:
        """Vectorized [B, T, 13] -> [B, T, 3, 64, 64] perspective RGB projection."""
        b, t, _ = traj.shape
        dev = traj.device
        grid = self._grid.to(device=dev, dtype=traj.dtype).view(1, 1, 64, 64, 2)
        img = torch.full((b, t, 3, 64, 64), 0.08, device=dev, dtype=traj.dtype)
        g_xy = torch.tensor(goal_xy, device=dev, dtype=traj.dtype).view(1, 1, 1, 1, 2)
        img[:, :, 1] = torch.where((grid - g_xy).norm(dim=-1) <= 0.10, 0.75, img[:, :, 1])
        r_mat = quat_to_rot(traj[..., 3:7])
        fn = self._face_n.to(device=dev, dtype=traj.dtype)
        world_fn = torch.einsum("fc,btkc->btfk", fn, r_mat)  # [B, T, 6, 3]
        proj_c = traj[..., None, :2] + self.half * (world_fn[..., :2] + 0.35 * world_fn[..., 2:3])
        vis = (world_fn[..., 2] > -0.2).float().view(b, t, 6, 1, 1)
        d2 = (grid.unsqueeze(2) - proj_c.view(b, t, 6, 1, 1, 2)).norm(dim=-1)
        face_m = (d2 <= self.half * 0.95).float() * vis
        shade = (0.4 + 0.5 * world_fn[..., 2].clamp(0.0, 1.0)).view(b, t, 6, 1, 1)
        cube_i = (face_m * shade).amax(dim=2)
        img[:, :, 0] = torch.maximum(img[:, :, 0], cube_i * 0.95)
        img[:, :, 2] = torch.maximum(img[:, :, 2], cube_i * 0.85)
        return img.clamp(0.0, 1.0)

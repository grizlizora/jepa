"""Deterministic 32-particle evolutionary 3D pinhole + Fisher-precision filter."""

from __future__ import annotations

import math
from typing import Any

import torch


def focal_norm(fov_deg: float = 60.0) -> float:
    """Normalized pinhole focal length f = 0.5 / tan(fov / 2)."""
    return 0.5 / math.tan(math.radians(max(1.0, min(179.0, float(fov_deg)))) * 0.5)


class Spatial3DParticleFilter:
    """Evolutionary 3D particle/Fisher filter over [X, Y, Z, Vx, Vy, Vz] in meters."""

    def __init__(self, num_particles: int = 32, seed: int = 42) -> None:
        self.n = max(8, int(num_particles))
        self.seed = int(seed)
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.particles: torch.Tensor | None = None
        self.weights: torch.Tensor = torch.full((self.n,), 1.0 / self.n, dtype=torch.float32)
        self._initialized = False

    def reset(self) -> None:
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.particles = None
        self.weights = torch.full((self.n,), 1.0 / self.n, dtype=torch.float32)
        self._initialized = False

    def _zero_mean_randn(self, cols: int) -> torch.Tensor:
        eps = torch.randn((self.n, cols), generator=self._gen, dtype=torch.float32)
        eps = eps - eps.mean(dim=0, keepdim=True)
        return eps / eps.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)

    def predict(self, dt_sec: float) -> None:
        """Constant-velocity propagation with bounded depth-scaled deterministic process noise."""
        if self.particles is None:
            return
        dt = max(1e-4, min(2.0, float(dt_sec)))
        p = self.particles
        p[:, 0] = p[:, 0] + p[:, 3] * dt
        p[:, 1] = p[:, 1] + p[:, 4] * dt
        p[:, 2] = (p[:, 2] + p[:, 5] * dt).clamp_min(0.05)
        z_scale = p[:, 2:3].clamp(0.25, 25.0)
        # Keep existing zero-mean spread strictly non-shrinking during coasting
        p_noise = self._zero_mean_randn(3)
        v_noise = self._zero_mean_randn(3)
        centered = p[:, :3] - (self.weights[:, None] * p[:, :3]).sum(dim=0, keepdim=True)
        p[:, :3] = p[:, :3] + 0.08 * dt * centered + (0.18 * dt) * z_scale * p_noise
        p[:, 2] = p[:, 2].clamp_min(0.05)
        p[:, 3:] = p[:, 3:] + (0.25 * dt) * z_scale * v_noise

    def _systematic_resample(self, z_ref: float) -> None:
        assert self.particles is not None
        u0 = float(torch.rand(1, generator=self._gen).item()) / float(self.n)
        pos = u0 + torch.arange(self.n, dtype=torch.float32) / float(self.n)
        cdf = torch.cumsum(self.weights, dim=0)
        cdf[-1] = 1.0
        idx = torch.searchsorted(cdf, pos).clamp(0, self.n - 1)
        p = self.particles[idx].clone()
        # Minimal roughening jitter to avoid particle impoverishment while letting std_z shrink
        p[:, :2] = p[:, :2] + (0.008 * z_ref) * self._zero_mean_randn(2)
        p[:, 2:3] = (p[:, 2:3] + (0.015 * z_ref) * self._zero_mean_randn(1)).clamp_min(0.05)
        p[:, 3:] = p[:, 3:] + (0.04 * z_ref) * self._zero_mean_randn(3)
        self.particles = p
        self.weights = torch.full((self.n,), 1.0 / self.n, dtype=torch.float32)

    @torch.no_grad()
    def update_metric(
        self, cx: float, cy: float, r_norm: float, metric_size_m: float,
        fov_deg: float = 60.0, dt_sec: float = 1.0 / 30.0, occluded: bool = False,
    ) -> dict[str, Any]:
        """Update 3D particle/Fisher posterior from subpixel pinhole observation or coast."""
        f = focal_norm(fov_deg)
        z_obs = max(0.05, min(500.0, (f * float(metric_size_m)) / max(2.0 * float(r_norm), 1e-3)))
        x_obs = (float(cx) - 0.5) * z_obs / f
        y_obs = (float(cy) - 0.5) * z_obs / f
        obs = torch.tensor([x_obs, y_obs, z_obs], dtype=torch.float32)
        dt = max(1e-4, min(2.0, float(dt_sec)))

        if not self._initialized or self.particles is None:
            p = torch.zeros((self.n, 6), dtype=torch.float32)
            p[:, :2] = obs[:2] + (0.08 * z_obs) * self._zero_mean_randn(2)
            p[:, 2:3] = (obs[2] + (0.20 * z_obs) * self._zero_mean_randn(1)).clamp_min(0.05)
            p[:, 3:] = (0.25 * z_obs) * self._zero_mean_randn(3)
            self.particles = p
            self.weights = torch.full((self.n,), 1.0 / self.n, dtype=torch.float32)
            self._initialized = True
        else:
            prev_pos = (self.weights[:, None] * self.particles[:, :3]).sum(dim=0).clone()
            self.predict(dt)
            if not occluded:
                # Fisher precision scales inversely with z_obs^2 (pinhole depth variance ~ Z^2)
                inv_var_xy = 1.0 / max((0.03 * z_obs) ** 2, 1e-5)
                inv_var_z = 1.0 / max((0.06 * z_obs) ** 2, 1e-5)
                err_xy = (self.particles[:, :2] - obs[:2]).square().sum(dim=-1)
                err_z = (self.particles[:, 2] - obs[2]).square()
                log_w = self.weights.clamp_min(1e-12).log() - 0.5 * (err_xy * inv_var_xy + err_z * inv_var_z)  # noqa: E501
                log_w = log_w - log_w.max()
                w_un = log_w.exp()
                self.weights = w_un / w_un.sum().clamp_min(1e-12)
                ess_pre = float(1.0 / self.weights.square().sum().clamp_min(1e-12).item())
                if ess_pre < 0.5 * self.n:
                    self._systematic_resample(z_obs)
                # Smoothly anchor posterior mean & update velocity from displacement
                post_pos = (self.weights[:, None] * self.particles[:, :3]).sum(dim=0)
                if dt > 1e-4:
                    v_inst = (post_pos - prev_pos) / dt
                    v_mean = (self.weights[:, None] * self.particles[:, 3:]).sum(dim=0)
                    self.particles[:, 3:] = self.particles[:, 3:] + 0.55 * (v_inst - v_mean)

        assert self.particles is not None
        mean = (self.weights[:, None] * self.particles).sum(dim=0)
        var_z = float((self.weights * (self.particles[:, 2] - mean[2]).square()).sum().item())
        std_z = math.sqrt(max(var_z, 0.0))
        ess = float(1.0 / self.weights.square().sum().clamp_min(1e-12).item())
        fisher_prec = 1.0 / max(var_z, 1e-6)
        return {
            "metric_calibrated": True,
            "fov_deg": round(float(fov_deg), 2),
            "pos_3d_m": [round(float(mean[0].item()), 4), round(float(mean[1].item()), 4), round(float(mean[2].item()), 4)],  # noqa: E501
            "vel_3d_mps": [round(float(mean[3].item()), 4), round(float(mean[4].item()), 4), round(float(mean[5].item()), 4)],  # noqa: E501
            "depth_std_m": round(std_z, 4),
            "fisher_precision": round(fisher_prec, 4),
            "ess": round(ess, 2),
        }

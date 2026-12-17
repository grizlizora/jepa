"""Conditional Flow Matching (Flow-JEPA) for multimodal stochastic futures."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.registry import OBJECTIVES, PREDICTORS


@PREDICTORS.register("flow_field")
class ConditionalFlowField(nn.Module):
    """Velocity field v_theta(z_tau, tau, z_t, a) in latent space."""

    def __init__(
        self, latent_dim: int, act_dim: int, hidden_dim: int = 64,
        residual: bool = False, noise_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.noise_scale = (0.3 if residual else 1.0) if noise_scale is None else noise_scale
        in_dim = latent_dim * 2 + act_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self, z_tau: torch.Tensor, tau: torch.Tensor, z_t: torch.Tensor, a_t: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([z_tau, tau, z_t, a_t], dim=-1))

    @torch.no_grad()
    def sample(
        self, z_t: torch.Tensor, a_t: torch.Tensor, steps: int = 8, z_0: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Integrate ODE from tau=0 to tau=1 using true 2nd-order RK2 midpoint steps."""
        z = (torch.randn_like(z_t) * self.noise_scale) if z_0 is None else z_0.clone()
        dt = 1.0 / steps
        for i in range(steps):
            t0 = torch.full((*z.shape[:-1], 1), i * dt, device=z.device, dtype=z.dtype)
            v1 = self.forward(z, t0, z_t, a_t)
            z_mid = z + 0.5 * dt * v1
            v2 = self.forward(z_mid, t0 + 0.5 * dt, z_t, a_t)
            z = z + dt * v2
        return z

    @torch.no_grad()
    def sample_composite(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_drift: torch.Tensor,
        steps: int = 8,
        z_0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Composite Residual-CFM sampling: deterministic drift z_drift + stochastic residual."""
        return z_drift + self.sample(z_t, a_t, steps=steps, z_0=z_0)

    @torch.no_grad()
    def rollout_branches(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        num_branches: int = 4,
        steps: int = 6,
    ) -> torch.Tensor:
        """Roll out M stochastic trajectory branches [B, M, T, D] from z0 [B, D]."""
        bs, horizon, act_dim = actions.shape
        d = z0.size(-1)
        z_cur = z0.unsqueeze(1).expand(-1, num_branches, -1).reshape(bs * num_branches, d)
        traj = []
        for t in range(horizon):
            a_t = actions[:, t].unsqueeze(1).expand(-1, num_branches, -1).reshape(-1, act_dim)
            z_cur = self.sample(z_cur, a_t, steps=steps)
            traj.append(z_cur.view(bs, num_branches, d))
        return torch.stack(traj, dim=2)


@OBJECTIVES.register("cfm")
def cfm_loss(
    field: ConditionalFlowField,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    z_next: torch.Tensor,
    z_0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Conditional Flow Matching loss ||v_theta(Z_tau, tau, z_t, a) - (Z - Z_0)||^2."""
    noise = (torch.randn_like(z_next) * field.noise_scale) if z_0 is None else z_0
    tau = torch.rand((*z_next.shape[:-1], 1), device=z_next.device, dtype=z_next.dtype)
    z_tau = (1.0 - tau) * noise + tau * z_next
    target = z_next - noise
    pred = field(z_tau, tau, z_t, a_t)
    return (pred - target).square().mean()


@OBJECTIVES.register("residual_cfm")
def residual_cfm_loss(
    field: ConditionalFlowField,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    z_next: torch.Tensor,
    z_drift: torch.Tensor,
    z_0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Composite Residual-CFM over symplectic drift z_drift (gradients flow through z_t & drift)."""
    z_d = 0.1 * z_drift + 0.9 * z_drift.detach()
    r_target = z_next.detach() - z_d
    noise = (torch.randn_like(r_target) * field.noise_scale) if z_0 is None else z_0
    tau = torch.rand((*r_target.shape[:-1], 1), device=r_target.device, dtype=r_target.dtype)
    r_tau = (1.0 - tau) * noise + tau * r_target
    pred = field(r_tau, tau, z_t, a_t)
    return (pred - (r_target - noise)).square().mean()

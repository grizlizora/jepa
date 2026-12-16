"""Conditional Flow Matching (Flow-JEPA) for multimodal stochastic futures."""

from __future__ import annotations

import torch
from torch import nn

from jepa_core.registry import OBJECTIVES, PREDICTORS


@PREDICTORS.register("flow_field")
class ConditionalFlowField(nn.Module):
    """Velocity field v_theta(z_tau, tau, z_t, a) in latent space."""

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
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
        """Integrate ODE from tau=0 to tau=1 using Euler steps."""
        z = torch.randn_like(z_t) if z_0 is None else z_0.clone()
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((*z.shape[:-1], 1), (i + 0.5) * dt, device=z.device, dtype=z.dtype)
            z = z + dt * self.forward(z, tau, z_t, a_t)
        return z


@OBJECTIVES.register("cfm")
def cfm_loss(
    field: ConditionalFlowField,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    z_next: torch.Tensor,
    z_0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Conditional Flow Matching loss ||v_theta(Z_tau, tau, z_t, a) - (Z - Z_0)||^2."""
    noise = torch.randn_like(z_next) if z_0 is None else z_0
    tau = torch.rand((*z_next.shape[:-1], 1), device=z_next.device, dtype=z_next.dtype)
    z_tau = (1.0 - tau) * noise + tau * z_next
    target = z_next - noise
    pred = field(z_tau, tau, z_t, a_t)
    return (pred - target).square().mean()

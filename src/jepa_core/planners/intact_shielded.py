"""INTACT search-free actor, iterative fail-closed JEPA-Shield, and CEM fallback."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn

from jepa_core.dynamics.viability_sdf import ViabilitySDF
from jepa_core.objectives.flow_matching import ConditionalFlowField
from jepa_core.registry import PLANNERS


@PLANNERS.register("intact_actor")
class IntentActionActor(nn.Module):
    """Gaussian policy over shared grammar [z, intent, z * intent, prev_act]."""

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = latent_dim * 3 + act_dim
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, prev_act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(torch.cat([z, intent, z * intent, prev_act], dim=-1))
        return torch.tanh(self.mean_head(h)), self.log_std_head(h).clamp(-5.0, 1.0)


def _gaussian_nll(mean: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    var = (2.0 * log_std).exp()
    return 0.5 * ((target - mean).square() / var + 2.0 * log_std + math.log(2.0 * math.pi)).mean()


def intact_nll_loss(
    actor: IntentActionActor, z_t: torch.Tensor, z_next: torch.Tensor,
    z_goal: torch.Tensor, act_t: torch.Tensor, prev_act: torch.Tensor,
) -> torch.Tensor:
    """Paired local (z_{t+1}-z_t) + goal (sg(z_g)-z_t) action NLL (L2)."""
    mean_l, lstd_l = actor(z_t, z_next - z_t, prev_act)
    mean_g, lstd_g = actor(z_t, z_goal.detach() - z_t, prev_act)
    return 0.5 * (_gaussian_nll(mean_l, lstd_l, act_t) + _gaussian_nll(mean_g, lstd_g, act_t))


@PLANNERS.register("shielded_planner")
class ShieldedPlanner:
    """Iterative fail-closed JEPA-Shield around INTACT actor."""

    def __init__(
        self, actor: IntentActionActor, sdf: ViabilitySDF, tau_max: float = 0.0,
        action_bound: float = 1.0,
    ) -> None:
        self.actor, self.sdf, self.tau_max, self.action_bound = actor, sdf, tau_max, action_bound

    def _nudge_safe(
        self,
        zb: torch.Tensor,
        ab: torch.Tensor,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        with torch.enable_grad():
            a_req = ab.detach().requires_grad_(True)
            w = self.sdf(step_fn(zb, a_req))
            if not w.requires_grad:
                return ab
            grad_a = torch.autograd.grad(w.sum(), a_req, allow_unused=True)[0]
            if grad_a is None:
                return ab
        w_det = w.detach()
        margin = 0.15 * torch.maximum(w_det.std(unbiased=False), (w_det - self.tau_max).abs().mean()) if w.numel() > 1 else 0.15 * (w_det - self.tau_max).abs()  # noqa: E501
        excess = torch.relu(w - self.tau_max) + margin
        denom = grad_a.square().sum(dim=-1) + 1e-4
        step = (excess / denom).unsqueeze(-1) * grad_a
        return (ab - step).clamp(-self.action_bound, self.action_bound)

    @torch.no_grad()
    def plan(
        self, z_t: torch.Tensor, z_goal: torch.Tensor, prev_act: torch.Tensor,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        num_samples: int = 32, rounds: int = 3,
        flow_field: ConditionalFlowField | None = None, flow_branches: int = 4,
    ) -> tuple[torch.Tensor, bool]:
        """Iterative CVaR JEPA-Shield; rejects fail-closed if mean or flow branch is unsafe."""
        mean, log_std = self.actor(z_t, z_goal - z_t, prev_act)
        mean = mean * self.action_bound
        std = log_std.exp() * self.action_bound
        best_acts = (-0.5 * prev_act).clamp(-self.action_bound, self.action_bound)
        rejected = False
        for b in range(z_t.size(0)):
            zb = z_t[b : b + 1].expand(num_samples, -1)
            cur_mean, cur_std = mean[b], std[b]
            noise = torch.randn(num_samples, mean.size(-1), device=mean.device)
            ab = (cur_mean + cur_std * noise).clamp(-self.action_bound, self.action_bound)
            ab[0] = cur_mean
            safe_mask = torch.zeros(num_samples, dtype=torch.bool, device=mean.device)
            z_next = zb
            for r in range(max(1, rounds)):
                z_next = step_fn(zb, ab)
                w = self.sdf(z_next)
                if flow_field is not None and flow_branches > 0:
                    for _ in range(flow_branches):
                        z_br = (
                            flow_field.sample_composite(zb, ab, z_next, steps=4)
                            if flow_field.residual
                            else flow_field.sample(zb, ab, steps=4)
                        )
                        w = torch.maximum(w, self.sdf(z_br))
                safe_mask = ViabilitySDF.is_safe(w, self.tau_max)
                if r == rounds - 1:
                    break
                if safe_mask.any():
                    d = (z_next - z_goal[b : b + 1]).norm(dim=-1).masked_fill(~safe_mask, float("inf"))  # noqa: E501
                    elite = ab[d.topk(min(4, int(safe_mask.sum())), largest=False).indices]
                    cur_mean = elite.mean(dim=0)
                    ab = (cur_mean + 0.5 * cur_std * torch.randn_like(ab)).clamp(-self.action_bound, self.action_bound)  # noqa: E501
                    ab[0] = elite[0]
                else:
                    ab = self._nudge_safe(zb, ab, step_fn)
            if not safe_mask.any():
                rejected = True
                continue
            dist = (z_next - z_goal[b : b + 1]).norm(dim=-1).masked_fill(~safe_mask, float("inf"))
            best_acts[b] = ab[dist.argmin()]
        return best_acts, rejected

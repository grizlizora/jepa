"""Real Toy-World evaluation helpers for Baseline vs Hybrid ablation (no hardcoded metrics)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor
from jepa_core.eval import obstacle_violation_rate
from jepa_core.objectives import ConditionalFlowField
from jepa_core.planners import ShieldedPlanner
from jepa_core.worlds import StochasticToyWorld


class Encoder(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return h, self.proj(h)


@torch.no_grad()
def eval_planning_violation(
    world: StochasticToyWorld,
    enc: nn.Module,
    dev: torch.device,
    planner: ShieldedPlanner | None = None,
    step_fn: SymplecticPredictor | None = None,
    horizon: int = 10,
) -> float:
    """Step real physics toward goal (1.0, 0.0) past obstacle (0.5, 0.0) and count hits."""
    s = torch.zeros(16, 4, device=dev)
    s[:, 0] = 0.05
    s[:, 1] = torch.linspace(-0.08, 0.08, 16, device=dev)
    goal_s = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(16, -1)
    _, z_goal = enc(goal_s)
    prev_a = torch.zeros(16, 2, device=dev)
    states = [s]
    for _ in range(horizon):
        if planner is not None and step_fn is not None:
            _, z_t = enc(s)
            act, _ = planner.plan(z_t, z_goal, prev_a, step_fn.step, num_samples=32)
        else:
            # Unshielded greedy PD baseline: steers straight toward (1.0, 0.0)
            act = ((goal_s[:, :2] - s[:, :2]) * 2.0 - s[:, 2:4] * 0.5).clamp(-1.0, 1.0)
        s = world.step(s, act, friction=0.8)
        prev_a = act
        states.append(s)
    traj = torch.stack(states, dim=1)
    return obstacle_violation_rate(world.signed_distance(traj) > 0.0)


@torch.no_grad()
def eval_ice_adaptation(
    world: StochasticToyWorld,
    enc: nn.Module,
    base_pred: nn.Module,
    dev: torch.device,
    cow: CoWFastLinear | None = None,
    is_symp: bool = False,
) -> float:
    """Evaluate 1-step prediction error under floor->ice friction shift (0.8 -> 0.05)."""
    gen = torch.Generator(device="cpu").manual_seed(9001)
    ice_t, ice_a, _ = world.rollout(32, horizon=5, friction=0.05, gen=gen, device=dev)
    _, z_ice = enc(ice_t)
    z0, a0, z1 = z_ice[:, 0], ice_a[:, 0], z_ice[:, 1]
    if cow is None:
        pred = base_pred(torch.cat([z0, a0], dim=-1))
        return float(F.mse_loss(pred, z1).item())
    assert is_symp and isinstance(base_pred, SymplecticPredictor)
    base_next = base_pred.step(z0, a0)
    res_target = z1 - base_next
    x_ice = torch.cat([z0, a0], dim=-1)
    for _ in range(25):
        cow.guarded_adapt_step(x_ice, res_target, surprise=0.5, lr=0.2)
    pred = base_next + cow(x_ice, surprise=0.5)
    return float(F.mse_loss(pred, z1).item())


@torch.no_grad()
def eval_bimodal_branching(
    world: StochasticToyWorld,
    enc: nn.Module,
    predictor: nn.Module,
    dev: torch.device,
    num_samples: int = 8,
) -> float:
    """Evaluate stochastic_branch=True futures: min-of-K Flow-JEPA vs single-point MLP."""
    gen = torch.Generator(device="cpu").manual_seed(7777)
    traj, acts, _ = world.rollout(
        32, horizon=4, friction=0.8, gen=gen, device=dev, stochastic_branch=True
    )
    _, z = enc(traj)
    z0, a0, z1 = z[:, 0], acts[:, 0], z[:, 1]
    if isinstance(predictor, ConditionalFlowField):
        errs = []
        for _ in range(num_samples):
            sample = predictor.sample(z0, a0, steps=8)
            errs.append((sample - z1).square().mean(dim=-1))
        return float(torch.stack(errs, dim=0).min(dim=0).values.mean().item())
    pred = predictor(torch.cat([z0, a0], dim=-1))
    return float(F.mse_loss(pred, z1).item())

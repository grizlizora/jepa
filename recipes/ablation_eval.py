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


def bimodal_batch(
    world: StochasticToyWorld, bs: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic bimodal transition batch for fair 1:1 MLP vs Flow training."""
    gen = torch.Generator("cpu").manual_seed(5555)
    bt, ba, _ = world.rollout(bs, 2, gen=gen, device=dev, stochastic_branch=True)
    return bt[:, :2], ba[:, :1]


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

class ResStep(nn.Module):
    def __init__(self, lat: int, act: int) -> None:
        super().__init__()
        self.lat = lat
        self.net = nn.Sequential(nn.Linear(lat + act, 64), nn.SiLU(), nn.Linear(64, lat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : self.lat] + self.net(x)

    def rollout(self, z0: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        zc, preds = z0, []
        for t in range(acts.size(1)):
            zc = self.forward(torch.cat([zc, acts[:, t]], dim=-1))
            preds.append(zc)
        return torch.stack(preds, dim=1)


@torch.no_grad()
def eval_planning_violation(
    world: StochasticToyWorld, enc: nn.Module, dev: torch.device,
    planner: ShieldedPlanner | None = None, step_fn: SymplecticPredictor | None = None,
    base_pred: nn.Module | None = None, flow_field: ConditionalFlowField | None = None,
    horizon: int = 10,
) -> float:
    """Step real physics toward goal (0.85, 0.0) via ShieldedPlanner or unshielded MPC baseline."""
    s = torch.zeros(16, 4, device=dev)
    s[:, 0], s[:, 1] = 0.10, torch.linspace(-0.08, 0.08, 16, device=dev)
    _, z_goal = enc(torch.tensor([[0.85, 0.0, 0.0, 0.0]], device=dev).expand(16, -1))
    prev_a, states = torch.zeros(16, 2, device=dev), [s]
    for _ in range(horizon):
        _, z_t = enc(s)
        if planner is not None and step_fn is not None:
            act, _ = planner.plan(z_t, z_goal, prev_a, step_fn.step, 32, flow_field=flow_field)
        elif base_pred is not None:
            cands = torch.rand(16, 32, 2, device=dev) * 2.0 - 1.0
            zc = z_t.unsqueeze(1).expand(-1, 32, -1)
            for _ in range(3):
                zc = base_pred(torch.cat([zc, cands], dim=-1))
            idx = (zc - z_goal.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
            act = cands[torch.arange(16, device=dev), idx]
        else:
            act = ((torch.tensor([[1.0, 0.0]], device=dev) - s[:, :2]) * 2.0).clamp(-1.0, 1.0)
        s, prev_a = world.step(s, act, friction=0.8), act
        states.append(s)
    return obstacle_violation_rate(world.signed_distance(torch.stack(states, dim=1)) > 0.0)


@torch.no_grad()
def adapt_and_predict_ice(
    enc: nn.Module, symp: SymplecticPredictor, cow: CoWFastLinear,
    ad_t: torch.Tensor, ad_a: torch.Tensor, va_t: torch.Tensor, va_a: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapt CoW strictly on ad_t and predict held-out va_t with causal surprise (zero leak)."""
    z0_a, a0_a, z1_a = enc(ad_t)[1][:, 0], ad_a[:, 0], enc(ad_t)[1][:, 1]
    base_a, x_ad = symp.step(z0_a, a0_a), torch.cat([z0_a, a0_a], dim=-1)
    surp_a = float((z1_a - base_a).norm(dim=-1).mean().item())
    for _ in range(25):
        cow.guarded_adapt_step(x_ad, z1_a - base_a, surprise=surp_a, lr=0.2)
    z0_v, a0_v, z1_v = enc(va_t)[1][:, 0], va_a[:, 0], enc(va_t)[1][:, 1]
    return symp.step(z0_v, a0_v) + cow(torch.cat([z0_v, a0_v], dim=-1), surprise=surp_a), z1_v


@torch.no_grad()
def eval_ice_adaptation(
    world: StochasticToyWorld, enc: nn.Module, base_pred: nn.Module, dev: torch.device,
    cow: CoWFastLinear | None = None, is_symp: bool = False,
) -> float:
    """Adapt on ice split (seed=9001) and evaluate on held-out split (seed=9002)."""
    g1, g2 = torch.Generator("cpu").manual_seed(9001), torch.Generator("cpu").manual_seed(9002)
    ad_t, ad_a, _ = world.rollout(16, 5, friction=0.05, gen=g1, device=dev)
    va_t, va_a, _ = world.rollout(32, 5, friction=0.05, gen=g2, device=dev)
    if cow is None:
        z0_v, a0_v, z1_v = enc(va_t)[1][:, 0], va_a[:, 0], enc(va_t)[1][:, 1]
        return float(F.mse_loss(base_pred(torch.cat([z0_v, a0_v], dim=-1)), z1_v).item())
    assert is_symp and isinstance(base_pred, SymplecticPredictor)
    pred, z1_v = adapt_and_predict_ice(enc, base_pred, cow, ad_t, ad_a, va_t, va_a)
    return float(F.mse_loss(pred, z1_v).item())


@torch.no_grad()
def eval_bimodal_branching(
    world: StochasticToyWorld, enc: nn.Module, predictor: nn.Module,
    dev: torch.device, num_samples: int = 8, drift_pred: SymplecticPredictor | None = None,
) -> float:
    """Symmetric 2-sample Energy Distance between K predicted and K true stochastic draws."""
    gen = torch.Generator(device="cpu").manual_seed(7777)
    traj, acts, _ = world.rollout(32, 4, friction=0.8, gen=gen, device=dev, stochastic_branch=True)
    s0, a0, z0 = traj[:, 0], acts[:, 0], enc(traj[:, 0])[1]
    draws = []
    for _ in range(num_samples):
        sign = torch.randint(0, 2, (32, 1), generator=gen, device="cpu").to(dev).float() * 2.0 - 1.0
        noise = torch.cat([torch.zeros_like(sign), sign * 0.8], dim=-1)
        draws.append(enc(world.step(s0, a0, friction=0.8, branch_noise=noise))[1])
    y_mat = torch.stack(draws, dim=1)
    if isinstance(predictor, ConditionalFlowField):
        if drift_pred is not None:
            zd = drift_pred.step(z0, a0)
            x_mat = torch.stack([predictor.sample_composite(z0, a0, zd, steps=8) for _ in range(num_samples)], 1)  # noqa: E501
        else:
            x_mat = torch.stack([predictor.sample(z0, a0, steps=8) for _ in range(num_samples)], 1)
    else:
        x_mat = predictor(torch.cat([z0, a0], dim=-1)).unsqueeze(1).expand(-1, num_samples, -1)
    d_xy = torch.cdist(x_mat, y_mat).mean(dim=(-2, -1))
    den = max(1, num_samples * (num_samples - 1))
    d_xx = torch.cdist(x_mat, x_mat).sum((-2, -1)) / den
    d_yy = torch.cdist(y_mat, y_mat).sum((-2, -1)) / den
    ed = (2.0 * d_xy - d_xx - d_yy).clamp_min(0.0) / d_yy.clamp_min(1e-4)
    return float(ed.mean().item())

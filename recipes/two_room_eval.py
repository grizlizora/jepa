"""Residual encoder and closed-loop evaluation helper for TwoRoom ablation."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_core.dynamics import SymplecticPredictor
from jepa_core.eval import obstacle_violation_rate, rollout_drift
from jepa_core.planners import ExAbsHierarchicalPlanner
from jepa_core.worlds import TwoRoomMaze


class ResidualEncoder(nn.Module):
    """Residual encoder preserving latent topology for ExAbs graph planning."""

    def __init__(self, obs_dim: int = 4, hidden_dim: int = 32, latent_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.proj = nn.Linear(hidden_dim, latent_dim)
        self.skip = nn.Linear(obs_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return h, 0.35 * self.proj(h) + self.skip(x)


@torch.no_grad()
def eval_two_room(
    maze: TwoRoomMaze,
    enc: ResidualEncoder,
    symp: SymplecticPredictor,
    exabs: ExAbsHierarchicalPlanner | None,
    bank: torch.Tensor | None,
    dev: torch.device,
    horizon: int = 75,
) -> dict[str, float]:
    """Run closed-loop baseline or ExAbs + Hybrid rollout and compute metrics."""
    n_eval, q_dim = 8, enc.proj.out_features // 2
    s = torch.zeros(n_eval, 4, device=dev)
    s[:, 0] = 0.15 + torch.linspace(-0.04, 0.04, n_eval, device=dev)
    s[:, 1] = -0.35 + torch.linspace(-0.04, 0.04, n_eval, device=dev)
    goal_xy = torch.tensor([[0.85, -0.35]], device=dev).expand(n_eval, -1)
    _, z_goal = enc(torch.cat([goal_xy, torch.zeros_like(goal_xy)], dim=-1))
    prev_a, traj = torch.zeros(n_eval, 2, device=dev), [s]
    if exabs is not None and bank is not None:
        wp_idx = torch.zeros(n_eval, dtype=torch.long, device=dev)
        wps = exabs.plan_subgoals(enc(s)[1], z_goal, num_waypoints=7, traj_bank=bank)
        tol = 1.15 * float((bank[:, 1:, :q_dim] - bank[:, :-1, :q_dim]).norm(dim=-1).median())
        for _ in range(horizon):
            act, wp_idx, _ = exabs.step_action(enc(s)[1], wps, prev_a, wp_idx, advance_tol=tol)
            s = maze.step(s, act)
            prev_a = act
            traj.append(s)
    else:
        for _ in range(horizon):
            act = ((goal_xy - s[:, :2]) * 2.0 - s[:, 2:4] * 0.4).clamp(-1.0, 1.0)
            s = maze.step(s, act)
            traj.append(s)
    traj_t = torch.stack(traj, dim=1)
    wall_band = (traj_t[..., 0] - maze.wall_x).abs() <= (maze.wall_half + 0.025)
    not_door = (traj_t[..., 1] < maze.door_y[0]) | (traj_t[..., 1] > maze.door_y[1])
    viol = obstacle_violation_rate(wall_band & not_door)
    reached = (traj_t[:, -1, 0] > 0.60) & ((traj_t[:, -1, :2] - goal_xy).norm(dim=-1) < 0.35)
    v_traj, v_acts, _ = maze.rollout(24, horizon=60, seed=2025, device=dev)
    drift_60 = rollout_drift(symp.rollout(enc(v_traj)[1][:, 0], v_acts), enc(v_traj)[1][:, 1:])
    return {"success_rate": float(reached.float().mean()), "violation": viol, "drift_60": drift_60}

"""ExAbs Hierarchical Subgoal Planner (macro waypoints + multi-step CEM Shield)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from jepa_core.dynamics.viability_sdf import ViabilitySDF
from jepa_core.planners.exabs_graph import graph_subgoals, mask_momentum
from jepa_core.planners.intact_shielded import IntentActionActor, ShieldedPlanner
from jepa_core.registry import PLANNERS


@PLANNERS.register("exabs_hierarchical")
class ExAbsHierarchicalPlanner:
    """Two-level ExAbs planner: safe q-graph waypoints + 2-chunk safe CEM executor."""

    def __init__(
        self,
        actor: IntentActionActor,
        sdf: ViabilitySDF,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        tau_max: float = 0.0,
        macro_steps: int = 12,
        lookahead: int = 4,
    ) -> None:
        self.executor = ShieldedPlanner(actor, sdf, tau_max=tau_max)
        self.sdf, self.step_fn = sdf, step_fn
        self.tau_max, self.macro_steps, self.lookahead = tau_max, macro_steps, lookahead

    @torch.no_grad()
    def plan_subgoals(
        self,
        z_0: torch.Tensor,
        z_goal: torch.Tensor,
        num_waypoints: int = 7,
        num_cands: int = 64,
        traj_bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Plan [B, M+1, D] safe latent waypoints toward z_goal avoiding high-w walls."""
        if traj_bank is not None:
            g_wps = graph_subgoals(self.sdf, self.tau_max, z_0, z_goal, traj_bank, num_waypoints)
            if g_wps is not None:
                return g_wps
        b, d = z_0.shape
        dev, q_dim = z_0.device, d // 2
        waypoints = torch.empty(b, num_waypoints + 1, d, device=dev, dtype=z_0.dtype)
        waypoints[:, -1] = z_goal
        for i in range(b):
            cur_z = z_0[i : i + 1].expand(num_cands, -1)
            acts_seq = torch.rand(num_cands, num_waypoints, 2, device=dev) * 2.0 - 1.0
            z, pen = cur_z, torch.zeros(num_cands, device=dev)
            traj_wps = [cur_z for _ in range(num_waypoints)]
            for m in range(num_waypoints):
                for _ in range(self.macro_steps):
                    z = self.step_fn(z, acts_seq[:, m])
                    w = self.sdf(mask_momentum(z, q_dim))
                    pen = pen + 100.0 * torch.relu(w - self.tau_max)
                traj_wps[m] = z
            idx = int((pen + (z[:, :q_dim] - z_goal[i : i + 1, :q_dim]).norm(dim=-1)).argmin())
            for m in range(num_waypoints):
                waypoints[i, m] = traj_wps[m][idx]
        return waypoints

    @torch.no_grad()
    def step_action(
        self,
        z_t: torch.Tensor,
        waypoints: torch.Tensor,
        prev_act: torch.Tensor,
        wp_idx: torch.Tensor,
        advance_tol: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Track active q-subgoal with vectorized 2-chunk 81-pair safe CEM rollout."""
        b, d = z_t.shape
        dev, q_dim = z_t.device, d // 2
        max_idx = waypoints.size(1) - 1
        targets = waypoints[torch.arange(b, device=dev), wp_idx.clamp(max=max_idx)]
        dq_cur = (z_t[:, :q_dim] - targets[:, :q_dim]).norm(dim=-1)
        next_idx = torch.where((dq_cur < advance_tol) & (wp_idx < max_idx), wp_idx + 1, wp_idx)
        targets = waypoints[torch.arange(b, device=dev), next_idx.clamp(max=max_idx)]
        grid = torch.tensor(
            [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]],
            device=dev,
            dtype=z_t.dtype,
        )
        pair = torch.stack(
            torch.meshgrid(torch.arange(9, device=dev), torch.arange(9, device=dev), indexing="ij"),
            dim=-1,
        ).reshape(-1, 2)
        cands = torch.stack([grid[pair[:, 0]], grid[pair[:, 1]]], dim=1)
        cur = z_t.unsqueeze(1).expand(b, 81, d).reshape(-1, d)
        safe = torch.ones(b * 81, dtype=torch.bool, device=dev)
        for ch in range(2):
            a_ch = cands[:, ch].unsqueeze(0).expand(b, 81, 2).reshape(-1, 2)
            for _ in range(self.lookahead):
                cur = self.step_fn(cur, a_ch)
                safe &= ViabilitySDF.is_safe(self.sdf(mask_momentum(cur, q_dim)), self.tau_max)
        tgt_q = targets[:, :q_dim].unsqueeze(1).expand(b, 81, q_dim).reshape(-1, q_dim)
        dist = (cur[:, :q_dim] - tgt_q).norm(dim=-1).view(b, 81)
        dist = dist.masked_fill(~safe.view(b, 81), float("inf"))
        best_a = cands[dist.argmin(dim=-1), 0]
        no_safe = ~safe.view(b, 81).any(dim=-1)
        if no_safe.any():
            best_a[no_safe] = (-0.5 * prev_act[no_safe].clamp(-1.0, 1.0))
        return best_a, next_idx, bool(no_safe.any().item())

"""ExAbs Hierarchical Subgoal Planner (act_dim-agnostic waypoints + continuous CEM Shield)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from jepa_core.dynamics.viability_sdf import ViabilitySDF
from jepa_core.planners.exabs_graph import graph_subgoals, mask_momentum
from jepa_core.planners.intact_shielded import IntentActionActor, ShieldedPlanner
from jepa_core.registry import PLANNERS


@PLANNERS.register("exabs_hierarchical")
class ExAbsHierarchicalPlanner:
    """Two-level ExAbs planner: safe q-graph waypoints + act_dim-agnostic 2-chunk CEM executor."""

    def __init__(
        self,
        actor: IntentActionActor,
        sdf: ViabilitySDF,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        tau_max: float = 0.0,
        macro_steps: int = 12,
        lookahead: int = 4,
        action_bound: float = 1.0,
    ) -> None:
        self.executor = ShieldedPlanner(actor, sdf, tau_max=tau_max, action_bound=action_bound)
        self.act_dim = actor.mean_head.out_features
        self.sdf, self.step_fn, self.action_bound = sdf, step_fn, action_bound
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
            acts_seq = (torch.rand(num_cands, num_waypoints, self.act_dim, device=dev) * 2.0 - 1.0) * self.action_bound  # noqa: E501
            z, pen = cur_z, torch.zeros(num_cands, device=dev)
            traj_wps = [cur_z for _ in range(num_waypoints)]
            for m in range(num_waypoints):
                for _ in range(self.macro_steps):
                    z = self.step_fn(z, acts_seq[:, m])
                    w = self.sdf(mask_momentum(z, q_dim))
                    pen = pen + torch.relu(w - self.tau_max)
                traj_wps[m] = z
            dist_g = (z[:, :q_dim] - z_goal[i : i + 1, :q_dim]).norm(dim=-1)
            safe_p = pen <= 0.0
            idx = int((dist_g.masked_fill(~safe_p, float("inf")) if safe_p.any() else pen).argmin())
            for m in range(num_waypoints):
                waypoints[i, m] = traj_wps[m][idx]
        return waypoints

    @torch.no_grad()
    def step_action(
        self, z_t: torch.Tensor, waypoints: torch.Tensor, prev_act: torch.Tensor,
        wp_idx: torch.Tensor, advance_tol: float | None = None, num_cands: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Track active q-subgoal with act_dim-agnostic 2-chunk safe CEM rollout."""
        b, d = z_t.shape
        dev, q_dim, act_dim, ab = z_t.device, d // 2, prev_act.size(-1), self.action_bound
        max_idx = waypoints.size(1) - 1
        if advance_tol is None and waypoints.size(1) >= 2:
            sp = (waypoints[:, 1:, :q_dim] - waypoints[:, :-1, :q_dim]).norm(dim=-1)
            tol = float((0.5 * sp.median()).clamp_min(1e-2).item())
        else:
            tol = 0.25 if advance_tol is None else advance_tol
        targets = waypoints[torch.arange(b, device=dev), wp_idx.clamp(max=max_idx)]
        dq_cur = (z_t[:, :q_dim] - targets[:, :q_dim]).norm(dim=-1)
        next_idx = torch.where((dq_cur < tol) & (wp_idx < max_idx), wp_idx + 1, wp_idx)
        targets = waypoints[torch.arange(b, device=dev), next_idx.clamp(max=max_idx)]
        a_mu, a_lstd = self.executor.actor(z_t, targets - z_t, prev_act)
        mean = (a_mu * ab).unsqueeze(1).expand(b, 2, act_dim).clone()
        std = (a_lstd.exp().clamp(min=0.35) * ab).unsqueeze(1).expand(b, 2, act_dim).clone()
        best_a = (-0.5 * prev_act).clamp(-ab, ab)
        no_safe_any = False
        half_c, elite_best, ok0 = num_cands // 2, mean.clone(), torch.zeros(b, dtype=torch.bool, device=dev)  # noqa: E501
        for it in range(2):
            eps_n = torch.randn(b, half_c, 2, act_dim, device=dev)
            loc = mean.unsqueeze(1) + std.unsqueeze(1) * eps_n
            unif = (torch.rand(b, num_cands - half_c, 2, act_dim, device=dev) * 2.0 - 1.0) * ab
            cands = torch.cat([loc, unif], dim=1).clamp(-ab, ab)
            cands[:, 0] = mean if it == 0 else torch.where(ok0.view(b, 1, 1), elite_best, mean)
            cur = z_t.unsqueeze(1).expand(b, num_cands, d).reshape(-1, d)
            safe = torch.ones(b * num_cands, dtype=torch.bool, device=dev)
            for ch in range(2):
                a_ch = cands[:, :, ch].reshape(-1, act_dim)
                for _ in range(self.lookahead):
                    cur = self.step_fn(cur, a_ch)
                    safe &= ViabilitySDF.is_safe(self.sdf(mask_momentum(cur, q_dim)), self.tau_max)
            tgt_q = targets[:, :q_dim].unsqueeze(1).expand(b, num_cands, q_dim).reshape(-1, q_dim)
            dist = (cur[:, :q_dim] - tgt_q).norm(dim=-1).view(b, num_cands)
            sf_b = safe.view(b, num_cands)
            cost = dist.masked_fill(~sf_b, float("inf"))
            if it == 0:
                ok0 = sf_b.any(dim=-1)
                idx0 = cost.masked_fill(~ok0.unsqueeze(-1), 0.0).topk(min(8, num_cands), dim=-1, largest=False).indices  # noqa: E501
                e_idx = idx0[..., None, None].expand(-1, -1, 2, act_dim)
                elite, e_sf = cands.gather(1, e_idx), sf_b.gather(1, idx0).float()[..., None, None]
                w_sum = e_sf.sum(dim=1).clamp_min(1.0)
                e_mean = (elite * e_sf).sum(dim=1) / w_sum
                e_var = ((elite - e_mean.unsqueeze(1)).square() * e_sf).sum(dim=1) / w_sum
                elite_best = elite[:, 0].clone()
                m0 = ok0.view(b, 1, 1)
                mean = torch.where(m0, e_mean, mean)
                std = torch.where(m0, e_var.clamp_min(0.0).sqrt().clamp_min(0.1 * ab), std)
            elif it == 1:
                ok = sf_b.any(dim=-1)
                picked = cands[torch.arange(b, device=dev), cost.argmin(dim=-1), 0]
                best_a = torch.where(ok.unsqueeze(-1), picked, best_a)
                no_safe_any = bool((~ok).any().item())
        return best_a, next_idx, no_safe_any

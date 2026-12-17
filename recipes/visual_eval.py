"""Visual X-Ray evaluation helpers with honest Ridge probe (L4/L6, no scale-cheating)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import SymplecticPredictor
from jepa_core.eval import obstacle_violation_rate, rankme, rollout_drift
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import ConditionalFlowField
from jepa_core.planners import ShieldedPlanner
from jepa_core.worlds import VisualToyWorld, stack_frames


def _fit_probe(z: torch.Tensor, target: torch.Tensor, ridge: float = 1e-1) -> torch.Tensor:
    zf = z.detach().reshape(-1, z.size(-1)).float().cpu()
    tf = target.detach().reshape(-1, target.size(-1)).float().cpu()
    zf1 = torch.cat([zf, torch.ones(zf.size(0), 1)], dim=-1)
    gram = zf1.T @ zf1 + ridge * torch.eye(zf1.size(1))
    return torch.linalg.solve(gram, zf1.T @ tf).to(z.device)


def _apply_probe(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    zf = z.float()
    ones = torch.ones(*zf.shape[:-1], 1, device=zf.device)
    return torch.cat([zf, ones], dim=-1) @ w


@torch.no_grad()
def eval_visual_xray(
    world: VisualToyWorld,
    enc: VisualConvEncoder,
    dev: torch.device,
    pred_step: nn.Module | SymplecticPredictor,
    z_train: torch.Tensor,
    traj_train: torch.Tensor,
    planner: ShieldedPlanner | None = None,
    symp: SymplecticPredictor | None = None,
    flow: ConditionalFlowField | None = None,
) -> dict[str, float]:
    """Evaluate RGB obstacle violation, distractor MSE/RankMe, and 3-frame occlusion MSE."""
    probe = _fit_probe(z_train, traj_train[..., :2])
    s = torch.zeros(12, 4, device=dev)
    s[:, 0], s[:, 1] = 0.05, torch.linspace(-0.08, 0.08, 12, device=dev)
    goal_s = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(12, -1)
    _, z_goal = enc(stack_frames(world.render(goal_s.unsqueeze(1)), k=2)[:, 0])
    hist, traj, prev_a = [s], [s], torch.zeros(12, 2, device=dev)
    for _ in range(8):
        imgs = stack_frames(world.render(torch.stack(hist[-2:], dim=1)), k=2)[:, -1]
        _, z_t = enc(imgs)
        if planner is not None and symp is not None:
            act, _ = planner.plan(z_t, z_goal, prev_a, symp.step, num_samples=24, flow_field=flow)
        else:
            cands = torch.rand(12, 24, 2, device=dev) * 2.0 - 1.0
            zc = z_t.unsqueeze(1).expand(-1, 24, -1)
            for _ in range(3):
                zc = pred_step(torch.cat([zc, cands], dim=-1))
            idx = (zc - z_goal.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
            act = cands[torch.arange(12, device=dev), idx]
        s = world.phys.step(s, act, friction=0.8)
        prev_a = act
        hist.append(s)
        traj.append(s)
    viol = obstacle_violation_rate(world.phys.signed_distance(torch.stack(traj, dim=1)) > 0.0)
    d_imgs, d_acts, d_traj, _ = world.rollout_visual(
        24, horizon=8, distractors=True, seed=7101, device=dev
    )
    c_imgs, o_acts, c_traj, _ = world.rollout_visual(24, horizon=8, seed=7202, device=dev)
    o_imgs = stack_frames(world.render(c_traj, occlusion_frames=(3, 6)), k=2)
    hd, zd = enc(d_imgs)
    _, zo = enc(o_imgs)
    if symp is not None:
        d_pred = symp.rollout(zd[:, 0], d_acts)
        o_pred = symp.rollout(zo[:, 2], o_acts[:, 2:6])
    else:
        assert not isinstance(pred_step, SymplecticPredictor)
        zc_d, preds_d = zd[:, 0], []
        for t in range(d_acts.size(1)):
            zc_d = pred_step(torch.cat([zc_d, d_acts[:, t]], dim=-1))
            preds_d.append(zc_d)
        d_pred = torch.stack(preds_d, dim=1)
        zc_o, preds_o = zo[:, 2], []
        for t in range(2, 6):
            zc_o = pred_step(torch.cat([zc_o, o_acts[:, t]], dim=-1))
            preds_o.append(zc_o)
        o_pred = torch.stack(preds_o, dim=1)
    d_pos, o_pos = _apply_probe(d_pred, probe), _apply_probe(o_pred, probe)
    return {
        "violation": viol,
        "drift": rollout_drift(d_pos, d_traj[:, 1:, :2]),
        "distractor_mse": float(F.mse_loss(d_pos, d_traj[:, 1:, :2]).item()),
        "occlusion_mse": float(F.mse_loss(o_pos, c_traj[:, 3:7, :2]).item()),
        "rankme_h": rankme(hd),
    }

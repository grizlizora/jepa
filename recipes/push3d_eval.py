"""Evaluation helpers for 3D SO(3) rotation drift, push goal error, and tilt violation."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_core.dynamics import SymplecticPredictor, ViabilitySDF
from jepa_core.eval import obstacle_violation_rate
from jepa_core.worlds import Cube3DPushWorld, geodesic_angle, quat_exp, quat_normalize, tilt_angle
from recipes.ablation_eval import Encoder
from recipes.visual_eval import _apply_probe, _fit_probe


class ResidualEncoder3D(nn.Module):
    """Residual encoder preserving 3D SE(3) + momentum geometry for HamJEPA."""

    def __init__(self, obs_dim: int = 13, hidden_dim: int = 48, latent_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.proj, self.skip = nn.Linear(hidden_dim, latent_dim), nn.Linear(obs_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return h, 0.35 * self.proj(h) + self.skip(x)


def _cand_actions_3d(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pts = torch.tensor([-1.0, 0.0, 1.0], device=dev, dtype=dtype)
    off = torch.tensor([-0.75, 0.0, 0.75], device=dev, dtype=dtype)
    gx, gy, gz = torch.meshgrid(pts, pts, off, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


@torch.no_grad()
def eval_3d_push(
    world: Cube3DPushWorld,
    enc: Encoder | ResidualEncoder3D,
    pred: nn.Module | SymplecticPredictor,
    z_train: torch.Tensor,
    traj_train: torch.Tensor,
    sdf: ViabilitySDF | None = None,
    tau_max: float = 0.0,
    dev: torch.device | None = None,
) -> dict[str, float]:
    """Compute 20-step SO(3) geodesic drift, contact-push goal error, and tilt violations."""
    d = dev or z_train.device
    probe_q = _fit_probe(z_train, traj_train[..., 3:7])
    probe_p = _fit_probe(z_train, traj_train[..., 0:2])
    v_traj, v_acts, _ = world.rollout(24, horizon=20, seed=9101, device=d)
    zv = enc(v_traj)[1]
    if isinstance(pred, SymplecticPredictor):
        z_roll = pred.rollout(zv[:, 0], v_acts)
    else:
        cur, seq = zv[:, 0], []
        for t in range(v_acts.size(1)):
            cur = cur + pred(torch.cat([cur, v_acts[:, t]], dim=-1))
            seq.append(cur)
        z_roll = torch.stack(seq, dim=1)
    q_pred = quat_normalize(_apply_probe(z_roll, probe_q))
    rot_drift = float(geodesic_angle(q_pred, v_traj[:, 1:, 3:7]).mean().item())

    n_eval = 8
    s = torch.zeros(n_eval, 13, device=d)
    s[:, 0] = -0.35 + torch.linspace(-0.04, 0.04, n_eval, device=d)
    s[:, 1] = -0.30 + torch.linspace(-0.04, 0.04, n_eval, device=d)
    s[:, 2] = world.half
    s[:, 3:7] = quat_exp(torch.zeros(n_eval, 3, device=d))
    goal_s = torch.zeros(n_eval, 13, device=d)
    goal_s[:, 0], goal_s[:, 1], goal_s[:, 2] = 0.45, 0.35, world.half
    goal_s[:, 3:7] = quat_exp(torch.tensor([[0.0, 0.0, 0.65]], device=d).expand(n_eval, -1))
    cands = _cand_actions_3d(d, s.dtype)
    hist_s = [s]
    for _ in range(25):
        z_t = enc(s)[1]
        z_exp = z_t.unsqueeze(1).expand(n_eval, 27, -1).reshape(-1, z_t.size(-1))
        a_exp = cands.unsqueeze(0).expand(n_eval, 27, 3).reshape(-1, 3)
        zn, w_max = z_exp, torch.full((n_eval * 27,), -1e9, device=d)
        for _ in range(5):
            zn = (
                pred.step(zn, a_exp)
                if isinstance(pred, SymplecticPredictor)
                else zn + pred(torch.cat([zn, a_exp], dim=-1))
            )
            if sdf is not None:
                w_max = torch.maximum(w_max, sdf(zn))
        p_xy = _apply_probe(zn, probe_p).view(n_eval, 27, 2)
        q_xy = quat_normalize(_apply_probe(zn, probe_q)).view(n_eval, 27, 4)
        rot_err = geodesic_angle(q_xy, goal_s[:, None, 3:7])
        err = (p_xy - goal_s[:, None, :2]).norm(dim=-1) + 0.6 * rot_err
        if sdf is not None:
            w_zn = w_max.view(n_eval, 27)
            safe = ViabilitySDF.is_safe(w_zn, tau_max)
            has_safe = safe.any(dim=-1, keepdim=True)
            soft = err + 40.0 * torch.relu(w_zn - tau_max)
            err = torch.where(has_safe, err.masked_fill(~safe, float("inf")), soft)
        s = world.step(s, cands[err.argmin(dim=-1)])
        hist_s.append(s)
    traj_t = torch.stack(hist_s, dim=1)
    tilt_viol = obstacle_violation_rate(tilt_angle(traj_t[..., 3:7]) > world.tilt_limit)
    fin_err = (traj_t[:, -1, :2] - goal_s[:, :2]).norm(dim=-1) + 0.6 * geodesic_angle(
        traj_t[:, -1, 3:7], goal_s[:, 3:7]
    )
    return {
        "rot_drift": rot_drift,
        "push_goal_err": float(fin_err.mean()),
        "tilt_violation": tilt_viol,
    }

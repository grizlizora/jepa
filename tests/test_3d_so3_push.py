"""FIX #7: 3D SO(3) non-commutativity, unit quaternion, and contact-push ablation tests."""

from __future__ import annotations

import math

import torch

from jepa_core.worlds import Cube3DPushWorld, quat_exp, quat_to_rot
from recipes.ablation_3d_push import run_3d_push_ablation


def test_so3_non_commutativity_unit_quat_and_render() -> None:
    rx = quat_to_rot(quat_exp(torch.tensor([math.pi / 2.0, 0.0, 0.0])))
    ry = quat_to_rot(quat_exp(torch.tensor([0.0, math.pi / 2.0, 0.0])))
    assert not torch.allclose(rx @ ry, ry @ rx, atol=1e-4)
    world = Cube3DPushWorld()
    traj, acts, _ = world.rollout(4, horizon=20, seed=7)
    assert traj.shape == (4, 21, 13) and acts.shape == (4, 20, 3)
    assert torch.allclose(traj[..., 3:7].norm(dim=-1), torch.ones(4, 21), atol=1e-5)
    imgs = world.render(traj[:, :5])
    assert imgs.shape == (4, 5, 3, 64, 64)
    assert torch.isfinite(imgs).all() and imgs.min() >= 0.0 and imgs.max() <= 1.0


def test_3d_so3_push_hybrid_beats_baseline() -> None:
    res = run_3d_push_ablation(steps=110, batch_size=64, prefer_device="cpu")
    base, hyb = res["baseline"], res["hybrid"]
    assert hyb["elapsed_sec"] < 15.0
    assert hyb["rot_drift"] < base["rot_drift"]
    assert hyb["push_goal_err"] < base["push_goal_err"]
    assert hyb["tilt_violation"] <= base["tilt_violation"]
    assert hyb["tilt_violation"] <= 0.05

"""FIX #6: TwoRoom long-horizon (65-step) ExAbs hierarchical planning & SWM adapter tests."""

from __future__ import annotations

import torch

from jepa_core.worlds import StableWorldModelAdapter, TwoRoomMaze
from recipes.ablation_two_room import run_two_room_ablation


def test_two_room_maze_and_swm_offline_adapter() -> None:
    maze = TwoRoomMaze()
    traj, acts, _ = maze.rollout(4, horizon=10, seed=1)
    imgs = maze.render(traj)
    assert imgs.shape == (4, 11, 3, 64, 64)
    assert acts.shape == (4, 10, 2)
    assert bool(maze.in_wall(torch.tensor([[0.50, -0.35]])).item()) is True
    assert bool(maze.in_wall(torch.tensor([[0.50, 0.40]])).item()) is False
    adapter = StableWorldModelAdapter(offline=True)
    obs, img = adapter.reset()
    assert obs.shape == (1, 4) and img.shape == (1, 3, 64, 64)
    obs2, img2, done = adapter.step(torch.tensor([[0.0, 1.0]]))
    assert obs2.shape == (1, 4) and img2.shape == (1, 3, 64, 64) and not done


def test_exabs_hybrid_solves_two_room_65_steps() -> None:
    res = run_two_room_ablation(steps=100, batch_size=96, prefer_device="cpu")
    base, hyb = res["baseline"], res["hybrid"]
    assert hyb["elapsed_sec"] < 15.0
    assert hyb["success_rate"] > 0.7
    assert hyb["success_rate"] > base["success_rate"]
    assert hyb["violation"] <= 0.05
    assert torch.isfinite(torch.tensor(hyb["drift_60"]))

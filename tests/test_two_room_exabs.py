"""FIX #6: TwoRoom long-horizon (65-step) ExAbs hierarchical planning & SWM adapter tests."""

from __future__ import annotations

import torch

from jepa_core.dynamics import ViabilitySDF
from jepa_core.planners.exabs_graph import graph_subgoals, mask_momentum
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
    res = run_two_room_ablation(steps=120, batch_size=96, prefer_device="cpu")
    base, hyb = res["baseline"], res["hybrid"]
    assert hyb["elapsed_sec"] < 15.0
    assert hyb["success_rate"] > 0.7
    assert hyb["success_rate"] > base["success_rate"]
    assert hyb["violation"] <= 0.05
    assert torch.isfinite(torch.tensor(hyb["drift_60"]))


def test_exabs_landmark_compression_over_500_nodes() -> None:
    torch.manual_seed(55)
    sdf = ViabilitySDF(state_dim=8, alpha=4.0)
    with torch.no_grad():
        last = sdf.net[-1]
        assert isinstance(last, torch.nn.Linear) and last.bias is not None
        last.weight.zero_()
        last.bias.fill_(-1.0)
    bank = torch.randn(32, 20, 8)  # 640 nodes > 500
    wps = graph_subgoals(sdf, 0.0, torch.randn(2, 8), torch.randn(2, 8), bank, 4, max_landmarks=64)
    assert wps is not None and wps.shape == (2, 5, 8)
    assert bool(ViabilitySDF.is_safe(sdf(mask_momentum(wps, 4)), 0.0).all())

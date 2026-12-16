"""Optional stable-worldmodel (swm/TwoRoom, swm/PushT) adapter with offline fallback."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.worlds.two_room_maze import TwoRoomMaze


class StableWorldModelAdapter:
    """Wraps stable_worldmodel env when installed; falls back cleanly to TwoRoomMaze offline."""

    def __init__(self, env_id: str = "swm/TwoRoom-v0", offline: bool = True) -> None:
        self.env_id = env_id
        self.offline = offline
        self._swm_env: Any = None
        if not offline:
            try:
                import stable_worldmodel as swm  # type: ignore[import-not-found]

                self._swm_env = swm.make(env_id)
            except Exception:
                self._swm_env = None
        self._fallback = TwoRoomMaze()
        self._state = torch.tensor([[0.15, -0.35, 0.0, 0.0]])
        self._goal = (0.85, -0.35)

    @property
    def using_swm(self) -> bool:
        return self._swm_env is not None

    def reset(self, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        if self._swm_env is not None:
            obs, _ = self._swm_env.reset(seed=seed)
            img = torch.as_tensor(self._swm_env.render()).permute(2, 0, 1).float() / 255.0
            return torch.as_tensor(obs).float().unsqueeze(0), img.unsqueeze(0)
        self._state = torch.tensor([[0.15, -0.35, 0.0, 0.0]])
        img = self._fallback.render(self._state.unsqueeze(1), goal=self._goal)[:, 0]
        return self._state, img

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if self._swm_env is not None:
            obs, _, term, trunc, _ = self._swm_env.step(action.squeeze(0).cpu().tolist())
            img = torch.as_tensor(self._swm_env.render()).permute(2, 0, 1).float() / 255.0
            return torch.as_tensor(obs).float().unsqueeze(0), img.unsqueeze(0), bool(term or trunc)
        self._state = self._fallback.step(self._state, action)
        img = self._fallback.render(self._state.unsqueeze(1), goal=self._goal)[:, 0]
        done = bool((self._state[:, :2] - torch.tensor(self._goal)).norm().item() < 0.15)
        return self._state, img, done

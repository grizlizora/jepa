"""Live interactive JEPA WorldSession with pure neural Shield, fault injection, CoW & entropy."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.contracts import get_device, seed_everything
from jepa_core.live_qa.session_ops import is_state_unsafe, select_safe_action, step_world_phys
from jepa_core.live_qa.session_state import advance_entropy, compute_goal_err, initial_world_state
from jepa_core.live_qa.session_train import train_session_models
from jepa_core.worlds import StableWorldModelAdapter

WORLD_NAMES = ("two_room", "cube3d", "visual", "swm_two_room", "arm_7dof")
FAULT_IDS = ("FRICTION_SHIFT", "OCCLUSION", "IMPULSE_NOISE", "DOOR_SHIFT")


class WorldSession:
    """Interactive trained JEPA session supporting pure ViabilitySDF Shield, CoW & GENERIC s."""

    def __init__(
        self, world: str = "two_room", seed: int = 42, prefer_device: str | None = "cpu",
        offline: bool = True, integrator: str = "verlet", track_entropy: bool = False,
    ) -> None:
        if world not in WORLD_NAMES:
            raise ValueError(f"Unsupported world: {world}")
        self.world_name, self.seed, self.dev = world, seed, get_device(prefer_device)
        self.fault_id: str | None = None
        seed_everything(seed)
        self.step_idx, self.violations, self.blocked_count, self.last_cow_err = 0, 0, 0, 0.0
        self.entropy_s, self.last_ds, self.energy_drift = 0.0, 0.0, 0.0
        self._e0: float | None = None
        self._snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._swm = StableWorldModelAdapter("swm/TwoRoom-v0", offline=offline) if world == "swm_two_room" else None  # noqa: E501
        self.b = train_session_models(world, seed, self.dev, integrator=integrator, track_entropy=track_entropy)  # noqa: E501
        self._orig_door_y = self.b.maze.door_y if self.b.maze is not None else None
        self.reset_state()

    def _entropy_dict(self) -> dict[str, float]:
        return {} if self.b.entropy_step is None else {"entropy_s": self.entropy_s, "last_ds": self.last_ds, "energy_drift": self.energy_drift}  # noqa: E501

    def reset_state(self) -> None:
        self.step_idx, self.violations, self.blocked_count = 0, 0, 0
        self.entropy_s, self.last_ds, self.energy_drift, self._e0 = 0.0, 0.0, 0.0, None
        self.state = initial_world_state(self.world_name, self.b, self.dev)
        if self._swm is not None:
            self._swm.reset(seed=self.seed)
        self._hist = [self.state.clone()]

    def _encode_cur(self, st: torch.Tensor, prev_st: torch.Tensor | None = None) -> torch.Tensor:
        if self.b.vis is None:
            return self.b.enc(st.unsqueeze(1))[1][:, 0]
        occ = (0, 1) if self.fault_id == "OCCLUSION" else None
        use_p2 = prev_st is None and len(self._hist) >= 2 and torch.equal(st, self._hist[-1])
        prv = (self._hist[-2] if use_p2 else self._hist[-1]) if prev_st is None else prev_st
        imgs = self.b.vis.render(torch.cat([prv, st], 0).unsqueeze(0), occlusion_frames=occ)
        return self.b.enc(torch.cat([imgs[:, 0], imgs[:, 1]], 1).unsqueeze(1))[1][:, 0]

    @torch.no_grad()
    def raw_action(self, action: list[float]) -> dict[str, Any]:
        if len(action) != self.b.act_dim:
            raise ValueError(f"Expected action len {self.b.act_dim} for '{self.world_name}'")
        act = torch.tensor([action], device=self.dev, dtype=torch.float32)
        zn, wmax, sim_st, phys_bad = self._encode_cur(self.state), torch.tensor(-1e9, device=self.dev), self.state, False  # noqa: E501
        for _ in range(5):
            zn = self.b.symp.step(zn, act) + self.b.cow(torch.cat([zn, act], -1), self.last_cow_err)
            wmax = torch.maximum(wmax, self.b.sdf(zn).max())
            sim_st = step_world_phys(sim_st, act, self.fault_id, self.b)
            phys_bad = phys_bad or is_state_unsafe(sim_st, self.b)
        w_val, blocked = float(wmax.item()), float(wmax.item()) > self.b.tau_max
        if blocked:
            self.blocked_count += 1
        else:
            self.state = step_world_phys(self.state, act, self.fault_id, self.b)
            self._hist.append(self.state.clone())
            self.step_idx += 1
        return {"blocked": blocked, "phys_unsafe": phys_bad, "w_max": w_val,
                "tau_max": self.b.tau_max, "state": self.state[0].tolist()}

    @torch.no_grad()
    def plan_step(
        self, goal_xy: list[float] | None = None, goal_yaw: float = 0.65, steps: int = 5,
        goal_xyz: list[float] | None = None, goal_q: list[float] | None = None,
    ) -> dict[str, Any]:
        err_before = compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q)
        for _ in range(steps):
            zt = self._encode_cur(self.state)
            act = select_safe_action(zt, self.b, goal_xy, goal_yaw, self.last_cow_err, None, goal_xyz, goal_q)  # noqa: E501
            nxt = step_world_phys(self.state, act, self.fault_id, self.b)
            self.violations += int(is_state_unsafe(nxt, self.b))
            zp, zr = self.b.symp.step(zt, act), self._encode_cur(nxt, prev_st=self.state)
            self.entropy_s, self.last_ds, self.energy_drift, self._e0 = advance_entropy(self.b, zt, act, self.entropy_s, self._e0)  # noqa: E501
            za, surp = torch.cat([zt, act], -1), float((zr - zp).norm().item())
            if surp <= self.b.cow.tau_enter:
                self.b.cow.record_anchor(za, zr - zp)
            self.last_cow_err, _ = self.b.cow.guarded_adapt_step(za, zr - zp, surp, lr=0.08)
            self.state, self.step_idx = nxt, self.step_idx + 1
            self._hist.append(nxt.clone())
        return {
            "steps_run": steps, "goal_err": compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q),  # noqa: E501
            "goal_err_before": err_before, "violations": self.violations, "cow_active": self.b.cow._active,  # noqa: E501
            "cow_err": self.last_cow_err, "state": self.state[0].tolist(), **self._entropy_dict(),
        }

    def fault(self, action: str = "apply", fault_id: str | None = None) -> dict[str, Any]:
        if action == "clear" or fault_id is None:
            self.fault_id = None
            self.b.cow.reset_fast_weights()
            if self.b.maze is not None and self._orig_door_y is not None:
                self.b.maze.door_y = self._orig_door_y
            return {"fault": None, "cow_active": False}
        if fault_id not in FAULT_IDS:
            raise ValueError(f"Unknown fault: {fault_id}")
        self.fault_id = fault_id
        if fault_id == "DOOR_SHIFT" and self.b.maze is not None:
            self.b.maze.door_y = (-0.05, 0.25)
        return {"fault": self.fault_id, "cow_active": self.b.cow._active}

    def snapshot(self) -> dict[str, Any]:
        self._snap = self.b.cow.snapshot_point_a()
        return {"base_sha256": self.b.cow.base_sha256(), "cow_active": self.b.cow._active}

    def rollback(self) -> dict[str, Any]:
        if self._snap is not None:
            self.b.cow.rollback_point_a(self._snap)
        return {"rolled_back": self._snap is not None, "base_sha256": self.b.cow.base_sha256()}

    def status(self) -> dict[str, Any]:
        return {"world": self.world_name, "integrator": self.b.integrator, "step": self.step_idx,
                "fault": self.fault_id, "cow_active": self.b.cow._active, "cow_err": self.last_cow_err,  # noqa: E501
                "base_sha256": self.b.cow.base_sha256(), "violations": self.violations,
                "blocked_count": self.blocked_count, "state": self.state[0].tolist(),
                "using_swm": bool(self._swm and self._swm.using_swm), **self._entropy_dict()}

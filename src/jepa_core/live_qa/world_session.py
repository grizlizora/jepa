"""Live interactive JEPA WorldSession with Symbiotic bridge, pure Shield, CoW, ACI & GENERIC."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.contracts import get_device, seed_everything
from jepa_core.live_qa import session_state as ss
from jepa_core.live_qa import symbiotic_bridge as sb
from jepa_core.live_qa.session_ops import is_state_unsafe, select_safe_action, step_world_phys, symp_step_mech  # noqa: E501
from jepa_core.live_qa.session_train import train_session_models
from jepa_core.worlds import StableWorldModelAdapter

WORLD_NAMES = ("two_room", "cube3d", "visual", "swm_two_room", "arm_7dof")
FAULT_IDS = ("FRICTION_SHIFT", "OCCLUSION", "IMPULSE_NOISE", "DOOR_SHIFT")


class WorldSession:
    """Interactive JEPA session supporting Constant 21 Symbiotic bridge, Shield, CoW & GENERIC."""

    def __init__(self, world: str = "two_room", seed: int = 42, prefer_device: str | None = "cpu",
                 offline: bool = True, integrator: str = "verlet", track_entropy: bool = False,
                 physics_prior: str | dict[str, Any] | None = None, regime_mode: str = "strict") -> None:  # noqa: E501
        if world not in WORLD_NAMES:
            raise ValueError(f"Unsupported world: {world}")
        self.regime_mode = sb.validate_regime_mode(regime_mode)
        self.world_name, self.seed, self.dev, self.fault_id = world, seed, get_device(prefer_device), None  # noqa: E501
        seed_everything(seed)
        self._snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._swm = StableWorldModelAdapter("swm/TwoRoom-v0", offline=offline) if world == "swm_two_room" else None  # noqa: E501
        self.b = train_session_models(world, seed, self.dev, integrator=integrator, track_entropy=track_entropy)  # noqa: E501
        self._init_tau = float(self.b.tau_max)
        self._orig_door_y = self.b.maze.door_y if self.b.maze is not None else None
        self.c_sem, self.resolved_prior = sb.encode_physics_prior(physics_prior, self.b.symp.sem_dim, self.dev)  # noqa: E501
        self.reset_state()

    def _apply_prior(self, prior: str | dict[str, Any] | None) -> float:
        if prior is not None:
            self.c_sem, self.resolved_prior = sb.encode_physics_prior(prior, self.b.symp.sem_dim, self.dev)  # noqa: E501
        return sb.effective_tau(self.b.tau_max, self.resolved_prior)

    def _telem(self, w_val: float, tau_eff: float | None = None, reanchored: bool = False) -> dict[str, Any]:  # noqa: E501
        t_eff = sb.effective_tau(self.b.tau_max, self.resolved_prior) if tau_eff is None else tau_eff  # noqa: E501
        return sb.build_physics_telemetry(w_val, t_eff, self.energy_drift, self.last_ds, self.last_base_surp, self.b.cow.tau_enter, reanchored=reanchored)  # noqa: E501

    def _finish_step(self, nxt: torch.Tensor, mode: str) -> bool:
        self.state, self.step_idx = nxt, self.step_idx + 1
        if mode == "override_reanchor":
            self.state = sb.damp_state_momentum(self.state, self.world_name, factor=0.5)
            self.b.cow.reset_fast_weights()
            self.last_base_surp, self._e0, self._hist = 0.0, None, [self.state.clone()]
            return True
        self._hist.append(self.state.clone())
        return False

    def _entropy_dict(self) -> dict[str, float]:
        return {} if self.b.entropy_step is None else {"entropy_s": self.entropy_s, "last_ds": self.last_ds, "energy_drift": self.energy_drift}  # noqa: E501

    def reset_state(self) -> dict[str, Any]:
        self.step_idx, self.violations, self.blocked_count = 0, 0, 0
        self.last_base_surp, self.last_cow_err, self.b.tau_max = 0.0, 0.0, self._init_tau
        self.entropy_s, self.last_ds, self.energy_drift, self._last_w, self._e0 = 0.0, 0.0, 0.0, 0.0, None  # noqa: E501
        self.state = ss.initial_world_state(self.world_name, self.b, self.dev)
        if self._swm is not None:
            self._swm.reset(seed=self.seed)
        self._hist = [self.state.clone()]
        return self.status()

    @torch.no_grad()
    def raw_action(self, action: list[float], physics_prior: str | dict[str, Any] | None = None, regime_mode: str | None = None) -> dict[str, Any]:  # noqa: E501
        if len(action) != self.b.act_dim:
            raise ValueError(f"Expected action len {self.b.act_dim} for '{self.world_name}'")
        mode, tau_eff = sb.validate_regime_mode(regime_mode or self.regime_mode), self._apply_prior(physics_prior)  # noqa: E501
        act = torch.tensor([action], device=self.dev, dtype=torch.float32)
        z0 = ss.encode_session_obs(self.b, self.state, self._hist, self.fault_id)
        w_val, phys_bad = ss.probe_raw_action_safety(self.b, self.state, z0, act, self.fault_id, self.last_base_surp, self.c_sem)  # noqa: E501
        self._last_w, would_block = w_val, w_val > tau_eff
        blocked = would_block if mode == "strict" else False
        reanchored = False if blocked else self._finish_step(step_world_phys(self.state, act, self.fault_id, self.b), mode)  # noqa: E501
        self.blocked_count += int(blocked)
        return {"blocked": blocked, "would_block": would_block, "reanchored": reanchored, "regime_mode": mode,  # noqa: E501
                "phys_unsafe": phys_bad, "w_max": w_val, "tau_max": tau_eff, "state": self.state[0].tolist(),  # noqa: E501
                "physics_telemetry": self._telem(w_val, tau_eff, reanchored)}

    @torch.no_grad()
    def plan_step(self, goal_xy: list[float] | None = None, goal_yaw: float = 0.65, steps: int = 5, goal_xyz: list[float] | None = None, goal_q: list[float] | None = None, physics_prior: str | dict[str, Any] | None = None, regime_mode: str | None = None) -> dict[str, Any]:  # noqa: E501
        mode, tau_eff = sb.validate_regime_mode(regime_mode or self.regime_mode), self._apply_prior(physics_prior)  # noqa: E501
        err_before, w_peak, reanchored = ss.compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q), 0.0, False  # noqa: E501
        for _ in range(steps):
            zt = ss.encode_session_obs(self.b, self.state, self._hist, self.fault_id)
            act = select_safe_action(zt, self.b, goal_xy, goal_yaw, self.last_base_surp, None, goal_xyz, goal_q, self.c_sem, tau_eff)  # noqa: E501
            nxt = step_world_phys(self.state, act, self.fault_id, self.b)
            step_viol = is_state_unsafe(nxt, self.b)
            self.violations += int(step_viol)
            zp, zr = symp_step_mech(self.b, zt, act, self.c_sem), ss.encode_session_obs(self.b, nxt, self._hist, self.fault_id, self.state)  # noqa: E501
            w_peak = max(w_peak, float(self.b.sdf(zr).max().item()))
            self.entropy_s, self.last_ds, self.energy_drift, self._e0 = ss.advance_entropy(self.b, zt, act, self.entropy_s, self._e0, self.c_sem)  # noqa: E501
            if mode == "strict":
                self.last_base_surp, self.last_cow_err = ss.apply_strict_cow_aci(self.b, zt, act, zp, zr, self.step_idx, self.last_base_surp, step_viol, self._init_tau)  # noqa: E501
            reanchored = self._finish_step(nxt, mode) or reanchored
        self._last_w = w_peak
        return {"steps_run": steps, "goal_err": ss.compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q),  # noqa: E501
                "goal_err_before": err_before, "violations": self.violations, "cow_active": self.b.cow._active,  # noqa: E501
                "cow_err": self.last_cow_err, "base_surp": self.last_base_surp, "tau_max": self.b.tau_max,  # noqa: E501
                "regime_mode": mode, "reanchored": reanchored, "would_block": w_peak > tau_eff,
                "state": self.state[0].tolist(), "physics_telemetry": self._telem(w_peak, tau_eff, reanchored), **self._entropy_dict()}  # noqa: E501

    def fault(self, action: str = "apply", fault_id: str | None = None) -> dict[str, Any]:
        if action == "clear":
            self.fault_id, self.last_base_surp = None, 0.0
            self.b.cow.reset_fast_weights()
            if self.b.maze is not None and self._orig_door_y is not None:
                self.b.maze.door_y = self._orig_door_y
            return {"fault": None, "cow_active": False, "physics_telemetry": self._telem(self._last_w)}  # noqa: E501
        if fault_id is None or fault_id not in FAULT_IDS:
            raise ValueError(f"Unknown or missing fault id: {fault_id!r}")
        self.fault_id = fault_id
        if fault_id == "DOOR_SHIFT" and self.b.maze is not None:
            self.b.maze.door_y = (-0.05, 0.25)
        return {"fault": self.fault_id, "cow_active": self.b.cow._active, "physics_telemetry": self._telem(self._last_w)}  # noqa: E501

    def snapshot(self) -> dict[str, Any]:
        self._snap = self.b.cow.snapshot_point_a()
        return {"base_sha256": self.b.cow.base_sha256(), "cow_active": self.b.cow._active}

    def rollback(self) -> dict[str, Any]:
        if self._snap is not None:
            self.b.cow.rollback_point_a(self._snap)
        return {"rolled_back": self._snap is not None, "base_sha256": self.b.cow.base_sha256()}

    def status(self) -> dict[str, Any]:
        return {"world": self.world_name, "integrator": self.b.integrator, "step": self.step_idx, "fault": self.fault_id, "regime_mode": self.regime_mode, "resolved_prior": self.resolved_prior, "cow_active": self.b.cow._active, "cow_err": self.last_cow_err, "base_surp": self.last_base_surp, "tau_max": self.b.tau_max, "violations": self.violations, "base_sha256": self.b.cow.base_sha256(), "blocked_count": self.blocked_count, "state": self.state[0].tolist(), "using_swm": bool(self._swm and self._swm.using_swm), "physics_telemetry": self._telem(self._last_w), **self._entropy_dict()}  # noqa: E501

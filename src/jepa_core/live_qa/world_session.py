"""Live interactive JEPA WorldSession: Symbiotic bridge, BeliefFilter, Verdicts & Cache."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.contracts import get_device, seed_everything
from jepa_core.dynamics import LatentBeliefFilter
from jepa_core.live_qa import session_belief as sbel
from jepa_core.live_qa import session_ops as so
from jepa_core.live_qa import session_state as ss
from jepa_core.live_qa import symbiotic_bridge as sb
from jepa_core.live_qa.session_train import get_or_train_session_models
from jepa_core.worlds import StableWorldModelAdapter

WORLD_NAMES = ("two_room", "cube3d", "visual", "swm_two_room", "arm_7dof")
FAULT_IDS = ("FRICTION_SHIFT", "OCCLUSION", "IMPULSE_NOISE", "DOOR_SHIFT")


class WorldSession:
    """Interactive JEPA session: Symbiotic bridge, live BeliefFilter, Verdicts & zero_retrain."""
    def __init__(self, world: str = "two_room", seed: int = 42, prefer_device: str | None = "cpu",
                 offline: bool = True, integrator: str = "verlet", track_entropy: bool = False,
                 physics_prior: str | dict[str, Any] | None = None, regime_mode: str = "strict",
                 checkpoint_path: str | None = None, zero_retrain: bool = False,
                 text_embed: list[float] | None = None) -> None:
        if world not in WORLD_NAMES:
            raise ValueError(f"Unsupported world: {world}")
        self.regime_mode = sb.validate_regime_mode(regime_mode)
        self.world_name, self.seed, self.dev = world, seed, get_device(prefer_device)
        self.fault_id: str | None = None
        self.step_idx, self._detail_cd, self.energy_drift, self.last_ds, self.belief_trace_var, self._belief_base_var = 0, 0, 0.0, 0.0, 0.0, 0.0  # noqa: E501
        self._e0: float | None = None
        self._snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._text_embed: list[float] | None = list(text_embed) if text_embed is not None else None
        seed_everything(seed)
        self._swm = StableWorldModelAdapter("swm/TwoRoom-v0", offline=offline) if world == "swm_two_room" else None  # noqa: E501
        self.b, self.zero_retrain_used = get_or_train_session_models(world, seed, self.dev, integrator, track_entropy, checkpoint_path, zero_retrain)  # noqa: E501
        self._bf, self._init_tau, self._orig_door_y = LatentBeliefFilter(2 * self.b.symp.q_dim).to(self.dev), float(self.b.tau_max), (self.b.maze.door_y if self.b.maze is not None else None)  # noqa: E501
        self.c_sem, self.resolved_prior = sb.encode_physics_prior(physics_prior, self.b.symp.sem_dim, self.dev, self._text_embed)  # noqa: E501
        self.reset_state()
    def _apply_prior(self, prior: str | dict[str, Any] | None, text_embed: list[float] | None = None) -> float:  # noqa: E501
        return sbel.resolve_session_prior(self, prior, text_embed)
    def _telem(self, w_val: float, tau_eff: float | None = None, reanchored: bool = False, consume_cd: bool = False) -> dict[str, Any]:  # noqa: E501
        t_eff = sb.effective_tau(self.b.tau_max, self.resolved_prior) if tau_eff is None else tau_eff  # noqa: E501
        e_ref = 1.0 if self._e0 is None else max(abs(self._e0), 1e-6)
        telem = sb.build_physics_telemetry(w_val, t_eff, self.energy_drift, self.last_ds, self.last_base_surp, self.b.cow.tau_enter, reanchored, self.belief_trace_var, self._belief_base_var, {"conflict_param": self.fault_id or "none"}, False, self._detail_cd, e_ref=e_ref)  # noqa: E501
        if consume_cd:
            self._detail_cd = 2 if telem["detail_request"]["need_detail"] else max(0, self._detail_cd - 1)  # noqa: E501
        return telem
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
        self.step_idx, self.violations, self.blocked_count, self._detail_cd, self.last_base_surp, self.last_cow_err = 0, 0, 0, 0, 0.0, 0.0  # noqa: E501
        self.b.tau_max, self.entropy_s, self.last_ds, self.energy_drift, self._last_w, self._e0 = self._init_tau, 0.0, 0.0, 0.0, 0.0, None  # noqa: E501
        self.b.cow.reset_fast_weights()
        self.state = ss.initial_world_state(self.world_name, self.b, self.dev)
        if self._swm is not None:
            self._swm.reset(seed=self.seed)
        self._hist = [self.state.clone()]
        with torch.no_grad():
            self._belief, self.belief_trace_var = sbel.init_session_belief(self.b, self.state, self._hist, self.fault_id)  # noqa: E501
            self._belief_base_var = self.belief_trace_var
        return self.status()
    def report_verdict(self, verdict: str) -> dict[str, Any]:
        v, tau_before = sb.validate_verdict(verdict), float(self.b.tau_max)
        tau_after = sbel.apply_llm_verdict_aci(self.b, self._init_tau, v)
        return {"verdict": v, "tau_before": tau_before, "tau_max": tau_after, "physics_telemetry": self._telem(self._last_w)}  # noqa: E501
    @torch.no_grad()
    def raw_action(self, action: list[float], physics_prior: str | dict[str, Any] | None = None, regime_mode: str | None = None, llm_verdict: str | None = None) -> dict[str, Any]:  # noqa: E501
        if len(action) != self.b.act_dim:
            raise ValueError(f"Expected action len {self.b.act_dim} for '{self.world_name}'")
        if llm_verdict is not None:
            self.report_verdict(llm_verdict)
        mode, tau_eff = sb.validate_regime_mode(self.regime_mode if regime_mode is None else regime_mode), self._apply_prior(physics_prior)  # noqa: E501
        act, z0 = torch.tensor([action], device=self.dev, dtype=torch.float32), ss.encode_session_obs(self.b, self.state, self._hist, self.fault_id)  # noqa: E501
        w_val, phys_bad = ss.probe_raw_action_safety(self.b, self.state, z0, act, self.fault_id, self.last_base_surp, self.c_sem)  # noqa: E501
        self._last_w, would_block = w_val, w_val > tau_eff
        blocked = would_block if mode == "strict" else False
        reanchored = False
        if not blocked:
            nxt = so.step_world_phys(self.state, act, self.fault_id, self.b)
            self.violations += int(so.is_state_unsafe(nxt, self.b))
            zr = ss.encode_session_obs(self.b, nxt, self._hist, self.fault_id, self.state)
            self._belief, self.belief_trace_var = sbel.step_session_belief(self._bf, self._belief, zr, act, self.b, self.c_sem, self.fault_id == "OCCLUSION")  # noqa: E501
            self.entropy_s, self.last_ds, self.energy_drift, self._e0 = ss.advance_entropy(self.b, z0, act, self.entropy_s, self._e0, self.c_sem)  # noqa: E501
            reanchored = self._finish_step(nxt, mode)
        self.blocked_count += int(blocked)
        return {"blocked": blocked, "would_block": would_block, "reanchored": reanchored, "regime_mode": mode, "phys_unsafe": phys_bad, "w_max": w_val, "tau_max": tau_eff, "belief_trace_var": self.belief_trace_var, "violations": self.violations, "state": self.state[0].tolist(), "physics_telemetry": self._telem(w_val, tau_eff, reanchored, consume_cd=not blocked), **self._entropy_dict()}  # noqa: E501
    @torch.no_grad()
    def plan_step(self, goal_xy: list[float] | None = None, goal_yaw: float = 0.65, steps: int = 5, goal_xyz: list[float] | None = None, goal_q: list[float] | None = None, physics_prior: str | dict[str, Any] | None = None, regime_mode: str | None = None, llm_verdict: str | None = None, text_embed: list[float] | None = None) -> dict[str, Any]:  # noqa: E501
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError(f"INVALID_ARG:steps:{steps}")
        if llm_verdict is not None:
            self.report_verdict(llm_verdict)
        mode, tau_eff = sb.validate_regime_mode(self.regime_mode if regime_mode is None else regime_mode), self._apply_prior(physics_prior, text_embed)  # noqa: E501
        err_before = ss.compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q)
        w_peak, reanchored = sbel.execute_plan_steps(self, goal_xy, goal_yaw, steps, goal_xyz, goal_q, mode, tau_eff)  # noqa: E501
        self._last_w = w_peak
        return {"steps_run": steps, "goal_err": ss.compute_goal_err(self.state, self.b, goal_xy, goal_xyz, goal_q), "goal_err_before": err_before, "violations": self.violations, "cow_active": self.b.cow._active, "cow_err": self.last_cow_err, "base_surp": self.last_base_surp, "tau_max": self.b.tau_max, "regime_mode": mode, "reanchored": reanchored, "would_block": w_peak > tau_eff, "belief_trace_var": self.belief_trace_var, "state": self.state[0].tolist(), "physics_telemetry": self._telem(w_peak, tau_eff, reanchored, consume_cd=True), **self._entropy_dict()}  # noqa: E501
    def fault(self, action: str = "apply", fault_id: str | None = None) -> dict[str, Any]:
        if action not in ("apply", "clear"):
            raise ValueError(f"INVALID_ARG:action:{action}")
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
        return {"base_sha256": self.b.cow.base_sha256(), "cow_active": self.b.cow._active, "physics_telemetry": self._telem(self._last_w)}  # noqa: E501
    def rollback(self) -> dict[str, Any]:
        if self._snap is not None:
            self.b.cow.rollback_point_a(self._snap)
        return {"rolled_back": self._snap is not None, "base_sha256": self.b.cow.base_sha256(), "physics_telemetry": self._telem(self._last_w)}  # noqa: E501
    def status(self) -> dict[str, Any]:
        return {"world": self.world_name, "integrator": self.b.integrator, "step": self.step_idx, "fault": self.fault_id, "regime_mode": self.regime_mode, "resolved_prior": self.resolved_prior, "zero_retrain_used": self.zero_retrain_used, "belief_trace_var": self.belief_trace_var, "cow_active": self.b.cow._active, "cow_err": self.last_cow_err, "base_surp": self.last_base_surp, "tau_max": self.b.tau_max, "violations": self.violations, "base_sha256": self.b.cow.base_sha256(), "blocked_count": self.blocked_count, "state": self.state[0].tolist(), "using_swm": bool(self._swm and self._swm.using_swm), "physics_telemetry": self._telem(self._last_w), **self._entropy_dict()}  # noqa: E501

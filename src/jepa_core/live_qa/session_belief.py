"""Live LatentBeliefFilter stepping, localized zone binding, verdicts & plan-loop helper."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.dynamics import BeliefState, LatentBeliefFilter, update_conformal_tau
from jepa_core.live_qa import session_ops as so
from jepa_core.live_qa import session_state as ss
from jepa_core.live_qa import symbiotic_bridge as sb
from jepa_core.live_qa.session_ops import SessionBundle


def extract_spatial_pos(state: torch.Tensor, b: SessionBundle) -> torch.Tensor:
    """Extract canonical 3D spatial position per world (2D padded, cube3d xyz, arm_7dof EE)."""
    if b.arm is not None:
        return b.arm.fk_and_jacobians(state[:, :7])[2][0]
    if b.c3d is not None:
        return state[0, :3]
    return torch.cat([state[0, :2], state.new_zeros(1)], dim=0)


def resolve_session_prior(
    sess: Any, prior: str | dict[str, Any] | None, text_embed: list[float] | None = None,
) -> float:
    """Update c_sem & tau_eff while preserving zones and blending text_embed without overwrite."""
    if text_embed is not None:
        sess._text_embed = list(text_embed)
    if prior is not None:
        sess.c_sem, sess.resolved_prior = sb.encode_physics_prior(prior, sess.b.symp.sem_dim, sess.dev, sess._text_embed)  # noqa: E501
    elif text_embed is not None:
        emb_vec = sb.encode_text_embed_prior(sess._text_embed, sess.b.symp.sem_dim, sess.dev)
        sess.c_sem = (0.65 * sess.c_sem + 0.35 * emb_vec).clamp(-1.0, 1.0)
        sess.resolved_prior["text_embed_dim"] = len(sess._text_embed)
    if sess.resolved_prior.get("zones") and hasattr(sess, "state"):
        pos = extract_spatial_pos(sess.state, sess.b)
        vec, eff = sb.eval_spatial_zones(pos, sess.resolved_prior, sess.b.symp.sem_dim, sess.dev)
        if sess._text_embed is not None:
            emb_vec = sb.encode_text_embed_prior(sess._text_embed, sess.b.symp.sem_dim, sess.dev)
            vec = (0.65 * vec + 0.35 * emb_vec).clamp(-1.0, 1.0)
        sess.c_sem = vec
        return sb.effective_tau(sess.b.tau_max, eff)
    return sb.effective_tau(sess.b.tau_max, sess.resolved_prior)


def init_session_belief(
    b: SessionBundle, state: torch.Tensor, hist: list[torch.Tensor], fault_id: str | None,
) -> tuple[BeliefState, float]:
    """Initialize BeliefState centered at encoded initial observation."""
    z0 = ss.encode_session_obs(b, state, hist, fault_id)
    bel = BeliefState(mu=z0.clone(), log_var=torch.full_like(z0, -5.0))
    return bel, float(bel.var.sum(dim=-1).mean().item())


def step_session_belief(
    bf: LatentBeliefFilter, belief: BeliefState, z_obs: torch.Tensor, act: torch.Tensor,
    b: SessionBundle, c_sem: torch.Tensor | None, occluded: bool,
) -> tuple[BeliefState, float]:
    """Advance live LatentBeliefFilter: predict always, skip update under OCCLUSION."""
    pred = bf.predict(belief, act, lambda zz, aa: so.symp_step_mech(b, zz, aa, c_sem))
    mask = torch.zeros(z_obs.size(0), 1, device=z_obs.device) if occluded else torch.ones(z_obs.size(0), 1, device=z_obs.device)  # noqa: E501
    upd = bf.update(pred, z_obs, obs_mask=mask)
    return upd, float(upd.var.sum(dim=-1).mean().item())


def apply_llm_verdict_aci(b: SessionBundle, init_tau: float, verdict: str) -> float:
    """Closed-loop LLM commander verdict -> ACI conformal tau_max calibration."""
    if verdict == "expected_context":
        return float(b.tau_max)
    new_tau = update_conformal_tau(b.tau_max, violated=(verdict == "true_violation"), alpha=0.05, gamma=0.04)  # noqa: E501
    b.tau_max = max(init_tau - 0.50, min(init_tau + 0.50, new_tau))
    return float(b.tau_max)


def execute_plan_steps(
    sess: Any, goal_xy: list[float] | None, goal_yaw: float, steps: int,
    goal_xyz: list[float] | None, goal_q: list[float] | None, mode: str, tau_eff: float,
) -> tuple[float, bool]:
    """Run shielded MPC rollout steps updating spatial zones, belief, GENERIC, CoW & ACI."""
    w_peak, reanchored, cur_tau = 0.0, False, tau_eff
    for _ in range(steps):
        if sess.resolved_prior.get("zones"):
            cur_tau = resolve_session_prior(sess, None, None)
        zt = ss.encode_session_obs(sess.b, sess.state, sess._hist, sess.fault_id)
        act = so.select_safe_action(zt, sess.b, goal_xy, goal_yaw, sess.last_base_surp, None, goal_xyz, goal_q, sess.c_sem, cur_tau)  # noqa: E501
        nxt = so.step_world_phys(sess.state, act, sess.fault_id, sess.b)
        step_viol = so.is_state_unsafe(nxt, sess.b)
        sess.violations += int(step_viol)
        zp = so.symp_step_mech(sess.b, zt, act, sess.c_sem)
        zr = ss.encode_session_obs(sess.b, nxt, sess._hist, sess.fault_id, sess.state)
        sess._belief, sess.belief_trace_var = step_session_belief(sess._bf, sess._belief, zr, act, sess.b, sess.c_sem, sess.fault_id == "OCCLUSION")  # noqa: E501
        w_peak = max(w_peak, float(sess.b.sdf(zr).max().item()))
        sess.entropy_s, sess.last_ds, sess.energy_drift, sess._e0 = ss.advance_entropy(sess.b, zt, act, sess.entropy_s, sess._e0, sess.c_sem)  # noqa: E501
        if mode == "strict":
            sess.last_base_surp, sess.last_cow_err = ss.apply_strict_cow_aci(sess.b, zt, act, zp, zr, sess.step_idx, sess.last_base_surp, step_viol, sess._init_tau)  # noqa: E501
        reanchored = sess._finish_step(nxt, mode) or reanchored
    return w_peak, reanchored

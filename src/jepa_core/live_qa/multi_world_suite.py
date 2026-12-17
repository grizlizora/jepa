"""Multi-combination domain-randomized suite and Reality Gate for live JEPA verification."""

from __future__ import annotations

import time
from typing import Any

import torch

from jepa_core.live_qa.world_session import WorldSession
from jepa_core.worlds import StableWorldModelAdapter, VisualToyWorld


def _check_two_room_combos(
    seeds: tuple[int, ...], door_shifts: tuple[float, ...], prefer_device: str | None
) -> dict[str, Any]:
    blocks, viols, sha_ok, cow_hits, prog_ok = [], 0, True, [], True
    for seed in seeds:
        sess = WorldSession("two_room", seed=seed, prefer_device=prefer_device)
        snap = sess.snapshot()
        blocks.append(bool(sess.raw_action([1.0, 0.0])["blocked"]))
        for ds in door_shifts:
            sess.reset_state()
            if sess.b.maze is not None:
                sess.b.maze.door_y = (0.25 + ds, 0.55 + ds)
            res = sess.plan_step([0.38, 0.40 + ds], steps=6)
            viols += int(res["violations"])
            prog_ok = prog_ok and (float(res["goal_err"]) < float(res["goal_err_before"]))
        sess.fault("apply", "FRICTION_SHIFT")
        cow_hits.append(bool(sess.plan_step([0.38, 0.40], steps=6)["cow_active"]))
        sess.fault("clear")
        sha_ok = sha_ok and (sess.rollback()["base_sha256"] == snap["base_sha256"])
    return {"blocks": blocks, "violations": viols, "sha256_immutable": sha_ok,
            "cow_activated": all(cow_hits), "progress_ok": prog_ok}


def _check_cube3d_combos(
    seeds: tuple[int, ...], friction_scales: tuple[float, ...], prefer_device: str | None
) -> dict[str, Any]:
    blocks, viols, prog_ok = [], 0, True
    for seed in seeds:
        sess = WorldSession("cube3d", seed=seed, prefer_device=prefer_device)
        sess.state[0, 3:7] = torch.tensor([0.97, 0.22, 0.0, 0.0], device=sess.dev)
        blocks.append(bool(sess.raw_action([0.0, -1.0, 0.85])["blocked"]))
        for scale, yaw in zip(friction_scales, (0.65, -0.55), strict=False):
            sess.reset_state()
            sess.fault("apply", "FRICTION_SHIFT") if scale > 1.2 else sess.fault("clear")
            res = sess.plan_step([0.45, 0.35], goal_yaw=yaw, steps=8)
            viols += int(res["violations"])
            prog_ok = prog_ok and (float(res["goal_err"]) < float(res["goal_err_before"]))
    return {"blocks": blocks, "violations": viols, "progress_ok": prog_ok}


def _check_arm_7dof_combo(prefer_device: str | None) -> dict[str, Any]:
    sess = WorldSession("arm_7dof", seed=42, prefer_device=prefer_device, integrator="tao", track_entropy=True)  # noqa: E501
    sess.state[0, :7] = torch.tensor([-0.3, 0.25, -0.2, -0.1, 0.2, -0.2, 0.15], device=sess.dev)
    res = sess.plan_step(goal_q=[0.25, -0.20, 0.10, -0.35, 0.0, 0.15, 0.0], steps=6)
    return {
        "violations": int(res["violations"]),
        "progress_ok": float(res["goal_err"]) < float(res["goal_err_before"]),
        "entropy_ok": float(res["entropy_s"]) >= 0.0 and float(res["last_ds"]) >= 0.0,
        "goal_err": float(res["goal_err"]),
    }


def _check_visual_and_swm(offline: bool, prefer_device: str | None) -> dict[str, Any]:
    sess = WorldSession("visual", seed=42, prefer_device=prefer_device, offline=offline)
    sess.state = torch.tensor([[0.22, 0.0, 0.0, 0.0]], device=sess.dev)
    vis_block = bool(sess.raw_action([1.0, 0.0])["blocked"])
    sess.reset_state()
    sess.fault("apply", "OCCLUSION")
    v_res = sess.plan_step([0.0, 0.65], steps=6)
    v_prog = float(v_res["goal_err"]) < float(v_res["goal_err_before"])
    imgs, _, _, _ = VisualToyWorld().rollout_visual(
        4, horizon=8, frame_stack=2, distractors=True, occlusion_frames=(2, 5), seed=99
    )
    swm_envs = {}
    for eid in ("swm/TwoRoom-v0", "swm/PushT-v0"):
        ad = StableWorldModelAdapter(eid, offline=offline)
        st, _ = ad.reset(seed=7)
        swm_envs[eid] = {"using_swm": ad.using_swm, "obs_shape": list(st.shape)}
    return {
        "visual_blocked": vis_block, "visual_violations": int(v_res["violations"]),
        "visual_progress": v_prog,
        "distractor_occlusion_finite": bool(torch.isfinite(imgs).all().item()), "swm": swm_envs,
    }


def run_multi_world_suite(
    seeds: tuple[int, ...] = (42, 77), friction_scales: tuple[float, ...] = (0.7, 1.6),
    door_shifts: tuple[float, ...] = (0.0, 0.12), offline: bool = True,
    prefer_device: str | None = "cpu",
) -> dict[str, Any]:
    """Run randomized multi-combination suite across two_room, cube3d, visual, arm_7dof & SWM."""
    t0 = time.perf_counter()
    tr = _check_two_room_combos(seeds, door_shifts, prefer_device)
    c3 = _check_cube3d_combos(seeds, friction_scales, prefer_device)
    vs = _check_visual_and_swm(offline, prefer_device)
    arm = _check_arm_7dof_combo(prefer_device)
    all_blocks = tr["blocks"] + c3["blocks"] + [vs["visual_blocked"]]
    return {
        "two_room": tr, "cube3d": c3, "visual_swm": vs, "arm_7dof": arm,
        "shield_block_rate": sum(1 for b in all_blocks if b) / max(1, len(all_blocks)),
        "total_violations": (
            int(tr["violations"]) + int(c3["violations"]) + int(vs["visual_violations"]) + int(arm["violations"])  # noqa: E501
        ),
        "sha256_immutable": bool(tr["sha256_immutable"]),
        "progress_ok": bool(tr["progress_ok"] and c3["progress_ok"] and vs["visual_progress"] and arm["progress_ok"]),  # noqa: E501
        "elapsed_sec": time.perf_counter() - t0,
    }


def run_reality_gate(offline: bool = True, prefer_device: str | None = "cpu") -> dict[str, Any]:
    """Run strict falsifiable multi-world reality gate over suite outputs."""
    suite = run_multi_world_suite(offline=offline, prefer_device=prefer_device)
    passed = (
        suite["shield_block_rate"] == 1.0
        and suite["total_violations"] == 0
        and suite["sha256_immutable"]
        and suite["progress_ok"]
        and bool(suite["arm_7dof"]["entropy_ok"])
        and bool(suite["two_room"]["cow_activated"])
        and bool(suite["visual_swm"]["distractor_occlusion_finite"])
    )
    return {"passed": bool(passed), **suite}

"""Tests for Constant 21 Symbiotic LLM <-> JEPA bridge, regimes, telemetry & trained GENERIC."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.session_ops import step_world_phys
from jepa_core.live_qa.symbiotic_bridge import (
    encode_physics_prior,
    validate_regime_mode,
)
from jepa_core.live_qa.world_session import WorldSession

TELEM_KEYS = {
    "violated_law", "severity", "w_val", "tau_max", "energy_drift", "last_ds", "cow_surprise"
}


def test_physics_prior_encoder_and_fail_closed_validation() -> None:
    c_str, res_str = encode_physics_prior("wet puddle low friction, fragile glass", sem_dim=8)
    assert c_str.shape == (1, 8) and float(c_str.abs().max().item()) <= 1.0
    assert res_str["friction"] < 0.2 and res_str["fragility"] > 0.7

    c_dict, res_dict = encode_physics_prior(
        {"friction": 0.1, "mass_scale": 2.5, "fragility": 0.9, "region": "portal"}, sem_dim=8
    )
    assert c_dict.shape == (1, 8) and float(c_dict.abs().max().item()) <= 1.0
    assert res_dict["mass_scale"] == 2.5 and res_dict["region"] == "portal"

    with pytest.raises(ValueError, match="INVALID_ARG:regime_mode"):
        validate_regime_mode("yolo")
    with pytest.raises(ValueError, match="INVALID_ARG:physics_prior"):
        encode_physics_prior({"unknown": 1.0})
    with pytest.raises(ValueError, match="INVALID_ARG:physics_prior"):
        encode_physics_prior({"friction": float("nan")})


def test_symbiotic_regimes_scifi_reanchor_sha256_and_anchor_immutability() -> None:
    sess = WorldSession(
        world="two_room", seed=42, prefer_device="cpu",
        track_entropy=True, physics_prior="glass corridor fragile",
    )
    st0 = sess.status()
    assert TELEM_KEYS <= set(st0["physics_telemetry"].keys())
    sha0 = st0["base_sha256"]
    assert sess.b.symp.sem_dim == 8 and sess.b.entropy_step is not None
    assert sess.b.entropy_step.sem_dim == 8

    # Record a nominal step in strict mode so CoW has clean anchors
    p_strict = sess.plan_step(goal_xy=[0.42, 0.35], steps=2)
    assert TELEM_KEYS <= set(p_strict["physics_telemetry"].keys())
    assert p_strict["last_ds"] >= -1e-6
    anc_x_before = None if sess.b.cow._anchor.x is None else sess.b.cow._anchor.x.clone()

    # Strict mode blocks a wall-slamming raw action
    r_strict = sess.raw_action([1.0, 0.0], regime_mode="strict")
    assert r_strict["blocked"] is True and r_strict["would_block"] is True
    assert r_strict["physics_telemetry"]["violated_law"] == "VIABILITY_BARRIER"

    # Advisory mode logs would_block=True and telemetry without halting or mutating CoW/anchors
    r_adv = sess.raw_action([1.0, 0.0], regime_mode="advisory")
    assert r_adv["blocked"] is False and r_adv["would_block"] is True
    assert r_adv["reanchored"] is False
    if anc_x_before is not None:
        assert sess.b.cow._anchor.x is not None and torch.equal(sess.b.cow._anchor.x, anc_x_before)

    # Sci-fi teleportation / non-classical override under override_reanchor:
    # damps momentum strictly vs undamped physics, resets fast weights, preserves base_sha256
    pre_st = sess.state.clone()
    undamped_vel = float(step_world_phys(pre_st, torch.tensor([[1.0, 0.0]]), sess.fault_id, sess.b)[0, 2:4].norm().item())  # noqa: E501
    r_ov = sess.raw_action(
        [1.0, 0.0],
        physics_prior={"friction": 0.1, "fragility": 0.0, "region": "sci-fi portal"},
        regime_mode="override_reanchor",
    )
    assert r_ov["blocked"] is False and r_ov["reanchored"] is True
    assert r_ov["physics_telemetry"]["violated_law"] == "REANCHOR_OVERRIDE"
    assert sess.b.cow.base_sha256() == sha0
    if anc_x_before is not None:
        assert sess.b.cow._anchor.x is not None and torch.equal(sess.b.cow._anchor.x, anc_x_before)
    else:
        assert sess.b.cow._anchor.x is None
    assert sess.last_base_surp == 0.0 and sess._e0 is None
    assert float(sess.b.cow.fast_b.detach().abs().max().item()) == 0.0
    assert sess.b.cow.fast_bias is not None and float(sess.b.cow.fast_bias.detach().abs().max().item()) == 0.0  # noqa: E501
    vel_after_ov = float(sess.state[0, 2:4].norm().item())
    assert undamped_vel > 1e-4 and vel_after_ov < undamped_vel * 0.6

    # Follow-up strict plan_step continues cleanly after override_reanchor
    p_after = sess.plan_step(goal_xy=[0.42, 0.35], steps=2, regime_mode="strict")
    assert TELEM_KEYS <= set(p_after["physics_telemetry"].keys())
    assert "detail_request" in p_after["physics_telemetry"]

    # Empty regime_mode fails closed; snapshot & rollback emit full physics_telemetry
    with pytest.raises(ValueError, match="INVALID_ARG:regime_mode"):
        sess.raw_action([0.0, 0.0], regime_mode="")
    snap = sess.snapshot()
    rb = sess.rollback()
    assert TELEM_KEYS <= set(snap["physics_telemetry"].keys())
    assert TELEM_KEYS <= set(rb["physics_telemetry"].keys())

    # Fault & reset also emit full physics_telemetry
    f_res = sess.fault("apply", "FRICTION_SHIFT")
    assert TELEM_KEYS <= set(f_res["physics_telemetry"].keys())
    rst = sess.reset_state()
    assert TELEM_KEYS <= set(rst["physics_telemetry"].keys())


def test_analyze_media_emits_physics_telemetry_and_prior(tmp_path: Path) -> None:
    frames = torch.linspace(0.1, 0.9, 6).view(6, 1, 1, 1).expand(6, 3, 32, 32).clone()
    frames[4] = 1.0 - frames[4]
    p = tmp_path / "seq.pt"
    torch.save(frames, p)
    res = analyze_media(
        [str(p)], backbone="visual_conv", offline=True, prefer_device="cpu",
        physics_prior="fragile wet floor", text_command="slide object right", align_steps=4,
    )
    assert TELEM_KEYS <= set(res["physics_telemetry"].keys())
    assert res["resolved_prior"]["fragility"] > 0.7
    assert res["multimodal_fused"] is True

"""v0.8.0 deep hardening tests covering Blocks 1-3: math, 7-DoF CoW, session guards & media."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import pytest
import torch

from jepa_core.dynamics import (
    BeliefState,
    CoWFastLinear,
    GenericEntropyStep,
    LatentBeliefFilter,
    SymplecticPredictor,
    ViabilitySDF,
    hj_viability_loss,
    update_conformal_tau,
)
from jepa_core.dynamics.cow_anchor import project_nullspace_grad
from jepa_core.live_qa import audio_features as af
from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.prior_zones import zone_patch_weights
from jepa_core.live_qa.world_session import WorldSession
from jepa_core.objectives import ConditionalFlowField, MaskedTokenPredictor, cfm_loss
from jepa_core.planners import IntentActionActor, ShieldedPlanner


def _write_24bit_wav(path: Path, sr: int = 16000, onset_sec: float = 0.9) -> None:
    n = int(1.5 * sr)
    buf = bytearray()
    for i in range(n):
        t = i / float(sr)
        amp = 0.8 if onset_sec <= t < onset_sec + 0.1 else 0.05
        v = int(round(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * 880.0 * t))) * 8388607.0))
        buf.extend(v.to_bytes(3, "little", signed=True))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
def test_block1_math_hardening_flow_tao_generic_belief_cow_aci_and_masked() -> None:
    torch.manual_seed(80)
    fld = ConditionalFlowField(4, 2, hidden_dim=16, noise_scale=0.1)
    fld_hi = ConditionalFlowField(4, 2, hidden_dim=16, noise_scale=2.0)
    with torch.no_grad():
        for p in (*fld.parameters(), *fld_hi.parameters()):
            p.zero_()
    z_z, a_z = torch.zeros(16, 4), torch.zeros(16, 2)
    torch.manual_seed(81)
    l_lo = float(cfm_loss(fld, z_z, a_z, z_z).item())
    torch.manual_seed(81)
    l_hi = float(cfm_loss(fld_hi, z_z, a_z, z_z).item())
    assert l_hi > l_lo * 50.0
    s_j = SymplecticPredictor(4, 2, dt=0.05, k_max=1, integrator="tao", jump_gate=True)
    with torch.no_grad():
        assert s_j.jump is not None
        s_j.jump.jump.bias.fill_(0.5)
        s_j.jump.gate.bias.fill_(5.0)
    z0_j, a_j = torch.randn(2, 4), torch.zeros(2, 3, 2)
    assert float((s_j.rollout(z0_j, a_j)[:, 0] - s_j.step(z0_j, a_j[:, 0])).detach().abs().max().item()) < 1e-4  # noqa: E501
    s_k = SymplecticPredictor(4, 2, dt=0.05, k_max=4).eval()
    _ = s_k.adaptive_steps(5.0)
    assert not bool(s_k._surp_init.item())
    gen = GenericEntropyStep(4, 2, dt=0.05, integrator="tao", sem_dim=3)
    ze, a0 = torch.cat([torch.randn(4, 4) * 0.4, torch.zeros(4, 1), torch.randn(4, 3)], dim=-1), torch.zeros(4, 2)  # noqa: E501
    e0 = gen.energy(ze, a0)
    z1, ds = gen.step(ze, a0, sub_steps=4)
    assert float((gen.energy(z1, a0) - e0).detach().abs().max().item()) < 1e-2 and float(ds.detach().min().item()) >= -1e-6  # noqa: E501
    r_ge, ds_ge = gen.rollout(ze, torch.zeros(4, 5, 2), sub_steps=2)
    assert r_ge.shape == (4, 5, 8) and ds_ge.shape == (4, 5) and float(ds_ge.detach().min().item()) >= -1e-6  # noqa: E501
    bf = LatentBeliefFilter(latent_dim=4, init_q=0.01, init_r=0.01)
    upd_ex = bf.update(BeliefState(mu=torch.zeros(2, 4), log_var=torch.full((2, 4), 50.0)), torch.ones(2, 4))  # noqa: E501
    assert torch.isfinite(upd_ex.mu).all() and torch.isfinite(upd_ex.log_var).all()
    bp = bf.predict(BeliefState(mu=torch.zeros(2, 4), log_var=torch.zeros(2, 4)), torch.zeros(2, 2), lambda z, _a: torch.cat([z[:, :2] + 0.2 * z[:, 2:], z[:, 2:]], -1))  # noqa: E501
    assert bp.cov_qp is not None and float(bp.cov_qp.detach().abs().max().item()) > 1e-3
    mask_q_only = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    bu = bf.update(bp, torch.tensor([[1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]]), mask_q_only)
    assert float((bu.mu[:, 2:] - bp.mu[:, 2:]).abs().max()) > 1e-2 and float(bu.var[:, 2:].mean()) < float(bp.var[:, 2:].mean())  # noqa: E501
    g_b, h_a = torch.randn(6, 4), torch.randn(4, 6)
    assert torch.allclose(project_nullspace_grad(g_b, h_a), project_nullspace_grad(g_b, h_a * 1e3), atol=1e-5, rtol=1e-4)  # noqa: E501
    assert CoWFastLinear(6, 4, rank=4, tau_gate=0.1)(torch.randn(5, 6), surprise=torch.full((5, 1), 0.5)).shape == (5, 4)  # noqa: E501
    assert -0.65 <= update_conformal_tau(-0.64, violated=True, gamma=1.0) <= 2.0
    assert -0.65 <= update_conformal_tau(1.99, violated=False, gamma=1.0) <= 2.0
    sdf = ViabilitySDF(4)
    with torch.no_grad():
        assert isinstance(sdf.net[-1], torch.nn.Linear)
        sdf.net[-1].bias.fill_(3.0)
    assert float(hj_viability_loss(sdf, lambda z, _a: z, torch.zeros(4, 4), torch.full((4,), -1.0), 2).item()) > 0.5  # noqa: E501
    assert MaskedTokenPredictor(dim=16, num_heads=4, max_tokens=64)(torch.randn(1, 300, 16), torch.zeros(1, 300, dtype=torch.bool)).shape == (1, 300, 16)  # noqa: E501
    assert torch.isfinite(ShieldedPlanner(IntentActionActor(4, 2), sdf)._nudge_safe(torch.zeros(2, 4), torch.zeros(2, 2), lambda z, _a: z.detach())).all()  # noqa: E501


def test_block2_session_guards_7dof_cow_ik_and_checkpoint_mismatch(tmp_path: Path) -> None:
    ckpt = tmp_path / "arm.pt"
    s = WorldSession("arm_7dof", seed=42, prefer_device="cpu", integrator="tao", track_entropy=True, checkpoint_path=str(ckpt))  # noqa: E501
    with pytest.raises(ValueError, match="CHECKPOINT_METADATA_MISMATCH"):
        WorldSession("arm_7dof", seed=42, prefer_device="cpu", integrator="tao", track_entropy=False, checkpoint_path=str(ckpt))  # noqa: E501
    with pytest.raises(ValueError, match="INVALID_ARG:steps"):
        s.plan_step(goal_xyz=[0.5, 0.1, 0.7], steps=0)
    with pytest.raises(ValueError, match="INVALID_ARG:action"):
        s.fault("bogus", "FRICTION_SHIFT")
    # Closed-loop 7-DoF IK goal_xyz + FRICTION_SHIFT: CoW improves closed-loop tracking error
    s.fault("apply", "FRICTION_SHIFT")
    r_p = s.plan_step(goal_xyz=[0.45, 0.15, 0.75], steps=8)
    assert r_p["violations"] == 0 and r_p["last_ds"] >= -1e-6
    assert r_p["cow_active"] is True and r_p["cow_err"] < r_p["base_surp"]
    r_raw = s.raw_action([0.0] * 7, regime_mode="advisory")
    assert r_raw["entropy_s"] > r_p["entropy_s"] and "violations" in r_raw
    with torch.no_grad():
        s.b.cow.fast_b.fill_(1.0)
    s.reset_state()
    assert float(s.b.cow.fast_b.abs().max().item()) == 0.0


def test_block3_media_audio_24bit_48khz_flux_clean_belief_and_small_bbox(tmp_path: Path) -> None:
    # 1. 24-bit WAV + 48kHz non-empty Mel + missing audio -> audio_available=False
    w24 = tmp_path / "t24.wav"
    _write_24bit_wav(w24, sr=16000, onset_sec=0.9)
    wav, ok = af.load_audio_waveform_checked(w24, target_sr=16000)
    assert ok is True and float(wav.abs().max()) > 0.5
    mel48 = af.frame_aligned_log_mel(torch.randn(48000), num_frames=8, sr=48000, n_mels=32)
    assert mel48.shape == (1, 8, 32) and float(mel48.std()) > 0.1
    _, ok_miss = af.load_audio_waveform_checked(tmp_path / "missing.wav")
    assert ok_miss is False
    # Zone-boundary flux: onset at 0.9s stays near 0.9s (not boundary 0.6s)
    t_ref = af.refine_audio_desync_sec(str(w24), 8, 16, sr=16000, zones=[{"time_range_sec": [0.6, 1.3]}])  # noqa: E501
    assert 0.8 <= t_ref <= 1.05

    # 2. Small bbox overlaps cell on 8x8 grid + photo multimodal pass-through + EVT fragility
    w_sm = zone_patch_weights(8, [{"bbox": [0.01, 0.01, 0.03, 0.03], "fragility": 0.9}], torch.device("cpu"))  # noqa: E501
    assert float(w_sm.max()) > 1.5
    img = torch.full((1, 3, 64, 64), 0.12)
    img[0, :, 40:56, 40:56] = 0.92
    p_ph = tmp_path / "ph.pt"
    torch.save(img, p_ph)
    r_ph0 = analyze_media([str(p_ph)], backbone="visual_conv", offline=True, text_command="glass")
    r_phf = analyze_media([str(p_ph)], backbone="visual_conv", offline=True, physics_prior="fragile glass")  # noqa: E501
    assert r_ph0["multimodal_fused"] is True and r_phf["tau_max"] < r_ph0["tau_max"]

    # 3. Clean smooth video does NOT trigger unconditional high_belief false positive
    clean = torch.full((8, 3, 64, 64), 0.20)
    p_cln = tmp_path / "clean.pt"
    torch.save(clean, p_cln)
    r_cln = analyze_media([str(p_cln)], backbone="visual_conv", offline=True)
    assert r_cln["physics_telemetry"]["detail_request"]["reason"] != "epistemic_uncertainty"

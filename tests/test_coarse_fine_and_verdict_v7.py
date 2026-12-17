"""v0.7.0 tests: Live BeliefFilter, detail_request, LLM verdict ACI, cache & 4-modality C2F."""

from __future__ import annotations

import math
import struct
import time
import wave
from pathlib import Path

import pytest
import torch

from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.media_coarse_fine import localize_slot_anomaly
from jepa_core.live_qa.world_session import WorldSession


def _write_wav(path: Path, dur_sec: float = 1.6, onset_sec: float = 1.0, sr: int = 8000) -> None:
    n = int(dur_sec * sr)
    samples = []
    for i in range(n):
        t = i / float(sr)
        amp = 0.90 if (onset_sec <= t < onset_sec + 0.12) else 0.03
        val = max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * 680.0 * t)))
        samples.append(int(round(val * 32767.0)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_live_belief_filter_occlusion_verdict_aci_and_zero_retrain_cache(tmp_path: Path) -> None:
    ckpt = tmp_path / "two_room_s42.pt"
    t0 = time.perf_counter()
    s1 = WorldSession(
        world="two_room", seed=42, prefer_device="cpu",
        checkpoint_path=str(ckpt), zero_retrain=False, text_embed=[0.4, -0.2, 0.7, 0.1],
    )
    dt_train = time.perf_counter() - t0
    assert ckpt.exists() and s1.zero_retrain_used is False
    assert s1.resolved_prior.get("text_embed_dim") == 4
    sha0 = s1.status()["base_sha256"]

    # Zero-retrain reload from disk checkpoint & LRU cache verifies base_sha256 in milliseconds
    t1 = time.perf_counter()
    s2 = WorldSession(
        world="two_room", seed=42, prefer_device="cpu",
        checkpoint_path=str(ckpt), zero_retrain=True,
    )
    dt_reload = time.perf_counter() - t1
    assert s2.zero_retrain_used is True and s2.status()["base_sha256"] == sha0
    assert dt_reload < max(dt_train, 0.5)

    # Tampered checkpoint fails closed on base_sha256 mismatch
    bad = torch.load(ckpt, map_location="cpu", weights_only=True)
    bad["base_sha256"] = "0" * 64
    bad_ckpt = tmp_path / "tampered.pt"
    torch.save(bad, bad_ckpt)
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        WorldSession(world="two_room", seed=42, prefer_device="cpu", checkpoint_path=str(bad_ckpt))

    # Closed-loop LLM verdict -> ACI tau_max calibration + fail-closed invalid verdict
    r_v1 = s2.report_verdict("true_violation")
    assert r_v1["tau_max"] < r_v1["tau_before"]
    r_v2 = s2.report_verdict("false_alarm_camera")
    assert r_v2["tau_max"] > r_v2["tau_before"]
    r_v3 = s2.report_verdict("expected_context")
    assert r_v3["tau_max"] == r_v3["tau_before"]
    with pytest.raises(ValueError, match="INVALID_ARG:verdict"):
        s2.report_verdict("unknown_verdict")

    # Live LatentBeliefFilter uncertainty grows under OCCLUSION & triggers detail_request=True
    s2.reset_state()
    v0 = s2.belief_trace_var
    s2.fault("apply", "OCCLUSION")
    p_occ = s2.plan_step(goal_xy=[0.42, 0.35], steps=4)
    assert p_occ["belief_trace_var"] > v0
    dr = p_occ["physics_telemetry"]["detail_request"]
    assert dr["need_detail"] is True and isinstance(dr["focus"], dict)
    # Read-only status/snapshot/rollback never mutate _detail_cd
    cd_before = s2._detail_cd
    _ = s2.status()
    _ = s2.snapshot()
    _ = s2.rollback()
    assert s2._detail_cd == cd_before


def test_anti_spam_uniform_camera_shift_vs_localized_slot_anomaly() -> None:
    torch.manual_seed(70)
    # 1. Uniform camera pan across periodic textured scene -> uniform_shift=True (anti-spam)
    xs = torch.linspace(0.0, 2.0 * math.pi * 4.0, 64)
    ys = torch.linspace(0.0, 2.0 * math.pi * 4.0, 64)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    tex = (0.5 + 0.35 * torch.sin(gx) * torch.cos(gy)).view(1, 1, 64, 64).expand(1, 3, 64, 64)
    pan = torch.stack([torch.roll(tex[0], shifts=t * 3, dims=-1) for t in range(6)], 0)[None]
    foc_pan, is_uni_pan = localize_slot_anomaly(pan, torch.device("cpu"))
    assert is_uni_pan is True and len(foc_pan["roi_bbox"]) == 4

    # 2. Localized object flash in one 8x8 tile -> uniform_shift=False & accurate roi_bbox
    loc = torch.full((1, 6, 3, 64, 64), 0.1)
    loc[0, 3, 0, 8:16, 48:56] = 0.95  # row 1, col 6 of 8x8 grid
    foc_loc, is_uni_loc = localize_slot_anomaly(loc, torch.device("cpu"))
    assert is_uni_loc is False
    x0, y0, x1, y1 = foc_loc["roi_bbox"]
    assert 0.6 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 0.35


def test_four_modality_coarse_to_fine_photo_video_audio_and_text_embed(tmp_path: Path) -> None:
    # 1. Single photo (src_n==1) -> mode='photo_spatial', normalized roi_bbox, no 3-frame dup
    img = torch.full((1, 3, 64, 64), 0.12)
    img[0, :, 40:56, 40:56] = 0.92
    p_photo = tmp_path / "single.pt"
    torch.save(img, p_photo)
    res_ph = analyze_media([str(p_photo)], backbone="visual_conv", offline=True, prefer_device="cpu")  # noqa: E501
    assert res_ph["mode"] == "photo_spatial" and res_ph["num_frames"] == 1
    assert len(res_ph["roi_bbox"]) == 4
    assert all(0.0 <= v <= 1.0 for v in res_ph["roi_bbox"])
    assert "roi_bbox" in res_ph["physics_telemetry"]["detail_request"]["focus"]

    # 2. 48-frame video (src_n=48 > max_frames=16) + audio burst + text_embed -> fine_zoom & STFT
    vid = torch.full((48, 3, 64, 64), 0.10)
    for t in range(48):
        cx = 8 + int(t * 0.8)
        vid[t, 1, 28:36, max(0, cx - 3) : min(64, cx + 3)] = 0.85
    vid[30:33, 0, 12:28, 40:56] = 0.98  # 3-frame event starting at native frame 30 (coarse hits 31)
    p_vid = tmp_path / "long_vid.pt"
    torch.save(vid, p_vid)
    p_wav = tmp_path / "impact.wav"
    _write_wav(p_wav, dur_sec=1.6, onset_sec=1.0)
    res_v = analyze_media(
        [str(p_vid)], backbone="visual_conv", offline=True, prefer_device="cpu",
        audio_path=str(p_wav), text_command="inspect sudden object flash",
        text_embed=[0.2, -0.5, 0.8, 0.3, -0.1, 0.6], max_frames=16, align_steps=6,
    )
    assert res_v["mode"] == "video_temporal" and res_v["source_num_frames"] == 48
    assert res_v["fine_zoom"] is not None
    w0, w1 = res_v["fine_zoom"]["window"]
    assert 0 <= w0 <= res_v["fine_zoom"]["refined_anomaly_frame"] <= w1 < 48
    assert abs(res_v["fine_zoom"]["refined_anomaly_frame"] - 30) <= 2
    assert res_v["multimodal_fused"] is True and res_v["text_embed_dim"] == 6
    assert 0.7 <= float(res_v["refined_desync_sec"]) <= 1.35

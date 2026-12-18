"""v1.0.0 tests: subpixel ROI, biological tau-divergence TTC, 3D particle/Fisher & SymPy."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
import torch

from jepa_core.dynamics import Spatial3DParticleFilter, focal_norm
from jepa_core.live_qa import (
    LiveStreamEngine,
    SpatialTracker,
    analyze_media,
    compute_tau_divergence,
    extract_subpixel_roi,
    run_formal_checks,
)
from jepa_core.live_qa.prior_zones import parse_prior_zones
from jepa_core.live_qa.stream_step import StreamFilterState


def _render_disc_energy(cx: float, cy: float, r_norm: float, size: int = 64) -> torch.Tensor:
    cs = (torch.arange(size, dtype=torch.float32) + 0.5) / float(size)
    gy, gx = torch.meshgrid(cs, cs, indexing="ij")
    return (((gx - cx).square() + (gy - cy).square()) <= (r_norm**2)).float()


def _render_disc_rgb(cx: float, cy: float, r_norm: float, size: int = 64) -> torch.Tensor:
    disc = _render_disc_energy(cx, cy, r_norm, size=size)
    img = torch.full((3, size, size), 0.08)
    img[0] = torch.where(disc > 0.5, 0.92, img[0])
    img[1] = torch.where(disc > 0.5, 0.35, img[1])
    img[2] = torch.where(disc > 0.5, 0.20, img[2])
    return img


def test_subpixel_roi_accuracy_and_zone_bbox() -> None:
    """Subpixel ROI achieves <0.02 error (beating 1/8=0.125 grid) & respects zone_bbox."""
    for cx_gt, cy_gt, r_gt in [(0.312, 0.684, 0.095), (0.743, 0.271, 0.125)]:
        e = _render_disc_energy(cx_gt, cy_gt, r_gt, size=64)
        (cx, cy), r_est, bbox = extract_subpixel_roi(e)
        assert abs(cx - cx_gt) < 0.02 and abs(cy - cy_gt) < 0.02
        assert abs(r_est - r_gt) < 0.02
        assert bbox[0] < cx < bbox[2] and bbox[1] < cy < bbox[3]
    # Dual discs: zone_bbox isolates the dimmer left disc over the brighter right disc
    e_dual = 0.6 * _render_disc_energy(0.25, 0.30, 0.08) + 1.0 * _render_disc_energy(0.75, 0.70, 0.08)  # noqa: E501
    (cx_z, cy_z), _, _ = extract_subpixel_roi(e_dual, zone_bbox=[0.05, 0.10, 0.45, 0.50])
    assert abs(cx_z - 0.25) < 0.02 and abs(cy_z - 0.30) < 0.02


def test_biological_tau_divergence_and_looming_need_detail() -> None:
    """Looming disc matches analytical Z/v, raises looming_risk & triggers need_detail."""
    f = focal_norm(60.0)
    s_m, dt = 0.20, 1.0 / 30.0
    # Approaching Z(t) = 1.6 - 0.18*t -> at t=5, Z=0.70, discrete tau = 0.88/0.18 = 4.89
    tr = SpatialTracker()
    sp = {}
    for t in range(6):
        z_t = 1.6 - 0.18 * t
        r_t = (f * s_m) / (2.0 * z_t)
        sp = tr.update(_render_disc_energy(0.5, 0.5, r_t), {"fragility": 0.0}, dt_sec=dt)
    assert sp["depth_trend"] == "approaching"
    assert sp["tau_ttc_frames"] is not None and abs(sp["tau_ttc_frames"] - (0.88 / 0.18)) < 1.5
    assert sp["looming_risk"] > 0.0
    # Uncalibrated honesty: zero fabricated meters when metric_size_m is absent
    assert sp["metric_calibrated"] is False and sp["pos_3d_m"] is None
    assert sp["vel_3d_mps"] is None and sp["depth_std_m"] is None

    # Receding & steady trends
    rec = compute_tau_divergence(0.18, 0.14, dt)
    assert rec["depth_trend"] == "receding" and rec["tau_ttc_frames"] is None and rec["looming_risk"] == 0.0  # noqa: E501
    stdy = compute_tau_divergence(0.15, 0.1505, dt)
    assert stdy["depth_trend"] == "steady" and stdy["looming_risk"] == 0.0

    # Looming triggers need_detail: true inside StreamFilterState
    flt = StreamFilterState(torch.device("cpu"), backbone="visual_conv", offline=True)
    telem = {}
    for t in range(6):
        z_t = 1.6 - 0.18 * t
        r_t = (f * s_m) / (2.0 * z_t)
        telem = flt.process(_render_disc_rgb(0.5, 0.5, r_t), t, {"fragility": 0.5}, dt_sec=dt)
    assert telem["detail_request"]["need_detail"] is True
    assert flt.last_spatial["depth_trend"] == "approaching"
    assert flt.last_spatial["looming_risk"] > 0.0


def test_metric_anchored_3d_particle_fisher_and_occlusion_coasting() -> None:
    """LLM metric anchor tracks Z=2.0->1.0m (<15% err), shrinks std, and coasts cleanly."""
    f, s_m, fov, dt = focal_norm(60.0), 0.20, 60.0, 1.0 / 30.0
    prior = {"zones": [{"label": "mug", "metric_size_m": s_m, "fov_deg": fov}]}
    tr = SpatialTracker(num_particles=32, seed=7)
    stds: list[float] = []
    out = {}
    for t in range(11):
        z_gt = 2.0 - 0.10 * t  # 2.0m -> 1.0m
        r_t = (f * s_m) / (2.0 * z_gt)
        out = tr.update(_render_disc_energy(0.55, 0.45, r_t), prior, dt_sec=dt, occluded=False)
        stds.append(float(out["depth_std_m"]))
    assert out["metric_calibrated"] is True and out["anchor_label"] == "mug"
    assert abs(out["pos_3d_m"][2] - 1.0) / 1.0 < 0.15
    assert out["vel_3d_mps"][2] < 0.0
    assert stds[-1] < stds[0]
    assert out["ess"] > 0.0 and out["fisher_precision"] > 0.0

    # Occlusion coasting: 3 occluded frames advance smoothly along vz < 0 & grow depth_std_m
    z_pre, std_pre = float(out["pos_3d_m"][2]), float(out["depth_std_m"])
    occ = out
    for _ in range(3):
        occ = tr.update(torch.zeros(64, 64), prior, dt_sec=dt, occluded=True)
        assert all(math.isfinite(v) for v in occ["pos_3d_m"] + occ["vel_3d_mps"])
    assert occ["pos_3d_m"][2] < z_pre and occ["pos_3d_m"][2] >= 0.05
    assert float(occ["depth_std_m"]) > std_pre
    assert isinstance(Spatial3DParticleFilter(32, 1), Spatial3DParticleFilter)


def test_fail_closed_metric_size_and_fov_validation() -> None:
    """Invalid metric_size_m and fov_deg fail closed with explicit ValueError."""
    for bad_ms in (0.0, -1.0, float("nan"), 1e9, True):
        with pytest.raises(ValueError, match="metric_size_m"):
            parse_prior_zones([{"metric_size_m": bad_ms}])
    for bad_fov in (0.0, 1.0, 179.0, 180.0, float("nan"), False):
        with pytest.raises(ValueError, match="fov_deg"):
            parse_prior_zones([{"fov_deg": bad_fov}])
    ok = parse_prior_zones([{"label": "cup", "metric_size_m": 0.09, "fov_deg": 62.5}])
    assert ok[0]["metric_size_m"] == 0.09 and ok[0]["fov_deg"] == 62.5


def test_live_stream_media_analyzer_and_sympy_pinhole_proof(tmp_path: Path) -> None:
    """End-to-end LiveStreamEngine, analyze_media looming video & SymPy pinhole tau proof."""
    f, s_m = focal_norm(60.0), 0.20
    eng = LiveStreamEngine("push_buffer", backbone="visual_conv", offline=True)
    try:
        for t in range(5):
            r_t = (f * s_m) / (2.0 * (1.8 - 0.15 * t))
            eng.push_frame(_render_disc_rgb(0.5, 0.5, r_t))
            deadline = time.monotonic() + 2.0
            while eng.poll()["frames_processed"] < t + 1 and time.monotonic() < deadline:
                time.sleep(0.005)
        t0 = time.perf_counter()
        snap = eng.poll(physics_prior={"zones": [{"label": "ball", "metric_size_m": s_m, "fov_deg": 60.0}]})  # noqa: E501
        poll_ms = (time.perf_counter() - t0) * 1000.0
        assert poll_ms < 5.0 and "spatial_3d" in snap
        eng.push_frame(_render_disc_rgb(0.5, 0.5, (f * s_m) / (2.0 * 1.0)))
        deadline = time.monotonic() + 2.0
        while eng.poll()["frames_processed"] < 6 and time.monotonic() < deadline:
            time.sleep(0.005)
        snap2 = eng.poll()
        assert snap2["spatial_3d"]["metric_calibrated"] is True
        assert snap2["spatial_3d"]["pos_3d_m"] is not None
        assert snap2["latency_ms"] < 25.0
    finally:
        eng.stop()

    # End-to-end analyze_media on synthetic looming video (.pt)
    vid = torch.stack([_render_disc_rgb(0.5, 0.5, (f * s_m) / (2.0 * (1.6 - 0.18 * t))) for t in range(6)], dim=0)  # noqa: E501
    vpath = tmp_path / "looming.pt"
    torch.save(vid, vpath)
    res_m = analyze_media([str(vpath)], backbone="visual_conv", offline=True, physics_prior={"zones": [{"label": "ball", "metric_size_m": s_m, "fov_deg": 60.0}]})  # noqa: E501
    assert "spatial_3d" in res_m and res_m["spatial_3d"]["metric_calibrated"] is True
    assert res_m["spatial_3d"]["depth_trend"] == "approaching"
    assert res_m["spatial_3d"]["looming_risk"] > 0.0

    # SymPy formal theorem inside jepa_verify_formal
    sym = run_formal_checks(["sympy"])["checks"]["sympy"]
    assert sym["passed"] is True and sym["details"]["pinhole_tau_ttc_identity"] is True


def test_spatial_tracker_nonfinite_energy_and_none_metric_anchor() -> None:
    """Non-finite pixels are sanitized and explicit metric_size_m=None falls back cleanly."""
    e_bad = _render_disc_energy(0.42, 0.58, 0.10, size=64)
    e_bad[0, 0] = float("nan")
    e_bad[0, 1] = float("inf")
    e_bad[0, 2] = float("-inf")
    (cx, cy), r_est, bbox = extract_subpixel_roi(e_bad)
    assert all(math.isfinite(v) for v in (cx, cy, r_est, *bbox))
    assert abs(cx - 0.42) < 0.02 and abs(cy - 0.58) < 0.02

    # All-nonfinite energy map must not poison Spatial3DParticleFilter or last_roi
    tr = SpatialTracker(num_particles=32, seed=11)
    prior_m = {"zones": [{"label": "cup", "metric_size_m": 0.10, "fov_deg": 60.0}]}
    out1 = tr.update(e_bad, prior_m)
    assert all(math.isfinite(v) for v in (*out1["center_norm"], out1["radius_norm"], *out1["pos_3d_m"]))  # noqa: E501
    e_all_bad = torch.full((64, 64), float("nan"))
    e_all_bad[10, 10] = float("inf")
    out2 = tr.update(e_all_bad, prior_m)
    assert all(math.isfinite(v) for v in (*out2["center_norm"], out2["radius_norm"], *out2["roi_bbox"], *out2["pos_3d_m"]))  # noqa: E501
    assert tr.pf.particles is not None and torch.isfinite(tr.pf.particles).all()

    # Explicit metric_size_m=None falls back cleanly to uncalibrated mode without TypeError
    out_none = tr.update(
        _render_disc_energy(0.5, 0.5, 0.10),
        {"zones": [{"label": "unknown", "metric_size_m": None}]},
    )
    assert out_none["metric_calibrated"] is False and out_none["pos_3d_m"] is None
    assert out_none["vel_3d_mps"] is None and out_none["depth_std_m"] is None

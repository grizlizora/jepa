"""Air-gapped tests for real-format media analysis, LOO cuts/ramps & native sampling."""

from __future__ import annotations

from pathlib import Path

import torch

from jepa_core.live_qa import analyze_media, dispatch_command
from jepa_core.live_qa.daemon import DaemonState
from jepa_core.live_qa.media_features import loo_inliers
from jepa_core.live_qa.media_loader import load_media_frames_meta


def _write_ppm(path: Path, frame: torch.Tensor) -> None:
    rgb = (frame.clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(1, 2, 0).contiguous()
    header = f"P6\n{frame.size(2)} {frame.size(1)}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(rgb.reshape(-1).tolist()))


def _make_sequence(num_frames: int = 9, jump_idx: int = 6) -> list[torch.Tensor]:
    coords = torch.linspace(-1.0, 1.0, 48)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    frames: list[torch.Tensor] = []
    for t in range(num_frames):
        cx = -0.6 + 0.14 * (t * 9.0 / max(1, num_frames))
        cy = 0.0 if t != jump_idx else 0.75
        dist = ((gx - cx) ** 2 + (gy - cy) ** 2).sqrt()
        img = torch.full((3, 48, 48), 0.08)
        img[1] = torch.where(dist < 0.18, 0.9, img[1])
        if t == jump_idx:
            img[0] = 0.95
        frames.append(img)
    return frames


def test_analyze_media_ppm_and_pt_detects_abrupt_jump(tmp_path: Path) -> None:
    frames = _make_sequence(num_frames=9, jump_idx=6)
    ppm_dir = tmp_path / "frames"
    ppm_dir.mkdir()
    for idx, fr in enumerate(frames):
        _write_ppm(ppm_dir / f"f_{idx:02d}.ppm", fr)

    meta = load_media_frames_meta([str(ppm_dir)], torch.device("cpu"))
    seq64, orig_hw, src_n, samp_idx, seq224 = meta
    assert seq64.shape == (1, 9, 3, 64, 64) and seq224.shape == (1, 9, 3, 224, 224)
    assert orig_hw == [48, 48] and src_n == 9 and samp_idx == list(range(9))

    res = analyze_media([str(ppm_dir)], backbone="visual_conv", offline=True, prefer_device="cpu")
    assert res["backbone_used"] == "visual_conv"
    assert res["num_frames"] == 9 and res["source_num_frames"] == 9
    assert res["rankme_h"] > 1.5 and res["rollout_drift"] >= 0.0
    assert 6 in res["anomaly_frames"] and 6 in res["source_anomaly_frames"]

    pt_path = tmp_path / "clip.pt"
    torch.save(torch.stack(frames, dim=0), pt_path)
    st = DaemonState()
    rep = dispatch_command(
        st, {"cmd": "analyze-media", "args": {"paths": [str(pt_path)], "backbone": "auto"}}
    )
    assert rep["ok"] is True and rep["data"]["backbone_used"] in ("visual_conv", "dinov2-small")
    assert 6 in rep["data"]["source_anomaly_frames"]


def test_loo_cut_gradual_ramp_and_source_subsampling(tmp_path: Path) -> None:
    # 1. T=4 50/50 scene cut [A, A, B, B]
    a, b = torch.zeros(3, 48, 48), torch.zeros(3, 48, 48)
    a[1, 8:20, 8:20], b[0, 28:40, 28:40] = 0.9, 0.95
    p_cut = tmp_path / "cut4.pt"
    torch.save(torch.stack([a, a, b, b]), p_cut)
    r_cut = analyze_media([str(p_cut)], backbone="visual_conv", offline=True, prefer_device="cpu")
    assert 2 in r_cut["anomaly_frames"]

    # 2. Smooth gradual lighting ramp (no false anomaly, consistent max_sdf_score <= tau_max)
    base = torch.zeros(3, 48, 48)
    base[:, 10:30, 10:30] = 0.6
    base[1, 20:35, 20:35] = 0.9
    ramp = torch.stack([(base * (0.2 + 0.08 * t)).clamp(0.0, 1.0) for t in range(10)])
    p_ramp = tmp_path / "ramp10.pt"
    torch.save(ramp, p_ramp)
    r_ramp = analyze_media([str(p_ramp)], backbone="visual_conv", offline=True, prefer_device="cpu")
    assert r_ramp["anomaly_frames"] == []
    assert r_ramp["max_sdf_score"] <= r_ramp["tau_max"] + 1e-6

    # 3. T=40 long sequence subsampled to 32 preserving source frame 20
    p_40 = tmp_path / "long40.pt"
    torch.save(torch.stack(_make_sequence(num_frames=40, jump_idx=20)), p_40)
    r_40 = analyze_media([str(p_40)], backbone="visual_conv", offline=True, prefer_device="cpu")
    assert r_40["source_num_frames"] == 40 and r_40["num_frames"] == 32
    assert len(r_40["sampled_frame_indices"]) == 32
    assert 20 in r_40["source_anomaly_frames"]


def test_loo_inliers_weber_fechner_scale_invariance() -> None:
    normal = torch.tensor([0.003, 0.004, 0.008, 0.003])
    spike = torch.tensor([0.003, 0.004, 0.065, 0.003])
    exp_normal = torch.tensor([True, True, True, True])
    exp_spike = torch.tensor([True, True, False, True])

    for factor in (0.01, 1.0, 100.0):
        assert torch.equal(loo_inliers(normal * factor), exp_normal)
        assert torch.equal(loo_inliers(spike * factor), exp_spike)

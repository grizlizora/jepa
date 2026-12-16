"""Air-gapped tests for real-format media frame analysis & daemon analyze-media."""

from __future__ import annotations

from pathlib import Path

import torch

from jepa_core.live_qa import analyze_media, dispatch_command
from jepa_core.live_qa.daemon import DaemonState


def _write_ppm(path: Path, frame: torch.Tensor) -> None:
    rgb = (frame.clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(1, 2, 0).contiguous()
    header = f"P6\n{frame.size(2)} {frame.size(1)}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(rgb.reshape(-1).tolist()))


def _make_sequence(num_frames: int = 9, jump_idx: int = 6) -> list[torch.Tensor]:
    coords = torch.linspace(-1.0, 1.0, 48)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    frames: list[torch.Tensor] = []
    for t in range(num_frames):
        cx = -0.6 + 0.14 * t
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

    res = analyze_media([str(ppm_dir)], backbone="visual_conv", offline=True, prefer_device="cpu")
    assert res["backbone_used"] == "visual_conv"
    assert res["num_frames"] == 9
    assert res["resolution"] == [48, 48]
    assert res["rankme_h"] > 1.5 and res["rollout_drift"] >= 0.0
    assert 6 in res["anomaly_frames"]

    pt_path = tmp_path / "clip.pt"
    torch.save(torch.stack(frames, dim=0), pt_path)
    st = DaemonState()
    rep = dispatch_command(
        st, {"cmd": "analyze-media", "args": {"paths": [str(pt_path)], "backbone": "auto"}}
    )
    assert rep["ok"] is True
    assert rep["data"]["backbone_used"] == "visual_conv"
    assert 6 in rep["data"]["anomaly_frames"]

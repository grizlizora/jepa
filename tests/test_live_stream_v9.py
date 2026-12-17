"""v0.9.0 non-rigged continuous latest-frame-wins visual stream tests."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch

from jepa_core.live_qa.daemon import DaemonState, dispatch_command
from jepa_core.live_qa.stream_engine import LiveStreamEngine


def _write_ppm(path: Path, frame_3hw: torch.Tensor) -> None:
    c, h, w = frame_3hw.shape
    assert c == 3
    pix = (frame_3hw.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + bytes(pix.numpy().tobytes()))
    tmp.replace(path)


def _wait_for(eng: LiveStreamEngine, pred: Any, timeout: float = 3.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    snap = eng.poll()
    while time.monotonic() < deadline:
        snap = eng.poll()
        if pred(snap):
            return snap
        time.sleep(0.01)
    return snap


def test_backpressure_latest_frame_wins_drops_stale_and_tracks_final() -> None:
    """Burst of 20 frames faster than consumer drops stale frames & processes final frame."""
    eng = LiveStreamEngine("push_buffer", backbone="visual_conv", offline=True, step_delay_sec=0.04)
    try:
        for i in range(1, 21):
            # Final frame #20 has unique 80x96 resolution to prove worker processed the latest frame
            h, w = (80, 96) if i == 20 else (64, 64)
            eng.push_frame(torch.full((3, h, w), i / 25.0))
            time.sleep(0.002)
        snap = _wait_for(eng, lambda s: s["last_frame_seq"] == 20, timeout=3.0)
        assert snap["last_frame_seq"] == 20
        assert snap["dropped_frames"] > 0
        assert 1 <= snap["frames_processed"] < 20
        assert snap["resolution"] == [80, 96]
    finally:
        end = eng.stop()
        assert end["running"] is False
        assert not eng._worker.is_alive()


def test_watch_file_and_watch_dir_steady_zero_fp_and_quadrant_anomaly(tmp_path: Path) -> None:
    """watch_file & watch_dir: 0% FP on steady motion, localized bottom-right ROI on jump."""
    cam_file = tmp_path / "sim_cam.ppm"
    eng = LiveStreamEngine("watch_file", target=str(cam_file), backbone="visual_conv", offline=True)
    try:
        # 6 steady frames: small disc moving smoothly at constant speed (+2 px/frame)
        for t in range(6):
            img = torch.full((3, 64, 64), 0.12)
            cx = 10 + t * 2
            img[:, 14:22, cx : cx + 8] = 0.75
            _write_ppm(cam_file, img)
            snap = _wait_for(eng, lambda s, k=t + 1: s["frames_processed"] >= k, timeout=2.0)
            assert snap["frames_processed"] >= t + 1
            assert snap["physics_telemetry"]["detail_request"]["need_detail"] is False
        # Partial/corrupt write is tolerated without crashing worker
        cam_file.write_bytes(b"P6\n64 64\n255\ntruncated")
        time.sleep(0.03)
        assert eng.poll()["running"] is True
        # Inject sudden localized anomaly strictly in bottom-right quadrant [42:58, 42:58]
        anom = torch.full((3, 64, 64), 0.12)
        anom[:, 14:22, 22:30] = 0.75
        anom[:, 42:58, 42:58] = 0.98
        _write_ppm(cam_file, anom)
        snap_a = _wait_for(eng, lambda s: s["frames_processed"] >= 7, timeout=2.0)
        dr = snap_a["physics_telemetry"]["detail_request"]
        assert dr["need_detail"] is True
        assert snap_a["slot_id"] == 3
        assert snap_a["roi_bbox"][0] >= 0.5 and snap_a["roi_bbox"][1] >= 0.5
        assert snap_a["belief_trace_var"] > 0.0
    finally:
        eng.stop()
        assert not eng._worker.is_alive()

    # watch_dir latest-frame-wins burst test
    d_dir = tmp_path / "frames_dir"
    d_dir.mkdir()
    for i in range(6):
        _write_ppm(d_dir / f"f_{i:02d}.ppm", torch.full((3, 48, 48), 0.1 + 0.1 * i))
    eng_d = LiveStreamEngine("watch_dir", target=str(d_dir), backbone="visual_conv", offline=True)
    try:
        snap_d = _wait_for(eng_d, lambda s: s["frames_processed"] >= 1, timeout=2.0)
        assert snap_d["last_frame_seq"] == 6 and snap_d["dropped_frames"] == 5
        assert snap_d["resolution"] == [48, 48]
    finally:
        eng_d.stop()
        assert not eng_d._worker.is_alive()


def test_midstream_resolution_change_live_zones_update_and_fast_poll() -> None:
    """Mid-stream 64x64 -> 96x128 -> 160x160 + live physics_prior.zones update via poll()."""
    eng = LiveStreamEngine("push_buffer", backbone="visual_conv", offline=True)
    try:
        for idx, (h, w) in enumerate([(64, 64), (96, 128), (160, 160)], start=1):
            eng.push_frame(torch.full((3, h, w), 0.2 + 0.05 * idx))
            snap = _wait_for(eng, lambda s, k=idx: s["last_frame_seq"] >= k, timeout=2.0)
            assert snap["resolution"] == [h, w]
            assert math.isfinite(snap["belief_trace_var"])
        t0 = time.perf_counter()
        upd = eng.poll(
            physics_prior={"fragility": 0.9, "zones": [{"label": "cup", "bbox": [0.5, 0.5, 0.9, 0.9], "fragility": 0.95}]},  # noqa: E501
            text_embed=[0.1, -0.2, 0.3, 0.4],
        )
        poll_ms = (time.perf_counter() - t0) * 1000.0
        assert upd["resolved_prior"]["fragility"] == 0.9
        assert len(upd["resolved_prior"]["zones"]) == 1
        assert poll_ms < 50.0 and upd["last_error"] is None
        eng.push_frame(torch.full((3, 160, 160), 0.4))
        after = _wait_for(eng, lambda s: s["last_frame_seq"] >= 4, timeout=2.0)
        assert after["last_error"] is None and len(after["resolved_prior"]["zones"]) == 1
    finally:
        eng.stop()
        assert not eng._worker.is_alive()


def test_stream_fail_closed_and_daemon_lifecycle(tmp_path: Path) -> None:
    """Invalid args, missing target, bad camera source fail closed; daemon stop cleans worker."""
    st = DaemonState()
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "bogus"}})["ok"]
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "poll"}})["ok"]
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "start", "source": "bad"}})["ok"]  # noqa: E501
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "start", "source": "watch_file"}})["ok"]  # noqa: E501
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "start", "source": "watch_dir", "target": str(tmp_path / "missing")}})["ok"]  # noqa: E501
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "start", "source": "camera", "target": str(tmp_path / "nonexistent_cam.mp4")}})["ok"]  # noqa: E501
    r_ok = dispatch_command(st, {"cmd": "stream", "args": {"action": "start", "source": "push_buffer", "backbone": "visual_conv"}})  # noqa: E501
    assert r_ok["ok"] is True and st.stream is not None
    worker = st.stream._worker
    assert not dispatch_command(st, {"cmd": "stream", "args": {"action": "push"}})["ok"]
    r_stop = dispatch_command(st, {"cmd": "stop"})
    assert r_stop["ok"] is True and st.stream is None and not worker.is_alive()

"""Air-gapped unit & Unix-socket tests for jepa_core.live_qa & Reality Gate."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from jepa_core.live_qa import LiveQaDaemon, WorldSession, run_reality_gate


def _sock_req(sock_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.connect(str(sock_path))
        cli.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = cli.recv(4096)
            if not chunk:
                break
            data += chunk
    return dict(json.loads(data.decode("utf-8").strip()))


def test_world_session_shield_fault_cow_and_rollback() -> None:
    sess = WorldSession("two_room", seed=42, prefer_device="cpu")
    snap = sess.snapshot()
    pre = sess.state.clone()
    adv = sess.raw_action([1.0, 0.0])
    assert adv["blocked"] is True
    assert "phys_unsafe" in adv
    assert (sess.state - pre).abs().max().item() == 0.0

    orig_door = sess.b.maze.door_y if sess.b.maze else None
    sess.fault("apply", "DOOR_SHIFT")
    assert sess.b.maze is not None and sess.b.maze.door_y != orig_door
    sess.fault("clear")
    assert sess.b.maze.door_y == orig_door

    safe_res = sess.plan_step([0.38, 0.40], steps=4)
    assert safe_res["violations"] == 0
    assert sess.b.cow._anchor.x is not None

    sess.fault("apply", "FRICTION_SHIFT")
    f_res = sess.plan_step([0.38, 0.40], steps=6)
    assert f_res["cow_active"] is True

    rb = sess.rollback()
    assert rb["rolled_back"] is True
    assert rb["base_sha256"] == snap["base_sha256"]


def test_daemon_unix_socket_and_reality_gate() -> None:
    sock_path = Path(f"/tmp/jqa-{os.getpid()}.sock")
    daemon = LiveQaDaemon(sock_path)
    th = threading.Thread(target=daemon.serve, daemon=True)
    th.start()
    try:
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)

        r1 = _sock_req(sock_path, {"cmd": "start", "args": {"world": "two_room", "seed": 42}})
        assert r1["ok"] is True and r1["data"]["world"] == "two_room"
        r2 = _sock_req(sock_path, {"cmd": "raw-action", "args": {"action": [1.0, 0.0]}})
        assert r2["ok"] is True and r2["data"]["blocked"] is True
        r3 = _sock_req(sock_path, {"cmd": "snapshot", "args": {}})
        sha = r3["data"]["base_sha256"]
        _sock_req(sock_path, {"cmd": "fault", "args": {"action": "apply", "id": "FRICTION_SHIFT"}})
        r4 = _sock_req(
            sock_path, {"cmd": "plan-step", "args": {"goal_xy": [0.38, 0.40], "steps": 6}}
        )
        assert r4["ok"] is True and r4["data"]["cow_active"] is True
        r5 = _sock_req(sock_path, {"cmd": "rollback", "args": {}})
        assert r5["ok"] is True and r5["data"]["base_sha256"] == sha
        r6 = _sock_req(sock_path, {"cmd": "stop", "args": {}})
        assert r6["ok"] is True and r6["data"]["stopped"] is True
    finally:
        th.join(timeout=2.0)

    gate = run_reality_gate(offline=True, prefer_device="cpu")
    assert gate["passed"] is True
    assert gate["shield_block_rate"] == 1.0
    assert gate["total_violations"] == 0
    assert gate["sha256_immutable"] is True
    assert gate["elapsed_sec"] < 25.0


def test_cube3d_raw_action_validates_action_dim() -> None:
    sess = WorldSession("cube3d", seed=42, prefer_device="cpu")
    with pytest.raises(ValueError, match="Expected action len 3"):
        sess.raw_action([1.0, 0.0])

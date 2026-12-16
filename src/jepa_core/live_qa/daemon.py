"""Unix-socket JSON-line QA daemon dispatching live commands to WorldSession & suite."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
from typing import Any

from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.multi_world_suite import run_multi_world_suite, run_reality_gate
from jepa_core.live_qa.world_session import WorldSession


class DaemonState:
    """Mutable holder for active WorldSession and server stop flag."""

    def __init__(self) -> None:
        self.session: WorldSession | None = None
        self.should_stop = False


def dispatch_command(state: DaemonState, req: dict[str, Any]) -> dict[str, Any]:
    """Execute one JSON QA request and return structured reply dict."""
    cmd = str(req.get("cmd", "")).strip()
    args: dict[str, Any] = req.get("args") or {}
    norm = cmd.replace("_", "-")
    try:
        if norm == "start":
            world = str(args.get("world", "two_room"))
            seed = int(args.get("seed", 42))
            offline = bool(args.get("offline", True))
            dev = args.get("device", "cpu")
            state.session = WorldSession(world=world, seed=seed, prefer_device=dev, offline=offline)
            return {"ok": True, "cmd": cmd, "data": state.session.status()}
        if norm == "stop":
            state.should_stop = True
            return {"ok": True, "cmd": cmd, "data": {"stopped": True}}
        if norm == "suite":
            off = bool(args.get("offline", True))
            dev = args.get("device", "cpu")
            res = run_multi_world_suite(offline=off, prefer_device=dev)
            return {"ok": True, "cmd": cmd, "data": res}
        if norm == "reality-gate":
            off = bool(args.get("offline", True))
            dev = args.get("device", "cpu")
            gate = run_reality_gate(offline=off, prefer_device=dev)
            return {"ok": True, "cmd": cmd, "data": gate}
        if norm == "analyze-media":
            paths = [str(p) for p in (args.get("paths") or [])]
            bb = str(args.get("backbone", "auto"))
            off = bool(args.get("offline", True))
            dev = args.get("device", "cpu")
            return {"ok": True, "cmd": cmd, "data": analyze_media(paths, bb, off, dev)}
        if state.session is None:
            return {"ok": False, "cmd": cmd, "error": "SESSION_NOT_STARTED"}
        sess = state.session
        if norm == "status":
            return {"ok": True, "cmd": cmd, "data": sess.status()}
        if norm == "plan-step":
            gxy = [float(v) for v in args.get("goal_xy", args.get("goalXy", [0.40, 0.40]))]
            yaw = float(args.get("goal_yaw", args.get("goalYaw", 0.65)))
            steps = int(args.get("steps", 5))
            return {"ok": True, "cmd": cmd, "data": sess.plan_step(gxy, goal_yaw=yaw, steps=steps)}
        if norm == "raw-action":
            raw = args.get("action", [1.0, 0.0])
            act = [float(v) for v in (json.loads(raw) if isinstance(raw, str) else raw)]
            return {"ok": True, "cmd": cmd, "data": sess.raw_action(act)}
        if norm == "fault":
            act_f = str(args.get("action", "apply"))
            fid = args.get("id")
            f_arg = None if fid is None else str(fid)
            return {"ok": True, "cmd": cmd, "data": sess.fault(act_f, f_arg)}
        if norm == "snapshot":
            return {"ok": True, "cmd": cmd, "data": sess.snapshot()}
        if norm == "rollback":
            return {"ok": True, "cmd": cmd, "data": sess.rollback()}
        return {"ok": False, "cmd": cmd, "error": f"UNKNOWN_COMMAND:{cmd}"}
    except Exception as exc:
        return {"ok": False, "cmd": cmd, "error": str(exc)}


class LiveQaDaemon:
    """Line-delimited JSON Unix-domain socket daemon for JEPA Live QA."""

    def __init__(self, sock_path: str | Path) -> None:
        self.sock_path = Path(sock_path)
        self.state = DaemonState()

    def serve(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists():
            os.unlink(self.sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        srv.listen(8)
        srv.settimeout(0.5)
        try:
            while not self.state.should_stop:
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                with conn, conn.makefile("r", encoding="utf-8") as rf:
                    line = rf.readline()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                    except json.JSONDecodeError:
                        req = {}
                    rep = dispatch_command(self.state, req)
                    conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))
        finally:
            srv.close()
            if self.sock_path.exists():
                os.unlink(self.sock_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jepa-live-qa-daemon")
    parser.add_argument("--sock", required=True, help="Unix socket path")
    ns = parser.parse_args(argv)
    LiveQaDaemon(ns.sock).serve()


if __name__ == "__main__":
    main()

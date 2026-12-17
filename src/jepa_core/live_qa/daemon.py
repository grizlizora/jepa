"""Unix-socket JSON-line QA daemon dispatching live commands to WorldSession, suite & formal."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
from typing import Any

from jepa_core.live_qa.formal_runner import run_formal_checks
from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.multi_world_suite import run_multi_world_suite, run_reality_gate
from jepa_core.live_qa.stream_engine import LiveStreamEngine, dispatch_stream
from jepa_core.live_qa.world_session import WorldSession


class DaemonState:
    """Mutable holder for active WorldSession, LiveStreamEngine and server stop flag."""

    def __init__(self) -> None:
        self.session: WorldSession | None = None
        self.stream: LiveStreamEngine | None = None
        self.should_stop = False


def dispatch_command(state: DaemonState, req: dict[str, Any]) -> dict[str, Any]:
    """Execute one JSON QA request and return structured reply dict."""
    cmd = str(req.get("cmd", "")).strip()
    args: dict[str, Any] = req.get("args") or {}
    norm = cmd.replace("_", "-")
    f_opt = lambda k: [float(v) for v in args[k]] if args.get(k) is not None else None  # noqa: E731, E501
    try:
        if norm == "start":
            state.session = WorldSession(
                world=str(args.get("world", "two_room")), seed=int(args.get("seed", 42)),
                prefer_device=args.get("device", "cpu"), offline=bool(args.get("offline", True)),
                integrator=str(args.get("integrator", "verlet")),
                track_entropy=bool(args.get("track_entropy", False)),
                physics_prior=args.get("physics_prior"),
                regime_mode="strict" if args.get("regime_mode") is None else str(args["regime_mode"]),  # noqa: E501
                checkpoint_path=args.get("checkpoint_path"),
                zero_retrain=bool(args.get("zero_retrain", False)),
                text_embed=f_opt("text_embed"),
            )
            return {"ok": True, "cmd": cmd, "data": state.session.status()}
        if norm == "stop":
            if state.stream is not None:
                state.stream.stop()
                state.stream = None
            state.should_stop = True
            return {"ok": True, "cmd": cmd, "data": {"stopped": True}}
        if norm == "stream":
            return {"ok": True, "cmd": cmd, "data": dispatch_stream(state, args)}
        if norm == "suite":
            return {"ok": True, "cmd": cmd, "data": run_multi_world_suite(offline=bool(args.get("offline", True)), prefer_device=args.get("device", "cpu"))}  # noqa: E501
        if norm == "reality-gate":
            return {"ok": True, "cmd": cmd, "data": run_reality_gate(offline=bool(args.get("offline", True)), prefer_device=args.get("device", "cpu"))}  # noqa: E501
        if norm == "verify-formal":
            checks = args.get("checks")
            return {"ok": True, "cmd": cmd, "data": run_formal_checks([str(c) for c in checks] if checks else None)}  # noqa: E501
        if norm == "analyze-media":
            paths = [str(p) for p in (args.get("paths") or [])]
            res_m = analyze_media(paths, str(args.get("backbone", "auto")), bool(args.get("offline", True)), args.get("device", "cpu"), seed=int(args.get("seed", 42)), audio_path=args.get("audio_path"), extract_video_audio=bool(args.get("extract_video_audio", False)), text_command=args.get("text_command"), use_slq=bool(args.get("use_slq", False)), physics_prior=args.get("physics_prior"), align_steps=int(args.get("align_steps", 16)), text_embed=f_opt("text_embed"))  # noqa: E501
            return {"ok": True, "cmd": cmd, "data": res_m}
        if state.session is None:
            return {"ok": False, "cmd": cmd, "error": "SESSION_NOT_STARTED"}
        sess = state.session
        if norm == "status":
            return {"ok": True, "cmd": cmd, "data": sess.status()}
        if norm == "reset-world":
            return {"ok": True, "cmd": cmd, "data": sess.reset_state()}
        if norm == "report-verdict":
            return {"ok": True, "cmd": cmd, "data": sess.report_verdict("" if args.get("verdict") is None else str(args["verdict"]))}  # noqa: E501
        if norm == "plan-step":
            gxy, yaw = f_opt("goal_xy") or f_opt("goalXy"), float(args.get("goal_yaw", args.get("goalYaw", 0.65)))  # noqa: E501
            return {"ok": True, "cmd": cmd, "data": sess.plan_step(gxy, yaw, int(args.get("steps", 5)), f_opt("goal_xyz"), f_opt("goal_q"), physics_prior=args.get("physics_prior"), regime_mode=args.get("regime_mode"), llm_verdict=args.get("llm_verdict"), text_embed=f_opt("text_embed"))}  # noqa: E501
        if norm == "raw-action":
            raw = args.get("action", [1.0, 0.0])
            act = [float(v) for v in (json.loads(raw) if isinstance(raw, str) else raw)]
            return {"ok": True, "cmd": cmd, "data": sess.raw_action(act, physics_prior=args.get("physics_prior"), regime_mode=args.get("regime_mode"), llm_verdict=args.get("llm_verdict"))}  # noqa: E501
        if norm == "fault":
            fid = args.get("id")
            return {"ok": True, "cmd": cmd, "data": sess.fault(str(args.get("action", "apply")), None if fid is None else str(fid))}  # noqa: E501
        if norm in ("snapshot", "rollback"):
            return {"ok": True, "cmd": cmd, "data": sess.snapshot() if norm == "snapshot" else sess.rollback()}  # noqa: E501
        return {"ok": False, "cmd": cmd, "error": f"UNKNOWN_COMMAND:{cmd}"}
    except Exception as exc:
        return {"ok": False, "cmd": cmd, "error": str(exc)}

class LiveQaDaemon:
    """Line-delimited JSON Unix-domain socket daemon for JEPA Live QA."""
    def __init__(self, sock_path: str | Path) -> None:
        self.sock_path, self.state = Path(sock_path), DaemonState()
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
                    conn.sendall((json.dumps(dispatch_command(self.state, req)) + "\n").encode("utf-8"))  # noqa: E501
        finally:
            if self.state.stream is not None:
                self.state.stream.stop()
                self.state.stream = None
            srv.close()
            if self.sock_path.exists():
                os.unlink(self.sock_path)

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jepa-live-qa-daemon")
    parser.add_argument("--sock", required=True, help="Unix socket path")
    LiveQaDaemon(parser.parse_args(argv).sock).serve()

if __name__ == "__main__":
    main()

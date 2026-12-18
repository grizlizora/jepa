"""Continuous latest-frame-wins visual stream engine (1 background thread, <1 ms poll)."""

from __future__ import annotations

import threading
import time
from typing import Any

import torch

from jepa_core.contracts import get_device
from jepa_core.live_qa.stream_camera import create_frame_source
from jepa_core.live_qa.stream_sources import FrameSource, PushBufferSource
from jepa_core.live_qa.stream_step import StreamFilterState
from jepa_core.live_qa.symbiotic_bridge import encode_physics_prior

STREAM_ACTIONS = ("start", "poll", "push", "stop")


class LiveStreamEngine:
    """Single-worker continuous visual JEPA stream with strict latest-frame-wins mailbox."""

    def __init__(
        self, source: str, target: str | None = None, backbone: str = "auto",
        offline: bool = True, prefer_device: str | None = "cpu",
        physics_prior: str | dict[str, Any] | None = None,
        text_embed: list[float] | None = None, step_delay_sec: float = 0.0,
    ) -> None:
        if backbone not in ("auto", "dinov2", "visual_conv"):
            raise ValueError(f"INVALID_ARG:backbone:{backbone}")
        self.source_name, self.target, self.dev = source, target, get_device(prefer_device)
        self._step_delay = max(0.0, float(step_delay_sec))
        self._c_sem, self._resolved_prior = encode_physics_prior(physics_prior, 8, self.dev, text_embed)  # noqa: E501
        self._src: FrameSource = create_frame_source(source, target)  # type: ignore[assignment]
        self._flt = StreamFilterState(self.dev, backbone=backbone, offline=offline)
        self._lock, self._stop_ev = threading.Lock(), threading.Event()
        self._running, self._start_ts, self._last_ts = True, time.monotonic(), 0.0
        self._frames, self._dropped, self._seq, self._latency_ms, self._prior_ver, self._bvar = 0, 0, 0, 0.0, 0, 0.0  # noqa: E501
        self._resolution, self._backbone, self._slot, self._bbox, self._uniform = [0, 0], self._flt.backbone_used, self._flt.last_slot, list(self._flt.last_bbox), False  # noqa: E501
        self._last_error: str | None = None
        self._spatial, self._telem = dict(self._flt.last_spatial), self._flt.make_telemetry(self._resolved_prior)  # noqa: E501
        self._worker = threading.Thread(target=self._loop, name="jepa-stream-worker", daemon=True)
        self._worker.start()
    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                item = self._src.grab(self._stop_ev, timeout=0.05)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                self._stop_ev.wait(0.02)
                continue
            if item is None:
                continue
            frame, seq, dropped = item
            t0, now_pre = time.perf_counter(), time.monotonic()
            if self._step_delay > 0.0:
                self._stop_ev.wait(self._step_delay)
            with self._lock:
                prior_snap, next_idx, p_ver = dict(self._resolved_prior), self._frames, self._prior_ver  # noqa: E501
                dt_sec = max(1e-3, min(1.0, now_pre - self._last_ts)) if self._last_ts > 0.0 else (1.0 / 30.0)  # noqa: E501
            try:
                telem = self._flt.process(frame, next_idx, prior_snap, dt_sec=dt_sec)
                bvar = float(self._flt.bel.var.sum().item()) if self._flt.bel is not None else 0.0
                bb, sl, bx, uni, sp = self._flt.backbone_used, self._flt.last_slot, list(self._flt.last_bbox), self._flt.last_uniform, dict(self._flt.last_spatial)  # noqa: E501
                dt_ms, now = (time.perf_counter() - t0) * 1000.0, time.monotonic()
                with self._lock:
                    if self._prior_ver != p_ver:
                        telem = self._flt.make_telemetry(self._resolved_prior)
                    self._frames, self._dropped, self._seq = self._frames + 1, self._dropped + dropped, max(self._seq, seq)  # noqa: E501
                    self._latency_ms, self._last_ts, self._telem, self._last_error, self._spatial = dt_ms, now, telem, None, sp  # noqa: E501
                    self._resolution, self._bvar, self._backbone, self._slot, self._bbox, self._uniform = [int(frame.size(1)), int(frame.size(2))], bvar, bb, sl, bx, uni  # noqa: E501
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
        with self._lock:
            self._running = False
    def push_frame(self, frame: torch.Tensor) -> int:
        if not isinstance(self._src, PushBufferSource):
            raise ValueError("INVALID_ARG:push_requires_push_buffer")
        return self._src.push(frame)
    def push_path(self, path: str) -> int:
        if not isinstance(self._src, PushBufferSource):
            raise ValueError("INVALID_ARG:push_requires_push_buffer")
        return self._src.push_path(path)
    def poll(self, physics_prior: str | dict[str, Any] | None = None, text_embed: list[float] | None = None) -> dict[str, Any]:  # noqa: E501
        """Instant <1 ms telemetry snapshot with optional live physics_prior/zones update."""
        now = time.monotonic()
        with self._lock:
            if physics_prior is not None or text_embed is not None:
                p_in = self._resolved_prior if physics_prior is None else physics_prior
                self._c_sem, self._resolved_prior = encode_physics_prior(p_in, 8, self.dev, text_embed)  # noqa: E501
                self._prior_ver += 1
                self._telem = self._flt.make_telemetry(self._resolved_prior)
            elapsed, stale = max(now - self._start_ts, 1e-6), (0.0 if self._last_ts == 0.0 else max(0.0, now - self._last_ts))  # noqa: E501
            return {
                "running": bool(self._running and self._worker.is_alive()), "source": self.source_name, "target": self.target, "backbone_used": self._backbone,  # noqa: E501
                "frames_processed": self._frames, "dropped_frames": self._dropped, "last_frame_seq": self._seq, "fps_processed": round(self._frames / elapsed, 3),  # noqa: E501
                "latency_ms": round(self._latency_ms, 3), "stale_sec": round(stale, 4), "resolution": list(self._resolution), "belief_trace_var": self._bvar,  # noqa: E501
                "slot_id": self._slot, "roi_bbox": list(self._bbox), "uniform_shift": self._uniform, "resolved_prior": dict(self._resolved_prior),  # noqa: E501
                "spatial_3d": dict(self._spatial), "physics_telemetry": dict(self._telem), "last_error": self._last_error,  # noqa: E501
            }
    def stop(self) -> dict[str, Any]:
        self._stop_ev.set()
        self._src.close()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        with self._lock:
            self._running = False
        return {**self.poll(), "running": False}


def dispatch_stream(state: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Handle daemon 'stream' command (start/poll/push/stop) with fail-closed validation."""
    act = str(args.get("action", "")).strip()
    if act not in STREAM_ACTIONS:
        raise ValueError(f"INVALID_ARG:action:{act}")
    f_opt = lambda k: [float(v) for v in args[k]] if args.get(k) is not None else None  # noqa: E731
    if act == "start":
        if state.stream is not None:
            state.stream.stop()
        state.stream = LiveStreamEngine(str(args.get("source", "")), None if args.get("target") is None else str(args["target"]), str(args.get("backbone", "auto")), bool(args.get("offline", True)), args.get("device", "cpu"), args.get("physics_prior"), f_opt("text_embed"))  # noqa: E501
        return state.stream.poll()
    if state.stream is None:
        raise RuntimeError("STREAM_NOT_STARTED")
    if act == "poll":
        return state.stream.poll(args.get("physics_prior"), f_opt("text_embed"))
    if act == "push":
        p = args.get("path")
        if not isinstance(p, str) or not p.strip():
            raise ValueError("INVALID_ARG:path")
        seq = state.stream.push_path(p)
        return {**state.stream.poll(), "pushed_seq": seq}
    snap, state.stream = state.stream.stop(), None
    return snap

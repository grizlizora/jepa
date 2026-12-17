"""Live ffmpeg RGB camera/RTSP/MJPEG stream source with 1-slot mailbox and clean teardown."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

import torch

from jepa_core.live_qa.stream_sources import PushBufferSource


def _read_ppm_stream_frame(stream: object) -> torch.Tensor | None:
    hdr: list[bytes] = []
    read_fn = getattr(stream, "read", None)
    if read_fn is None:
        return None
    while len(hdr) < 4:
        tok = bytearray()
        while True:
            b = read_fn(1)
            if not b:
                return None
            if b == b"#":
                while b and b != b"\n":
                    b = read_fn(1)
                continue
            if b.isspace():
                if tok:
                    break
                continue
            tok.extend(b)
        hdr.append(bytes(tok))
    if hdr[0] != b"P6":
        return None
    w, h, mv = int(hdr[1]), int(hdr[2]), max(1, int(hdr[3]))
    need, buf = w * h * 3, bytearray()
    while len(buf) < need:
        chunk = read_fn(need - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return torch.frombuffer(buf, dtype=torch.uint8).reshape(h, w, 3).permute(2, 0, 1).float() / float(mv)  # noqa: E501


class CameraSource:
    """Live ffmpeg RGB capture drained into a 1-slot mailbox with guaranteed teardown."""

    def __init__(self, target: str) -> None:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("STREAM_SOURCE_UNAVAILABLE:ffmpeg_missing")
        if not target.strip():
            raise ValueError("INVALID_ARG:target")
        if target.startswith(("avfoundation:", "v4l2:", "lavfi:")):
            fmt, inp = target.split(":", 1)
            cmd = [ff, "-v", "error", "-f", fmt, "-i", inp, "-f", "image2pipe", "-vcodec", "ppm", "-"]  # noqa: E501
        else:
            cmd = [ff, "-v", "error", "-i", target, "-f", "image2pipe", "-vcodec", "ppm", "-"]
        self._mbox, self._stop = PushBufferSource(), threading.Event()
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            if self._mbox._seq > 0:
                break
            if self._proc.poll() is not None:
                self.close()
                raise RuntimeError(f"STREAM_SOURCE_UNAVAILABLE:ffmpeg_exit:{self._proc.returncode}")
            time.sleep(0.01)

    def _drain(self) -> None:
        while not self._stop.is_set() and self._proc.stdout is not None:
            frame = _read_ppm_stream_frame(self._proc.stdout)
            if frame is None:
                break
            self._mbox.push(frame)

    def grab(self, stop_event: threading.Event, timeout: float = 0.05) -> tuple[torch.Tensor, int, int] | None:  # noqa: E501
        return self._mbox.grab(stop_event, timeout=timeout)

    def close(self) -> None:
        self._stop.set()
        self._mbox.close()
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        if self._reader.is_alive():
            self._reader.join(timeout=1.0)
        if self._proc.stdout is not None:
            self._proc.stdout.close()


def create_frame_source(source: str, target: str | None = None) -> object:
    from jepa_core.live_qa.stream_sources import (
        STREAM_SOURCES,
        WatchDirSource,
        WatchFileSource,
    )

    if source not in STREAM_SOURCES:
        raise ValueError(f"INVALID_ARG:source:{source}")
    if source == "push_buffer":
        return PushBufferSource()
    if target is None or not str(target).strip():
        raise ValueError("INVALID_ARG:target")
    t_str = str(target)
    if source == "watch_file":
        return WatchFileSource(t_str)
    return WatchDirSource(t_str) if source == "watch_dir" else CameraSource(t_str)

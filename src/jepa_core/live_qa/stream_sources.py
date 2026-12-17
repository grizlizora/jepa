"""Pluggable fail-closed latest-frame sources (watch_file, watch_dir, push_buffer, camera)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

import torch

from jepa_core.live_qa.media_loader import IMAGE_EXTS, _load_image_file

STREAM_SOURCES = ("watch_file", "watch_dir", "push_buffer", "camera")


def load_single_frame(path: Path) -> torch.Tensor:
    """Decode one image or .pt frame into CPU float32 tensor [3, H, W] in [0, 1]."""
    if not path.exists() or path.is_dir():
        raise FileNotFoundError(f"Frame path not found: {path}")
    if path.suffix.lower() == ".pt":
        t = torch.load(path, map_location="cpu", weights_only=True).float()
        t = t.reshape(-1, *t.shape[-3:])[0] if t.ndim >= 4 else t
        if t.ndim != 3 or t.size(0) != 3:
            raise ValueError(f"Expected [3, H, W] frame tensor, got {tuple(t.shape)}")
        return t.clamp(0.0, 1.0)
    return _load_image_file(path).float().clamp(0.0, 1.0)


class FrameSource(Protocol):
    def grab(self, stop_event: threading.Event, timeout: float = 0.05) -> tuple[torch.Tensor, int, int] | None: ...  # noqa: E501
    def close(self) -> None: ...


class WatchFileSource:
    """Watch one file by (st_mtime_ns, st_size), tolerating partial writes without crashing."""

    def __init__(self, target: str) -> None:
        self.path = Path(target)
        if not target.strip() or self.path.is_dir():
            raise ValueError("INVALID_ARG:target")
        self._last_sig: tuple[int, int] | None = None
        self._seq, self._sleep = 0, 0.005

    def grab(self, stop_event: threading.Event, timeout: float = 0.05) -> tuple[torch.Tensor, int, int] | None:  # noqa: E501
        try:
            st = self.path.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
            if st.st_size > 0 and sig != self._last_sig:
                frame = load_single_frame(self.path)
                self._last_sig, self._seq, self._sleep = sig, self._seq + 1, 0.005
                return frame, self._seq, 0
        except Exception:
            pass
        stop_event.wait(min(self._sleep, timeout))
        self._sleep = min(0.05, self._sleep * 1.5)
        return None
    def close(self) -> None:
        return None

class WatchDirSource:
    """Watch a directory and emit ONLY the newest image file (latest-frame-wins)."""
    def __init__(self, target: str) -> None:
        self.root = Path(target)
        if not target.strip() or not self.root.exists() or not self.root.is_dir():
            raise ValueError("STREAM_SOURCE_UNAVAILABLE:watch_dir")
        self._last_key: tuple[int, str] | None = None
        self._seq, self._sleep = 0, 0.005
    def grab(self, stop_event: threading.Event, timeout: float = 0.05) -> tuple[torch.Tensor, int, int] | None:  # noqa: E501
        items: list[tuple[int, str, Path]] = []
        try:
            for p in self.root.iterdir():
                if p.suffix.lower() in IMAGE_EXTS or p.suffix.lower() == ".pt":
                    st = p.stat()
                    if st.st_size > 0:
                        items.append((int(st.st_mtime_ns), p.name, p))
        except Exception:
            items = []
        items.sort(key=lambda x: (x[0], x[1]))
        newer = [it for it in items if self._last_key is None or (it[0], it[1]) > self._last_key]
        if newer:
            mt, name, newest = newer[-1]
            try:
                frame = load_single_frame(newest)
                self._last_key, self._sleep, self._seq = (mt, name), 0.005, self._seq + len(newer)
                return frame, self._seq, max(0, len(newer) - 1)
            except Exception:
                pass
        stop_event.wait(min(self._sleep, timeout))
        self._sleep = min(0.05, self._sleep * 1.5)
        return None
    def close(self) -> None:
        return None

class PushBufferSource:
    """Thread-safe 1-slot latest-frame mailbox; overwriting an unread slot counts drops."""
    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._slot: tuple[torch.Tensor, int] | None = None
        self._seq, self._dropped, self._closed = 0, 0, False
    def push(self, frame: torch.Tensor) -> int:
        t = frame.detach().cpu().float()
        t = t[0] if t.ndim == 4 and t.size(0) == 1 else t
        if t.ndim != 3 or t.size(0) != 3:
            raise ValueError(f"Expected [3, H, W] frame tensor, got {tuple(t.shape)}")
        with self._cond:
            self._dropped += int(self._slot is not None)
            self._seq += 1
            self._slot = (t.clamp(0.0, 1.0), self._seq)
            self._cond.notify_all()
            return self._seq
    def push_path(self, path: str) -> int:
        if not path.strip():
            raise ValueError("INVALID_ARG:path")
        return self.push(load_single_frame(Path(path)))
    def grab(self, stop_event: threading.Event, timeout: float = 0.05) -> tuple[torch.Tensor, int, int] | None:  # noqa: E501
        with self._cond:
            if self._slot is None and not self._closed and not stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if self._slot is None:
                return None
            frame, seq, dropped = self._slot[0], self._slot[1], self._dropped
            self._slot, self._dropped = None, 0
            return frame, seq, dropped
    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

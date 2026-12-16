"""Local photo/video/tensor frame loading and optional DINOv2-small feature extraction."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".ppm"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _read_ppm(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    idx = 0
    tokens: list[str] = []
    while len(tokens) < 4:
        while idx < len(raw) and raw[idx : idx + 1].isspace():
            idx += 1
        if idx < len(raw) and raw[idx : idx + 1] == b"#":
            nl = raw.find(b"\n", idx)
            idx = len(raw) if nl < 0 else nl + 1
            continue
        start = idx
        while idx < len(raw) and not raw[idx : idx + 1].isspace():
            idx += 1
        tokens.append(raw[start:idx].decode("ascii"))
    if tokens[0] != "P6":
        raise ValueError(f"Unsupported PPM magic: {tokens[0]}")
    w, h, mv = int(tokens[1]), int(tokens[2]), int(tokens[3])
    pix = torch.frombuffer(bytearray(raw[idx + 1 : idx + 1 + w * h * 3]), dtype=torch.uint8)
    return pix.reshape(h, w, 3).permute(2, 0, 1).float() / float(max(1, mv))


def _load_image_file(path: Path) -> torch.Tensor:
    if path.suffix.lower() == ".ppm":
        return _read_ppm(path)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            raw = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
            return raw.reshape(rgb.height, rgb.width, 3).permute(2, 0, 1).float() / 255.0
    except ImportError:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("Install pillow or ffmpeg to load PNG/JPG files") from None
        cmd = [
            ff, "-v", "error", "-i", str(path),
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-",
        ]
        out = subprocess.check_output(cmd)
        tmp = torch.frombuffer(bytearray(out), dtype=torch.uint8)
        nl3 = out.find(b"\n", out.find(b"\n", out.find(b"\n") + 1) + 1)
        hdr = out[:nl3].decode("ascii").split()
        w, h = int(hdr[1]), int(hdr[2])
        return tmp[nl3 + 1 : nl3 + 1 + w * h * 3].reshape(h, w, 3).permute(2, 0, 1).float() / 255.0


def load_media_frames(paths: list[str], dev: torch.device) -> tuple[torch.Tensor, list[int]]:
    """Load local images/directory/video/.pt into ([1, T, 3, H', W'], [orig_h, orig_w])."""
    if not paths:
        raise ValueError("paths must be non-empty")
    tensors: list[torch.Tensor] = []
    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Media path not found: {p}")
        if p.is_dir():
            for child in sorted(c for c in p.iterdir() if c.suffix.lower() in IMAGE_EXTS):
                tensors.append(_load_image_file(child))
        elif p.suffix.lower() == ".pt":
            t_in = torch.load(p, map_location="cpu", weights_only=True)
            t_4d = t_in.reshape(-1, *t_in.shape[-3:])
            tensors.extend([t_4d[i].float() for i in range(t_4d.size(0))])
        elif p.suffix.lower() in VIDEO_EXTS:
            ff = shutil.which("ffmpeg")
            if ff is None:
                raise RuntimeError("ffmpeg required to decode video files")
            with tempfile.TemporaryDirectory() as td:
                cmd_v = [ff, "-v", "error", "-y", "-i", str(p), "-vf", "fps=4"]
                subprocess.run(cmd_v + [str(Path(td) / "%04d.ppm")], check=True)
                tensors.extend(_read_ppm(f) for f in sorted(Path(td).glob("*.ppm")))
        else:
            tensors.append(_load_image_file(p))
    if not tensors:
        raise ValueError("No valid frames decoded from paths")
    orig_hw = [int(tensors[0].size(1)), int(tensors[0].size(2))]
    rz = [
        F.interpolate(t.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False)[0]
        for t in tensors
    ]
    seq = torch.stack(rz, dim=0).unsqueeze(0).to(dev)  # [1, T, 3, 64, 64]
    while seq.size(1) < 3:
        seq = torch.cat([seq, seq[:, -1:]], dim=1)
    return seq, orig_hw


def extract_dinov2_features(frames: torch.Tensor, offline: bool) -> torch.Tensor | None:
    """Optionally extract [1, T, 384] DINOv2-small features if transformers cache exists."""
    try:
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=offline)
        mod = mod.to(frames.device).eval()
        imgs = [f.clamp(0.0, 1.0).cpu() for f in frames[0]]
        inp = proc(images=imgs, return_tensors="pt", do_rescale=False)
        with torch.no_grad():
            out = mod(pixel_values=inp["pixel_values"].to(frames.device))
        return out.last_hidden_state[:, 0].unsqueeze(0)
    except Exception:
        return None


class DinoTemporalNeck(nn.Module):
    """Project paired 2-frame DINOv2 features [1, T, 768] into (h, z=[q, p])."""

    def __init__(self, in_dim: int = 768, hid: int = 48, lat: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU())
        self.proj = nn.Linear(hid, lat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return h, self.proj(h)

"""Local photo/video/tensor frame decoder with native sampling & fine-zoom window loading."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".ppm"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _read_ppm(path: Path) -> torch.Tensor:
    raw, idx = path.read_bytes(), 0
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
            return torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).reshape(rgb.height, rgb.width, 3).permute(2, 0, 1).float() / 255.0  # noqa: E501
    except ImportError:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("Install pillow or ffmpeg to load PNG/JPG files") from None
        out = subprocess.check_output([ff, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"])  # noqa: E501
        tmp = torch.frombuffer(bytearray(out), dtype=torch.uint8)
        nl3 = out.find(b"\n", out.find(b"\n", out.find(b"\n") + 1) + 1)
        hdr = out[:nl3].decode("ascii").split()
        w, h = int(hdr[1]), int(hdr[2])
        return tmp[nl3 + 1 : nl3 + 1 + w * h * 3].reshape(h, w, 3).permute(2, 0, 1).float() / 255.0
def _resize_seq(tensors: list[torch.Tensor], size: int, dev: torch.device, min_frames: int = 3) -> torch.Tensor:  # noqa: E501
    rz = [F.interpolate(t.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False)[0] for t in tensors]  # noqa: E501
    seq = torch.stack(rz, dim=0).unsqueeze(0).to(dev)
    while seq.size(1) < min_frames:
        seq = torch.cat([seq, seq[:, -1:]], dim=1)
    return seq


def _decode_raw_frames(paths: list[str]) -> list[torch.Tensor]:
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
            t_4d = torch.load(p, map_location="cpu", weights_only=True)
            t_4d = t_4d.reshape(-1, *t_4d.shape[-3:])
            tensors.extend([t_4d[i].float() for i in range(t_4d.size(0))])
        elif p.suffix.lower() in VIDEO_EXTS:
            ff = shutil.which("ffmpeg")
            if ff is None:
                raise RuntimeError("ffmpeg required to decode video files")
            with tempfile.TemporaryDirectory() as td:
                cmd_v = [ff, "-v", "error", "-y", "-i", str(p), str(Path(td) / "%04d.ppm")]
                subprocess.run(cmd_v, check=True)
                tensors.extend(_read_ppm(f) for f in sorted(Path(td).glob("*.ppm")))
        else:
            tensors.append(_load_image_file(p))
    if not tensors:
        raise ValueError("No valid frames decoded from paths")
    return tensors


def load_media_frames_meta(
    paths: list[str], dev: torch.device, max_frames: int = 32, allow_single: bool = False,
) -> tuple[torch.Tensor, list[int], int, list[int], torch.Tensor]:
    """Decode native media frames into (seq_64, orig_hw, source_n, sampled_idx, seq_224)."""
    tensors = _decode_raw_frames(paths)
    src_n = len(tensors)
    idx = torch.linspace(0, src_n - 1, max_frames).round().long().tolist() if src_n > max_frames else list(range(src_n))  # noqa: E501
    sampled = [tensors[i] for i in idx]
    orig_hw = [int(sampled[0].size(1)), int(sampled[0].size(2))]
    min_fr = 1 if (allow_single and src_n == 1) else 3
    return _resize_seq(sampled, 64, dev, min_fr), orig_hw, src_n, idx, _resize_seq(sampled, 224, dev, min_fr)  # noqa: E501


def load_media_window(paths: list[str], start: int, end: int, dev: torch.device) -> torch.Tensor:
    """Decode only native frames in inclusive window [start, end] (windowed ffmpeg for video)."""
    s, e = max(0, start), max(0, end)
    if len(paths) == 1 and Path(paths[0]).suffix.lower() in VIDEO_EXTS:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("ffmpeg required to decode video files")
        with tempfile.TemporaryDirectory() as td:
            vf = f"select=between(n\\,{s}\\,{e})"
            cmd = [ff, "-v", "error", "-y", "-i", str(paths[0]), "-vf", vf, "-vsync", "0", str(Path(td) / "%04d.ppm")]  # noqa: E501
            subprocess.run(cmd, check=True)
            win = [_read_ppm(f) for f in sorted(Path(td).glob("*.ppm"))]
        if win:
            return _resize_seq(win, 64, dev, min_frames=2)
    tensors = _decode_raw_frames(paths)
    return _resize_seq(tensors[s : min(len(tensors) - 1, e) + 1], 64, dev, min_frames=2)


def load_media_frames(paths: list[str], dev: torch.device) -> tuple[torch.Tensor, list[int]]:
    seq_64, orig_hw, _, _, _ = load_media_frames_meta(paths, dev)
    return seq_64, orig_hw
def load_media_audio(audio_path: str, num_frames: int, dev: torch.device, n_mels: int = 32) -> torch.Tensor:  # noqa: E501
    from jepa_core.live_qa.audio_features import frame_aligned_log_mel, load_audio_waveform
    return frame_aligned_log_mel(load_audio_waveform(audio_path).to(dev), num_frames=num_frames, n_mels=n_mels)  # noqa: E501

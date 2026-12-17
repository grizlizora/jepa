"""Zero-dependency Audio (WAV/MP4 log-Mel) + Text Command multimodal JEPA encoders & fusion."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import torch
import torch.nn.functional as F

from jepa_core.live_qa.media_loader import VIDEO_EXTS
from jepa_core.models.multimodal_encoders import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
)

__all__ = [
    "AudioSpecEncoder",
    "MultimodalJepaFusion",
    "TextCommandEncoder",
    "frame_aligned_log_mel",
    "load_audio_waveform",
]


def load_audio_waveform(path: str | Path, target_sr: int = 16000) -> torch.Tensor:
    """Decode mono float32 waveform [-1, 1] from .wav (stdlib wave) or video (ffmpeg)."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        with wave.open(str(p), "rb") as wf:
            n_ch, sw, sr, n_fr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()  # noqa: E501
            raw = wf.readframes(n_fr)
        if sw == 2:
            vals = struct.unpack(f"<{len(raw) // 2}h", raw)
            wav = torch.tensor(vals, dtype=torch.float32) / 32768.0
        else:
            wav = (torch.tensor(list(raw), dtype=torch.float32) - 128.0) / 128.0
        wav = wav.view(-1, n_ch).mean(dim=-1)
        if sr != target_sr and wav.numel() > 1:
            new_len = max(2, int(round(wav.numel() * target_sr / sr)))
            wav = F.interpolate(wav[None, None], size=new_len, mode="linear", align_corners=False)[0, 0]  # noqa: E501
        return wav
    if p.suffix.lower() in VIDEO_EXTS and (ff := shutil.which("ffmpeg")):
        cmd = [ff, "-v", "error", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "-"]  # noqa: E501
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and len(res.stdout) >= 4:
            n_samp = len(res.stdout) // 4
            return torch.tensor(struct.unpack(f"<{n_samp}f", res.stdout[: n_samp * 4]))
    return torch.zeros(target_sr, dtype=torch.float32)


def _mel_filterbank(n_fft: int, n_mels: int, sr: int, device: torch.device) -> torch.Tensor:
    mels = torch.linspace(0.0, 2595.0 * math.log10(1.0 + (sr / 2.0) / 700.0), n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = ((n_fft + 1) * hz / sr).floor().long().tolist()
    fb = torch.zeros(n_mels, n_fft // 2 + 1, device=device)
    for m in range(n_mels):
        l_b, c_b, r_b = bins[m], bins[m + 1], bins[m + 2]
        if c_b > l_b:
            fb[m, l_b:c_b] = torch.linspace(0.0, 1.0, c_b - l_b, device=device)
        if r_b > c_b:
            fb[m, c_b:r_b] = torch.linspace(1.0, 0.0, r_b - c_b, device=device)
    return fb


def frame_aligned_log_mel(
    wav: torch.Tensor, num_frames: int, sr: int = 16000, n_mels: int = 32
) -> torch.Tensor:
    """Compute frame-aligned log-Mel spectrogram [1, T, n_mels] via torch.stft."""
    n_fft, w = 256, wav.float()
    w = F.pad(w, (0, n_fft - w.numel())) if w.numel() < n_fft else w
    hop = max(32, w.numel() // max(num_frames * 2, 4))
    spec = torch.stft(w, n_fft, hop, window=torch.hann_window(n_fft, device=w.device), return_complex=True)  # noqa: E501
    log_mel = torch.log((_mel_filterbank(n_fft, n_mels, sr, w.device) @ spec.abs().square()).clamp_min(1e-5))  # noqa: E501
    aligned = F.interpolate(log_mel.unsqueeze(0), size=num_frames, mode="linear", align_corners=False)  # noqa: E501
    return aligned.transpose(1, 2)

"""Zero-dependency Audio (WAV/MP4 log-Mel) + Text Command multimodal JEPA encoders & fusion."""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.live_qa.media_loader import VIDEO_EXTS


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


class AudioSpecEncoder(nn.Module):
    """2-frame temporal audio log-Mel encoder returning (h_a, z_a)."""

    def __init__(self, n_mels: int = 32, hidden_dim: int = 48, latent_dim: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_mels * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()  # noqa: E501
        )
        self.proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([torch.cat([mel[:, :1], mel[:, :-1]], dim=1), mel], dim=-1))
        return h, self.proj(h)


class TextCommandEncoder(nn.Module):
    """Deterministic zero-dependency hash-BoW text command encoder -> z_txt."""

    def __init__(self, vocab_dim: int = 64, latent_dim: int = 12) -> None:
        super().__init__()
        self.vocab_dim = vocab_dim
        self.net = nn.Sequential(nn.Linear(vocab_dim, 32), nn.SiLU(), nn.Linear(32, latent_dim))

    def encode_text(self, command: str, device: torch.device) -> torch.Tensor:
        vec = torch.zeros(1, self.vocab_dim, device=device)
        for tok in command.lower().split():
            idx = int(hashlib.blake2b(tok.encode(), digest_size=4).hexdigest(), 16) % self.vocab_dim
            vec[0, idx] += 1.0
        return self.net(vec / vec.norm().clamp_min(1.0))


class MultimodalJepaFusion(nn.Module):
    """Gated multimodal fusion of (z_vis, z_aud, z_txt) with cross-modal desync score."""

    def __init__(self, latent_dim: int = 12) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(latent_dim * 3, latent_dim), nn.Sigmoid())
        self.fuse = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim * 2), nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(
        self, z_vis: torch.Tensor, z_aud: torch.Tensor, z_txt: torch.Tensor
    ) -> torch.Tensor:
        zt = z_txt.unsqueeze(1).expand_as(z_vis) if z_txt.ndim == 2 else z_txt
        cat = torch.cat([z_vis, z_aud, zt], dim=-1)
        g = self.gate(cat)
        return g * z_vis + (1.0 - g) * z_aud + 0.25 * self.fuse(cat)

    @staticmethod
    def desync_scores(z_vis: torch.Tensor, z_aud: torch.Tensor) -> torch.Tensor:
        """Per-step audiovisual innovation mismatch |dv_norm - da_norm| [B, T-1]."""
        dv = (z_vis[:, 1:] - z_vis[:, :-1]).norm(dim=-1)
        da = (z_aud[:, 1:] - z_aud[:, :-1]).norm(dim=-1)
        dv_n = dv / dv.median(dim=-1, keepdim=True).values.clamp_min(1e-4)
        da_n = da / da.median(dim=-1, keepdim=True).values.clamp_min(1e-4)
        return (da_n - dv_n).abs()

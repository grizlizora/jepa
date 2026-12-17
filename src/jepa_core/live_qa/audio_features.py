"""Zero-dependency Audio (8/16/24/32-bit WAV & MP4 log-Mel) + Text encoders & fusion."""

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
    "load_audio_waveform_checked",
    "refine_audio_desync_sec",
]


def _decode_pcm_bytes(raw: bytes, sw: int) -> torch.Tensor:
    if sw == 1:
        return (torch.tensor(list(raw), dtype=torch.float32) - 128.0) / 128.0
    if sw == 2:
        n = len(raw) // 2
        return torch.tensor(struct.unpack(f"<{n}h", raw[: n * 2]), dtype=torch.float32) / 32768.0
    if sw == 3:
        n = len(raw) // 3
        vals = [int.from_bytes(raw[3 * i : 3 * i + 3], "little", signed=True) for i in range(n)]
        return torch.tensor(vals, dtype=torch.float32) / 8388608.0
    if sw == 4:
        n = len(raw) // 4
        return torch.tensor(struct.unpack(f"<{n}i", raw[: n * 4]), dtype=torch.float32) / 2147483648.0  # noqa: E501
    raise ValueError(f"Unsupported WAV sample width: {sw}")


def load_audio_waveform_checked(
    path: str | Path, target_sr: int = 16000,
) -> tuple[torch.Tensor, bool]:
    """Decode mono float32 waveform [-1, 1] returning (wav, audio_available)."""
    p = Path(path)
    if not p.exists():
        return torch.zeros(target_sr, dtype=torch.float32), False
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                n_ch, sw, sr, n_fr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()  # noqa: E501
                raw = wf.readframes(n_fr)
            wav = _decode_pcm_bytes(raw, sw).view(-1, max(1, n_ch)).mean(dim=-1)
            if wav.numel() == 0:
                return torch.zeros(target_sr, dtype=torch.float32), False
            if sr != target_sr and wav.numel() > 1:
                new_len = max(2, int(round(wav.numel() * target_sr / sr)))
                wav = F.interpolate(wav[None, None], size=new_len, mode="linear", align_corners=False)[0, 0]  # noqa: E501
            return wav, True
        except Exception:
            return torch.zeros(target_sr, dtype=torch.float32), False
    if p.suffix.lower() in VIDEO_EXTS and (ff := shutil.which("ffmpeg")):
        cmd = [ff, "-v", "error", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "-"]  # noqa: E501
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and len(res.stdout) >= 4:
            n_samp = len(res.stdout) // 4
            return torch.tensor(struct.unpack(f"<{n_samp}f", res.stdout[: n_samp * 4])), True
    return torch.zeros(target_sr, dtype=torch.float32), False


def load_audio_waveform(path: str | Path, target_sr: int = 16000) -> torch.Tensor:
    """Backward-compatible wrapper returning decoded waveform tensor."""
    return load_audio_waveform_checked(path, target_sr=target_sr)[0]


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
    """Compute SR-scaled (~16ms window) frame-aligned log-Mel [1, T, n_mels] via torch.stft."""
    n_fft = 1 << max(8, int(round(math.log2(max(sr, 4000) * 0.016))))
    w = wav.float()
    w = F.pad(w, (0, n_fft - w.numel())) if w.numel() < n_fft else w
    hop = max(max(1, n_fft // 4), w.numel() // max(num_frames * 2, 4))
    spec = torch.stft(w, n_fft, hop, window=torch.hann_window(n_fft, device=w.device), return_complex=True)  # noqa: E501
    log_mel = torch.log((_mel_filterbank(n_fft, n_mels, sr, w.device) @ spec.abs().square()).clamp_min(1e-5))  # noqa: E501
    aligned = F.interpolate(log_mel.unsqueeze(0), size=num_frames, mode="linear", align_corners=False)  # noqa: E501
    return aligned.transpose(1, 2)


def refine_audio_desync_sec(
    audio_path: str, peak_frame: int, num_frames: int, sr: int = 16000,
    zones: list[dict[str, object]] | None = None,
) -> float:
    """SR-scaled short-hop local STFT: computes spectral flux BEFORE applying temporal mask."""
    from jepa_core.live_qa.prior_zones import zone_audio_weights

    wav, _ = load_audio_waveform_checked(audio_path, target_sr=sr)
    n_fft = 1 << max(8, int(round(math.log2(max(sr, 4000) * 0.016))))
    hop, n_samp = max(1, n_fft // 4), max(1 << max(8, int(round(math.log2(max(sr, 4000) * 0.016)))), int(wav.numel()))  # noqa: E501
    t_center = (float(peak_frame) / float(max(1, num_frames))) * (n_samp / float(sr))
    s0, s1 = max(0, int((t_center - 0.5) * sr)), min(n_samp, int((t_center + 0.5) * sr))
    for z in zones or []:
        tr = z.get("time_range_sec")
        if isinstance(tr, (list, tuple)) and len(tr) == 2:
            s0, s1 = min(s0, max(0, int(float(tr[0]) * sr))), max(s1, min(n_samp, int(float(tr[1]) * sr)))  # noqa: E501
    seg = wav[s0:s1]
    seg = F.pad(seg, (0, n_fft - seg.numel())) if seg.numel() < n_fft else seg
    pw = torch.stft(seg, n_fft=n_fft, hop_length=hop, window=torch.hann_window(n_fft), return_complex=True).abs().square()  # noqa: E501
    f_w, t_w = zone_audio_weights(zones or [], sr, n_fft, s0, hop, pw.size(1), pw.device)  # type: ignore[arg-type]
    energy = (pw * f_w.unsqueeze(1)).mean(dim=0)
    flux = (torch.relu(energy[1:] - energy[:-1]) * t_w[1:]) if energy.numel() > 1 else energy * t_w
    idx = int(flux.argmax().item()) + (1 if energy.numel() > 1 else 0)
    return round(float(s0 + idx * hop) / float(sr), 4)

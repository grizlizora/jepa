"""Multimodal Audio + Text fusion diagnostics for analyze_media."""

from __future__ import annotations

from typing import Any

import torch

from jepa_core.eval import rankme
from jepa_core.live_qa.audio_features import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
)
from jepa_core.live_qa.media_loader import VIDEO_EXTS, load_media_audio


@torch.no_grad()
def run_multimodal_media(
    z_vis: torch.Tensor,
    paths: list[str],
    audio_path: str | None,
    extract_video_audio: bool,
    text_command: str | None,
    dev: torch.device,
) -> dict[str, Any]:
    """Compute audio/text fusion diagnostics when multimodal inputs are provided."""
    num_frames, lat = int(z_vis.size(1)), int(z_vis.size(-1))
    src_audio = audio_path
    if src_audio is None and extract_video_audio:
        for p in paths:
            if any(p.lower().endswith(ext) for ext in VIDEO_EXTS):
                src_audio = p
                break
    aud_enc = AudioSpecEncoder(n_mels=32, hidden_dim=32, latent_dim=lat).to(dev)
    txt_enc = TextCommandEncoder(vocab_dim=64, latent_dim=lat).to(dev)
    fusion = MultimodalJepaFusion(latent_dim=lat).to(dev)
    if src_audio is not None:
        mel = load_media_audio(src_audio, num_frames=num_frames, dev=dev, n_mels=32)
        _, z_aud = aud_enc(mel)
    else:
        z_aud = torch.zeros_like(z_vis)
    z_txt = txt_enc.encode_text(text_command or "", dev)
    z_fused = fusion(z_vis, z_aud, z_txt)
    desync = fusion.desync_scores(z_vis, z_aud)[0]
    return {
        "multimodal_fused": True,
        "desync_scores": [float(v) for v in desync.tolist()],
        "desync_peak_frame": int(desync.argmax().item()) + 1 if desync.numel() > 0 else 0,
        "rankme_audio": rankme(z_aud) if src_audio is not None else 0.0,
        "rankme_fused": rankme(z_fused),
        "text_command": text_command,
    }

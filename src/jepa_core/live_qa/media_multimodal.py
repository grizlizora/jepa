"""Online Cross-Modal JEPA alignment, text_embed & high-res audio desync forensics."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.eval import rankme
from jepa_core.live_qa.audio_features import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
    frame_aligned_log_mel,
    load_audio_waveform_checked,
)
from jepa_core.live_qa.media_coarse_fine import refine_audio_desync_sec
from jepa_core.live_qa.media_features import loo_inliers
from jepa_core.live_qa.media_loader import VIDEO_EXTS
from jepa_core.models.cross_modal_jepa import CrossModalJEPA


def run_multimodal_media(
    z_vis: torch.Tensor,
    paths: list[str],
    audio_path: str | None,
    extract_video_audio: bool,
    text_command: str | None,
    dev: torch.device,
    samp_idx: list[int] | None = None,
    align_steps: int = 16,
    text_embed: list[float] | None = None,
    zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Online cross-modal alignment (with 3-mod dropout) + verified audio & STFT desync."""
    num_frames, lat = int(z_vis.size(1)), int(z_vis.size(-1))
    src_audio = audio_path
    if src_audio is None and extract_video_audio:
        for p in paths:
            if any(p.lower().endswith(ext) for ext in VIDEO_EXTS):
                src_audio = p
                break
    audio_available, wav_t = False, None
    if src_audio is not None:
        wav_t, audio_available = load_audio_waveform_checked(src_audio)
    has_text = bool(text_command) or (text_embed is not None and len(text_embed) > 0)
    if not audio_available and not has_text:
        return {
            "multimodal_fused": False, "audio_available": False, "desync_scores": [],
            "desync_peak_frame": 0, "source_desync_peak_frame": 0,
            "rankme_audio": 0.0, "rankme_fused": rankme(z_vis), "text_command": text_command,
        }
    aud_enc = AudioSpecEncoder(n_mels=32, hidden_dim=32, latent_dim=lat).to(dev)
    emb_dim = len(text_embed) if text_embed else None
    txt_enc = TextCommandEncoder(vocab_dim=64, latent_dim=lat, embed_dim=emb_dim).to(dev)
    emb_t = torch.tensor([text_embed], device=dev, dtype=torch.float32) if text_embed else None
    fusion = MultimodalJepaFusion(latent_dim=lat).to(dev)
    cm_jepa = CrossModalJEPA(latent_dim=lat, hidden_dim=32).to(dev)
    zv_det = z_vis.detach()

    def _enc_txt() -> torch.Tensor:
        return txt_enc.encode_text(text_command or "", dev, text_embed=emb_t)

    if audio_available and wav_t is not None:
        mel = frame_aligned_log_mel(wav_t.to(dev), num_frames=num_frames, n_mels=32)
        with torch.no_grad():
            raw_da = (mel[0, 1:] - mel[0, :-1]).norm(dim=-1) if num_frames > 1 else torch.zeros(0, device=dev)  # noqa: E501
            inlier_frames = torch.cat([torch.ones(1, dtype=torch.bool, device=dev), loo_inliers(raw_da)]) if num_frames > 1 else torch.ones(1, dtype=torch.bool, device=dev)  # noqa: E501
        opt_params = list(aud_enc.parameters()) + list(cm_jepa.parameters()) + list(fusion.parameters())  # noqa: E501
        if has_text:
            opt_params = opt_params + list(txt_enc.parameters())
        opt = torch.optim.Adam(opt_params, lr=1e-2)
        drop_p = 0.25 if has_text else 0.0
        for _ in range(max(1, align_steps)):
            opt.zero_grad()
            _, za = aud_enc(mel)
            zv_in = zv_det[:, inlier_frames] if inlier_frames.sum() >= 2 else zv_det
            za_in = za[:, inlier_frames] if inlier_frames.sum() >= 2 else za
            mods: dict[str, torch.Tensor] = {"vision": zv_in, "audio": za_in}
            zt_in = _enc_txt()
            if has_text:
                mods["text"] = zt_in
            (cm_jepa.cross_modal_loss(mods, dropout_p=drop_p) + 0.25 * F.mse_loss(fusion(zv_in, za_in, zt_in), zv_in)).backward()  # noqa: E501
            opt.step()
        with torch.no_grad():
            _, z_aud = aud_enc(mel)
            desync = (cm_jepa.cross_modal_desync(zv_det, z_aud)[0][1:] + 0.5 * fusion.desync_scores(zv_det, z_aud)[0]) if num_frames > 1 else torch.zeros(0, device=dev)  # noqa: E501
    else:
        z_aud = torch.zeros_like(zv_det)
        if has_text:
            opt_t = torch.optim.Adam(list(txt_enc.parameters()) + list(fusion.parameters()) + list(cm_jepa.parameters()), lr=1e-2)  # noqa: E501
            for _ in range(max(1, align_steps)):
                opt_t.zero_grad()
                zt_in = _enc_txt()
                (cm_jepa.cross_modal_loss({"vision": zv_det, "text": zt_in}, dropout_p=0.0) + 0.25 * F.mse_loss(fusion(zv_det, z_aud, zt_in), zv_det)).backward()  # noqa: E501
                opt_t.step()
        with torch.no_grad():
            desync = torch.zeros(max(0, num_frames - 1), device=dev)
    with torch.no_grad():
        z_fused = fusion(zv_det, z_aud, _enc_txt())
        peak = int(desync.argmax().item()) + 1 if desync.numel() > 0 else 0
        src_peak = samp_idx[min(peak, len(samp_idx) - 1)] if samp_idx else peak
    out: dict[str, Any] = {
        "multimodal_fused": True, "audio_available": audio_available,
        "desync_scores": [float(v) for v in desync.tolist()], "desync_peak_frame": peak,
        "source_desync_peak_frame": src_peak, "rankme_audio": rankme(z_aud) if audio_available else 0.0,  # noqa: E501
        "rankme_fused": rankme(z_fused), "text_command": text_command,
    }
    if audio_available and src_audio is not None and desync.numel() > 0:
        out["refined_desync_sec"] = refine_audio_desync_sec(src_audio, peak, num_frames, zones=zones)  # noqa: E501
    if text_embed is not None:
        out["text_embed_dim"] = len(text_embed)
    return out

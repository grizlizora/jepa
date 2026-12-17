"""Online Cross-Modal JEPA alignment & desync forensics for analyze_media."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from jepa_core.eval import rankme
from jepa_core.live_qa.audio_features import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
)
from jepa_core.live_qa.media_features import loo_inliers
from jepa_core.live_qa.media_loader import VIDEO_EXTS, load_media_audio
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
) -> dict[str, Any]:
    """Online cross-modal alignment (P(z_vis->aud)) + native-frame desync mapping."""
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
    cm_jepa = CrossModalJEPA(latent_dim=lat, hidden_dim=32).to(dev)
    zv_det = z_vis.detach()
    if src_audio is not None:
        mel = load_media_audio(src_audio, num_frames=num_frames, dev=dev, n_mels=32)
        with torch.no_grad():
            raw_da = (mel[0, 1:] - mel[0, :-1]).norm(dim=-1)
            inlier_steps = loo_inliers(raw_da)
            inlier_frames = torch.cat([torch.ones(1, dtype=torch.bool, device=dev), inlier_steps])
        opt_params = list(aud_enc.parameters()) + list(cm_jepa.parameters()) + list(fusion.parameters())  # noqa: E501
        if text_command:
            opt_params = opt_params + list(txt_enc.parameters())
        opt = torch.optim.Adam(opt_params, lr=1e-2)
        for _ in range(max(1, align_steps)):
            opt.zero_grad()
            _, za = aud_enc(mel)
            zv_in = zv_det[:, inlier_frames] if inlier_frames.sum() >= 2 else zv_det
            za_in = za[:, inlier_frames] if inlier_frames.sum() >= 2 else za
            mods: dict[str, torch.Tensor] = {"vision": zv_in, "audio": za_in}
            zt_in = txt_enc.encode_text(text_command or "", dev)
            if text_command:
                mods["text"] = zt_in
            loss_cm = cm_jepa.cross_modal_loss(mods, dropout_p=0.0)
            loss_f = 0.25 * F.mse_loss(fusion(zv_in, za_in, zt_in), zv_in)
            (loss_cm + loss_f).backward()
            opt.step()
        with torch.no_grad():
            _, z_aud = aud_enc(mel)
            res_cm = cm_jepa.cross_modal_desync(zv_det, z_aud)[0]
            innov = fusion.desync_scores(zv_det, z_aud)[0]
            desync = res_cm[1:] + 0.5 * innov
    else:
        z_aud = torch.zeros_like(zv_det)
        if text_command:
            opt_t = torch.optim.Adam(
                list(txt_enc.parameters()) + list(fusion.parameters()) + list(cm_jepa.parameters()),
                lr=1e-2,
            )
            for _ in range(max(1, align_steps)):
                opt_t.zero_grad()
                zt_in = txt_enc.encode_text(text_command, dev)
                loss_t = cm_jepa.cross_modal_loss({"vision": zv_det, "text": zt_in}, dropout_p=0.0)
                (loss_t + 0.25 * F.mse_loss(fusion(zv_det, z_aud, zt_in), zv_det)).backward()
                opt_t.step()
        with torch.no_grad():
            desync = torch.zeros(max(0, num_frames - 1), device=dev)
    with torch.no_grad():
        z_txt = txt_enc.encode_text(text_command or "", dev)
        z_fused = fusion(zv_det, z_aud, z_txt)
        peak = int(desync.argmax().item()) + 1 if desync.numel() > 0 else 0
        src_peak = samp_idx[min(peak, len(samp_idx) - 1)] if samp_idx else peak
    return {
        "multimodal_fused": True,
        "desync_scores": [float(v) for v in desync.tolist()],
        "desync_peak_frame": peak,
        "source_desync_peak_frame": src_peak,
        "rankme_audio": rankme(z_aud) if src_audio is not None else 0.0,
        "rankme_fused": rankme(z_fused),
        "text_command": text_command,
    }

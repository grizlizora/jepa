"""Tests for Block 2.5 localized cross-modality physics_prior zones (3D, photo, audio)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest
import torch

from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.media_coarse_fine import refine_audio_desync_sec
from jepa_core.live_qa.prior_zones import eval_spatial_zones
from jepa_core.live_qa.symbiotic_bridge import effective_tau, encode_physics_prior


def _write_two_tone_wav(path: Path, sr: int = 16000) -> None:
    """Low 300Hz thump at t=0.35s + high 2800Hz glass clink at t=1.10s."""
    n = int(1.6 * sr)
    samples = []
    for i in range(n):
        t = i / float(sr)
        lo = 0.85 * math.sin(2.0 * math.pi * 300.0 * t) if 0.35 <= t < 0.45 else 0.0
        hi = 0.80 * math.sin(2.0 * math.pi * 2800.0 * t) if 1.10 <= t < 1.20 else 0.0
        val = max(-1.0, min(1.0, lo + hi + 0.01 * math.sin(2.0 * math.pi * 500.0 * t)))
        samples.append(int(round(val * 32767.0)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_localized_zones_3d_puddle_vs_dry_and_geometry_priors() -> None:
    prior = {
        "friction": 0.8,
        "fragility": 0.0,
        "zones": [
            {
                "label": "water_puddle",
                "center": [0.5, 0.5],
                "radius": 0.15,
                "friction": 0.08,
                "fragility": 0.9,
                "geometry": {"indent": 0.4, "tilt": -0.25, "curvature": 0.3, "asymmetry": 0.2},
            }
        ],
    }
    _, resolved = encode_physics_prior(prior, sem_dim=8)
    assert len(resolved["zones"]) == 1
    dev = torch.device("cpu")
    c_wet, eff_wet = eval_spatial_zones(torch.tensor([0.5, 0.5]), resolved, 8, dev)
    c_dry, eff_dry = eval_spatial_zones(torch.tensor([-0.6, -0.6]), resolved, 8, dev)
    # Puddle zone has low friction, high fragility & active geometry; dry floor stays untouched
    assert eff_wet["friction"] < 0.15 and eff_dry["friction"] > 0.75
    assert eff_wet["fragility"] > 0.85 and eff_dry["fragility"] < 0.05
    assert eff_wet["geometry"]["indent"] > 0.35 and abs(eff_dry["geometry"]["indent"]) < 1e-4
    assert float((c_wet - c_dry).norm().item()) > 0.5
    assert effective_tau(0.5, eff_wet) < effective_tau(0.5, eff_dry)

    # Coarse-to-fine precedence: finer zone overrides coarser parent regardless of input order
    z_coarse = {"label": "room", "center": [0.5, 0.5], "radius": 1.0, "friction": 0.9}
    z_fine = {"label": "ice_spot", "center": [0.5, 0.5], "radius": 0.12, "friction": 0.05}
    _, r_cf = encode_physics_prior({"friction": 0.5, "zones": [z_coarse, z_fine]}, sem_dim=8)
    _, r_fc = encode_physics_prior({"friction": 0.5, "zones": [z_fine, z_coarse]}, sem_dim=8)
    _, e_cf = eval_spatial_zones(torch.tensor([0.5, 0.5]), r_cf, 8, dev)
    _, e_fc = eval_spatial_zones(torch.tensor([0.5, 0.5]), r_fc, 8, dev)
    assert e_cf["friction"] < 0.15 and abs(e_cf["friction"] - e_fc["friction"]) < 1e-6

    # Invalid zone fields fail closed
    with pytest.raises(ValueError, match="INVALID_ARG:physics_prior:zones"):
        encode_physics_prior({"zones": [{"bbox": [0.8, 0.1, 0.2, 0.9]}]})
    with pytest.raises(ValueError, match="INVALID_ARG:physics_prior:zones"):
        encode_physics_prior({"zones": [{"center": [0.0, 0.0], "radius": -0.1}]})


def test_localized_zones_photo_bbox_and_audio_time_freq_focus(tmp_path: Path) -> None:
    # 1. Photo with two identical bright blobs: top-left [0..0.25] & bottom-right [0.75..1.0]
    img = torch.full((1, 3, 64, 64), 0.10)
    img[0, :, 4:14, 4:14] = 0.90
    img[0, :, 50:60, 50:60] = 0.90
    p_img = tmp_path / "two_objs.pt"
    torch.save(img, p_img)
    r_tl = analyze_media(
        [str(p_img)], backbone="visual_conv", offline=True, prefer_device="cpu",
        physics_prior={"zones": [{"label": "mug_tl", "bbox": [0.0, 0.0, 0.35, 0.35], "fragility": 0.9}]},  # noqa: E501
    )
    r_br = analyze_media(
        [str(p_img)], backbone="visual_conv", offline=True, prefer_device="cpu",
        physics_prior={"zones": [{"label": "mug_br", "bbox": [0.65, 0.65, 1.0, 1.0], "fragility": 0.9}]},  # noqa: E501
    )
    assert r_tl["roi_bbox"][2] <= 0.40 and r_tl["roi_bbox"][3] <= 0.40
    assert r_br["roi_bbox"][0] >= 0.60 and r_br["roi_bbox"][1] >= 0.60

    # 2. Audio with 300Hz thump at 0.35s & 2800Hz clink at 1.10s: band+time zone isolates 1.10s
    wav_p = tmp_path / "two_tone.wav"
    _write_two_tone_wav(wav_p)
    t_hi = refine_audio_desync_sec(
        str(wav_p), peak_frame=6, num_frames=16, sr=16000,
        zones=[{"label": "glass_clink", "time_range_sec": [0.8, 1.4], "freq_band_hz": [2000.0, 3500.0]}],  # noqa: E501
    )
    t_lo = refine_audio_desync_sec(
        str(wav_p), peak_frame=6, num_frames=16, sr=16000,
        zones=[{"label": "low_thump", "time_range_sec": [0.1, 0.7], "freq_band_hz": [100.0, 700.0]}],  # noqa: E501
    )
    assert 1.0 <= t_hi <= 1.25 and 0.25 <= t_lo <= 0.50

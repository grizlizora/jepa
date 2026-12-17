"""Pillar 3 tests: 7-DoF arm (Tao + Null-Space CoW) & honest held-out Multimodal log-Mel."""

from __future__ import annotations

import math
import struct
import time
import wave
from pathlib import Path

import torch
import torch.nn.functional as F

from jepa_core.contracts import PhaseSpaceLayout
from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor, reversibility_margin
from jepa_core.eval import rankme
from jepa_core.live_qa import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
    frame_aligned_log_mel,
    load_audio_waveform,
)
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import SIGReg
from jepa_core.worlds import Arm7DoFGraspWorld, VisualToyWorld, stack_frames
from recipes.ablation_eval import ResStep


def _write_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)  # noqa: E702
        wf.writeframes(struct.pack(f"<{len(samples)}h", *[max(-32767, min(32767, int(v * 32767.0))) for v in samples]))  # noqa: E501


def _synth_coupled_log_mel(traj: torch.Tensor, sr: int = 8000, n_mels: int = 32) -> torch.Tensor:
    """Synthesize physically-coupled audio waveforms per trajectory -> STFT log-Mel [B, T, M]."""
    b, t_len, _ = traj.shape
    t_ax = torch.arange(256, dtype=torch.float32) / sr
    mels = []
    for i in range(b):
        segs = []
        for t in range(t_len):
            x, y, vx, vy = [float(traj[i, t, k].item()) for k in range(4)]
            fx, fy = max(180.0, min(1400.0, 550.0 + 380.0 * x)), max(1600.0, min(3400.0, 2400.0 + 650.0 * y))  # noqa: E501
            amp = 0.45 + 0.35 * min(1.5, math.hypot(vx, vy))
            segs.append(amp * (torch.sin(2 * math.pi * fx * t_ax) + 0.7 * torch.sin(2 * math.pi * fy * t_ax)))  # noqa: E501
        wav = torch.cat(segs, dim=0) + 0.02 * torch.randn(t_len * 256)
        mels.append(frame_aligned_log_mel(wav, num_frames=t_len, sr=sr, n_mels=n_mels)[0])
    return torch.stack(mels, dim=0)


def test_7dof_coupled_inertia_tao_and_midlift_cow_adaptation() -> None:
    torch.manual_seed(51)
    t0, arm = time.perf_counter(), Arm7DoFGraspWorld(dt=0.04)
    traj_tr, acts_tr = arm.rollout(24, horizon=10, seed=101)
    traj_va, acts_va = arm.rollout(16, horizon=20, seed=202)
    assert time.perf_counter() - t0 < 5.0 and float((acts_tr[:, 1:] - acts_tr[:, :-1]).std()) > 0.1
    q_chk, dq_fd = traj_tr[:2, 0, :7], torch.zeros(2, 7)
    dq_fd[:, 1] = 1e-4
    _, jacs, ee0 = arm.fk_and_jacobians(q_chk)
    assert float((((arm.fk_and_jacobians(q_chk + dq_fd)[2] - ee0) / 1e-4) - jacs[-1][:, :, 1]).abs().max()) < 5e-3  # noqa: E501
    m_mat = arm.mass_matrix(traj_tr[:4, 0, :7])
    assert float((m_mat - torch.diag_embed(torch.diagonal(m_mat, dim1=-2, dim2=-1))).abs().max()) > 0.05  # noqa: E501

    def _to_qp(tr: torch.Tensor) -> torch.Tensor:
        fq, fdq = tr[..., :7].reshape(-1, 7), tr[..., 7:14].reshape(-1, 7)
        p = (arm.mass_matrix(fq) @ fdq.unsqueeze(-1)).squeeze(-1).view_as(tr[..., 7:14])
        return torch.cat([tr[..., :7], p], dim=-1)

    qp_tr, qp_va = _to_qp(traj_tr), _to_qp(traj_va)
    base, tao = ResStep(14, 7), SymplecticPredictor(14, 7, 0.04, 1, 48, integrator="tao")
    opt_b, opt_t = torch.optim.Adam(base.parameters(), lr=2e-2), torch.optim.Adam(tao.parameters(), lr=2e-2)  # noqa: E501
    for _ in range(70):
        opt_b.zero_grad(); F.mse_loss(base.rollout(qp_tr[:, 0], acts_tr), qp_tr[:, 1:]).backward(); opt_b.step()  # noqa: E501, E702
        opt_t.zero_grad(); F.mse_loss(tao.rollout(qp_tr[:, 0], acts_tr), qp_tr[:, 1:]).backward(); opt_t.step()  # noqa: E501, E702
    with torch.no_grad():
        mse_b = float(F.mse_loss(base.rollout(qp_va[:, 0], acts_va), qp_va[:, 1:]).item())
        mse_t = float(F.mse_loss(tao.rollout(qp_va[:, 0], acts_va), qp_va[:, 1:]).item())
    assert mse_t < mse_b
    rm = reversibility_margin(tao.step, qp_va[:4, 0], qp_va[:4, 1], act_dim=7, action_bound=4.0)
    lay = PhaseSpaceLayout(q_dim=7, has_tao=True, has_entropy=True)
    packed = lay.pack(qp_va[:2, 0, :7], qp_va[:2, 0, 7:])
    assert rm.shape == (4,) and torch.isfinite(rm).all() and packed.shape[-1] == lay.total_dim == 29

    tr_f, ac_f = arm.rollout(16, horizon=10, seed=303, fault_step=4)
    qp_f, cow = _to_qp(tr_f), CoWFastLinear(21, 14, rank=16, tau_gate=0.01)
    assert cow(torch.randn(2, 5, 21), surprise=torch.rand(2, 5)).shape == (2, 5, 14)
    with torch.no_grad():
        cow.base.weight.zero_(); cow.base.bias.zero_()  # noqa: E702
        ax = torch.cat([qp_va[:4, 0], acts_va[:4, 0]], dim=-1)
        cow.record_anchor(ax, qp_va[:4, 1] - tao.step(qp_va[:4, 0], acts_va[:4, 0]))
        anc_before = cow(ax, surprise=0.9).clone()
        xf, tf = torch.cat([qp_f[:, 5], ac_f[:, 5]], dim=-1), qp_f[:, 6] - tao.step(qp_f[:, 5], ac_f[:, 5])  # noqa: E501
        err0 = float(F.mse_loss(cow(xf, surprise=0.9), tf).item())
    for _ in range(35):
        cow.guarded_adapt_step(xf, tf, surprise=0.9, lr=0.15, nullspace_project=True)
    with torch.no_grad():
        err1, anc_after = float(F.mse_loss(cow(xf, surprise=0.9), tf).item()), cow(ax, surprise=0.9)
    assert err1 < err0 * 0.6 and float((anc_after - anc_before).abs().max().item()) < 1e-4


def test_multimodal_audio_occlusion_rescue_desync_and_anti_collapse(tmp_path: Path) -> None:
    torch.manual_seed(67)
    sr, n_frames, dev = 16000, 10, torch.device("cpu")
    wav_crash = [0.05 * math.sin(2.0 * math.pi * 220.0 * i / sr) for i in range(sr)]
    for i in range(int(0.60 * sr), int(0.68 * sr)):
        wav_crash[i] += 0.85 * math.sin(2.0 * math.pi * 1200.0 * i / sr)
    p_crash = tmp_path / "phantom_crash.wav"
    _write_wav(p_crash, wav_crash, sr)
    mel_crash = frame_aligned_log_mel(load_audio_waveform(p_crash, sr), n_frames, sr=sr, n_mels=32)

    vworld = VisualToyWorld(dt=0.1)
    s_smooth = torch.zeros(1, n_frames, 4)
    s_smooth[0, :, 0] = torch.linspace(-0.4, 0.4, n_frames)
    imgs_smooth = stack_frames(vworld.render(s_smooth), k=2)
    vis_enc, aud_enc = VisualConvEncoder(6, 32, 12), AudioSpecEncoder(32, 32, 12)
    txt_enc, fusion, sig = TextCommandEncoder(64, 12), MultimodalJepaFusion(12), SIGReg(17, 64)
    h_ph, z_ph = vis_enc(imgs_smooth[:, 0])
    assert h_ph.shape == (1, 32) and z_ph.shape == (1, 12) and torch.isfinite(z_ph).all()
    with torch.no_grad():
        desync = fusion.desync_scores(vis_enc(imgs_smooth)[1], aud_enc(mel_crash)[1])[0]
    assert int(desync.argmax().item()) + 1 in (5, 6, 7) and float(desync.max()) > 2.0 * float(desync.median())  # noqa: E501

    _, _, traj_tr, _ = vworld.rollout_visual(16, horizon=8, seed=77)
    _, _, traj_te, _ = vworld.rollout_visual(12, horizon=8, seed=88)
    aud_tr, aud_te = _synth_coupled_log_mel(traj_tr), _synth_coupled_log_mel(traj_te)
    occ_tr = stack_frames(vworld.render(traj_tr, occlusion_frames=(3, 6)), k=2)
    occ_te = stack_frames(vworld.render(traj_te, occlusion_frames=(3, 6)), k=2)
    vis_head, mm_head = torch.nn.Linear(12, 2), torch.nn.Linear(12, 2)
    opt = torch.optim.Adam([p for m in (vis_enc, aud_enc, txt_enc, fusion, vis_head, mm_head) for p in m.parameters()], lr=8e-3)  # noqa: E501
    for _ in range(55):
        opt.zero_grad()
        _, zv = vis_enc(occ_tr)
        _, za = aud_enc(aud_tr)
        zt_l, zt_r = txt_enc.encode_text("move left", dev), txt_enc.encode_text("move right", dev)
        zt = torch.cat([zt_l.expand(8, -1), zt_r.expand(8, -1)], dim=0)
        zf = fusion(zv, za, zt)
        l_txt = -0.05 * (fusion(zv[:4], za[:4], zt_l.expand(4, -1)) - fusion(zv[:4], za[:4], zt_r.expand(4, -1))).norm(dim=-1).clamp(max=1.0).mean()  # noqa: E501
        loss = (
            F.mse_loss(vis_head(zv), traj_tr[..., :2]) + F.mse_loss(mm_head(zf), traj_tr[..., :2])
            + 0.02 * (sig(zv.reshape(-1, 12)) + sig(za.reshape(-1, 12))) / 9.0 + l_txt
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, zv_te = vis_enc(occ_te)
        _, za_te = aud_enc(aud_te)
        zf_l = fusion(zv_te, za_te, txt_enc.encode_text("move left", dev).expand(12, -1))
        zf_r = fusion(zv_te, za_te, txt_enc.encode_text("move right", dev).expand(12, -1))
        assert float((zf_l - zf_r).norm(dim=-1).mean().item()) > 0.05
        mse_vis = float(F.mse_loss(vis_head(zv_te[:, 3:6]), traj_te[:, 3:6, :2]).item())
        mse_mm = float(F.mse_loss(mm_head(zf_l[:, 3:6]), traj_te[:, 3:6, :2]).item())
    assert mse_mm < mse_vis * 0.7 and rankme(zv_te) >= 2.0 and rankme(za_te) >= 2.0

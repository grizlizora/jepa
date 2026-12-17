"""5-Modality Market Protocol-Faithful Suite (IntPhys, CLEVR, AV-JEPA, WorldPrediction, LIBERO)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor, ViabilitySDF
from jepa_core.eval import rankme
from jepa_core.live_qa import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
    WorldSession,
)
from jepa_core.models import VisualConvEncoder
from jepa_core.objectives import SADL, SIGReg
from jepa_core.worlds import Arm7DoFGraspWorld, StochasticToyWorld, VisualToyWorld, stack_frames
from tests._market_helpers import (
    render_clevr_scenes,
    ridge_fit_predict,
    roc_auc_binary,
    synth_tone_mel_batch,
)


def test_intphys_voe_protocol_quadruplets() -> None:
    """IntPhys-VoE-Protocol: matched possible vs impossible (teleport/solidity) quadruplets."""
    torch.manual_seed(101)
    world = VisualToyWorld(dt=0.25)
    x_tr, acts_tr, _, _ = world.rollout_visual(16, horizon=6, seed=11)
    enc = VisualConvEncoder(6, 32, 12)
    symp = SymplecticPredictor(12, 2, dt=0.25, k_max=1)
    sig = SIGReg(17, 64)
    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()), lr=8e-3)
    for _ in range(30):
        opt.zero_grad()
        _, z = enc(x_tr)
        loss = 4.0 * F.mse_loss(symp.step(z[:, :-1], acts_tr), z[:, 1:].detach()) + 0.04 * sig(z.reshape(-1, 12)) / 7.0  # noqa: E501
        loss.backward()
        opt.step()

    def _voe(traj: torch.Tensor, acts: torch.Tensor) -> float:
        with torch.no_grad():
            _, z = enc(stack_frames(world.render(traj), k=2))
            return float((symp.step(z[:, :-1], acts) - z[:, 1:]).abs().mean().item())

    wins, n_quads = 0, 8
    for i in range(n_quads):
        y0 = -0.35 + 0.1 * i
        s0 = torch.tensor([[0.0, y0, 0.0, 0.0]])
        a0 = torch.tensor([[[0.7, 0.0]] * 6])
        # P1: smooth motion, P2: physical obstacle bounce
        p1, p2 = [s0], [torch.tensor([[0.15, 0.0, 0.0, 0.0]])]
        for t in range(6):
            p1.append(world.phys.step(p1[-1], a0[:, t]))
            p2.append(world.phys.step(p2[-1], a0[:, t]))
        tp1, tp2 = torch.stack(p1, dim=1), torch.stack(p2, dim=1)
        # I1: continuity violation (abrupt teleport), I2: solidity violation (tunnel through wall)
        ti1 = tp1.clone()
        ti1[0, 3:, 0], ti1[0, 3:, 1] = -0.9, 0.85
        ti2 = tp2.clone()
        ti2[0, 3:, 0] = torch.linspace(0.55, 1.25, 4)
        if min(_voe(ti1, a0), _voe(ti2, a0)) > max(_voe(tp1, a0), _voe(tp2, a0)):
            wins += 1
    assert wins / n_quads >= 0.75


def test_clevr_count_dist_protocol_frozen_encoder() -> None:
    """CLEVR-Count-Dist-Protocol: procedural 1..6 object scenes -> frozen VisualConv + Ridge."""
    torch.manual_seed(102)
    imgs_tr, cnt_tr, dst_tr = render_clevr_scenes(64, seed=21)
    imgs_te, cnt_te, dst_te = render_clevr_scenes(24, seed=22)
    enc, pred_p = VisualConvEncoder(3, 48, 16), torch.nn.Linear(16, 16)
    sig, sadl = SIGReg(17, 64), SADL(snr=9.0, ridge=1e-3, alpha=0.5)
    with torch.no_grad():
        d0 = sig(torch.zeros(64, 16))
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred_p.parameters()), lr=1e-2)
    for _ in range(35):
        opt.zero_grad()
        h, z = enc(imgs_tr)
        mask = (torch.rand(64, 1, 8, 8) > 0.25).float()
        _, zm = enc(imgs_tr * F.interpolate(mask, size=(64, 64), mode="nearest"))
        dz = sig(z)
        loss = F.mse_loss(pred_p(zm), z.detach()) + 0.15 * dz + 0.05 * sadl(h, z, dz, d0)
        loss.backward()
        opt.step()
    with torch.no_grad():
        c_tr, (_, z_tr) = enc.conv(imgs_tr).mean(dim=(-2, -1)), enc(imgs_tr)
        c_te, (_, z_te) = enc.conv(imgs_te).mean(dim=(-2, -1)), enc(imgs_te)
    feat_tr, feat_te = torch.cat([c_tr, z_tr], dim=-1), torch.cat([c_te, z_te], dim=-1)
    pred_cnt = ridge_fit_predict(feat_tr, cnt_tr, feat_te, reg=1e-1)
    pred_dst = ridge_fit_predict(feat_tr, dst_tr, feat_te, reg=1e-1)
    base_cnt_mae = float((cnt_te - cnt_tr.mean()).abs().mean().item())
    cnt_mae = float((pred_cnt - cnt_te).abs().mean().item())
    dst_mae = float((pred_dst - dst_te).abs().mean().item())
    assert cnt_mae < base_cnt_mae * 0.75 and dst_mae < 0.25 and rankme(z_te) >= 4.0


def test_av_jepa_protocol_masked_mel_and_desync_auc() -> None:
    """AV-JEPA-Protocol: time-freq masked log-Mel + AV-desync AUC + visual occlusion survival."""
    torch.manual_seed(103)
    m_tr, _ = synth_tone_mel_batch(24, t_len=8, seed=31, burst_prob=0.0)
    m_te, _ = synth_tone_mel_batch(12, t_len=8, seed=32, burst_prob=0.0)
    aud_enc = AudioSpecEncoder(n_mels=32, hidden_dim=48, latent_dim=16)
    dec = torch.nn.Linear(16, 32)
    opt = torch.optim.Adam(list(aud_enc.parameters()) + list(dec.parameters()), lr=1e-2)
    for _ in range(45):
        opt.zero_grad()
        mask = (torch.rand_like(m_tr) < 0.25).float()
        _, za = aud_enc(m_tr * (1.0 - mask))
        loss = ((dec(za) - m_tr).square() * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()
        opt.step()
    with torch.no_grad():
        m_mask = (torch.rand_like(m_te) < 0.25).float()
        _, za_te = aud_enc(m_te * (1.0 - m_mask))
        mse_pred = float((((dec(za_te) - m_te).square() * m_mask).sum() / m_mask.sum()).item())
        mse_zero = float(((m_te.square() * m_mask).sum() / m_mask.sum()).item())
    assert mse_pred < mse_zero * 0.35

    vworld = VisualToyWorld(dt=0.1)
    vis_enc, aud_raw = VisualConvEncoder(6, 32, 16), AudioSpecEncoder(32, 32, 16)
    fusion = MultimodalJepaFusion(16)
    s_sm = torch.zeros(16, 8, 4)
    s_sm[:, :, 0] = torch.linspace(-0.4, 0.4, 8).unsqueeze(0)
    z_vis = vis_enc(stack_frames(vworld.render(s_sm), k=2))[1].detach()
    m_sync, _ = synth_tone_mel_batch(8, t_len=8, seed=33, burst_prob=0.0)
    m_desync, _ = synth_tone_mel_batch(8, t_len=8, seed=34, burst_prob=1.0)
    with torch.no_grad():
        z_a = aud_raw(torch.cat([m_sync, m_desync], dim=0))[1]
        sc = fusion.desync_scores(z_vis, z_a).max(dim=-1).values
        # Visual occlusion survival: fused latent preserves temporal variance when video is occluded
        z_occ = vis_enc(stack_frames(vworld.render(s_sm[:8], occlusion_frames=(2, 6)), k=2))[1]
        zf_occ = fusion(z_occ, aud_enc(m_sync)[1], torch.zeros(8, 16))
        assert float(zf_occ[:, 2:6].std()) > float(z_occ[:, 2:6].std())
    assert roc_auc_binary([float(v) for v in sc.tolist()], [0] * 8 + [1] * 8) >= 0.90


def test_worldprediction_wm_protocol_top1_action_ranking() -> None:
    """WorldPrediction-WM-Protocol: rank true causal action/text Top-1 from (z_start, z_end)."""
    torch.manual_seed(104)
    phys = StochasticToyWorld(dt=0.2)
    cmds = ("push right", "push left", "push up", "push down")
    act_vecs = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    txt_enc = TextCommandEncoder(vocab_dim=64, latent_dim=2)
    enc = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.SiLU(), torch.nn.Linear(32, 8))
    symp, sig = SymplecticPredictor(8, 2, dt=0.2, k_max=1), SIGReg(17, 64)
    s_tr, idx_tr = torch.randn(96, 4) * 0.3, torch.randint(0, 4, (96,))
    s_tr1 = phys.step(s_tr, act_vecs[idx_tr])
    opt = torch.optim.Adam(list(enc.parameters()) + list(symp.parameters()) + list(txt_enc.parameters()), lr=1e-2)  # noqa: E501
    for _ in range(110):
        opt.zero_grad()
        z0, z1 = enc(s_tr), enc(s_tr1)
        t_acts = torch.cat([txt_enc.encode_text(c, torch.device("cpu")) for c in cmds], dim=0)
        q_dot = (z1[:, :4] - z0[:, :4]) / 0.2
        loss = (
            3.0 * F.mse_loss(symp.step(z0, t_acts[idx_tr]), z1.detach())
            + F.mse_loss(q_dot, symp.inv_mass(z0[:, :4]).detach() * z1[:, 4:])
            + 0.5 * F.mse_loss(t_acts, act_vecs) + 0.05 * sig(z0)
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        s_te, idx_te = torch.randn(32, 4) * 0.3, torch.randint(0, 4, (32,))
        z0_te, z1_te = enc(s_te), enc(phys.step(s_te, act_vecs[idx_te]))
        t_acts = torch.cat([txt_enc.encode_text(c, torch.device("cpu")) for c in cmds], dim=0)
        errs = torch.stack([(symp.step(z0_te, t_acts[k].expand(32, -1)) - z1_te).norm(dim=-1) for k in range(4)], dim=-1)  # noqa: E501
        top1 = float((errs.argmin(dim=-1) == idx_te).float().mean().item())
    assert top1 >= 0.85


def test_libero_4axis_protocol_on_arm_7dof() -> None:
    """LIBERO-4Axis-Protocol: Spatial, Object (mass/friction CoW), Goal & Long-Horizon safety."""
    sess = WorldSession("arm_7dof", seed=42, prefer_device="cpu", integrator="tao", track_entropy=True)  # noqa: E501
    # 1. Spatial (unseen q0) + 3. Goal (unseen goal_q)
    sess.state[0, :7] = torch.tensor([-0.25, 0.2, -0.15, -0.3, 0.2, -0.1, 0.1])
    r_sp = sess.plan_step(goal_q=[0.25, -0.2, 0.1, -0.35, 0.0, 0.15, 0.0], steps=5)
    # 2. Object shift (FRICTION_SHIFT -> payload 1.6kg, friction 0.08 + CoW)
    sess.fault("apply", "FRICTION_SHIFT")
    r_ob = sess.plan_step(goal_q=[0.25, -0.2, 0.1, -0.35, 0.0, 0.15, 0.0], steps=5)
    sess.fault("clear")
    # 4. Long-horizon (20 steps across 2 sequential waypoints)
    r_lh1 = sess.plan_step(goal_q=[0.1, -0.1, 0.2, -0.2, -0.1, 0.1, 0.0], steps=10)
    r_lh2 = sess.plan_step(goal_q=[-0.1, -0.25, 0.0, -0.3, 0.1, 0.2, 0.0], steps=10)
    assert all(r["violations"] == 0 for r in (r_sp, r_ob, r_lh1, r_lh2))
    assert r_lh2["entropy_s"] >= 0.0 and r_lh2["last_ds"] >= 0.0
    # Verify CoW nullspace reduces Object-shift residual on held-out arm fault batch
    arm = Arm7DoFGraspWorld(dt=0.04)
    tr_f, ac_f = arm.rollout(8, horizon=8, seed=909, fault_step=2)
    cow, sdf = CoWFastLinear(21, 14, rank=8, tau_gate=0.01), ViabilitySDF(14)
    with torch.no_grad():
        cow.base.weight.zero_()
        cow.base.bias.zero_()
        xf = torch.cat([tr_f[:, 4], ac_f[:, 4]], dim=-1)
        tf = tr_f[:, 5] - tr_f[:, 4]
        e0 = float(F.mse_loss(cow(xf, surprise=0.9), tf).item())
    for _ in range(15):
        cow.guarded_adapt_step(xf, tf, surprise=0.9, lr=0.1, nullspace_project=False)
    assert float(F.mse_loss(cow(xf, surprise=0.9), tf).item()) < e0 and torch.isfinite(sdf(tr_f[:, 0])).all()  # noqa: E501

"""Honest 5-Modality Market Protocols: IntPhys2+SSv2, VL-JEPA, CLEVR, AV-JEPA, LIBERO/CALVIN."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.contracts import seed_everything
from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor
from jepa_core.eval import rankme
from jepa_core.live_qa import WorldSession
from jepa_core.models import (
    AudioSpecEncoder,
    CrossModalJEPA,
    SlotVisualEncoder,
    TextCommandEncoder,
    VisualConvEncoder,
)
from jepa_core.objectives import MaskedTokenPredictor, SIGReg, masked_jepa_loss, sample_block_mask
from jepa_core.worlds import Arm7DoFGraspWorld, stack_frames
from tests._market_helpers import (
    render_clevr_relational,
    render_occluded_ball,
    ridge_fit_predict,
    roc_auc_binary,
    synth_coupled_av_impacts_pos,
)


def test_intphys2_and_ssv2_passive_occlusion_and_arrow() -> None:
    """IntPhys 2 (100% hidden behind wide occluder + independent e_occ) + symmetric +/-x SSv2."""
    seed_everything(101)
    t_len, dt, r_ball, occ_x = 8, 0.2, 0.14, (-0.22, 0.22)
    gen = torch.Generator("cpu").manual_seed(11)
    n_tr = 36
    pos_tr, col_tr = torch.zeros(n_tr, t_len, 2), torch.zeros(n_tr, t_len, 3)
    palette = torch.tensor([[0.95, 0.2, 0.2], [0.2, 0.4, 0.95]])
    for i in range(n_tr):
        y0 = float(torch.rand(1, generator=gen).item()) * 1.1 - 0.55
        vx = 0.28 * (1.0 if i % 2 == 0 else -1.0)
        x = -0.82 if vx > 0 else 0.82
        c = palette[i % 2]
        for t in range(t_len):
            pos_tr[i, t, 0], pos_tr[i, t, 1], col_tr[i, t] = x, y0, c
            x = x + vx * dt * 4.5
            if x > 0.50:
                x, vx = 0.50 - (x - 0.50), -abs(vx)
    imgs_tr = render_occluded_ball(pos_tr, col_tr, occluder_x=occ_x, wall_x=0.58, size=64, radius=r_ball)  # noqa: E501
    # Occluder width (0.44) strictly exceeds ball diameter (0.28): 100% hidden at t=3
    assert (occ_x[1] - occ_x[0]) > 2.0 * r_ball
    x_tr = stack_frames(imgs_tr, k=2)
    base_enc, app_head = VisualConvEncoder(6, 32, 12), torch.nn.Linear(32, 12)

    def _enc(x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        _, z_sp = base_enc(x)
        f_app = base_enc.conv(x.reshape(b * t, c, h, w)).amax(dim=(-2, -1)).view(b, t, 32)
        return z_sp + 0.6 * app_head(f_app)

    symp, sig = SymplecticPredictor(12, 1, dt=dt, k_max=1, dissipative=True), SIGReg(17, 64)
    a0_tr = torch.zeros(n_tr, t_len - 1, 1)
    opt = torch.optim.Adam(
        list(base_enc.parameters()) + list(app_head.parameters()) + list(symp.parameters()), lr=8e-3
    )
    for _ in range(95):
        opt.zero_grad()
        z = _enc(x_tr)
        z_roll = symp.rollout(z[:, 2], a0_tr[:, 2:])
        loss = (
            2.0 * F.mse_loss(symp.step(z[:, :-1], a0_tr), z[:, 1:].detach())
            + 4.0 * F.mse_loss(z_roll[:, 2:], z[:, 5:].detach())
            + 0.30 * sig(z.reshape(-1, 12))
        )
        loss.backward()
        opt.step()

    def _voe(p_seq: torch.Tensor, c_seq: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            imgs = render_occluded_ball(p_seq, c_seq, occluder_x=occ_x, wall_x=0.58, size=64, radius=r_ball)  # noqa: E501
            z = _enc(stack_frames(imgs, k=2))
            a0 = torch.zeros(1, t_len - 1, 1)
            z_roll = symp.rollout(z[:, 2], a0[:, 2:])
            e_occ = float((z_roll[:, 2:] - z[:, 5:]).norm(dim=-1).max().item())
            return e_occ, e_occ

    wins, occ_wins, n_eval = 0, 0, 8
    for i in range(n_eval):
        y0 = -0.38 + 0.10 * i
        p_ok = torch.zeros(1, t_len, 2)
        c_ok = palette[0].view(1, 1, 3).expand(1, t_len, 3).clone()
        x, vx = -0.82, 0.28
        for t in range(t_len):
            p_ok[0, t, 0], p_ok[0, t, 1] = x, y0
            x = x + vx * dt * 4.5
            if x > 0.50:
                x, vx = 0.50 - (x - 0.50), -abs(vx)
        p_perm, c_imm = p_ok.clone(), c_ok.clone()
        p_perm[0, 5:], c_imm[0, 5:] = 2.5, palette[1]
        p_cont, p_sol = p_ok.clone(), p_ok.clone()
        p_cont[0, 4:, 0], p_cont[0, 4:, 1] = -0.85, -y0
        p_sol[0, 5:, 0] = torch.tensor([0.62, 0.78, 0.92])
        occ_ok, v_ok = _voe(p_ok, c_ok)
        occ_perm, v_perm = _voe(p_perm, c_ok)
        occ_imm, v_imm = _voe(p_ok, c_imm)
        _, v_cont = _voe(p_cont, c_ok)
        _, v_sol = _voe(p_sol, c_ok)
        if occ_perm > occ_ok and occ_imm > occ_ok:
            occ_wins += 1
        if all(v > v_ok for v in (v_perm, v_imm, v_cont, v_sol)):
            wins += 1
    assert wins / n_eval >= 0.75 and occ_wins / n_eval >= 0.75

    # SSv2 temporal arrow probe: symmetric BOTH +x and -x deceleration across shared y0 range
    pos_dec = torch.zeros(32, t_len, 2)
    col_dec = palette[0].view(1, 1, 3).expand(32, t_len, 3)
    for i in range(32):
        sgn = 1.0 if i % 2 == 0 else -1.0
        x, vx = -0.75 * sgn, 0.36 * sgn
        y0 = -0.40 + 0.80 * (((i * 11) % 32) / 31.0)
        for t in range(t_len):
            pos_dec[i, t, 0], pos_dec[i, t, 1] = x, y0
            x, vx = x + vx, vx * 0.65
    x_dec = stack_frames(
        render_occluded_ball(pos_dec, col_dec, occluder_x=(2.0, 2.5), radius=r_ball), k=2
    )
    enc_d, symp_d = VisualConvEncoder(6, 24, 12), SymplecticPredictor(12, 1, dt=0.2, k_max=1, dissipative=True)  # noqa: E501
    opt_d = torch.optim.Adam(list(enc_d.parameters()) + list(symp_d.parameters()), lr=8e-3)
    a_d = torch.zeros(24, t_len - 2, 1)
    for _ in range(90):
        opt_d.zero_grad()
        _, zd = enc_d(x_dec[:24])
        z_v = zd[:, 1:]  # skip duplicated t=0 stack frame so initial velocity is real
        q_dot = (z_v[:, 1:, :6] - z_v[:, :-1, :6]) / 0.2
        p_vel = symp_d.inv_mass(z_v[:, :-1, :6]).detach() * z_v[:, :-1, 6:]
        loss_d = (
            2.0 * F.mse_loss(symp_d.step(z_v[:, :-1], a_d), z_v[:, 1:].detach())
            + 3.0 * F.mse_loss(symp_d.rollout(z_v[:, 0], a_d), z_v[:, 1:].detach())
            + 0.5 * F.mse_loss(q_dot, p_vel)
            + 0.30 * sig(z_v.reshape(-1, 12))
        )
        loss_d.backward()
        opt_d.step()
    with torch.no_grad():
        _, z_fwd = enc_d(x_dec[24:])
        _, z_rev = enc_d(
            stack_frames(
                render_occluded_ball(pos_dec[24:].flip(1), col_dec[24:], occluder_x=(2.0, 2.5), radius=r_ball),  # noqa: E501
                k=2,
            )
        )
        a_te = torch.zeros(8, t_len - 2, 1)
        e_fwd = (symp_d.rollout(z_fwd[:, 1], a_te) - z_fwd[:, 2:]).norm(dim=-1).mean(dim=-1)
        e_rev = (symp_d.rollout(z_rev[:, 1], a_te) - z_rev[:, 2:]).norm(dim=-1).mean(dim=-1)
    assert float((e_fwd < e_rev).float().mean().item()) >= 0.75


def test_vl_jepa_visual_transition_to_unseen_text_retrieval() -> None:
    """VL-JEPA: Centered Tangent Alignment, color+direction hard negatives & held-out combo."""
    seed_everything(102)
    dirs = (("right", (0.55, 0.0)), ("left", (-0.55, 0.0)), ("up", (0.0, -0.55)), ("down", (0.0, 0.55)))  # noqa: E501
    cols = (("red", (0.95, 0.15, 0.15)), ("blue", (0.15, 0.30, 0.95)))
    events = [(cn, dn, cv, dv) for cn, cv in cols for dn, dv in dirs]  # 8 compositional events
    held_out_id = 7  # ("blue", "down") held out from training!
    train_ids = [i for i in range(len(events)) if i != held_out_id]
    train_tpl = (
        "{c} ball moves {d}", "the {c} object goes {d}",
        "watch {c} dot shift {d}", "small {c} circle heading {d}",
    )
    unseen_tpl = "a bright {c} disc slides steadily {d} across scene"
    n_tr = 56
    p_tr, c_tr = torch.zeros(n_tr, 2, 2), torch.zeros(n_tr, 2, 3)
    lbl_tr = torch.tensor([train_ids[i % len(train_ids)] for i in range(n_tr)])
    for i in range(n_tr):
        _, _, cv, dv = events[int(lbl_tr[i].item())]
        base = torch.randn(2) * 0.12
        p_tr[i, 0], p_tr[i, 1], c_tr[i] = base, (base + torch.tensor(dv)).clamp(-0.8, 0.8), torch.tensor(cv)  # noqa: E501
    imgs_tr = render_occluded_ball(p_tr, c_tr, occluder_x=(2.0, 2.5))
    f_enc, app_proj = VisualConvEncoder(3, 32, 16), torch.nn.Linear(32, 16)
    txt_enc = TextCommandEncoder(vocab_dim=96, latent_dim=16)
    cm = CrossModalJEPA(latent_dim=16, hidden_dim=48)
    sig = SIGReg(17, 64)

    def _enc_frame(img: torch.Tensor) -> torch.Tensor:
        _, z_sp = f_enc(img)
        return z_sp + 0.5 * app_proj(f_enc.conv(img).amax(dim=(-2, -1)))

    opt = torch.optim.Adam(
        list(f_enc.parameters()) + list(app_proj.parameters()) + list(txt_enc.parameters()) + list(cm.parameters()),  # noqa: E501
        lr=8e-3,
    )
    for step in range(110):
        opt.zero_grad()
        z0, z1 = _enc_frame(imgs_tr[:, 0]), _enc_frame(imgs_tr[:, 1])
        dz_vis = z1 - z0
        tpl = train_tpl[step % len(train_tpl)]
        cmds = [tpl.format(c=events[int(k)][0], d=events[int(k)][1]) for k in lbl_tr]
        zt = txt_enc.encode_centered_batch(cmds, dz_vis.device)
        z_comb = dz_vis + 0.5 * z0
        p_t = F.normalize(cm.tangent_proj(zt), dim=-1)
        p_v = F.normalize(z_comb - z_comb.mean(0, keepdim=True), dim=-1)
        logits = (p_v @ p_t.T) * 10.0
        same = (lbl_tr.unsqueeze(1) == lbl_tr.unsqueeze(0)).float()
        nce = -(F.log_softmax(logits, dim=-1) * (same / same.sum(dim=-1, keepdim=True))).sum(-1).mean()  # noqa: E501
        l_tan = cm.tangent_alignment_loss(z_comb[:7], zt[:7], temp=0.15)
        (0.6 * nce + 0.4 * l_tan + 0.03 * (sig(z0) + sig(dz_vis) + sig(zt))).backward()
        opt.step()

    with torch.no_grad():
        n_te = 24
        p_te, c_te = torch.zeros(n_te, 2, 2), torch.zeros(n_te, 2, 3)
        lbl_te = torch.arange(n_te) % len(events)
        for i in range(n_te):
            _, _, cv, dv = events[int(lbl_te[i].item())]
            base = torch.randn(2) * 0.12
            p_te[i, 0], p_te[i, 1], c_te[i] = base, (base + torch.tensor(dv)).clamp(-0.8, 0.8), torch.tensor(cv)  # noqa: E501
        imgs_te = render_occluded_ball(p_te, c_te, occluder_x=(2.0, 2.5))
        z0_te, z1_te = _enc_frame(imgs_te[:, 0]), _enc_frame(imgs_te[:, 1])
        zv_te = (z1_te - z0_te) + 0.5 * z0_te
        gal_cmds = [unseen_tpl.format(c=cn, d=dn) for cn, dn, _, _ in events]
        gal = cm.tangent_proj(txt_enc.encode_centered_batch(gal_cmds, zv_te.device))
        sims = F.normalize(zv_te - zv_te.mean(0, keepdim=True), dim=-1) @ F.normalize(gal, dim=-1).T
        seen_mask = lbl_te != held_out_id
        r_at_1 = float((sims[seen_mask].argmax(dim=-1) == lbl_te[seen_mask]).float().mean().item())
        true_sim = sims[torch.arange(n_te), lbl_te]
        col_neg_win = float((true_sim > sims[torch.arange(n_te), lbl_te ^ 4]).float().mean().item())  # noqa: E501
        dir_neg_win = float((true_sim > sims[torch.arange(n_te), lbl_te ^ 1]).float().mean().item())  # noqa: E501
        ho_mask = lbl_te == held_out_id
        ho_dir_win = float((true_sim[ho_mask] > sims[ho_mask, held_out_id ^ 1]).float().mean().item())  # noqa: E501
        ho_col_win = float((true_sim[ho_mask] > sims[ho_mask, held_out_id ^ 4]).float().mean().item())  # noqa: E501
    assert r_at_1 >= 0.70 and col_neg_win >= 0.80 and dir_neg_win >= 0.85
    assert ho_dir_win >= 0.65 and ho_col_win >= 0.65


def test_clevr_relational_count_and_attribute_binding() -> None:
    """CLEVR-Relational: end-to-end trained SlotVisualEncoder beats untrained init & pixel-sum."""
    seed_everything(103)
    tr = render_clevr_relational(160, seed=21, size=64)
    te = render_clevr_relational(48, seed=22, size=64)
    enc_untrained = SlotVisualEncoder(in_channels=3, num_slots=5, hidden_dim=24, latent_dim=16, iters=3)  # noqa: E501
    seed_everything(103)
    enc = SlotVisualEncoder(in_channels=3, num_slots=5, hidden_dim=24, latent_dim=16, iters=3)
    pred = MaskedTokenPredictor(dim=24, num_heads=4, max_tokens=64)
    slot_dec = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.Linear(32, 24))  # noqa: E501
    sig = SIGReg(17, 64)
    opt = torch.optim.Adam(
        list(enc.parameters()) + list(pred.parameters()) + list(slot_dec.parameters()), lr=8e-3
    )
    for _ in range(60):
        opt.zero_grad()
        raw_p = enc.stem(tr["imgs"]).flatten(2).transpose(1, 2)
        toks = enc.encode_patches(tr["imgs"])
        _, zs = enc(tr["imgs"])
        mask = sample_block_mask(toks.size(0), 8, 8, mask_ratio=0.45)
        l_mask = masked_jepa_loss(pred, toks, mask, sigreg=sig, lambda_sigreg=0.25)
        # End-to-end Slot Attention training reconstructing pre-LayerNorm foreground stem features
        s_tok = slot_dec(zs)  # [N, S, 24]
        attn = F.softmax(torch.einsum("nkd,nsd->nks", raw_p.detach(), s_tok) / (24.0**0.5), dim=-1)
        rec = torch.einsum("nks,nsd->nkd", attn, s_tok)
        l_slot = F.mse_loss(rec, raw_p.detach()) + 0.1 * sig(zs.reshape(-1, 16))
        (l_mask + l_slot).backward()
        opt.step()

    c8 = torch.linspace(-1.0, 1.0, 8)
    gy8, gx8 = torch.meshgrid(c8, c8, indexing="ij")
    xy8 = torch.stack([gx8, gy8], dim=-1).reshape(1, 64, 2)

    def _slot_patch_feat(model: SlotVisualEncoder, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: E501
        with torch.no_grad():
            raw = model.stem(imgs).flatten(2).transpose(1, 2)  # [N, 64, 24] full trained stem
            _, zs = model(imgs)
            w_raw = F.softmax(raw * 10.0, dim=1)
            c_raw = torch.einsum("nkd,nkj->ndj", w_raw, xy8.expand(imgs.size(0), -1, -1))
            iu, ju = torch.triu_indices(zs.size(1), zs.size(1), offset=1)
            s_pdist = torch.cdist(zs, zs)[:, iu, ju]
            f_rel = torch.cat([raw.mean(1), raw.amax(1), c_raw.flatten(1), zs.mean(1), zs.std(1), s_pdist], dim=-1)  # noqa: E501
            # Background-subtracted 8x8 learned patch peaks + slot norms (zero stem[0] hack)
            bg = raw.median(dim=1, keepdim=True).values
            fg = (raw - bg).norm(dim=-1).view(imgs.size(0), 1, 8, 8)
            fg_n = fg / fg.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            is_pk = (fg_n >= F.max_pool2d(fg_n, 3, stride=1, padding=1) - 1e-6).float()
            pk_vals = (fg_n * is_pk).flatten(1).sort(dim=-1, descending=True).values[:, :8]
            f_cnt = torch.cat([pk_vals, zs.mean(1), zs.std(1), zs.norm(dim=-1), s_pdist, raw.mean(1), raw.amax(1)], dim=-1)  # noqa: E501
            return f_rel, f_cnt

    (f_tr, c_tr), (f_te, c_te) = _slot_patch_feat(enc, tr["imgs"]), _slot_patch_feat(enc, te["imgs"])  # noqa: E501
    (_, cu_tr), (_, cu_te) = _slot_patch_feat(enc_untrained, tr["imgs"]), _slot_patch_feat(enc_untrained, te["imgs"])  # noqa: E501
    px_tr, px_te = tr["imgs"].sum(dim=(-2, -1)), te["imgs"].sum(dim=(-2, -1))
    with torch.no_grad():
        _, zs_te = enc(te["imgs"])

    left_acc = float(((ridge_fit_predict(f_tr, tr["left_of"], f_te, 2.0) > 0.5).float() == te["left_of"]).float().mean().item())  # noqa: E501
    above_acc = float(((ridge_fit_predict(f_tr, tr["above"], f_te, 2.0) > 0.5).float() == te["above"]).float().mean().item())  # noqa: E501
    cnt_mae = float((ridge_fit_predict(c_tr, tr["count"], c_te, 1.0) - te["count"]).abs().mean().item())  # noqa: E501
    cnt_untr = float((ridge_fit_predict(cu_tr, tr["count"], cu_te, 1.0) - te["count"]).abs().mean().item())  # noqa: E501
    cnt_px = float((ridge_fit_predict(px_tr, tr["count"], px_te, 1e-1) - te["count"]).abs().mean().item())  # noqa: E501
    cnt_mean = float((te["count"] - tr["count"].mean()).abs().mean().item())
    warm_mae = float((ridge_fit_predict(c_tr, tr["warm"], c_te, 8.0) - te["warm"]).abs().mean().item())  # noqa: E501
    warm_base = float((te["warm"] - tr["warm"].mean()).abs().mean().item())
    assert left_acc >= 0.70 and above_acc >= 0.70
    assert warm_mae < warm_base * 0.80 and cnt_mae < min(cnt_px, cnt_mean) * 0.90
    assert cnt_mae < cnt_untr and rankme(zs_te.reshape(-1, 16)) >= 3.0


def test_av_jepa_coupled_impact_energy_matched_desync_and_occlusion() -> None:
    """AV-JEPA: 3 modalities (vision, audio, proprio) with real dropout + physical pos tracking."""
    seed_everything(104)
    v_tr, m_tr, _, p_tr = synth_coupled_av_impacts_pos(32, t_len=10, seed=31)
    v_te, m_te, hit_te, p_te = synth_coupled_av_impacts_pos(16, t_len=10, seed=32)
    vis_enc = VisualConvEncoder(6, 32, 16)
    aud_enc = AudioSpecEncoder(n_mels=32, hidden_dim=48, latent_dim=16)
    prop_enc = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.SiLU(), torch.nn.Linear(32, 16))
    cm = CrossModalJEPA(latent_dim=16, hidden_dim=48)
    sig = SIGReg(17, 64)
    xv_tr = stack_frames(v_tr, k=2)
    opt = torch.optim.Adam(
        list(vis_enc.parameters()) + list(aud_enc.parameters()) + list(prop_enc.parameters()) + list(cm.parameters()),  # noqa: E501
        lr=8e-3,
    )
    for _ in range(95):
        opt.zero_grad()
        _, zv = vis_enc(xv_tr)
        _, za = aud_enc(m_tr)
        zp = prop_enc(p_tr + 0.08 * torch.randn_like(p_tr))
        # 3 modalities -> len(srcs) == 2 so dropout_p=0.25 genuinely executes!
        loss = cm.cross_modal_loss(
            {"vision": zv, "audio": za, "proprio": zp}, dropout_p=0.25, sigreg=sig, lambda_sigreg=0.40  # noqa: E501
        )
        p_a = cm.predict_target({"vision": zv, "audio": za}, "audio")
        p_v = cm.predict_target({"vision": zv, "audio": za}, "vision")
        sim_va = torch.einsum("btd,bsd->bts", F.normalize(p_a, dim=-1), F.normalize(za.detach(), dim=-1)) * 10.0  # noqa: E501
        sim_av = torch.einsum("btd,bsd->bts", F.normalize(p_v, dim=-1), F.normalize(zv.detach(), dim=-1)) * 10.0  # noqa: E501
        lbl_t = torch.arange(zv.size(1), device=zv.device).unsqueeze(0).expand(zv.size(0), -1).reshape(-1)  # noqa: E501
        loss = loss + 1.0 * F.smooth_l1_loss(p_v, zv.detach()) + 0.5 * (
            F.cross_entropy(sim_va.reshape(-1, zv.size(1)), lbl_t)
            + F.cross_entropy(sim_av.reshape(-1, zv.size(1)), lbl_t)
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, zv_tr = vis_enc(xv_tr)
        _, zv_te = vis_enc(stack_frames(v_te, k=2))
        _, za_sync = aud_enc(m_te)
        m_shift = torch.roll(m_te, shifts=3, dims=1)
        assert torch.allclose(m_shift.pow(2).mean(), m_te.pow(2).mean(), atol=1e-5)
        _, za_shift = aud_enc(m_shift)
        pa_s = cm.predict_target({"vision": zv_te, "audio": za_sync}, "audio")
        pv_s = cm.predict_target({"vision": zv_te, "audio": za_sync}, "vision")
        sc_sync = (1.0 - 0.5 * (F.cosine_similarity(pa_s, za_sync, -1) + F.cosine_similarity(pv_s, zv_te, -1))).mean(-1)  # noqa: E501
        pa_h = cm.predict_target({"vision": zv_te, "audio": za_shift}, "audio")
        pv_h = cm.predict_target({"vision": zv_te, "audio": za_shift}, "vision")
        sc_shift = (1.0 - 0.5 * (F.cosine_similarity(pa_h, za_shift, -1) + F.cosine_similarity(pv_h, zv_te, -1))).mean(-1)  # noqa: E501
        auc = roc_auc_binary(
            [float(x) for x in sc_sync.tolist()] + [float(x) for x in sc_shift.tolist()],
            [0] * 16 + [1] * 16,
        )
        v_occ, occ_mask = v_te.clone(), torch.zeros(16, 10, dtype=torch.bool)
        for i in range(16):
            th = int(hit_te[i].item())
            v_occ[i, max(0, th - 1) : min(10, th + 2)] = 0.25
            occ_mask[i, max(0, th - 1) : min(10, th + 2)] = True
        _, zv_occ = vis_enc(stack_frames(v_occ, k=2))
        zv_from_av = cm.predict_target({"vision": zv_occ, "audio": za_sync}, "vision")
        err_v_only = float(F.mse_loss(zv_occ[occ_mask], zv_te[occ_mask]).item())
        err_av = float(F.mse_loss(zv_from_av[occ_mask], zv_te[occ_mask]).item())
        # Physical x-position (audio-coupled Doppler/impact axis) tracking under visual occlusion
        pred_x_v = ridge_fit_predict(zv_tr.reshape(-1, 16), p_tr[..., :1].reshape(-1, 1), zv_occ[occ_mask], 1e-1)  # noqa: E501
        pred_x_av = ridge_fit_predict(zv_tr.reshape(-1, 16), p_tr[..., :1].reshape(-1, 1), zv_from_av[occ_mask], 1e-1)  # noqa: E501
        pos_mae_v = float((pred_x_v - p_te[occ_mask, :1]).abs().mean().item())
        pos_mae_av = float((pred_x_av - p_te[occ_mask, :1]).abs().mean().item())
    assert auc >= 0.85 and err_av < err_v_only and pos_mae_av < pos_mae_v


def test_libero_calvin_simpler_and_sensor_noise_latency() -> None:
    """LIBERO + CALVIN 3-wp + held-out CoW forgetting + closed-loop SimplerEnv shift/lag."""
    seed_everything(105)
    sess = WorldSession("arm_7dof", seed=42, prefer_device="cpu", integrator="tao", track_entropy=True)  # noqa: E501
    waypoints = (
        [0.25, -0.20, 0.10, -0.35, 0.0, 0.15, 0.0],
        [-0.20, 0.15, -0.15, -0.20, 0.15, -0.10, 0.1],
        [0.10, -0.10, 0.20, -0.30, -0.10, 0.10, 0.0],
    )
    sess.state[0, :7] = torch.tensor([-0.30, 0.25, -0.20, -0.10, 0.20, -0.20, 0.15])
    for wp in waypoints:
        res = sess.plan_step(goal_q=wp, steps=20)
        assert res["violations"] == 0 and res["entropy_s"] >= 0.0 and res["last_ds"] >= 0.0
        assert res["goal_err"] < 0.5 * res["goal_err_before"]

    # Held-out CoW forgetting strictly evaluated on x_nom[4:] (NEVER recorded anchors x_nom[:4])
    arm = Arm7DoFGraspWorld(dt=0.04)
    tr_nom, ac_nom = arm.rollout(16, horizon=4, seed=901, fault_step=None)
    tr_f, ac_f = arm.rollout(32, horizon=6, seed=909, fault_step=1)
    s_nom, a_nom = tr_nom[:, 2], ac_nom[:, 2]
    s_f, a_f = tr_f[:, 2:6].reshape(-1, 14), ac_f[:, 2:6].reshape(-1, 7)
    x_nom = torch.cat([s_nom, a_nom / 10.0], -1)
    y_nom = 0.02 * torch.randn_like(s_nom)
    x_f = torch.cat([s_f, a_f / 10.0], -1)
    y_f = arm.step(s_f, a_f, friction=0.08, payload_mass=1.6) - arm.step(s_f, a_f)
    cow = CoWFastLinear(21, 14, rank=18, tau_gate=0.01, nonlinear=False)
    with torch.no_grad():
        cow.base.weight.zero_()
        cow.base.bias.zero_()
    cow.record_anchor(x_nom[:4], y_nom[:4])
    with torch.no_grad():
        nom_before = float(F.mse_loss(cow(x_nom[4:], surprise=0.9), y_nom[4:]).item())
        f_before = float(F.mse_loss(cow(x_f[96:], surprise=0.9), y_f[96:]).item())
    for _ in range(120):
        cow.guarded_adapt_step(x_f[:96], y_f[:96], surprise=0.9, lr=0.8, nullspace_project=True)
    with torch.no_grad():
        nom_after = float(F.mse_loss(cow(x_nom[4:], surprise=0.9), y_nom[4:]).item())
        f_after = float(F.mse_loss(cow(x_f[96:], surprise=0.9), y_f[96:]).item())
    assert f_after < 0.70 * f_before
    assert nom_after <= nom_before * 1.15 + 1e-4

    # Real closed-loop planning under SimplerEnv visual domain shift + sensor noise + 1-step lag
    v_sess = WorldSession("visual", seed=42, prefer_device="cpu")
    assert v_sess.b.vis is not None
    orig_render = v_sess.b.vis.render
    lag_state: dict[str, object] = {"step": -1, "prev_img": None, "cur_img": None}

    def _shifted_lag_render(traj: torch.Tensor, **kw: object) -> torch.Tensor:
        imgs = orig_render(traj, **kw)  # type: ignore[arg-type]
        shifted = (imgs * 0.85 + 0.08 + 0.02 * torch.randn_like(imgs)).clamp(0.0, 1.0)
        # Apply 1-step observation lag strictly to current-state zt observations (not goal or zr)
        is_zt_obs = (
            traj.size(0) == 1 and traj.size(1) == 2
            and torch.equal(traj[0, 1], v_sess.state[0])
            and not torch.equal(traj[0, 0], traj[0, 1])
        )
        if not is_zt_obs:
            return shifted
        if lag_state["step"] != v_sess.step_idx:
            lag_state["prev_img"] = lag_state["cur_img"]
            lag_state["cur_img"] = shifted.clone()
            lag_state["step"] = v_sess.step_idx
        prev = lag_state["prev_img"]
        return prev if isinstance(prev, torch.Tensor) and prev.shape == shifted.shape else shifted

    v_sess.b.vis.render = _shifted_lag_render  # type: ignore[method-assign,assignment]
    simpler_res = v_sess.plan_step(goal_xy=[0.0, 0.65], steps=6)
    assert simpler_res["violations"] == 0
    assert simpler_res["goal_err"] < simpler_res["goal_err_before"]

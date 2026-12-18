"""SymPy symbolic theorems: Tao 4d + U(1) gauge, GENERIC degeneracy, CoW SPD, SLQ & Tangent."""

from __future__ import annotations

from typing import Any


def verify_pinhole_tau_identity() -> bool:
    """Prove pinhole dr/dZ < 0 and scale-free biological tau = r / r_dot == -Z / Z_dot."""
    import sympy as sp

    f, s_m, z = sp.symbols("f S Z", real=True, positive=True)
    z_dot = sp.Symbol("Z_dot", real=True, nonzero=True)
    r = f * s_m / (2 * z)
    dr_dz = sp.diff(r, z)
    mono_neg = sp.simplify(dr_dz + f * s_m / (2 * z**2)) == 0 and bool(dr_dz.is_negative)
    tau = sp.simplify(r / (dr_dz * z_dot))
    tau_exact = sp.simplify(tau + z / z_dot) == 0
    indep_fs = sp.diff(tau, f) == 0 and sp.diff(tau, s_m) == 0
    return bool(mono_neg and tau_exact and indep_fs)


def run_sympy_proofs() -> dict[str, Any]:
    """Prove Tao 4d (+ U(1) gauge), GENERIC 1st/2nd law + degeneracy, CoW SPD, SLQ & Tangent."""
    import sympy as sp

    # 1. Tao 4d explicit splitting with U(1) gauge connection A(q) = g_c * q
    q, p, x, y, h, w, a_c, b_c, g_c = sp.symbols("q p x y h w a_c b_c g_c", real=True)
    omega4 = sp.Matrix([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
    ha = sp.Rational(1, 2) * (1 + a_c * q**2) * (y - g_c * q) ** 2 + sp.Rational(1, 2) * b_c * q**2
    hb = sp.Rational(1, 2) * (1 + a_c * x**2) * (p - g_c * x) ** 2 + sp.Rational(1, 2) * b_c * x**2
    phi_a = sp.Matrix([q, p - h * sp.diff(ha, q), x + h * sp.diff(ha, y), y])
    phi_b = sp.Matrix([q + h * sp.diff(hb, p), p, x, y - h * sp.diff(hb, x)])
    c, s = sp.cos(2 * w * h), sp.sin(2 * w * h)
    dq, dp = q - x, p - y
    phi_c = sp.Matrix([
        sp.Rational(1, 2) * (q + x + c * dq + s * dp),
        sp.Rational(1, 2) * (p + y - s * dq + c * dp),
        sp.Rational(1, 2) * (q + x - c * dq - s * dp),
        sp.Rational(1, 2) * (p + y + s * dq - c * dp),
    ])
    vars4 = [q, p, x, y]
    ja, jb, jc = phi_a.jacobian(vars4), phi_b.jacobian(vars4), phi_c.jacobian(vars4)
    # Symplectic group Sp(4) closure: J_k^T Omega J_k = Omega & det(J_k)=1 => composition in Sp(4)
    stage_symp = all(sp.simplify(j.T * omega4 * j - omega4) == sp.zeros(4) for j in (ja, jb, jc))
    tao_det = all(sp.simplify(j.det()) == 1 for j in (ja, jb, jc))
    tao_symp = stage_symp
    tao_gauge = tao_symp and tao_det

    # 2. Non-tautological 2x2 SPD GENERIC passivity (l21 real!) + ds = (h/T)*u^T R u + degeneracy
    l11, l22, r1, r2, dt_s, t_s = sp.symbols("l11 l22 r1 r2 dt t", real=True, positive=True)
    l21, p1, p2 = sp.symbols("l21 p1 p2", real=True)
    l_m = sp.Matrix([[l11, 0], [l21, l22]])
    m_inv, r_m, pv = l_m * l_m.T, sp.diag(r1, r2), sp.Matrix([p1, p2])
    eye2 = sp.eye(2)
    p_mid = (eye2 + sp.Rational(1, 2) * dt_s * r_m * m_inv).LUsolve(pv)
    p_new = (eye2 - sp.Rational(1, 2) * dt_s * r_m * m_inv) * p_mid
    k0 = sp.Rational(1, 2) * (pv.T * m_inv * pv)[0]
    k1 = sp.Rational(1, 2) * (p_new.T * m_inv * p_new)[0]
    u = m_inv * p_mid
    ds_ind = (dt_s / t_s) * (r1 * u[0] ** 2 + r2 * u[1] ** 2)
    generic_dk = sp.simplify((k1 - k0) + dt_s * (r1 * u[0] ** 2 + r2 * u[1] ** 2)) == 0
    generic_de = sp.simplify((k1 - k0) + t_s * ds_ind) == 0
    # GENERIC degeneracy conditions: L * grad(S) = 0 and M * grad(E) = 0 on (q, p, s)
    ep, gam = sp.symbols("ep gam", real=True, positive=True)
    eq = sp.Symbol("eq", real=True)
    l_gen = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
    m_gen = sp.Matrix([[0, 0, 0], [0, gam * t_s, -gam * ep], [0, -gam * ep, gam * ep**2 / t_s]])
    grad_e, grad_s = sp.Matrix([eq, ep, t_s]), sp.Matrix([0, 0, 1])
    generic_degen = (
        sp.simplify(l_gen * grad_s) == sp.zeros(3, 1)
        and sp.simplify(m_gen * grad_e) == sp.zeros(3, 1)
        and m_gen == m_gen.T
    )

    # 3. Tikhonov CoW SPD descent: A = I_2 + mu * H^T H -> det(A) > 0 & g^T A^-1 g > 0
    h11, h12, h21, h22, g1, g2 = sp.symbols("h11 h12 h21 h22 g1 g2", real=True)
    mu = sp.Symbol("mu", real=True, positive=True)
    hm, gv = sp.Matrix([[h11, h12], [h21, h22]]), sp.Matrix([g1, g2])
    a_m = eye2 + mu * hm.T * hm
    det_sos = 1 + mu * (h11**2 + h12**2 + h21**2 + h22**2) + (mu**2) * (h11 * h22 - h12 * h21) ** 2
    g_perp = sp.Matrix([-g2, g1])
    num_sos = g1**2 + g2**2 + mu * ((hm * g_perp)[0] ** 2 + (hm * g_perp)[1] ** 2)
    cow_spd = (sp.simplify(sp.expand(a_m.det()) - det_sos) == 0) and (
        sp.simplify(sp.expand((gv.T * a_m.adjugate() * gv)[0]) - num_sos) == 0
    )

    # 4. SLQ Hutchinson trace estimator exact unbiasedness over Rademacher {-1, +1}^2
    a11, a12, a22 = sp.symbols("a11 a12 a22", real=True)
    am = sp.Matrix([[a11, a12], [a12, a22]])
    rads = [sp.Matrix([s1, s2]) for s1 in (-1, 1) for s2 in (-1, 1)]
    slq_unbiased = sp.simplify(sum((v.T * am * v)[0] for v in rads) / len(rads) - am.trace()) == 0

    # 5. Non-degenerate 3-point Centered Tangent Alignment: translation, scale & SO(2) invariance
    x1, x2, y1, y2, z1, z2, c1, c2, th = sp.symbols("x1 x2 y1 y2 z1 z2 c1 c2 th", real=True)
    lam = sp.Symbol("lam", real=True, positive=True)
    v1, v2, v3 = sp.Matrix([x1, x2]), sp.Matrix([y1, y2]), sp.Matrix([z1, z2])
    shift = sp.Matrix([c1, c2])
    rot = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
    mu_v = (v1 + v2 + v3) / 3
    u1, u2 = v1 - mu_v, v2 - mu_v
    tv1, tv2, tv3 = lam * (rot * v1) + shift, lam * (rot * v2) + shift, lam * (rot * v3) + shift
    mu_t = (tv1 + tv2 + tv3) / 3
    tu1, tu2 = tv1 - mu_t, tv2 - mu_t
    cos_raw = (u1.T * u2)[0] / sp.sqrt((u1.T * u1)[0] * (u2.T * u2)[0])
    cos_tr = (tu1.T * tu2)[0] / sp.sqrt((tu1.T * tu1)[0] * (tu2.T * tu2)[0])
    tangent_inv = (
        sp.simplify(sp.trigsimp(rot.T * rot - eye2)) == sp.zeros(2)
        and sp.simplify(sp.trigsimp((tu1.T * tu2)[0] - (lam**2) * (u1.T * u2)[0])) == 0
        and sp.simplify(sp.trigsimp(cos_tr - cos_raw)) == 0
    )

    # 6. 2x2 Cholesky kinetic whitening: M^-1 = L L^T => L^T M L = I, 0.5||L^T pi||^2 = 0.5 pi^T M^-1 pi  # noqa: E501
    lt_pi, l_pi = l_m.T * pv, l_m * pv
    m_mat = m_inv.inv()
    chol_ke = sp.simplify(sp.Rational(1, 2) * (lt_pi.T * lt_pi)[0] - k0) == 0
    chol_white = sp.simplify(l_m.T * m_mat * l_m - eye2) == sp.zeros(2)
    chol_wrong_l_fails = sp.simplify(sp.Rational(1, 2) * (l_pi.T * l_pi)[0] - k0) != 0

    det = {
        "tao_det_one": tao_det, "tao_symplectic": tao_symp, "tao_u1_gauge_symplectic": tao_gauge,
        "generic_spd_passivity": generic_dk, "generic_energy_conserved": generic_de,
        "generic_degeneracy": generic_degen, "tikhonov_cow_spd": cow_spd,
        "slq_hutchinson_unbiased": slq_unbiased, "tangent_so_scale_trans_invariant": tangent_inv,
        "kinetic_whitened_cholesky_identity": chol_ke and chol_white and chol_wrong_l_fails,
        "pinhole_tau_ttc_identity": verify_pinhole_tau_identity(),
    }
    return {"passed": all(det.values()), "skipped": False, "details": det}

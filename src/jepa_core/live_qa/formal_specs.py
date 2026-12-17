"""Non-tautological Z3 SMT specs and SymPy theorem entry point for Hybrid JEPA Core."""

from __future__ import annotations

from jepa_core.live_qa.formal_sympy import run_sympy_proofs

SMT_PROOFS: dict[str, tuple[str, str]] = {
    "passivity_nra": (
        "(set-logic QF_NRA)(declare-const m Real)(declare-const p Real)(declare-const d Real)(declare-const t Real)"  # noqa: E501
        "(assert (> m 0.0))(assert (> t 0.0))(assert (and (>= d 0.0) (<= d 1.0)))"
        "(define-fun k0 () Real (* 0.5 m p p))(define-fun k1 () Real (* 0.5 m (* p d) (* p d)))"
        "(define-fun dk () Real (- k1 k0))(assert (not (and (>= k0 0.0) (<= dk 0.0) (>= (/ (- dk) t) 0.0))))(check-sat)",  # noqa: E501
        "unsat",
    ),
    "hj_monotonicity": (
        "(set-logic QF_NRA)"
        "(declare-const ell Real)(declare-const g Real)"
        "(declare-const u1 Real)(declare-const u2 Real)"
        "(declare-const v1 Real)(declare-const v2 Real)"
        "(assert (and (> g 0.0) (< g 1.0)))(assert (<= u1 v1))(assert (<= u2 v2))"
        "(define-fun mn ((a Real) (b Real)) Real (ite (<= a b) a b))"
        "(define-fun mx ((a Real) (b Real)) Real (ite (>= a b) a b))"
        "(define-fun tu () Real (mx ell (* g (mn u1 u2))))"
        "(define-fun tv () Real (mx ell (* g (mn v1 v2))))"
        "(assert (not (<= tu tv)))(check-sat)",
        "unsat",
    ),
    "hj_contraction": (
        "(set-logic QF_NRA)"
        "(declare-const ell Real)(declare-const g Real)"
        "(declare-const u1 Real)(declare-const u2 Real)"
        "(declare-const v1 Real)(declare-const v2 Real)"
        "(assert (and (> g 0.0) (< g 1.0)))"
        "(define-fun ab ((x Real)) Real (ite (>= x 0.0) x (- x)))"
        "(define-fun mn ((a Real) (b Real)) Real (ite (<= a b) a b))"
        "(define-fun mx ((a Real) (b Real)) Real (ite (>= a b) a b))"
        "(define-fun tu () Real (mx ell (* g (mn u1 u2))))"
        "(define-fun tv () Real (mx ell (* g (mn v1 v2))))"
        "(define-fun linf () Real (mx (ab (- u1 v1)) (ab (- u2 v2))))"
        "(assert (not (<= (ab (- tu tv)) (* g linf))))(check-sat)",
        "unsat",
    ),
    "aci_lra": (
        "(set-logic QF_LRA)(declare-const a Real)(declare-const al Real)(declare-const e Real)"
        "(assert (and (>= al 0.0) (<= al 1.0) (>= a (- 0.05)) (<= a 1.05)))(assert (or (= e 0.0) (= e 1.0)))"  # noqa: E501
        "(assert (=> (<= a 0.0) (= e 0.0)))(assert (=> (>= a 1.0) (= e 1.0)))"
        "(define-fun n () Real (+ a (* 0.05 (- al e))))(assert (not (and (>= n (- 0.05)) (<= n 1.05))))(check-sat)",  # noqa: E501
        "unsat",
    ),
    "aci_nra": (
        "(set-logic QF_NRA)(declare-const a Real)(declare-const al Real)(declare-const g Real)(declare-const e Real)"  # noqa: E501
        "(assert (> g 0.0))(assert (and (>= al 0.0) (<= al 1.0) (>= a (- g)) (<= a (+ 1.0 g))))"
        "(assert (or (= e 0.0) (= e 1.0)))(assert (=> (<= a 0.0) (= e 0.0)))(assert (=> (>= a 1.0) (= e 1.0)))"  # noqa: E501
        "(define-fun n () Real (+ a (* g (- al e))))(assert (not (and (>= n (- g)) (<= n (+ 1.0 g)))))(check-sat)",  # noqa: E501
        "unsat",
    ),
}

__all__ = ["SMT_PROOFS", "run_sympy_proofs"]

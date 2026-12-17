"""Shared Z3 SMT, SymPy symbolic, and Quint (+ ITF trace replay) formal verification runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

from jepa_core.dynamics import CoWFastLinear

_REPO = Path(__file__).resolve().parents[3]
QUINT_SPEC = _REPO / "formal" / "quint" / "cow_point_ab.qnt"
_QUINT_FB = _REPO.parent / "інструменти_агентів/oss-tools/node_modules/.bin/quint"
_SMT = {
    "passivity_nra": (
        "(set-logic QF_NRA)(declare-const m Real)(declare-const p Real)(declare-const d Real)(declare-const t Real)"  # noqa: E501
        "(assert (> m 0.0))(assert (> t 0.0))(assert (and (>= d 0.0) (<= d 1.0)))"
        "(define-fun k0 () Real (* 0.5 m p p))(define-fun k1 () Real (* 0.5 m (* p d) (* p d)))"
        "(define-fun dk () Real (- k1 k0))(assert (not (and (>= k0 0.0) (<= dk 0.0) (>= (/ (- dk) t) 0.0))))(check-sat)",  # noqa: E501
        "unsat",
    ),
    "viability_fp": (
        "(set-logic QF_FP)(declare-const w Float32)(declare-const tau Float32)(assert (not (fp.isNaN tau)))"  # noqa: E501
        "(define-fun s () Bool (and (not (fp.isNaN w)) (not (fp.isInfinite w)) (fp.leq w tau)))"
        "(assert (and (or (fp.isNaN w) (and (fp.isInfinite w) (fp.isPositive w)) (fp.gt w tau)) s))(check-sat)",  # noqa: E501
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


def _find_bin(env_key: str, name: str, fallback: Path) -> str | None:
    p = os.environ.get(env_key) or shutil.which(name)
    return p or (str(fallback) if fallback.exists() else None)


def _check_z3() -> dict[str, Any]:
    z3_bin = _find_bin("JEPA_Z3_BIN", "z3", Path("/opt/homebrew/bin/z3"))
    if z3_bin is None:
        return {"passed": False, "skipped": True, "error": "z3 not installed"}
    mut = _SMT["passivity_nra"][0].replace("(<= d 1.0)", "(<= d 2.0)")
    res: dict[str, bool] = {}
    for k, (smt, want) in {**_SMT, "zero_mock_mutant": (mut, "sat")}.items():
        p = subprocess.run([z3_bin, "-smt2", "-in"], input=smt, text=True, capture_output=True)
        res[k] = (p.stdout.strip().splitlines()[0].strip() if p.returncode == 0 and p.stdout else "") == want  # noqa: E501
    return {"passed": all(res.values()), "skipped": False, "details": res}


def _check_sympy() -> dict[str, Any]:
    import sympy as sp

    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4", real=True)
    x, j_mat = sp.Matrix([x1, x2, x3, x4]), sp.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])  # noqa: E501
    l11, l21, l22 = sp.symbols("l11 l21 l22", real=True, positive=True)
    l_mat, y = sp.Matrix([[l11, 0], [l21, l22]]), sp.Matrix([x1, x2])
    quad = sp.expand(-(y.T * (l_mat * l_mat.T) * y)[0])
    det = {
        "skew_zero": sp.simplify((x.T * j_mat * x)[0]) == 0,
        "psd_dissipation": sp.simplify(quad + (l11 * x1 + l21 * x2) ** 2 + (l22 * x2) ** 2) == 0,
        "gibbs_whitening": sp.simplify(l_mat.inv() * (l_mat * l_mat.T) * l_mat.inv().T) == sp.eye(2),  # noqa: E501
    }
    return {"passed": all(det.values()), "skipped": False, "details": det}


def _replay_itf_on_cow(states: list[dict[str, Any]]) -> tuple[bool, int]:
    torch.manual_seed(71)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=4, tau_gate=0.15)
    sha0, snap, ax = cow.base_sha256(), cow.snapshot_point_a(), torch.randn(16, 4)
    at = cow.base(ax) + 0.4 * ax
    cow.record_anchor(ax, at)
    for st in states[1:]:
        act, want_rb = str(st.get("last_action", "")), bool(st.get("rolled_back", False))
        if act == "snapshot":
            snap, rb = cow.snapshot_point_a(), False
        elif act == "rollback":
            cow.rollback_point_a(snap)
            rb = True
        elif act == "adapt_ok":
            _, rb = cow.guarded_adapt_step(ax, at, 0.9, 0.05, nullspace_project=False)
        elif act == "adapt_reject_anc":
            _, rb = cow.guarded_adapt_step(ax + 2.0, at + 50.0, 0.9, 0.05, nullspace_project=False)
        elif act == "adapt_reject_loss":
            _, rb = cow.guarded_adapt_step(ax, at, 0.9, 100.0, nullspace_project=False)
        else:
            continue
        if cow.base_sha256() != sha0 or (want_rb and not rb):
            return False, len(states)
    return True, len(states)


def _check_quint() -> dict[str, Any]:
    qbin = _find_bin("JEPA_QUINT_BIN", "quint", _QUINT_FB)
    if qbin is None or not QUINT_SPEC.exists():
        return {"passed": False, "skipped": True, "error": "quint or spec unavailable"}
    det: dict[str, Any] = {}
    for inv in ("inv_base_immutable", "inv_anchor_safe"):
        c = [qbin, "run", "--max-steps=20", "--max-samples=50", f"--invariant={inv}", str(QUINT_SPEC)]  # noqa: E501
        det[inv] = subprocess.run(c, text=True, capture_output=True).returncode == 0
    with tempfile.TemporaryDirectory() as td:
        mut, itf_p = Path(td) / "mut.qnt", Path(td) / "trace.itf.json"
        mut.write_text(QUINT_SPEC.read_text().replace("base_hash' = base_hash,", "base_hash' = base_hash + 1,", 1))  # noqa: E501
        pm = subprocess.run([qbin, "run", "--max-steps=15", "--max-samples=30", "--invariant=inv_base_immutable", str(mut)], text=True, capture_output=True)  # noqa: E501
        det["zero_mock_mutant_violation"] = pm.returncode != 0 and "violation" in (pm.stdout + pm.stderr).lower()  # noqa: E501
        pt = subprocess.run([qbin, "run", "--max-steps=10", "--max-samples=1", f"--out-itf={itf_p}", str(QUINT_SPEC)], text=True, capture_output=True)  # noqa: E501
        ok_r, n_s = _replay_itf_on_cow(json.loads(itf_p.read_text()).get("states", [])) if (pt.returncode == 0 and itf_p.exists()) else (False, 0)  # noqa: E501
        det["itf_replay_ok"], det["itf_states"] = ok_r, n_s
    passed = all(bool(v) for k, v in det.items() if k != "itf_states") and det["itf_states"] >= 2
    return {"passed": passed, "skipped": False, "details": det}


def run_formal_checks(checks: list[str] | None = None) -> dict[str, Any]:
    """Run Z3 SMT, SymPy symbolic, and Quint (+ ITF replay) formal certificates."""
    runners = {"z3": _check_z3, "sympy": _check_sympy, "quint": _check_quint}
    out = {n: runners[n]() for n in (list(checks) if checks else ["z3", "sympy", "quint"])}
    return {"passed": all(bool(v["passed"]) for v in out.values()), "checks": out}

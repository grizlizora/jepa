"""Shared Z3 SMT, SymPy symbolic, and Quint (+ two-sided ITF replay) formal verifier."""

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
from jepa_core.live_qa.formal_specs import SMT_PROOFS, run_sympy_proofs

_REPO = Path(__file__).resolve().parents[3]
QUINT_SPEC = _REPO / "formal" / "quint" / "cow_point_ab.qnt"
_QUINT_FB = _REPO.parent / "інструменти_агентів/oss-tools/node_modules/.bin/quint"


def _find_bin(env_key: str, name: str, fallback: Path) -> str | None:
    p = os.environ.get(env_key) or shutil.which(name)
    return p or (str(fallback) if fallback.exists() else None)


def _check_z3() -> dict[str, Any]:
    z3_bin = _find_bin("JEPA_Z3_BIN", "z3", Path("/opt/homebrew/bin/z3"))
    if z3_bin is None:
        return {"passed": False, "skipped": True, "error": "z3 not installed"}
    mut_pass = SMT_PROOFS["passivity_nra"][0].replace("(<= d 1.0)", "(<= d 2.0)")
    mut_hj = SMT_PROOFS["hj_contraction"][0].replace("(< g 1.0)", "(= g 1.5)").replace("(<= (ab (- tu tv)) (* g linf))", "(<= (ab (- tu tv)) linf)")  # noqa: E501
    mut_hjm = SMT_PROOFS["hj_monotonicity"][0].replace("(> g 0.0)", "(< g 0.0)")
    mut_aci = SMT_PROOFS["aci_nra"][0].replace("(assert (=> (<= a 0.0) (= e 0.0)))", "")
    mut_bel = SMT_PROOFS["belief_joseph_nra"][0].replace("(<= m 1.0)", "(<= m 3.0)")
    all_q = {
        **SMT_PROOFS,
        "zero_mock_passivity_sat": (mut_pass, "sat"),
        "zero_mock_hj_sat": (mut_hj, "sat"),
        "zero_mock_hj_mono_sat": (mut_hjm, "sat"),
        "zero_mock_aci_sat": (mut_aci, "sat"),
        "zero_mock_belief_joseph_sat": (mut_bel, "sat"),
    }
    res: dict[str, bool] = {}
    for k, (smt, want) in all_q.items():
        p = subprocess.run([z3_bin, "-smt2", "-in"], input=smt, text=True, capture_output=True)
        res[k] = (p.stdout.strip().splitlines()[0].strip() if p.returncode == 0 and p.stdout else "") == want  # noqa: E501
    return {"passed": all(res.values()), "skipped": False, "details": res}


def _replay_itf_on_cow(states: list[dict[str, Any]]) -> tuple[bool, int, set[str]]:
    """Two-sided ITF trace replay (want_rb == rb strictly) with nullspace_project=True."""
    torch.manual_seed(71)
    cow = CoWFastLinear(in_features=4, out_features=4, rank=4, tau_gate=0.15)
    sha0, snap = cow.base_sha256(), cow.snapshot_point_a()
    ax_anc = torch.randn(6, 4)
    at_anc = cow.base(ax_anc).detach() + 0.15 * ax_anc
    cow.record_anchor(ax_anc, at_anc)
    ax_new = torch.randn(16, 4)
    at_new = cow.base(ax_new).detach() + 0.45 * ax_new
    with torch.no_grad():
        anc0 = float(((cow.base(ax_anc) + cow._fast_delta(ax_anc)) - at_anc).square().mean().item())
    seen: set[str] = set()
    for st in states[1:]:
        act, want_rb = str(st.get("last_action", "")), bool(st.get("rolled_back", False))
        seen.add(act)
        if act == "snapshot":
            snap, rb = cow.snapshot_point_a(), False
        elif act == "rollback":
            cow.rollback_point_a(snap)
            rb = True
        elif act == "damped_reanchor":
            cow.reset_fast_weights()
            rb = False
        elif act == "adapt_ok":
            _, rb = cow.guarded_adapt_step(ax_new, at_new, 0.9, 0.01, nullspace_project=True)
        elif act == "adapt_reject_anc":
            _, rb = cow.guarded_adapt_step(ax_anc, at_anc + 25.0, 0.9, 0.15, nullspace_project=True, max_anchor_drift=1.15)  # noqa: E501
        elif act == "adapt_reject_loss":
            _, rb = cow.guarded_adapt_step(ax_new, at_new, 0.9, 100.0, nullspace_project=True)
        else:
            continue
        with torch.no_grad():
            anc_cur = float(((cow.base(ax_anc) + cow._fast_delta(ax_anc)) - at_anc).square().mean().item())  # noqa: E501
        if cow.base_sha256() != sha0 or rb != want_rb or anc_cur > 1.15 * max(anc0, 1e-8) + 1e-6:
            return False, len(states), seen
    return True, len(states), seen


def _check_quint() -> dict[str, Any]:
    qbin = _find_bin("JEPA_QUINT_BIN", "quint", _QUINT_FB)
    if qbin is None or not QUINT_SPEC.exists():
        return {"passed": False, "skipped": True, "error": "quint or spec unavailable"}
    det: dict[str, Any] = {}
    det["typecheck"] = subprocess.run([qbin, "typecheck", str(QUINT_SPEC)], text=True, capture_output=True).returncode == 0  # noqa: E501
    for seed in (133, 777):
        for inv in ("inv_base_immutable", "inv_anchor_safe"):
            c = [qbin, "run", f"--seed={seed}", "--max-steps=20", "--max-samples=40", f"--invariant={inv}", str(QUINT_SPEC)]  # noqa: E501
            det[f"{inv}_s{seed}"] = subprocess.run(c, text=True, capture_output=True).returncode == 0  # noqa: E501
    spec_txt = QUINT_SPEC.read_text()
    with tempfile.TemporaryDirectory() as td:
        m1, m2 = Path(td) / "m_base.qnt", Path(td) / "m_anc.qnt"
        m1.write_text(spec_txt.replace("base_hash' = base_hash,", "base_hash' = base_hash + 1,", 1))
        m2.write_text(spec_txt.replace("new_anc <= MAX_ANCHOR_ERR", "new_anc <= 1000", 1))
        p1 = subprocess.run([qbin, "run", "--seed=133", "--max-steps=15", "--max-samples=30", "--invariant=inv_base_immutable", str(m1)], text=True, capture_output=True)  # noqa: E501
        p2 = subprocess.run([qbin, "run", "--seed=133", "--max-steps=20", "--max-samples=40", "--invariant=inv_anchor_safe", str(m2)], text=True, capture_output=True)  # noqa: E501
        det["zero_mock_mutant_violation"] = p1.returncode != 0 and "violation" in (p1.stdout + p1.stderr).lower()  # noqa: E501
        det["zero_mock_anchor_violation"] = p2.returncode != 0 and "violation" in (p2.stdout + p2.stderr).lower()  # noqa: E501
        total_states, replay_ok = 0, True
        seen_all: set[str] = set()
        for seed in (133, 777, 1009, 2027):
            itf_p = Path(td) / f"trace_{seed}.itf.json"
            pt = subprocess.run([qbin, "run", f"--seed={seed}", "--max-steps=18", "--max-samples=1", f"--out-itf={itf_p}", str(QUINT_SPEC)], text=True, capture_output=True)  # noqa: E501
            ok_r, n_s, s_act = _replay_itf_on_cow(json.loads(itf_p.read_text()).get("states", [])) if (pt.returncode == 0 and itf_p.exists()) else (False, 0, set())  # noqa: E501
            replay_ok, total_states, seen_all = replay_ok and ok_r, total_states + n_s, seen_all | s_act  # noqa: E501
        req_acts = {"snapshot", "rollback", "damped_reanchor", "adapt_ok", "adapt_reject_anc", "adapt_reject_loss"}  # noqa: E501
        det["itf_replay_ok"], det["itf_states"] = replay_ok, total_states
        det["itf_action_coverage_ok"] = req_acts <= seen_all
    passed = all(bool(v) for k, v in det.items() if k != "itf_states") and det["itf_states"] >= 4
    return {"passed": passed, "skipped": False, "details": det}


def run_formal_checks(checks: list[str] | None = None) -> dict[str, Any]:
    """Run Z3 SMT, SymPy symbolic, and Quint (+ two-sided ITF replay) formal certificates."""
    runners = {"z3": _check_z3, "sympy": run_sympy_proofs, "quint": _check_quint}
    out = {n: runners[n]() for n in (list(checks) if checks else ["z3", "sympy", "quint"])}
    return {"passed": all(bool(v["passed"]) for v in out.values()), "checks": out}

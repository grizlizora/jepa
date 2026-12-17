"""Pillar 1: Machine-checked formal mathematical proofs (Z3 SMT, SymPy, Quint + ITF Replay)."""

from __future__ import annotations

import pytest

from jepa_core.live_qa.formal_runner import run_formal_checks


def test_z3_passivity_viability_aci_and_zero_mock_meta() -> None:
    res = run_formal_checks(["z3"])["checks"]["z3"]
    if res.get("skipped"):
        pytest.skip("z3 binary not installed")
    assert res["passed"] is True, res


def test_sympy_skew_psd_and_gibbs_kinetic_whitening() -> None:
    res = run_formal_checks(["sympy"])["checks"]["sympy"]
    assert res["passed"] is True, res


def test_quint_cow_spec_and_python_trace_replay() -> None:
    res = run_formal_checks(["quint"])["checks"]["quint"]
    if res.get("skipped"):
        pytest.skip("quint binary not installed")
    assert res["passed"] is True, res
    assert res["details"]["zero_mock_mutant_violation"] is True
    assert res["details"]["itf_replay_ok"] is True and res["details"]["itf_states"] >= 2

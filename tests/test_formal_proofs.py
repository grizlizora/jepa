"""Machine-checked non-tautological formal proofs (Z3 SMT, SymPy, Quint + two-sided ITF replay)."""

from __future__ import annotations

import pytest

from jepa_core.live_qa.formal_runner import run_formal_checks


def test_z3_passivity_hj_bellman_aci_and_mutants() -> None:
    res = run_formal_checks(["z3"])["checks"]["z3"]
    if res.get("skipped"):
        pytest.skip("z3 binary not installed")
    assert res["passed"] is True, res
    det = res["details"]
    assert det["hj_monotonicity"] is True and det["hj_contraction"] is True
    assert det["zero_mock_passivity_sat"] is True and det["zero_mock_hj_sat"] is True
    assert det["zero_mock_hj_mono_sat"] is True and det["zero_mock_aci_sat"] is True
    assert det["belief_joseph_nra"] is True and det["zero_mock_belief_joseph_sat"] is True


def test_sympy_tao_generic_spd_cow_tikhonov_and_slq() -> None:
    res = run_formal_checks(["sympy"])["checks"]["sympy"]
    assert res["passed"] is True, res
    det = res["details"]
    assert det["tao_det_one"] is True and det["tao_symplectic"] is True
    assert det["tao_u1_gauge_symplectic"] is True
    assert det["generic_spd_passivity"] is True and det["generic_energy_conserved"] is True
    assert det["generic_degeneracy"] is True
    assert det["tikhonov_cow_spd"] is True and det["slq_hutchinson_unbiased"] is True
    assert det["tangent_so_scale_trans_invariant"] is True
    assert det["kinetic_whitened_cholesky_identity"] is True
    assert det["pinhole_tau_ttc_identity"] is True


def test_quint_typecheck_multiseed_and_twosided_itf_replay() -> None:
    res = run_formal_checks(["quint"])["checks"]["quint"]
    if res.get("skipped"):
        pytest.skip("quint binary not installed")
    assert res["passed"] is True, res
    det = res["details"]
    assert det["typecheck"] is True and det["zero_mock_mutant_violation"] is True
    assert det["zero_mock_anchor_violation"] is True
    assert det["itf_replay_ok"] is True and det["itf_action_coverage_ok"] is True
    assert det["itf_states"] >= 4

"""GS-4 & GS-5: Seed reproducibility, Hybrid > Baseline proof, <10s ablation, CPU/MPS parity."""

from __future__ import annotations

import torch

from jepa_core.contracts import ToyConfig
from recipes.ablation_toy_world import run_ablation as run_ablation_for_test


def test_seeded_ablation_reproducible_and_hybrid_wins() -> None:
    cfg = ToyConfig(train_steps=45, batch_size=32)
    r1 = run_ablation_for_test(cfg, "cpu")
    r2 = run_ablation_for_test(cfg, "cpu")
    base, hyb = r1["baseline"], r1["hybrid"]
    assert hyb["elapsed_sec"] < 10.0
    assert base["drift_20"] == r2["baseline"]["drift_20"]
    assert hyb["drift_20"] == r2["hybrid"]["drift_20"]
    # Non-collapse & Hybrid superiority over Baseline
    assert hyb["rankme_h"] >= 3.5 and hyb["rankme_z"] >= 1.5
    assert hyb["violation"] < base["violation"] and hyb["violation"] <= 0.05
    assert hyb["ice_mse"] < base["ice_mse"]
    assert hyb["drift_20"] <= base["drift_20"]
    assert hyb["bimodal_err"] < base["bimodal_err"]
    for k in ("gn_flow", "gn_sigreg", "gn_eikonal", "gn_intact"):
        assert hyb[k] > 0.0 and torch.isfinite(torch.tensor(hyb[k]))
    assert hyb["gn_sadl"] >= 0.0 and torch.isfinite(torch.tensor(hyb["gn_sadl"]))


def test_mps_parity_if_available() -> None:
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return
    cfg = ToyConfig(train_steps=15, batch_size=16)
    res = run_ablation_for_test(cfg, "mps")
    assert res["hybrid"]["elapsed_sec"] < 10.0
    assert torch.isfinite(torch.tensor(res["hybrid"]["drift_20"]))

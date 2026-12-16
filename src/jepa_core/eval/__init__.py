"""Falsifiable evaluation oracles (L6, U4, GS-1..GS-5)."""

from jepa_core.eval.oracles import (
    check_grad_isolation,
    grad_norm_by_term,
    obstacle_violation_rate,
    rankme,
    rollout_drift,
)

__all__ = [
    "check_grad_isolation",
    "grad_norm_by_term",
    "obstacle_violation_rate",
    "rankme",
    "rollout_drift",
]

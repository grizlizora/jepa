"""Symbiotic LLM <-> JEPA bridge: physics_prior encoder, telemetry & regime modes (Constant 21)."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch

REGIME_MODES: tuple[str, ...] = ("strict", "advisory", "override_reanchor")
_PRIOR_KEYS = ("friction", "mass_scale", "restitution", "fragility", "region")


def validate_regime_mode(mode: str | None) -> str:
    """Validate execution regime mode fail-closed."""
    resolved = "strict" if mode is None else str(mode)
    if resolved not in REGIME_MODES:
        raise ValueError(f"INVALID_ARG:regime_mode:{resolved}")
    return resolved


def _hash_vec(text: str, dim: int, device: torch.device) -> torch.Tensor:
    out = torch.zeros(dim, device=device, dtype=torch.float32)
    if dim <= 0 or not text:
        return out
    digest = hashlib.blake2b(text.lower().encode("utf-8"), digest_size=32).digest()
    for i in range(dim):
        out[i] = (digest[i % 32] / 127.5) - 1.0
    return out.clamp(-1.0, 1.0)


def encode_physics_prior(
    prior: str | dict[str, Any] | None, sem_dim: int = 8, device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Deterministically encode natural-language or dict physics_prior into c_sem [1, sem_dim]."""
    dev = device or torch.device("cpu")
    res: dict[str, Any] = {"friction": 0.5, "mass_scale": 1.0, "restitution": 0.5, "fragility": 0.0, "region": ""}  # noqa: E501
    if prior is None:
        return torch.zeros(1, sem_dim, device=dev, dtype=torch.float32), res
    if isinstance(prior, str):
        low = prior.lower()
        res["friction"] = 0.15 if any(w in low for w in ("ice", "wet", "puddle", "slippery", "low friction")) else (0.9 if any(w in low for w in ("sticky", "rough", "high friction")) else 0.5)  # noqa: E501
        res["mass_scale"] = 2.0 if any(w in low for w in ("heavy", "dense", "massive")) else (0.5 if any(w in low for w in ("light", "feather", "hollow")) else 1.0)  # noqa: E501
        res["restitution"] = 0.9 if any(w in low for w in ("bouncy", "elastic", "rubber")) else (0.1 if any(w in low for w in ("inelastic", "clay", "soft")) else 0.5)  # noqa: E501
        res["fragility"] = 0.85 if any(w in low for w in ("fragile", "glass", "delicate", "brittle")) else 0.0  # noqa: E501
        res["region"] = prior.strip()[:64]
    elif isinstance(prior, dict):
        for k, v in prior.items():
            if k not in _PRIOR_KEYS:
                raise ValueError(f"INVALID_ARG:physics_prior:unknown_key:{k}")
            if k == "region":
                if not isinstance(v, str):
                    raise ValueError("INVALID_ARG:physics_prior:region")
                res["region"] = v.strip()[:64]
            else:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):  # noqa: E501
                    raise ValueError(f"INVALID_ARG:physics_prior:{k}")
                lo, hi = (0.1, 5.0) if k == "mass_scale" else (0.0, 1.0)
                res[k] = max(lo, min(hi, float(v)))
    else:
        raise ValueError("INVALID_ARG:physics_prior")
    vec = torch.zeros(1, sem_dim, device=dev, dtype=torch.float32)
    vals = [2.0 * float(res["friction"]) - 1.0, max(-1.0, min(1.0, math.log(max(float(res["mass_scale"]), 0.1)) / 1.6)),  # noqa: E501
            2.0 * float(res["restitution"]) - 1.0, 2.0 * float(res["fragility"]) - 1.0]
    for i, val in enumerate(vals[:sem_dim]):
        vec[0, i] = val
    if sem_dim > 4:
        vec[0, 4:] = _hash_vec(str(res["region"]), sem_dim - 4, dev)
    return vec.clamp(-1.0, 1.0), res


def effective_tau(base_tau: float, resolved_prior: dict[str, Any]) -> float:
    frag = max(0.0, min(1.0, float(resolved_prior.get("fragility", 0.0))))
    return float(base_tau) - 0.15 * frag * max(abs(float(base_tau)), 0.25)

def build_physics_telemetry(
    w_val: float, tau_max: float, energy_drift: float, last_ds: float,
    cow_surprise: float, tau_enter: float, reanchored: bool = False,
) -> dict[str, Any]:
    """Structured continuous physics telemetry emitted on every live JEPA response."""
    denom_t = max(abs(tau_max), 0.25)
    if reanchored:
        law, sev = "REANCHOR_OVERRIDE", min(1.0, max(0.5, max(0.0, w_val - tau_max) / denom_t))
    elif w_val > tau_max:
        law, sev = "VIABILITY_BARRIER", min(1.0, (w_val - tau_max) / denom_t)
    elif last_ds < -1e-5:
        law, sev = "ENTROPY_MONOTONICITY", min(1.0, abs(last_ds) * 10.0)
    elif energy_drift > 0.25:
        law, sev = "ENERGY_DRIFT", min(1.0, energy_drift / 2.0)
    elif cow_surprise > tau_enter:
        law, sev = "DYNAMICS_SURPRISE", min(1.0, (cow_surprise - tau_enter) / max(tau_enter, 0.25))
    else:
        law, sev = "NONE", 0.0
    return {"violated_law": law, "severity": float(max(0.0, min(1.0, sev))), "w_val": float(w_val),
            "tau_max": float(tau_max), "energy_drift": float(energy_drift),
            "last_ds": float(last_ds), "cow_surprise": float(cow_surprise)}

def damp_state_momentum(state: torch.Tensor, world_name: str, factor: float = 0.5) -> torch.Tensor:
    st, d = state.clone(), state.size(-1)
    if world_name == "arm_7dof" or d == 14:
        st[..., 7:14] = st[..., 7:14] * factor
    elif world_name == "cube3d" or d == 13:
        st[..., 7:13] = st[..., 7:13] * factor
    elif d >= 4:
        st[..., 2:4] = st[..., 2:4] * factor
    return st

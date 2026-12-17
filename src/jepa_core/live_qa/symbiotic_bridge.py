"""Symbiotic LLM <-> JEPA bridge: physics_prior, detail_request, verdicts & regimes."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch

from jepa_core.live_qa.prior_zones import (
    eval_spatial_zones as eval_spatial_zones,
)
from jepa_core.live_qa.prior_zones import parse_prior_zones

REGIME_MODES: tuple[str, ...] = ("strict", "advisory", "override_reanchor")
VERDICT_MODES: tuple[str, ...] = ("true_violation", "false_alarm_camera", "expected_context")
_PRIOR_KEYS = ("friction", "mass_scale", "restitution", "fragility", "region", "zones")


def validate_regime_mode(mode: str | None) -> str:
    resolved = "strict" if mode is None else str(mode)
    if resolved not in REGIME_MODES:
        raise ValueError(f"INVALID_ARG:regime_mode:{resolved}")
    return resolved

def validate_verdict(verdict: str | None) -> str:
    resolved = "" if verdict is None else str(verdict)
    if resolved not in VERDICT_MODES:
        raise ValueError(f"INVALID_ARG:verdict:{resolved}")
    return resolved

def _hash_vec(text: str, dim: int, device: torch.device) -> torch.Tensor:
    out = torch.zeros(dim, device=device, dtype=torch.float32)
    if dim <= 0 or not text:
        return out
    digest = hashlib.blake2b(text.lower().encode("utf-8"), digest_size=32).digest()
    for i in range(dim):
        out[i] = (digest[i % 32] / 127.5) - 1.0
    return out.clamp(-1.0, 1.0)


def encode_text_embed_prior(embed: list[float], sem_dim: int, device: torch.device) -> torch.Tensor:
    """Project an external LLM text_embed vector deterministically into c_sem [1, sem_dim]."""
    from jepa_core.models.multimodal_encoders import TextCommandEncoder

    if not embed or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in embed):  # noqa: E501
        raise ValueError("INVALID_ARG:text_embed")
    raw = torch.tensor([embed], device=device, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0x7E57 + len(embed) * 31 + sem_dim)
        enc = TextCommandEncoder(vocab_dim=32, latent_dim=sem_dim, embed_dim=len(embed)).to(device)
    with torch.no_grad():
        return torch.tanh(enc.encode_text("", device=device, text_embed=raw))


def encode_physics_prior(
    prior: str | dict[str, Any] | None, sem_dim: int = 8,
    device: torch.device | None = None, text_embed: list[float] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Deterministically encode natural-language, dict prior, or text_embed into c_sem."""
    dev = device or torch.device("cpu")
    res: dict[str, Any] = {"friction": 0.5, "mass_scale": 1.0, "restitution": 0.5, "fragility": 0.0, "region": ""}  # noqa: E501
    if prior is None:
        vec = encode_text_embed_prior(text_embed, sem_dim, dev) if text_embed is not None else torch.zeros(1, sem_dim, device=dev, dtype=torch.float32)  # noqa: E501
        if text_embed is not None:
            res["text_embed_dim"] = len(text_embed)
        return vec, res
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
            elif k == "zones":
                res["zones"] = parse_prior_zones(v)
            else:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):  # noqa: E501
                    raise ValueError(f"INVALID_ARG:physics_prior:{k}")
                lo, hi = (0.1, 5.0) if k == "mass_scale" else (0.0, 1.0)
                res[k] = max(lo, min(hi, float(v)))
    else:
        raise ValueError("INVALID_ARG:physics_prior")
    vec = torch.zeros(1, sem_dim, device=dev, dtype=torch.float32)
    vals = [2.0 * float(res["friction"]) - 1.0, max(-1.0, min(1.0, math.log(max(float(res["mass_scale"]), 0.1)) / 1.6)), 2.0 * float(res["restitution"]) - 1.0, 2.0 * float(res["fragility"]) - 1.0]  # noqa: E501
    for i, val in enumerate(vals[:sem_dim]):
        vec[0, i] = val
    if sem_dim > 4:
        vec[0, 4:] = _hash_vec(str(res["region"]), sem_dim - 4, dev)
    if text_embed is not None:
        vec = 0.65 * vec + 0.35 * encode_text_embed_prior(text_embed, sem_dim, dev)
        res["text_embed_dim"] = len(text_embed)
    return vec.clamp(-1.0, 1.0), res


def effective_tau(base_tau: float, resolved_prior: dict[str, Any]) -> float:
    frag = max(0.0, min(1.0, float(resolved_prior.get("fragility", 0.0))))
    return float(base_tau) - 0.15 * frag * max(abs(float(base_tau)), 0.25)


def build_physics_telemetry(
    w_val: float, tau_max: float, energy_drift: float, last_ds: float,
    cow_surprise: float, tau_enter: float, reanchored: bool = False,
    belief_trace_var: float = 0.0, belief_base_var: float = 0.0,
    focus: dict[str, Any] | None = None, uniform_shift: bool = False, cooldown_steps: int = 0,
    e_ref: float = 1.0,
) -> dict[str, Any]:
    """Structured continuous physics telemetry + epistemic detail_request with anti-spam guard."""
    denom_t, rel_e = max(abs(tau_max), 0.25), energy_drift / max(abs(e_ref), 1e-6)
    law, sev = ("REANCHOR_OVERRIDE", min(1.0, max(0.5, max(0.0, w_val - tau_max) / denom_t))) if reanchored else (("VIABILITY_BARRIER", min(1.0, (w_val - tau_max) / denom_t)) if w_val > tau_max else (("ENTROPY_MONOTONICITY", min(1.0, abs(last_ds) * 10.0)) if last_ds < -1e-5 else (("ENERGY_DRIFT", min(1.0, rel_e / 2.0)) if rel_e > 0.25 else (("DYNAMICS_SURPRISE", min(1.0, (cow_surprise - tau_enter) / max(tau_enter, 1e-6))) if cow_surprise > tau_enter else ("NONE", 0.0)))))  # noqa: E501
    near_barrier = w_val > tau_max - 0.1 * denom_t
    high_belief = belief_trace_var > max(belief_base_var * 1.35, 1e-4) and belief_base_var > 0.0
    high_surp = cow_surprise > tau_enter and tau_enter > 0.0
    raw_need = near_barrier or high_belief or high_surp
    suppressed = (uniform_shift or cooldown_steps > 0) and (w_val <= tau_max)
    need_detail = bool(raw_need and not suppressed)
    reason = ("viability_margin" if near_barrier else ("epistemic_uncertainty" if high_belief else ("dynamics_surprise" if high_surp else "none"))) if need_detail else ("uniform_camera_shift" if (raw_need and uniform_shift) else "none")  # noqa: E501
    foc: dict[str, Any] = dict(focus or {})
    foc.setdefault("belief_trace_var", float(belief_trace_var))
    return {"violated_law": law, "severity": float(max(0.0, min(1.0, sev))), "w_val": float(w_val), "tau_max": float(tau_max), "energy_drift": float(energy_drift), "last_ds": float(last_ds), "cow_surprise": float(cow_surprise), "belief_trace_var": float(belief_trace_var), "detail_request": {"need_detail": need_detail, "reason": reason, "focus": foc}}  # noqa: E501
def damp_state_momentum(state: torch.Tensor, world_name: str, factor: float = 0.5) -> torch.Tensor:
    st, d = state.clone(), state.size(-1)
    idx = slice(7, 14) if (world_name == "arm_7dof" or d == 14) else (slice(7, 13) if (world_name == "cube3d" or d == 13) else slice(2, 4))  # noqa: E501
    if d >= 4:
        st[..., idx] = st[..., idx] * factor
    return st

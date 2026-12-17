"""O(A) continuous reversibility margin & Adaptive Conformal Inference (ACI) helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from jepa_core.dynamics.viability_sdf import ViabilitySDF


def _shoot_reversibility(
    step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    zp: torch.Tensor,
    zc: torch.Tensor,
    act_dim: int,
    num_samples: int,
    opt_steps: int,
    action_bound: float = 1.0,
) -> torch.Tensor:
    n, d = zc.size(0), zc.size(-1)
    with torch.no_grad():
        a_cand = (
            torch.rand(n, num_samples, act_dim, device=zc.device, dtype=zc.dtype) * 2.0 - 1.0
        ) * action_bound
        z_back = step_fn(
            zc.repeat_interleave(num_samples, dim=0), a_cand.reshape(-1, act_dim)
        ).view(n, num_samples, d)
        best_d, best_idx = (z_back - zp.unsqueeze(1)).norm(dim=-1).min(dim=1)
        a_opt = a_cand[torch.arange(n, device=zc.device), best_idx].clone()
    if opt_steps > 0:
        a_var = a_opt.detach().clone().requires_grad_(True)
        for _ in range(opt_steps):
            with torch.enable_grad():
                per_err = (step_fn(zc, a_var) - zp).square().sum(dim=-1)
                loss_a = per_err.sum()
                if not loss_a.requires_grad:
                    break
                g_a = torch.autograd.grad(loss_a, a_var)[0]
            with torch.no_grad():
                gnorm2 = g_a.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
                step = 1.5 * per_err.unsqueeze(-1) / gnorm2 * g_a
                a_var = (a_var - step).clamp(-action_bound, action_bound).requires_grad_(True)
        a_opt = a_var.detach()
    with torch.no_grad():
        return torch.minimum(best_d, (step_fn(zc, a_opt) - zp).norm(dim=-1))


def reversibility_margin(
    step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_prev: torch.Tensor,
    z_cur: torch.Tensor,
    cand_actions: torch.Tensor | None = None,
    act_dim: int | None = None,
    num_samples: int = 16,
    opt_steps: int = 2,
    action_bound: float = 1.0,
) -> torch.Tensor:
    """Minimum return distance back to z_prev via grid or O(A) continuous shooting."""
    lead, d = z_cur.shape[:-1], z_cur.size(-1)
    zp, zc = z_prev.detach().reshape(-1, d), z_cur.detach().reshape(-1, d)
    if cand_actions is None:
        if act_dim is None:
            raise ValueError("act_dim is required when cand_actions is None")
        return _shoot_reversibility(
            step_fn, zp, zc, act_dim, num_samples, opt_steps, action_bound=action_bound
        ).view(lead)
    n, m = zc.size(0), cand_actions.size(0)
    with torch.no_grad():
        z_back = step_fn(zc.repeat_interleave(m, dim=0), cand_actions.repeat(n, 1)).view(n, m, d)
        return (z_back - zp.unsqueeze(1)).norm(dim=-1).min(dim=1).values.view(lead)


@torch.no_grad()
def calibrate_conformal_tau(
    sdf: ViabilitySDF, z_val: torch.Tensor, alpha: float = 0.05
) -> float:
    """Finite-sample split-conformal viability threshold tau_max on val latents (L4)."""
    w = sdf(z_val.reshape(-1, z_val.size(-1)).float())
    n = w.numel()
    q = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / max(1, n)))
    return float(torch.quantile(w, q).item())


def update_conformal_tau(
    tau_max: float, violated: bool, alpha: float = 0.05, gamma: float = 0.05,
    tau_min: float = -0.65, tau_max_cap: float = 2.0,
) -> float:
    """Bounded Gibbs & Candes Adaptive Conformal Inference (ACI) threshold update."""
    val = float(tau_max + gamma * (alpha - (1.0 if violated else 0.0)))
    return max(float(tau_min), min(float(tau_max_cap), val))


def hj_viability_loss(
    sdf: ViabilitySDF,
    step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_t: torch.Tensor,
    unsafe_lbl: torch.Tensor,
    act_dim: int,
    gamma: float = 0.95,
    num_samples: int = 16,
    action_bound: float = 1.0,
    r_bounds: tuple[float, float] = (-1.0, 1.0),
) -> torch.Tensor:
    """Hamilton-Jacobi viability Bellman loss: r(z) >= max(l_unsafe, gamma * min_a r(f(z, a)))."""
    n, d = z_t.shape[0], z_t.shape[-1]
    with torch.no_grad():
        acts = (
            torch.rand(n, num_samples, act_dim, device=z_t.device, dtype=z_t.dtype) * 2.0 - 1.0
        ) * action_bound
        z_next = step_fn(
            z_t.detach().repeat_interleave(num_samples, dim=0), acts.reshape(-1, act_dim)
        ).view(n, num_samples, d)
        u_lbl = unsafe_lbl.to(z_t.dtype)
        r_min = sdf.raw_sdf(z_next).min(dim=1).values.clamp(r_bounds[0], r_bounds[1])
        target = torch.maximum(u_lbl, gamma * r_min)
    return torch.nn.functional.mse_loss(sdf.raw_sdf(z_t), target)

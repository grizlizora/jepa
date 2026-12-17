"""Falsifiable evaluation oracles: RankMe, grad norms, isolation, drift, SR."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jepa_core.contracts import fp32_context


def rankme(x: torch.Tensor, eps: float = 1e-12) -> float:
    """Effective rank exp(-sum p_i log p_i) of singular values in FP32."""
    with fp32_context(x.device), torch.no_grad():
        mat = x.reshape(-1, x.size(-1)).float()
        mat = mat - mat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(mat)
        p = s / s.sum().clamp_min(eps)
        p = p[p > eps]
        entropy = -(p * p.log()).sum()
        return float(entropy.exp().item())


def check_grad_isolation(loss: torch.Tensor, target: torch.Tensor) -> bool:
    """Return True iff loss has zero gradient path to target (L2)."""
    g = torch.autograd.grad(loss, target, retain_graph=True, allow_unused=True)[0]
    return g is None or float(g.abs().max().item()) == 0.0


def grad_norm_by_term(
    losses: dict[str, torch.Tensor], params: list[torch.nn.Parameter]
) -> dict[str, float]:
    """Compute total L2 gradient norm per named loss term for competition check."""
    norms: dict[str, float] = {}
    for name, loss in losses.items():
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        sq = sum(g.detach().float().square().sum() for g in grads if g is not None)
        norms[name] = float(torch.as_tensor(sq).sqrt().item())
    return norms


def rollout_drift(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean L2 norm drift between predicted and target trajectories."""
    with torch.no_grad():
        return float((pred - target).norm(dim=-1).mean().item())


def obstacle_violation_rate(unsafe_mask: torch.Tensor) -> float:
    """Fraction of trajectory steps violating obstacle barrier."""
    with torch.no_grad():
        return float(unsafe_mask.float().mean().item())


def orthogonal_procrustes_align(
    src: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, float, float]:
    """Closed-form orthogonal Procrustes R = argmin_{R^T R = I} ||X_c R - Y_c||_F in FP32."""
    with fp32_context(src.device), torch.no_grad():
        x = src.reshape(-1, src.size(-1)).float()
        y = tgt.reshape(-1, tgt.size(-1)).float()
        xc = x - x.mean(dim=0, keepdim=True)
        yc = y - y.mean(dim=0, keepdim=True)
        u, _, vh = torch.linalg.svd(xc.T @ yc, full_matrices=False)
        r_mat = u @ vh
        aligned = xc @ r_mat
        rel_err = float(((aligned - yc).norm() / yc.norm().clamp_min(eps)).item())
        mean_cos = float(F.cosine_similarity(aligned, yc, dim=-1, eps=eps).mean().item())
        return r_mat.to(device=src.device, dtype=src.dtype), rel_err, mean_cos

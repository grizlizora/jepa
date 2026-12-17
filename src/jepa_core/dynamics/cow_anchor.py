"""Diversity Anchor Replay Buffer & Tikhonov/EWC natural-gradient guard for CoWFastLinear."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import torch
import torch.nn.functional as F


def module_sha256(weight: torch.Tensor, bias: torch.Tensor | None) -> str:
    """Deterministic SHA-256 of frozen base weights/bias (for tests/checkpoints)."""
    h = hashlib.sha256()
    for t in (weight, bias):
        if t is not None:
            h.update(bytes(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()


def anchor_drift_exceeded(
    anc_a: float | None, anc_b: float | None, max_drift: float
) -> bool:
    if anc_a is None or anc_b is None:
        return False
    return anc_b != anc_b or anc_b == float("inf") or anc_b > max_drift * max(anc_a, 1e-8)


def anchor_mse(
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
    anc: tuple[torch.Tensor, torch.Tensor] | None,
) -> float | None:
    if anc is None:
        return None
    return float(F.mse_loss(pred_fn(anc[0]), anc[1]).item())


def project_nullspace_grad(
    g_b: torch.Tensor, h_anc: torch.Tensor, mu: float | None = None
) -> torch.Tensor:
    """Scale-invariant float64 Tikhonov/EWC solve (I_R + (mu/scale) H^T H)^-1 g_b (strictly SPD)."""
    hf, gf = h_anc.detach().to(torch.float64), g_b.detach().to(torch.float64)
    n, r = hf.size(0), gf.size(0)
    if mu is None:
        deficit = max(0.0, float(r - n)) / max(1.0, float(r))
        mu_eff = (0.5 / max(1, n)) + 2e5 * (deficit * deficit)
    else:
        mu_eff = mu
    scale = (hf.square().sum() / float(max(1, r))).clamp_min(1e-12)
    gram = torch.eye(r, device=hf.device, dtype=torch.float64) + (mu_eff / scale) * (hf.T @ hf)
    return torch.linalg.solve(gram, gf).to(g_b.dtype)


class AnchorBuffer:
    """Bounded diversity replay buffer evicting the closest redundant pair when over capacity."""

    def __init__(self, max_size: int = 16) -> None:
        self.max_size = max(1, max_size)
        self.x: torch.Tensor | None = None
        self.target: torch.Tensor | None = None

    def _evict_closest(self, x: torch.Tensor, t: torch.Tensor, cap: int) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: E501
        while x.size(0) > cap:
            dmat = torch.cdist(x.float(), x.float())
            dmat.fill_diagonal_(float("inf"))
            flat_idx = int(dmat.argmin().item())
            i, j = divmod(flat_idx, x.size(0))
            drop = min(i, j)  # evict older member of closest pair
            keep = torch.arange(x.size(0), device=x.device) != drop
            x, t = x[keep], t[keep]
        return x, t

    def record(self, x: torch.Tensor, target: torch.Tensor, max_size: int | None = None) -> None:
        cap = max(1, max_size) if max_size is not None else self.max_size
        self.max_size = cap
        xd, td = x.detach().clone(), target.detach().clone()
        if self.x is None or self.target is None:
            self.x, self.target = self._evict_closest(xd, td, cap)
            return
        cat_x = torch.cat([self.x.to(xd.device, xd.dtype), xd], dim=0)
        cat_t = torch.cat([self.target.to(td.device, td.dtype), td], dim=0)
        self.x, self.target = self._evict_closest(cat_x, cat_t, cap)

    def gather(
        self, anchor_x: torch.Tensor | None, anchor_target: torch.Tensor | None,
        device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        xs, ts = [], []
        if self.x is not None and self.target is not None:
            xs.append(self.x.to(device, dtype))
            ts.append(self.target.to(device, dtype))
        if anchor_x is not None and anchor_target is not None:
            xs.append(anchor_x.detach().to(device, dtype))
            ts.append(anchor_target.detach().to(device, dtype))
        return (torch.cat(xs, dim=0), torch.cat(ts, dim=0)) if xs else None

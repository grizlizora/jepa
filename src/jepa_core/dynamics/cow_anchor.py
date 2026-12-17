"""FIFO Anchor Replay Buffer protecting CoWFastLinear from impulse-noise forgetting."""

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
    g_b: torch.Tensor, h_anc: torch.Tensor, lam: float = 1e-6
) -> torch.Tensor:
    """Project fast_b gradient g_b [R, O] onto ker(H_anc) so H_anc @ delta_b == 0."""
    hf = h_anc.detach().float()
    gf = g_b.detach().float()
    gram = hf @ hf.T + lam * torch.eye(hf.size(0), device=hf.device, dtype=hf.dtype)
    coeff = torch.linalg.solve(gram, hf @ gf)
    proj = gf - hf.T @ coeff
    if float(proj.norm().item()) < 1e-4 * float(gf.norm().item()):
        return torch.zeros_like(g_b)
    return proj.to(g_b.dtype)


class AnchorBuffer:
    """Bounded FIFO ring buffer of clean (x, target) anchor pairs."""

    def __init__(self, max_size: int = 16) -> None:
        self.max_size = max(1, max_size)
        self.x: torch.Tensor | None = None
        self.target: torch.Tensor | None = None

    def record(self, x: torch.Tensor, target: torch.Tensor, max_size: int | None = None) -> None:
        cap = max(1, max_size) if max_size is not None else self.max_size
        self.max_size = cap
        xd, td = x.detach().clone(), target.detach().clone()
        if self.x is None or self.target is None:
            self.x, self.target = xd[-cap:], td[-cap:]
            return
        self.x = torch.cat([self.x.to(xd.device, xd.dtype), xd], dim=0)[-cap:]
        self.target = torch.cat([self.target.to(td.device, td.dtype), td], dim=0)[-cap:]

    def gather(
        self,
        anchor_x: torch.Tensor | None,
        anchor_target: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        xs, ts = [], []
        if self.x is not None and self.target is not None:
            xs.append(self.x.to(device, dtype))
            ts.append(self.target.to(device, dtype))
        if anchor_x is not None and anchor_target is not None:
            xs.append(anchor_x.detach().to(device, dtype))
            ts.append(anchor_target.detach().to(device, dtype))
        if not xs:
            return None
        return torch.cat(xs, dim=0), torch.cat(ts, dim=0)

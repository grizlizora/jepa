"""Surprise-gated CoW Fast Weights with per-sample gate, nonlinear adapter & Point-A/B."""

from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F
from torch import nn


class CoWFastLinear(nn.Module):
    """Frozen base Linear + surprise-gated low-rank (linear/nonlinear) fast-weight delta."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        tau_gate: float = 0.15,
        scale: float = 1.0,
        nonlinear: bool = True,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.tau_gate = self.tau_enter = tau_gate
        self.tau_exit = 0.7 * tau_gate
        self._active, self.scale, self.nonlinear = False, scale, nonlinear
        self._h_bias: torch.Tensor
        self.register_buffer("_h_bias", torch.linspace(-3.5, 3.5, rank))
        self.fast_a = nn.Parameter(torch.randn(in_features, rank) * 0.7)
        self.fast_b = nn.Parameter(torch.zeros(rank, out_features))
        self.fast_bias = nn.Parameter(torch.zeros(out_features))

    def base_sha256(self) -> str:
        """Deterministic SHA-256 of frozen base weights/bias (for tests/checkpoints)."""
        h = hashlib.sha256()
        for t in (self.base.weight, self.base.bias):
            if t is not None:
                h.update(bytes(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
        return h.hexdigest()

    def calibrate_gate(self, errors: torch.Tensor, k_std: float = 2.0) -> float:
        """Set Zero-Churn hysteresis thresholds (tau_enter, tau_exit) from baseline errors."""
        flat = errors.detach().reshape(-1).float()
        std = flat.std(unbiased=False) if flat.numel() > 1 else torch.zeros((), device=flat.device)
        tau = float((flat.mean() + k_std * std).clamp_min(1e-4).item())
        self.tau_gate = self.tau_enter = tau
        self.tau_exit = 0.7 * tau
        return tau

    def snapshot_point_a(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.fast_a.detach().clone(),
            self.fast_b.detach().clone(),
            self.fast_bias.detach().clone(),
        )

    def rollback_point_a(self, snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        with torch.no_grad():
            self.fast_a.copy_(snap[0])
            self.fast_b.copy_(snap[1])
            self.fast_bias.copy_(snap[2])

    def gate(self, surprise: torch.Tensor | float | None) -> torch.Tensor:
        if surprise is None:
            self._active = False
            return torch.tensor(0.0, device=self.fast_a.device, dtype=self.fast_a.dtype)
        s = torch.as_tensor(surprise, device=self.fast_a.device, dtype=self.fast_a.dtype).detach()
        if s.ndim >= 1 and s.numel() > 1:
            return (s > self.tau_enter).to(self.fast_a.dtype).reshape(-1, 1)
        level = float(s.mean().item())
        if self._active and level <= self.tau_exit:
            self._active = False
        elif not self._active and level > self.tau_enter:
            self._active = True
        return torch.tensor(1.0 if self._active else 0.0, device=s.device, dtype=s.dtype)

    def forward(
        self, x: torch.Tensor, surprise: torch.Tensor | float | None = None
    ) -> torch.Tensor:
        pre = x @ self.fast_a
        u = pre + self._h_bias
        bump = F.silu(u + 1.0) - 2.0 * F.silu(u) + F.silu(u - 1.0)
        h_fast = (0.4 * pre + 1.4 * bump) if self.nonlinear else pre
        delta = self.scale * (h_fast @ self.fast_b + self.fast_bias)
        return self.base(x) + self.gate(surprise) * delta

    def adapt_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        surprise: torch.Tensor | float,
        lr: float = 0.05,
    ) -> float:
        """Unchecked fast-weight gradient step on (fast_a, fast_b, fast_bias)."""
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0
        with torch.enable_grad():
            loss = F.mse_loss(self.forward(x.detach(), surprise=surprise), target.detach())
            grads = torch.autograd.grad(loss, [self.fast_a, self.fast_b, self.fast_bias])
        with torch.no_grad():
            for p, g in zip((self.fast_a, self.fast_b, self.fast_bias), grads, strict=True):
                p.sub_(lr * g)
        return float(loss.item())

    def guarded_adapt_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        surprise: torch.Tensor | float,
        lr: float = 0.05,
    ) -> tuple[float, bool]:
        """Point-A/B trust-region step: roll back if loss_B >= loss_A or non-finite."""
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0, False
        with torch.no_grad():
            loss_a = F.mse_loss(self.forward(x, surprise=surprise), target)
        snap = self.snapshot_point_a()
        self.adapt_step(x, target, surprise=surprise, lr=lr)
        with torch.no_grad():
            loss_b = F.mse_loss(self.forward(x, surprise=surprise), target)
        if not torch.isfinite(loss_b) or float(loss_b.item()) >= float(loss_a.item()):
            self.rollback_point_a(snap)
            return float(loss_a.item()), True
        return float(loss_b.item()), False

    def reset_fast_weights(self) -> None:
        self._active = False
        with torch.no_grad():
            self.fast_b.zero_()
            self.fast_bias.zero_()

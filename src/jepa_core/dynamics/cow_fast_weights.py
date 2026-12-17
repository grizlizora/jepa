"""Surprise-gated CoW Fast Weights with per-sample gate, nonlinear adapter & Point-A/B."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import cow_anchor as ca


class CoWFastLinear(nn.Module):
    """Frozen base Linear + surprise-gated low-rank (linear/nonlinear) fast-weight delta."""

    def __init__(
        self, in_features: int, out_features: int, rank: int = 4,
        tau_gate: float = 0.15, scale: float = 1.0, nonlinear: bool = True,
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
        self._anchor = ca.AnchorBuffer(max_size=16)

    def record_anchor(self, x: torch.Tensor, target: torch.Tensor, max_size: int = 16) -> None:
        self._anchor.record(x, target, max_size=max_size)

    def base_sha256(self) -> str:
        return ca.module_sha256(self.base.weight, self.base.bias)

    def calibrate_gate(self, errors: torch.Tensor, k_std: float = 2.0) -> float:
        """Set Zero-Churn hysteresis thresholds (tau_enter, tau_exit) from baseline errors."""
        flat = errors.detach().reshape(-1).float()
        std = flat.std(unbiased=False) if flat.numel() > 1 else torch.zeros((), device=flat.device)
        tau = float((flat.mean() + k_std * std).clamp_min(1e-4).item())
        self.tau_gate = self.tau_enter = tau
        self.tau_exit = 0.7 * tau
        return tau

    def snapshot_point_a(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b, c = self.fast_a, self.fast_b, self.fast_bias
        return a.detach().clone(), b.detach().clone(), c.detach().clone()

    def rollback_point_a(self, snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        with torch.no_grad():
            for p, s in zip((self.fast_a, self.fast_b, self.fast_bias), snap, strict=True):
                p.copy_(s)

    def gate(self, surprise: torch.Tensor | float | None) -> torch.Tensor:
        if surprise is None:
            self._active = False
            return torch.tensor(0.0, device=self.fast_a.device, dtype=self.fast_a.dtype)
        s = torch.as_tensor(surprise, device=self.fast_a.device, dtype=self.fast_a.dtype).detach()
        if s.ndim >= 1 and s.numel() > 1:
            return (s > self.tau_enter).to(self.fast_a.dtype).unsqueeze(-1)
        level = float(s.mean().item())
        if self._active and level <= self.tau_exit:
            self._active = False
        elif not self._active and level > self.tau_enter:
            self._active = True
        return torch.tensor(1.0 if self._active else 0.0, device=s.device, dtype=s.dtype)

    def _hidden(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.fast_a
        u = pre + self._h_bias
        bump = F.silu(u + 1.0) - 2.0 * F.silu(u) + F.silu(u - 1.0)
        return (0.4 * pre + 1.4 * bump) if self.nonlinear else pre

    def _fast_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * (self._hidden(x) @ self.fast_b + self.fast_bias)

    def forward(
        self, x: torch.Tensor, surprise: torch.Tensor | float | None = None
    ) -> torch.Tensor:
        return self.base(x) + self.gate(surprise) * self._fast_delta(x)

    def adapt_step(
        self, x: torch.Tensor, target: torch.Tensor, surprise: torch.Tensor | float,
        lr: float = 0.05, h_anc: torch.Tensor | None = None,
    ) -> float:
        """Fast-weight gradient step (optional anchor null-space projection on fast_b)."""
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0
        with torch.enable_grad():
            loss = F.mse_loss(self.forward(x.detach(), surprise=surprise), target.detach())
            if h_anc is not None:
                g_b = torch.autograd.grad(loss, self.fast_b)[0]
                with torch.no_grad():
                    self.fast_b.sub_(lr * ca.project_nullspace_grad(g_b, h_anc))
                return float(loss.item())
            grads = torch.autograd.grad(loss, [self.fast_a, self.fast_b, self.fast_bias])
        with torch.no_grad():
            for p, g in zip((self.fast_a, self.fast_b, self.fast_bias), grads, strict=True):
                p.sub_(lr * g)
        return float(loss.item())

    def guarded_adapt_step(
        self, x: torch.Tensor, target: torch.Tensor, surprise: torch.Tensor | float,
        lr: float = 0.05, anchor_x: torch.Tensor | None = None,
        anchor_target: torch.Tensor | None = None, max_anchor_drift: float = 1.15,
        nullspace_project: bool = True,
    ) -> tuple[float, bool]:
        """Point-A/B trust-region step with anchor null-space projection & drift guard."""
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0, False
        anc = self._anchor.gather(anchor_x, anchor_target, x.device, x.dtype)
        eval_act = lambda xx: self.base(xx) + self._fast_delta(xx)  # noqa: E731
        with torch.no_grad():
            loss_a = F.mse_loss(self.forward(x, surprise=surprise), target)
            anc_a = ca.anchor_mse(eval_act, anc)
            h_anc = self._hidden(anc[0]) if (anc is not None and nullspace_project) else None
        snap = self.snapshot_point_a()
        self.adapt_step(x, target, surprise=surprise, lr=lr, h_anc=h_anc)
        with torch.no_grad():
            loss_b = F.mse_loss(self.forward(x, surprise=surprise), target)
            anc_b = ca.anchor_mse(eval_act, anc)
        bad = not torch.isfinite(loss_b) or float(loss_b.item()) >= float(loss_a.item())
        if bad or ca.anchor_drift_exceeded(anc_a, anc_b, max_anchor_drift):
            self.rollback_point_a(snap)
            return float(loss_a.item()), True
        return float(loss_b.item()), False

    def reset_fast_weights(self) -> None:
        self._active = False
        with torch.no_grad():
            self.fast_b.zero_()
            self.fast_bias.zero_()

"""Surprise-gated CoW Fast Weights with Tikhonov EWC natural gradient & LC-NE plasticity."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics import cow_anchor as ca


class CoWFastLinear(nn.Module):
    """Frozen base Linear + surprise-gated low-rank (linear/nonlinear) fast-weight delta."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4,
                 tau_gate: float = 0.15, scale: float = 1.0, nonlinear: bool = True) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.tau_gate = self.tau_enter = tau_gate
        self.tau_exit = 0.7 * tau_gate
        self._active, self.scale, self.nonlinear, self._prec_calibrated = False, scale, nonlinear, False  # noqa: E501
        self._h_bias: torch.Tensor
        self._precision: torch.Tensor
        self.register_buffer("_h_bias", torch.linspace(-3.5, 3.5, rank))
        self.register_buffer("_precision", torch.ones(out_features))
        self.fast_a = nn.Parameter(torch.randn(in_features, rank) * 0.7)
        self.fast_b = nn.Parameter(torch.zeros(rank, out_features))
        self.fast_bias = nn.Parameter(torch.zeros(out_features))
        self._anchor = ca.AnchorBuffer(max_size=16)

    def record_anchor(self, x: torch.Tensor, target: torch.Tensor, max_size: int = 16) -> None:
        self._anchor.record(x, target, max_size=max_size)

    def base_sha256(self) -> str:
        return ca.module_sha256(self.base.weight, self.base.bias)

    def calibrate_gate(self, errors: torch.Tensor, k_std: float = 2.0) -> float:
        err_f = errors.detach().float()
        if err_f.ndim >= 2 and err_f.size(-1) == self._precision.numel():
            var = err_f.reshape(-1, err_f.size(-1)).var(dim=0, unbiased=False).clamp_min(1e-3)
            self._precision.copy_((1.0 / var).to(self._precision.device, self._precision.dtype))
            self._prec_calibrated = True
            flat = err_f.norm(dim=-1).reshape(-1)
        else:
            flat = err_f.reshape(-1)
        std = flat.std(unbiased=False) if flat.numel() > 1 else torch.zeros((), device=flat.device)
        self.tau_gate = self.tau_enter = float((flat.mean() + k_std * std).clamp_min(1e-4).item())
        self.tau_exit = 0.7 * self.tau_enter
        return self.tau_enter

    def snapshot_point_a(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.fast_a.detach().clone(), self.fast_b.detach().clone(), self.fast_bias.detach().clone()  # noqa: E501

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
            g = (s > self.tau_enter).to(self.fast_a.dtype)
            return g if (s.ndim >= 2 and s.shape[-1] == 1) else g.unsqueeze(-1)
        level = float(s.mean().item())
        self._active = (level > self.tau_exit) if self._active else (level > self.tau_enter)
        return torch.tensor(1.0 if self._active else 0.0, device=s.device, dtype=s.dtype)

    def _hidden(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.fast_a
        u = pre + self._h_bias
        return (0.4 * pre + 1.4 * (F.silu(u + 1.0) - 2.0 * F.silu(u) + F.silu(u - 1.0))) if self.nonlinear else pre  # noqa: E501

    def _fast_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * (self._hidden(x) @ self.fast_b + self.fast_bias)

    def forward(self, x: torch.Tensor, surprise: torch.Tensor | float | None = None) -> torch.Tensor:  # noqa: E501
        return self.base(x) + self.gate(surprise) * self._fast_delta(x)

    def _wmse(self, pred: torch.Tensor, target: torch.Tensor, prec: torch.Tensor | None) -> torch.Tensor:  # noqa: E501
        sq = (pred - target).square()
        if prec is None:
            return sq.mean()
        w = prec.to(device=sq.device, dtype=sq.dtype)
        return (sq * (w / w.mean().clamp_min(1e-6))).mean()

    def _resolve_prec(self, precision: torch.Tensor | None) -> torch.Tensor | None:
        return self._precision if (precision is None and self._prec_calibrated) else precision

    def adapt_step(self, x: torch.Tensor, target: torch.Tensor, surprise: torch.Tensor | float,
                   lr: float = 0.05, h_anc: torch.Tensor | None = None,
                   precision: torch.Tensor | None = None) -> float:
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0
        with torch.enable_grad():
            loss = self._wmse(self.forward(x.detach(), surprise), target.detach(), self._resolve_prec(precision))  # noqa: E501
            params = (self.fast_b,) if h_anc is not None else (self.fast_a, self.fast_b, self.fast_bias)  # noqa: E501
            grads = list(torch.autograd.grad(loss, params))
        if h_anc is not None:
            grads[0] = ca.project_nullspace_grad(grads[0], h_anc)
        lr_eff = lr / (1.0 + 0.01 * sum(float(g.norm().item()) for g in grads)) if lr <= 1.0 else lr
        with torch.no_grad():
            for p, g in zip(params, grads, strict=True):
                p.sub_(lr_eff * g)
        return float(loss.item())

    def guarded_adapt_step(
        self, x: torch.Tensor, target: torch.Tensor, surprise: torch.Tensor | float, lr: float = 0.05,  # noqa: E501
        anchor_x: torch.Tensor | None = None, anchor_target: torch.Tensor | None = None,
        max_anchor_drift: float = 1.15, nullspace_project: bool = True, precision: torch.Tensor | None = None,  # noqa: E501
    ) -> tuple[float, bool]:
        if float(self.gate(surprise).max().item()) == 0.0:
            return 0.0, False
        prec, anc = self._resolve_prec(precision), self._anchor.gather(anchor_x, anchor_target, x.device, x.dtype)  # noqa: E501
        eval_act = lambda xx: self.base(xx) + self._fast_delta(xx)  # noqa: E731
        with torch.no_grad():
            loss_a, anc_a = self._wmse(self.forward(x, surprise), target, prec), ca.anchor_mse(eval_act, anc)  # noqa: E501
            h_anc = self._hidden(anc[0]) if (anc is not None and nullspace_project) else None
        snap = self.snapshot_point_a()
        self.adapt_step(x, target, surprise=surprise, lr=lr, h_anc=h_anc, precision=prec)
        with torch.no_grad():
            loss_b, anc_b = self._wmse(self.forward(x, surprise), target, prec), ca.anchor_mse(eval_act, anc)  # noqa: E501
        if not torch.isfinite(loss_b) or float(loss_b.item()) >= float(loss_a.item()) or ca.anchor_drift_exceeded(anc_a, anc_b, max_anchor_drift):  # noqa: E501
            self.rollback_point_a(snap)
            return float(loss_a.item()), True
        return float(loss_b.item()), False

    def reset_fast_weights(self) -> None:
        self._active = False
        with torch.no_grad():
            self.fast_b.zero_(), self.fast_bias.zero_()

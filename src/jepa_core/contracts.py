"""Canonical contracts, typed config, shape guards, and FP32/seed helpers."""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StateBundle:
    """Canonical latent state bundle Psi_t = (z, q, p, w, tau)."""

    z: torch.Tensor
    q: torch.Tensor | None = None
    p: torch.Tensor | None = None
    w: torch.Tensor | None = None
    tau: torch.Tensor | None = None


@dataclass(frozen=True)
class PhaseSpaceLayout:
    """Typed layout for packed phase-space tensors (q, p [, x, y] [, s])."""

    q_dim: int
    has_tao: bool = False
    has_entropy: bool = False

    @property
    def total_dim(self) -> int:
        return (4 if self.has_tao else 2) * self.q_dim + (1 if self.has_entropy else 0)

    def pack(
        self, q: torch.Tensor, p: torch.Tensor,
        x: torch.Tensor | None = None, y: torch.Tensor | None = None,
        s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [q, p]
        if self.has_tao:
            parts.extend([q if x is None else x, p if y is None else y])
        if self.has_entropy:
            parts.append(torch.zeros_like(q[..., :1]) if s is None else s)
        return torch.cat(parts, dim=-1)

    def unpack(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        d = self.q_dim
        out: dict[str, torch.Tensor] = {"q": z[..., :d], "p": z[..., d : 2 * d]}
        idx = 2 * d
        if self.has_tao:
            out["x"], out["y"] = z[..., idx : idx + d], z[..., idx + d : idx + 2 * d]
            idx += 2 * d
        if self.has_entropy:
            out["s"] = z[..., idx : idx + 1]
        return out


@dataclass(frozen=True)
class ToyConfig:
    """Typed hyperparameters for Hybrid JEPA & Stochastic Toy-World (K7/K16)."""

    seed: int = 42
    batch_size: int = 64
    obs_dim: int = 4
    act_dim: int = 2
    hidden_dim: int = 32
    latent_dim: int = 16
    horizon: int = 20
    knots: int = 17
    num_proj: int = 256
    lambda_sigreg: float = 0.03
    snr: float = 9.0
    ridge: float = 1e-3
    sadl_alpha: float = 0.5
    lambda_sadl: float = 0.01
    lambda_flow: float = 1.0
    lambda_eikonal: float = 0.05
    lambda_intact: float = 0.5
    sdf_alpha: float = 4.0
    tau_max: float = 0.0
    tau_gate: float = 0.15
    dt: float = 0.1
    k_max: int = 4
    lr: float = 3e-3
    train_steps: int = 60

    def __post_init__(self) -> None:
        if self.latent_dim % 2 != 0:
            raise ValueError(f"latent_dim must be even for (q, p) split, got {self.latent_dim}")
        if min(self.knots - 2, self.num_proj - 7, self.horizon, self.k_max) < 1 or self.dt <= 0.0:
            raise ValueError("Invalid SIGReg or rollout parameters")


def assert_btd(x: torch.Tensor, name: str = "tensor", dim: int | None = None) -> torch.Tensor:
    """Assert canonical [B, T, D] shape at module boundaries (K3)."""
    if x.ndim != 3 or (dim is not None and x.size(-1) != dim):
        raise ValueError(f"{name} expected [B, T, {dim or 'D'}], got shape {tuple(x.shape)}")
    return x


def check_finite(x: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Fail-fast on NaN/Inf (L5, GS-4)."""
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"Non-finite values detected in {name}: shape={tuple(x.shape)}")
    return x


@contextlib.contextmanager
def fp32_context(device: torch.device) -> Iterator[None]:
    """Disable autocast for FP32-sensitive stats/losses (L5)."""
    dev_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        yield


def get_device(prefer: str | None = None) -> torch.device:
    """Device-agnostic selector (CPU / MPS / CUDA, K17)."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> torch.Generator:
    """Deterministic seed across Python & PyTorch (L3, U7)."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.Generator(device="cpu").manual_seed(seed)

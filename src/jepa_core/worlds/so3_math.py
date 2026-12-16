"""Exact SO(3) unit-quaternion and rotation-matrix primitives (no Euler gimbal lock)."""

from __future__ import annotations

import torch


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product (w, x, y, z) on SO(3)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) exponential map exp(0.5 * rotvec) with small-angle Taylor guard."""
    theta = rotvec.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    scale = torch.where(
        theta > 1e-4, torch.sin(half) / theta.clamp_min(1e-8), 0.5 - theta.square() / 48.0
    )
    return quat_normalize(torch.cat([torch.cos(half), scale * rotvec], dim=-1))


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion [..., 4] (wxyz) to SO(3) rotation matrix [..., 3, 3]."""
    w, x, y, z = quat_normalize(q).unbind(-1)
    r0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1)
    r1 = torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1)
    r2 = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return torch.stack([r0, r1, r2], dim=-2)


def geodesic_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """SO(3) geodesic rotation angle in [0, pi]."""
    dot = (quat_normalize(q1) * quat_normalize(q2)).sum(dim=-1).abs().clamp(0.0, 1.0 - 1e-6)
    return 2.0 * torch.acos(dot)


def tilt_angle(q: torch.Tensor) -> torch.Tensor:
    """Body +Z tilt angle from vertical in [0, pi]."""
    w, x, y, z = quat_normalize(q).unbind(-1)
    r_zz = (w * w + z * z - x * x - y * y).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(r_zz)

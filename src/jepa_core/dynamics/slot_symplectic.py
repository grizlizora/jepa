"""Permutation-equivariant interacting multi-object Hamiltonian predictor over Tao 4d."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.dynamics.symplectic_nets import PotentialNet
from jepa_core.dynamics.tao_symplectic import FullSPDMetricNet, tao_step_4d
from jepa_core.registry import PREDICTORS


@PREDICTORS.register("slot_symplectic")
class SlotSymplecticPredictor(nn.Module):
    """Interacting multi-object Hamiltonian V_self(q_k, a) + 0.5 sum_{k!=j} V_pair(q_k, q_j)."""

    def __init__(
        self,
        slot_dim: int,
        act_dim: int = 2,
        dt: float = 0.1,
        hidden_dim: int = 32,
        tao_omega: float = 10.0,
    ) -> None:
        super().__init__()
        if slot_dim % 2 != 0:
            raise ValueError(f"slot_dim must be even, got {slot_dim}")
        self.q_dim, self.act_dim, self.dt, self.tao_omega = slot_dim // 2, act_dim, dt, tao_omega
        self.v_self = PotentialNet(self.q_dim, act_dim, hidden_dim=hidden_dim)
        self.v_pair = nn.Sequential(
            nn.Linear(self.q_dim + 1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        self.slot_mass = FullSPDMetricNet(self.q_dim, hidden_dim=hidden_dim)

    def potential(self, q_flat: torch.Tensor, a: torch.Tensor, k_slots: int) -> torch.Tensor:
        """Permutation-invariant potential sum_k V_self(q_k, a) + 0.5 sum_{k!=j} V_pair(q_k-q_j)."""
        b, d = q_flat.size(0), self.q_dim
        q = q_flat.view(b, k_slots, d)
        a_exp = a.unsqueeze(1).expand(b, k_slots, self.act_dim)
        v_s = self.v_self(q.reshape(-1, d), a_exp.reshape(-1, self.act_dim)).view(b, k_slots).sum(-1)  # noqa: E501
        if k_slots < 2:
            return v_s
        diff = q.unsqueeze(2) - q.unsqueeze(1)  # [B, K, K, d]
        dist = diff.square().sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        # Summing over all ordered pairs k != j already includes both (q_k - q_j) and (q_j - q_k)
        p_pos = self.v_pair(torch.cat([diff, dist], dim=-1)).squeeze(-1)
        mask = 1.0 - torch.eye(k_slots, device=q.device, dtype=q.dtype).unsqueeze(0)
        v_p = 0.5 * (p_pos * mask).sum(dim=(-1, -2))
        return v_s + v_p

    def _block_inv_mass(self, q_flat: torch.Tensor, k_slots: int) -> torch.Tensor:
        b, d = q_flat.size(0), self.q_dim
        m_slots = self.slot_mass(q_flat.view(b, k_slots, d))  # [B, K, d, d]
        big = torch.zeros(b, k_slots * d, k_slots * d, device=q_flat.device, dtype=q_flat.dtype)
        for k in range(k_slots):
            sl = slice(k * d, (k + 1) * d)
            big[:, sl, sl] = m_slots[:, k]
        return big

    def step_slots(self, z_slots: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Advance multi-object slot state z_slots [B, K, 2d] by dt via Tao 4d splitting."""
        b, k_slots, two_d = z_slots.shape
        d = two_d // 2
        q = z_slots[..., :d].reshape(b, k_slots * d)
        p = z_slots[..., d:].reshape(b, k_slots * d)
        z4 = torch.cat([q, p, q, p], dim=-1)
        z4_n = tao_step_4d(
            z4, a, self.dt,
            pot_fn=lambda qq, aa: self.potential(qq, aa, k_slots),
            inv_mass_fn=lambda qq: self._block_inv_mass(qq, k_slots),
            omega=self.tao_omega,
        )
        kd = k_slots * d
        qn, pn = z4_n[..., :kd].view(b, k_slots, d), z4_n[..., kd : 2 * kd].view(b, k_slots, d)
        return torch.cat([qn, pn], dim=-1)

    def rollout_slots(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out [B, T, K, 2d] persisting Tao 4d shadow states across all T steps."""
        b, k_slots, two_d = z0.shape
        d, kd = two_d // 2, k_slots * (two_d // 2)
        q, p = z0[..., :d].reshape(b, kd), z0[..., d:].reshape(b, kd)
        z4, out = torch.cat([q, p, q, p], dim=-1), []
        for t in range(actions.size(1)):
            z4 = tao_step_4d(
                z4, actions[:, t], self.dt,
                pot_fn=lambda qq, aa: self.potential(qq, aa, k_slots),
                inv_mass_fn=lambda qq: self._block_inv_mass(qq, k_slots),
                omega=self.tao_omega,
            )
            qn, pn = z4[..., :kd].view(b, k_slots, d), z4[..., kd : 2 * kd].view(b, k_slots, d)
            out.append(torch.cat([qn, pn], dim=-1))
        return torch.stack(out, dim=1)

    @staticmethod
    def pair_energy_norm(v_diff: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(v_diff, torch.zeros_like(v_diff))

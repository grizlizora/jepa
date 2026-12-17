"""Cross-Modal JEPA predictor P(z_{-m}, e_m) -> z_hat_m across {vision, audio, text, proprio}."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jepa_core.objectives.sigreg import SIGReg
from jepa_core.registry import PREDICTORS

MODALITIES = ("vision", "audio", "text", "proprio")


@PREDICTORS.register("cross_modal_jepa")
class CrossModalJEPA(nn.Module):
    """Shared cross-modal latent predictor across {vision, audio, text, proprio} with dropout."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.mod_to_idx = {m: i for i, m in enumerate(MODALITIES)}
        self.mod_emb = nn.Embedding(len(MODALITIES), latent_dim)
        self.src_proj = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim)
        )
        self.pred = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim),
        )
        self.tangent_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim)
        )

    def _emb(self, mod: str, ref: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor(self.mod_to_idx[mod], device=ref.device, dtype=torch.long)
        e = self.mod_emb(idx)
        return e.view(*([1] * (ref.ndim - 1)), -1).expand_as(ref)

    def predict_target(
        self,
        modalities: dict[str, torch.Tensor],
        target_mod: str,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        """Predict target modality latent z_hat_m from all other available modalities."""
        ref = modalities[target_mod] if target_mod in modalities else next(iter(modalities.values()))  # noqa: E501
        srcs: list[torch.Tensor] = []
        for m, z in modalities.items():
            if m == target_mod:
                continue
            if z.ndim < ref.ndim:
                z_al = z.unsqueeze(1).expand_as(ref)
            elif z.ndim > ref.ndim:
                z_al = z.mean(dim=1)
            else:
                z_al = z
            srcs.append(self.src_proj(torch.cat([z_al, self._emb(m, z_al)], dim=-1)))
        if not srcs:
            raise ValueError(f"Need at least one source modality distinct from {target_mod!r}")
        if dropout_p > 0.0 and len(srcs) > 1 and self.training:
            keep = [s for s in srcs if float(torch.rand(()).item()) >= dropout_p]
            srcs = keep if keep else [srcs[int(torch.randint(len(srcs), ()).item())]]
        ctx = torch.stack(srcs, dim=0).mean(dim=0)
        return self.pred(torch.cat([ctx, self._emb(target_mod, ctx)], dim=-1))

    def tangent_alignment_loss(
        self,
        delta_z: torch.Tensor,
        z_txt: torch.Tensor,
        temp: float = 0.1,
        detach_delta: bool = False,
    ) -> torch.Tensor:
        """Zero-template symmetric InfoNCE aligning centered text diffs to physical transitions."""
        dz = delta_z.detach() if detach_delta else delta_z
        dz_c = dz - dz.mean(dim=0, keepdim=True)
        zt_c = z_txt - z_txt.mean(dim=0, keepdim=True)
        p_t = F.normalize(self.tangent_proj(zt_c), dim=-1)
        p_d = F.normalize(dz_c, dim=-1)
        logits = (p_t @ p_d.T) / max(temp, 1e-4)
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def cross_modal_loss(
        self,
        modalities: dict[str, torch.Tensor],
        dropout_p: float = 0.25,
        sigreg: SIGReg | None = None,
        lambda_sigreg: float = 0.03,
    ) -> torch.Tensor:
        """Symmetric cross-modal latent prediction loss (targets detached) + optional SIGReg."""
        losses: list[torch.Tensor] = []
        for tgt, z_tgt in modalities.items():
            z_hat = self.predict_target(modalities, tgt, dropout_p=dropout_p)
            losses.append(F.smooth_l1_loss(z_hat, z_tgt.detach()))
        total = torch.stack(losses).mean()
        if sigreg is not None:
            reg = sum(
                sigreg(z.reshape(-1, z.size(-1))) / max(1, z.size(1) if z.ndim == 3 else 1)
                for z in modalities.values()
            )
            total = total + lambda_sigreg * (reg / max(1, len(modalities)))
        return total

    @torch.no_grad()
    def cross_modal_desync(self, z_vis: torch.Tensor, z_aud: torch.Tensor) -> torch.Tensor:
        """Per-frame cross-modal prediction residual ||P(z_vis->aud) - z_aud|| [B, T]."""
        p_a = self.predict_target({"vision": z_vis, "audio": z_aud}, "audio")
        p_v = self.predict_target({"vision": z_vis, "audio": z_aud}, "vision")
        return 0.5 * ((p_a - z_aud).norm(dim=-1) + (p_v - z_vis).norm(dim=-1))

"""In-memory LRU & disk checkpoint cache for zero-retrain WorldSession startups."""

from __future__ import annotations

import copy
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from jepa_core import dynamics as dyn
from jepa_core.live_qa.session_ops import SessionBundle
from jepa_core.models import VisualConvEncoder
from jepa_core.worlds import Arm7DoFGraspWorld, Cube3DPushWorld, TwoRoomMaze, VisualToyWorld

_LRU_MAX = 8
_BUNDLE_CACHE: OrderedDict[tuple[str, int, str, bool, str], SessionBundle] = OrderedDict()


class MlpEnc(nn.Module):
    """Compact residual encoder (cotangent-bundle fiber preserving when phase_split=True)."""

    def __init__(self, obs_dim: int, hid: int, lat: int, phase_split: bool = False) -> None:
        super().__init__()
        self.phase_split, self.d = phase_split, lat // 2
        self.net: nn.Module
        self.proj: nn.Module
        self.skip: nn.Module
        if phase_split:
            n_q, n_p = nn.Sequential(nn.Linear(self.d, hid), nn.SiLU(), nn.Linear(hid, self.d)), nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, self.d))  # noqa: E501
            with torch.no_grad():
                for layer in (n_q[-1], n_p[-1]):
                    assert isinstance(layer, nn.Linear)
                    layer.weight.mul_(0.1)
                    layer.bias.zero_()
            self.net, self.proj, self.skip = n_q, n_p, nn.Identity()
        else:
            self.net = nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU())  # noqa: E501
            self.proj, self.skip = nn.Linear(hid, lat), nn.Linear(obs_dim, lat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.phase_split:
            q, dq = x[..., : self.d], x[..., self.d :]
            return x, torch.cat([q + 0.15 * torch.tanh(self.net(q)), dq + 0.15 * torch.tanh(self.proj(x))], -1)  # noqa: E501
        h = self.net(x)
        return h, 0.35 * self.proj(h) + self.skip(x)


def build_bundle_shells(
    world_name: str, dev: torch.device, integrator: str = "verlet", track_entropy: bool = False,
) -> tuple[SessionBundle, bool]:
    """Instantiate fresh world handles and neural model shells without training."""
    arm = Arm7DoFGraspWorld(dt=0.04) if world_name == "arm_7dof" else None
    c3d = Cube3DPushWorld(dt=0.08) if world_name == "cube3d" else None
    vis = VisualToyWorld(dt=0.1) if world_name == "visual" else None
    maze = TwoRoomMaze(dt=0.1) if world_name in ("two_room", "swm_two_room") else None
    integ = "tao" if (arm is not None and integrator == "verlet") else integrator
    lat, act_dim, sem_dim = ((14, 7, 8) if arm else ((16, 3, 8) if c3d else (12, 2, 8)))
    dt, act_bound = (0.04, 12.0) if arm else ((0.08, 1.0) if c3d else (0.1, 1.0))
    obs_dim = 14 if arm else (13 if c3d else 4)
    is_phase = (vis is None) and (obs_dim == lat) and (2 * act_dim == lat)
    enc: nn.Module = VisualConvEncoder(in_channels=6, latent_dim=lat).to(dev) if vis is not None else MlpEnc(obs_dim, 48 if obs_dim > 4 else 32, lat, phase_split=is_phase).to(dev)  # noqa: E501
    symp = dyn.SymplecticPredictor(lat, act_dim, dt=dt, k_max=1 if is_phase else 2, nonlinear_act=act_dim == 3, anisotropic_mass=act_dim >= 3, integrator=integ, sem_dim=sem_dim).to(dev)  # noqa: E501
    sdf, cow = dyn.ViabilitySDF(lat, alpha=4.0).to(dev), dyn.CoWFastLinear(lat + act_dim, lat, rank=max(4, min(8, act_dim + 1))).to(dev)  # noqa: E501
    with torch.no_grad():
        cow.base.weight.zero_()
        if cow.base.bias is not None:
            cow.base.bias.zero_()
    ent = dyn.GenericEntropyStep(lat, act_dim, dt=dt, integrator=integ, sem_dim=sem_dim).to(dev) if track_entropy else None  # noqa: E501
    pxy, pq = torch.zeros(lat + 1, 2, device=dev), (torch.zeros(lat + 1, 4, device=dev) if c3d else None)  # noqa: E501
    return SessionBundle(c3d=c3d, vis=vis, maze=maze, enc=enc, symp=symp, sdf=sdf, cow=cow, probe_xy=pxy, probe_q=pq, tau_max=0.0, act_dim=act_dim, arm=arm, entropy_step=ent, action_bound=act_bound, integrator=integ), is_phase  # noqa: E501


def save_bundle_checkpoint(bundle: SessionBundle, path: str | Path, world: str, seed: int) -> str:
    """Persist trained SessionBundle weights & base_sha256 to a local checkpoint file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sha = bundle.cow.base_sha256()
    payload: dict[str, Any] = {
        "world": world, "seed": seed, "integrator": bundle.integrator,
        "track_entropy": bundle.entropy_step is not None, "tau_max": float(bundle.tau_max),
        "tau_enter": float(bundle.cow.tau_enter), "tau_exit": float(bundle.cow.tau_exit),
        "base_sha256": sha, "probe_xy": bundle.probe_xy.detach().cpu(),
        "probe_q": None if bundle.probe_q is None else bundle.probe_q.detach().cpu(),
        "enc": bundle.enc.state_dict(), "symp": bundle.symp.state_dict(),
        "sdf": bundle.sdf.state_dict(), "cow": bundle.cow.state_dict(),
        "ent": None if bundle.entropy_step is None else bundle.entropy_step.state_dict(),
    }
    torch.save(payload, p)
    return sha


def load_bundle_checkpoint(
    path: str | Path, world: str, dev: torch.device, integrator: str, track_entropy: bool,
) -> SessionBundle:
    """Load SessionBundle from disk and verify base_sha256 integrity fail-closed."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if str(data.get("integrator")) != integrator or bool(data.get("track_entropy")) != track_entropy:  # noqa: E501
        raise ValueError("CHECKPOINT_METADATA_MISMATCH")
    b, _ = build_bundle_shells(world, dev, integrator, track_entropy)
    b.enc.load_state_dict(data["enc"])
    b.symp.load_state_dict(data["symp"])
    b.sdf.load_state_dict(data["sdf"])
    b.cow.load_state_dict(data["cow"])
    if b.entropy_step is not None and data.get("ent") is not None:
        b.entropy_step.load_state_dict(data["ent"])
    b.probe_xy = data["probe_xy"].to(dev)
    b.probe_q = None if data.get("probe_q") is None else data["probe_q"].to(dev)
    b.tau_max, b.cow.tau_enter, b.cow.tau_exit = float(data["tau_max"]), float(data["tau_enter"]), float(data["tau_exit"])  # noqa: E501
    b.cow.reset_fast_weights()
    if b.cow.base_sha256() != str(data["base_sha256"]):
        raise ValueError("CHECKPOINT_SHA256_MISMATCH")
    return b


def cache_get(key: tuple[str, int, str, bool, str]) -> SessionBundle | None:
    if key not in _BUNDLE_CACHE:
        return None
    _BUNDLE_CACHE.move_to_end(key)
    cloned = copy.deepcopy(_BUNDLE_CACHE[key])
    cloned.cow.reset_fast_weights()
    return cloned


def cache_put(key: tuple[str, int, str, bool, str], bundle: SessionBundle) -> None:
    _BUNDLE_CACHE[key] = copy.deepcopy(bundle)
    _BUNDLE_CACHE.move_to_end(key)
    while len(_BUNDLE_CACHE) > _LRU_MAX:
        _BUNDLE_CACHE.popitem(last=False)

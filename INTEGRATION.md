# Integration Guide: Plugging Hybrid JEPA Core Into Any Backbone

> **Back to overview:** [README.md](README.md) · **License:** [MIT](LICENSE)

**Hybrid JEPA Core** is designed as a lightweight, backbone-agnostic plug-in layer (`PyTorch >= 2.1`, `CPU / MPS / CUDA`). You do **not** need to rewrite or retrain a large vision, video, or robotics foundation model (`DINOv2`, `V-JEPA`, `LeRobot ACT / Diffusion Policy`, `VLA`, or an `LLM` agent). Instead, you attach the physics, safety, and fast-adaptation modules in a compact latent space (`16–64D`) on top of your existing embeddings.

---

## Core Tensor & Precision Contracts

Before wiring modules together, follow these four exact contracts:

1. **Compact even-sized latent `z` (`D_z % 2 == 0`) & $O(D)$ Sketched `SADL`:** Project high-dimensional backbone features (`768–4096D`) into a compact latent (`D_z = 16..64`) where `q = z[..., :D_z//2]` (slow geometry) and `p = z[..., D_z//2:]` (fast momentum). `SADL(sketch_dim=64)` automatically switches to $O(B \cdot D \cdot k + k^3)$ Johnson–Lindenstrauss random sketching whenever `D > 64`, so you can attach `SADL` directly to raw `768–4096D` backbone representations `h` without hitting an $O(D^3)$ bottleneck. `SymplecticPredictor(dissipative=True)` also includes passive Port-Hamiltonian damping (`gamma(q, p) >= 0`) for real-world friction and inelastic contacts.
2. **Use `torch.no_grad()` (NOT `torch.inference_mode()`):** `SymplecticPredictor.step()`, `ShieldedPlanner.plan()`, and `CoWFastLinear.guarded_adapt_step()` internally invoke `torch.autograd.grad` inside `torch.enable_grad()`, which works cleanly under `torch.no_grad()` (with zero 2nd-order graph leaks in `v0.2.0`), whereas `torch.inference_mode()` disables autograd completely.
3. **Keep `ViabilitySDF` and `SIGReg` in `FP32`:** `calibrate_conformal_tau` and `SIGReg` run in `FP32` for numerical stability.
4. **Reset `CoWFastLinear` between episodes:** Call `cow.reset_fast_weights()` (or `cow.rollback_point_a(snap)`) at episode boundaries.

---

## Recipe 1: Frozen or Trainable Vision / Video Backbone (`DINOv2` / `V-JEPA`)

Single-frame frozen vision encoders (e.g., `DINOv2`) do not encode velocity `p`. Stack two consecutive pooled embeddings `[f_{t-1}, f_t]` into a thin trainable neck `(h, z)` and attach `SIGReg + SADL`, `SymplecticPredictor`, `ConditionalFlowField`, and `ViabilitySDF`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.dynamics import (
    SymplecticPredictor,
    ViabilitySDF,
    calibrate_conformal_tau,
    self_supervised_sdf_loss,
)
from jepa_core.objectives import ConditionalFlowField, SADL, SIGReg, cfm_loss


class BackboneJepaAdapter(nn.Module):
    """Wraps any pooled backbone feature sequence f [B, T, D_in] into (h, z=[q, p])."""

    def __init__(self, d_in: int, d_h: int = 64, d_z: int = 16) -> None:
        super().__init__()
        self.neck = nn.Sequential(nn.Linear(d_in * 2, d_h), nn.SiLU())
        self.proj = nn.Linear(d_h, d_z)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # feats: [B, T, D_in] (e.g. pooled DINOv2 / V-JEPA tokens)
        prev = torch.cat([feats[:, :1], feats[:, :-1]], dim=1)
        h = self.neck(torch.cat([prev, feats], dim=-1))  # [B, T, d_h]
        return h, self.proj(h)                           # [B, T, d_z]


# Example dimensions: DINOv2-small (384D) -> compact 16D symplectic latent
adapter = BackboneJepaAdapter(d_in=384, d_h=64, d_z=16)
symp = SymplecticPredictor(latent_dim=16, act_dim=6, dt=0.1, k_max=2, nonlinear_act=True)
flow = ConditionalFlowField(latent_dim=16, act_dim=6, hidden_dim=64)
sdf = ViabilitySDF(state_dim=16, alpha=4.0, hidden_dim=48)
sigreg, sadl = SIGReg(knots=17, num_proj=128), SADL(snr=9.0, ridge=1e-3, alpha=0.5)

# Training step on a batch of backbone features [B, T+1, 384] and actions [B, T, 6]
feats = torch.randn(16, 11, 384)
acts = torch.randn(16, 10, 6).clamp(-1.0, 1.0)
h, z = adapter(feats)  # [B, T+1, 64], [B, T+1, 16]

with torch.no_grad():
    d_zero = sigreg(torch.zeros_like(z[:, 0]))

d_z = sigreg(z[:, 0])
q_dim = z.size(-1) // 2
q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / symp.dt

loss_dyn = (
    0.03 * d_z
    + 0.01 * sadl(h[:, 0], z[:, 0], d_z, d_zero)
    + F.mse_loss(q_dot, symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:])
    + F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
    + 0.3 * cfm_loss(flow, z[:, :-1], acts, z[:, 1:].detach())
)
loss_dyn.backward()

# Self-supervised 4D State-SDF (zero oracle safety labels)
with torch.no_grad():
    z_det = z.detach()
    z_pred = symp.step(z_det[:, :-1], acts)
    residuals = (z_det[:, 1:] - z_pred).norm(dim=-1)
loss_sdf = self_supervised_sdf_loss(sdf, z_det[:, 1:], residuals, lambda_eikonal=0.1, mad_k=2.0)
loss_sdf.backward()

# Calibrate split-conformal safety threshold on clean validation latents
tau_max = calibrate_conformal_tau(sdf, z[:, :-1].detach(), alpha=0.05)
```

> **Note on passive video (no actions):** Pass `act_dim=0` and empty action tensors `torch.zeros(B, T, 0)` if you only need representation & dynamics learning without control.

---

## Recipe 2: Robotics Policy Shield & Test-Time Adaptation (`LeRobot ACT` / `Diffusion Policy` / `VLA`)

You can keep your existing robotics policy (`ACT`, `Diffusion Policy`, `SmolVLA`, etc.) completely unchanged and wrap its predicted action chunks with:
1. **Chunk-level Fail-Closed `ViabilitySDF` Shield** (rejects unsafe table/obstacle contacts before motors execute), and
2. **`CoWFastLinear` Residual Adaptation** (adapts to sudden friction, load, or camera shifts online while keeping `base_sha256` immutable).

```python
import torch

from jepa_core.dynamics import CoWFastLinear, SymplecticPredictor, ViabilitySDF

latent_dim, act_dim = 16, 6
symp = SymplecticPredictor(latent_dim=latent_dim, act_dim=act_dim, dt=0.1, k_max=2)
sdf = ViabilitySDF(state_dim=latent_dim)
cow = CoWFastLinear(in_features=latent_dim + act_dim, out_features=latent_dim, rank=4)

# Zero frozen base so CoW acts purely as an additive fast-weight residual delta
with torch.no_grad():
    cow.base.weight.zero_()
    cow.base.bias.zero_()
cow.calibrate_gate(torch.full((32,), 0.05), k_std=2.0)
snap = cow.snapshot_point_a()
base_hash = cow.base_sha256()

# Runtime loop (use torch.no_grad(), NOT torch.inference_mode())
with torch.no_grad():
    z_t = torch.randn(1, latent_dim)
    prev_act = torch.zeros(1, act_dim)
    # Candidate action chunks [N_cands, K_steps, act_dim] from ACT / Diffusion Policy
    action_chunks = torch.randn(8, 5, act_dim).clamp(-1.0, 1.0)
    tau_max = 0.0
    last_err = 0.0

    cur = z_t.expand(action_chunks.size(0), -1)
    w_max = torch.full((action_chunks.size(0),), -1e9)
    for k in range(action_chunks.size(1)):
        a_k = action_chunks[:, k]
        cur = symp.step(cur, a_k) + cow(torch.cat([cur, a_k], dim=-1), surprise=last_err)
        w_max = torch.maximum(w_max, sdf(cur))

    safe_mask = ViabilitySDF.is_safe(w_max, tau_max)
    if safe_mask.any():
        best_idx = int(w_max.masked_fill(~safe_mask, float("inf")).argmin().item())
        exec_act = action_chunks[best_idx : best_idx + 1, 0]
    else:
        # Fail-closed damped braking fallback
        exec_act = (-0.5 * prev_act).clamp(-1.0, 1.0)

# After stepping real robot and observing z_next: guarded CoW adaptation
z_next = torch.randn(1, latent_dim)
with torch.no_grad():
    z_pred = symp.step(z_t, exec_act)
    surprise = float((z_next - z_pred).norm().item())
loss, rolled_back = cow.guarded_adapt_step(
    torch.cat([z_t, exec_act], dim=-1), z_next - z_pred, surprise=surprise, lr=0.05
)

# Roll back fast weights cleanly between episodes (base weights never mutate)
cow.rollback_point_a(snap)
assert cow.base_sha256() == base_hash
```

> **Using `ShieldedPlanner` / `ExAbsHierarchicalPlanner` directly:** Any custom policy actor works via duck-typing if `actor(z, intent, prev_act)` returns `(mean [B, A], log_std [B, A])` in `[-1, 1]` (plus `actor.mean_head.out_features = act_dim` for `ExAbsHierarchicalPlanner`).

---

## Recipe 3: LLM / Agentic Tool Control (Native MCP `stdio` JSON-RPC 2.0)

### Option A — Plug-and-Play MCP Server (Recommended, Zero `npm install`)

Any MCP-compatible client (**Claude Desktop, Claude Code, Cursor, Antigravity, Windsurf**) can connect directly to `jepa/mcp/src/server.ts` using standard `stdio` JSON-RPC 2.0:

```json
{
  "mcpServers": {
    "jepa": {
      "command": "node",
      "args": ["--experimental-strip-types", "/ABS/PATH/TO/jepa/mcp/src/server.ts"]
    }
  }
}
```

It auto-spawns `jepa_core.live_qa.daemon` over a Unix socket and exposes all **11 JEPA `v0.4.0` tools** (`jepa_start_world`, `jepa_status`, `jepa_plan_step`, `jepa_check_action`, `jepa_inject_fault`, `jepa_snapshot`, `jepa_rollback`, `jepa_reality_gate`, `jepa_analyze_media`, `jepa_verify_formal`, `jepa_stop`), verified by `node --experimental-strip-types --test mcp/test/mcp-server.test.ts`. See [mcp/AGENT_HELM_SCENARIOS.md](mcp/AGENT_HELM_SCENARIOS.md) for interactive Agent-at-the-Helm missions (including `arm_7dof` with `integrator="tao"` + `track_entropy=true`, multimodal `audio_path`/`text_command`, and live Z3/SymPy/Quint `jepa_verify_formal`). Run `uv sync --extra vision` if you want `jepa_analyze_media` to use `facebook/dinov2-small` (`Apache-2.0`) on real photos/videos (otherwise it works offline via `VisualConvEncoder`).

### Option B — Direct Unix-Socket JSON-Line RPC (Custom Python Agents)

When an LLM acts as a high-level commander (translating user instructions into goals/subgoals), keep continuous physics and safety enforcement inside the JEPA daemon over a Unix domain socket (1 JSON-line request → 1 JSON-line response per connection):

```bash
# Start the local PyTorch JEPA daemon
PYTHONPATH=src uv run python -m jepa_core.live_qa.daemon --sock /tmp/jepa_qa.sock
```

```python
import json
import socket


def jepa_rpc(sock_path: str, cmd: str, args: dict | None = None) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(120.0)
        s.connect(sock_path)
        s.sendall((json.dumps({"cmd": cmd, "args": args or {}}) + "\n").encode("utf-8"))
        with s.makefile("r", encoding="utf-8") as rf:
            return json.loads(rf.readline())


# 1. Start a live world ("two_room" | "cube3d" | "visual" | "swm_two_room" | "arm_7dof")
jepa_rpc("/tmp/jepa_qa.sock", "start", {"world": "arm_7dof", "seed": 42, "integrator": "tao", "track_entropy": True})

# 2. High-level goal planned through the neural ViabilitySDF shield
res = jepa_rpc("/tmp/jepa_qa.sock", "plan-step", {"goal_q": [0.3, -0.2, 0.15, -0.3, 0.1, 0.15, 0.0], "steps": 4})

# 3. Run machine-checked formal certificates (Z3, SymPy, Quint + ITF replay)
formal = jepa_rpc("/tmp/jepa_qa.sock", "verify-formal", {"checks": ["z3", "sympy", "quint"]})

# 4. Inject a physics fault ("FRICTION_SHIFT" | "OCCLUSION" | "IMPULSE_NOISE" | "DOOR_SHIFT")
jepa_rpc("/tmp/jepa_qa.sock", "fault", {"action": "apply", "id": "FRICTION_SHIFT"})
jepa_rpc("/tmp/jepa_qa.sock", "stop")
```

Supported commands: `start`, `status`, `plan-step`, `raw-action`, `fault`, `snapshot`, `rollback`, `suite`, `reality-gate`, `analyze-media`, `verify-formal`, `stop`.

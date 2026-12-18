# Integration Guide: Plugging Hybrid JEPA Core (`v1.0.0`) Into Any Backbone

> **Back to overview:** [README.md](README.md) · **License:** [MIT](LICENSE)

**Hybrid JEPA Core (`v1.0.0`)** is designed as a lightweight, backbone-agnostic plug-in layer (`PyTorch >= 2.1`, `numpy >= 1.24`, `CPU / MPS / CUDA`). You do **not** need to rewrite or retrain a large vision, video, robotics, or LLM/VLM foundation model (`DINOv2`, `V-JEPA`, `LeRobot ACT / Diffusion Policy`, `VLA`, or an `LLM` transformer). Instead, you attach the physics, 2×2 coupled belief-filtering, subpixel 3D perception (`Spatial3DParticleFilter` + biological $\tau$-divergence TTC), semantic subspace, safety, and scale-invariant `float64` fast-adaptation modules in a compact latent space (`16–64D`) on top of your existing embeddings — or connect externally via the zero-dependency 14-tool symbiotic `stdio` MCP server (including zero-backlog continuous visual stream `jepa_stream`, `physics_prior` + localized `zones` with optional `metric_size_m`/`fov_deg`, `detail_request`, `jepa_report_verdict`, `zero_retrain`, `regime_mode`).

### Why Standalone JEPA Cannot Replace an LLM (`LLM Commander → JEPA Instrument`)

By the **Data Processing Inequality**, a standalone JEPA encoder compressing observations into a compact latent state cannot reconstruct unseen material, metric scale, or intent priors (*glass vs. steel, 9 cm mug vs. 2 m boulder, slippery water puddle vs. dry shadow, or intentional sci-fi portal rules*) before first contact. In `v1.0.0`, the LLM acts as the **Commander** injecting global or localized `physics_prior.zones` (including optional `metric_size_m` and `fov_deg`) and `text_embed` into `c_sem`, JEPA acts as the **Instrument** running symplectic dynamics, 2×2 $(q,p)$ `LatentBeliefFilter`, continuous latest-frame `jepa_stream` (`spatial_3d`: subpixel ROI, scale-free biological $\tau$-TTC, and metric 3D particle/Fisher tracking only when anchored), and `ViabilitySDF` while emitting epistemic `detail_request`, and the LLM closes the loop via `jepa_report_verdict` or `override_reanchor`.

---

## Core Tensor & Precision Contracts

1. **Structured latent `[q, p [, c_sem]]` (`PhaseSpaceLayout`) & $O(D)$ `SADL`:** Project high-dimensional backbone features (`768–4096D`) into an even mechanical latent (`q = z[..., :d]`, `p = z[..., d:2d]`) plus an optional non-Hamiltonian semantic subspace `c_sem` (`sem_dim >= 0`) so text, lighting, or discrete switches evolve via gated residual transitions without forcing momentum $p = M\dot{q}$ onto them. `SADL(use_slq=True)` or multi-sketch `SADL(sketch_dim=64, num_sketches=4)` runs in $O(D)$ time directly on `768–4096D` hidden states `h`.
2. **Use `torch.no_grad()` (NOT `torch.inference_mode()`):** `SymplecticPredictor.step()`, `ShieldedPlanner.plan()`, and `CoWFastLinear.guarded_adapt_step()` invoke `torch.autograd.grad` inside `torch.enable_grad()` (with zero 2nd-order graph leaks under `torch.no_grad()`), whereas `torch.inference_mode()` disables autograd completely.
3. **Keep `ViabilitySDF` and `SIGReg` in `FP32`:** Gauss–Hermite `SIGReg`, Cholesky `kinetic_whitened_sigreg`, and `calibrate_conformal_tau` run in `FP32` for numerical stability.
4. **Reset `CoWFastLinear` between episodes & populate anchors:** Record nominal clean transitions via `cow.record_anchor(x_clean, target_clean)` so the Tikhonov/EWC natural-gradient guard protects prior regimes, and call `cow.reset_fast_weights()` (or `cow.rollback_point_a(snap)`) at episode boundaries.

---

## Recipe 1: Frozen or Trainable Vision / Video Backbone (`DINOv2` / `V-JEPA`)

Single-frame frozen vision encoders (`DINOv2`) do not encode velocity `p`. Stack two consecutive pooled embeddings `[f_{t-1}, f_t]` into a thin trainable neck `(h, z)` and attach Gauss–Hermite `SIGReg + SADL`, `SymplecticPredictor`, Composite `Residual-CFM`, and self-supervised `ViabilitySDF`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import (
    ConditionalFlowField,
    SADL,
    SIGReg,
    SymplecticPredictor,
    ViabilitySDF,
    residual_cfm_loss,
)
from jepa_core.dynamics import calibrate_conformal_tau, self_supervised_sdf_loss


class BackboneJepaAdapter(nn.Module):
    """Wraps any pooled backbone feature sequence f [B, T, D_in] into (h, z=[q, p])."""

    def __init__(self, d_in: int, d_h: int = 64, d_z: int = 16) -> None:
        super().__init__()
        self.neck = nn.Sequential(nn.Linear(d_in * 2, d_h), nn.SiLU())
        self.proj = nn.Linear(d_h, d_z)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev = torch.cat([feats[:, :1], feats[:, :-1]], dim=1)
        h = self.neck(torch.cat([prev, feats], dim=-1))
        return h, self.proj(h)


adapter = BackboneJepaAdapter(d_in=384, d_h=64, d_z=16)
symp = SymplecticPredictor(latent_dim=16, act_dim=6, dt=0.1, k_max=2, nonlinear_act=True, integrator="tao")
flow = ConditionalFlowField(latent_dim=16, act_dim=6, hidden_dim=64, residual=True)
sdf = ViabilitySDF(state_dim=16, alpha=4.0, hidden_dim=48)
sigreg, sadl = SIGReg(knots=17, num_proj=128), SADL(snr=9.0, ridge=1e-3, alpha=0.5, use_slq=True)

feats = torch.randn(16, 11, 384)
acts = torch.randn(16, 10, 6).clamp(-1.0, 1.0)
h, z = adapter(feats)

with torch.no_grad():
    d_zero = sigreg(torch.zeros_like(z[:, 0]))

d_z = sigreg(z.reshape(-1, z.size(-1))) / z.size(1)
q_dim = z.size(-1) // 2
q_dot = (z[:, 1:, :q_dim] - z[:, :-1, :q_dim]) / symp.dt
z_drift = symp.step(z[:, :-1], acts)

loss_dyn = (
    0.03 * d_z
    + 0.01 * sadl(h[:, 0], z[:, 0], d_z, d_zero)
    + F.mse_loss(q_dot, symp.inv_mass(z[:, :-1, :q_dim]).detach() * z[:, 1:, q_dim:])
    + F.mse_loss(symp.rollout(z[:, 0], acts), z[:, 1:].detach())
    + 0.3 * residual_cfm_loss(flow, z[:, :-1], acts, z[:, 1:], z_drift)
)
loss_dyn.backward()

with torch.no_grad():
    z_det = z.detach()
    residuals = (z_det[:, 1:] - z_drift.detach()).norm(dim=-1)
loss_sdf = self_supervised_sdf_loss(sdf, z_det[:, 1:], residuals, lambda_eikonal=0.1, mad_k=2.0)
loss_sdf.backward()

tau_max = calibrate_conformal_tau(sdf, z[:, :-1].detach(), alpha=0.05)
```

---

## Recipe 2: Robotics Policy Shield & Test-Time Adaptation (`LeRobot ACT` / `Diffusion Policy` / `VLA`)

Wrap any existing robotics policy (`ACT`, `Diffusion Policy`, `SmolVLA`) with:
1. **Chunk-level Fail-Closed `ViabilitySDF` Shield** + **ACI (`update_conformal_tau`)**, and
2. **`CoWFastLinear` Tikhonov/EWC Residual Adaptation** with diversity `record_anchor(...)` and immutable `base_sha256`.

```python
import torch

from jepa_core import CoWFastLinear, SymplecticPredictor, ViabilitySDF
from jepa_core.dynamics import update_conformal_tau

latent_dim, act_dim = 16, 6
symp = SymplecticPredictor(latent_dim=latent_dim, act_dim=act_dim, dt=0.1, k_max=2, integrator="tao")
sdf = ViabilitySDF(state_dim=latent_dim)
cow = CoWFastLinear(in_features=latent_dim + act_dim, out_features=latent_dim, rank=8)

with torch.no_grad():
    cow.base.weight.zero_()
    cow.base.bias.zero_()
cow.calibrate_gate(torch.full((32,), 0.05), k_std=2.0)
snap = cow.snapshot_point_a()
base_hash = cow.base_sha256()

tau_max, last_base_surp = 0.0, 0.0
with torch.no_grad():
    z_t = torch.randn(1, latent_dim)
    prev_act = torch.zeros(1, act_dim)
    action_chunks = torch.randn(8, 5, act_dim).clamp(-1.0, 1.0)
    cur = z_t.expand(action_chunks.size(0), -1)
    w_max = torch.full((action_chunks.size(0),), -1e9)
    for k in range(action_chunks.size(1)):
        a_k = action_chunks[:, k]
        cur = symp.step(cur, a_k) + cow(torch.cat([cur, a_k], dim=-1), surprise=last_base_surp)
        w_max = torch.maximum(w_max, sdf(cur))
    safe_mask = ViabilitySDF.is_safe(w_max, tau_max)
    exec_act = (
        action_chunks[int(w_max.masked_fill(~safe_mask, float("inf")).argmin().item()), 0:1]
        if safe_mask.any()
        else (-0.5 * prev_act).clamp(-1.0, 1.0)
    )

# Observe real next state: record clean anchors, adapt under shift, and update ACI tau_max
z_next = torch.randn(1, latent_dim)
with torch.no_grad():
    z_pred = symp.step(z_t, exec_act)
    za = torch.cat([z_t, exec_act], dim=-1)
    last_base_surp = float((z_next - z_pred).norm().item())
if last_base_surp <= cow.tau_enter:
    cow.record_anchor(za, z_next - z_pred)
loss, rolled_back = cow.guarded_adapt_step(za, z_next - z_pred, surprise=last_base_surp, lr=0.05)
tau_max = update_conformal_tau(tau_max, violated=False, alpha=0.05, gamma=0.02)

cow.rollback_point_a(snap)
assert cow.base_sha256() == base_hash
```

---

## Recipe 3: Direct Under-the-Hood LLM / VLM World-Model Integration (`v1.0.0`)

Attach Hybrid JEPA Core directly to an LLM/VLM transformer's final hidden states (`hidden_states[-1]`) alongside multi-object `SlotVisualEncoder`, `CrossModalJEPA` (Centered Tangent Alignment), `LatentBeliefFilter` for occluded states, `PhaseSpaceLayout(q_dim, sem_dim)`, `GenericEntropyStep` (`Tao 4d` + convex $U(s)$ / $T(s)$ entropy feedback), and centered matrix-free `SADL(use_slq=True)`:

```python
import torch
import torch.nn as nn

from jepa_core import (
    CrossModalJEPA,
    GenericEntropyStep,
    PhaseSpaceLayout,
    SADL,
    SIGReg,
    SlotVisualEncoder,
    TextCommandEncoder,
)

# 1. Multi-object slots [B, T, K, D] + LLM hidden_states[-1] projected into shared latent space
slot_enc = SlotVisualEncoder(in_channels=3, num_slots=4, hidden_dim=32, latent_dim=16)
txt_enc = TextCommandEncoder(vocab_dim=128, latent_dim=16, embed_dim=4096)
llm_to_sem = nn.Linear(4096, 8)
cross_modal = CrossModalJEPA(latent_dim=16, hidden_dim=64)

# 2. Structured [q(8), p(8), s(1), c_sem(8)] metriplectic physics + semantic channel
layout = PhaseSpaceLayout(q_dim=8, has_tao=False, has_entropy=True, sem_dim=8)
gen_step = GenericEntropyStep(latent_dim=16, act_dim=4, dt=0.05, integrator="tao", use_gauge=True, sem_dim=8)
sigreg, sadl = SIGReg(knots=17, num_proj=128), SADL(use_slq=True)

frames = torch.randn(4, 2, 3, 64, 64)
llm_hidden = torch.randn(4, 4096)  # e.g. outputs.hidden_states[-1][:, -1]
_, z_slots = slot_enc(frames)      # [4, 2, 4, 16]
z_vis = z_slots[:, -1].mean(dim=1) # pooled scene latent [4, 16]
z_txt = txt_enc.encode_text("", device=frames.device, text_embed=llm_hidden)
c_sem = llm_to_sem(llm_hidden)

# Cross-modal alignment (vision <-> LLM text) + O(D) SLQ anti-collapse on 4096D LLM states
loss_cm = cross_modal.cross_modal_loss({"vision": z_vis, "text": z_txt}, dropout_p=0.25, sigreg=sigreg)
with torch.no_grad():
    d0 = sigreg(torch.zeros_like(z_txt))
dz = sigreg(z_txt)
loss_slq = sadl(llm_hidden, z_txt, dz, d0)

# Advance physics [q, p] via Tao 4d + GENERIC entropy s while c_sem evolves via gated residual
z_ent = layout.pack(z_vis[:, :8], z_vis[:, 8:], s=torch.zeros(4, 1), c_sem=c_sem)
z_next, ds = gen_step.step(z_ent, torch.zeros(4, 4), apply_dissipation=True, sub_steps=2)
assert float(ds.min().item()) >= 0.0
```

---

## Recipe 4: LLM / Agentic Tool Control (14-Tool Native `stdio` MCP Server)

### Option A — Plug-and-Play MCP Server (Zero `npm install`, Optional JSONL Trace Recorder)

Connect **Claude Desktop, Claude Code, Cursor, Antigravity, or Windsurf** directly to `jepa/mcp/src/server.ts` (`Node.js >= 22.18`):

```json
{
  "mcpServers": {
    "jepa": {
      "command": "node",
      "args": ["--experimental-strip-types", "/ABS/PATH/TO/jepa/mcp/src/server.ts"],
      "env": {
        "JEPA_MCP_TRACE_OUT": "/tmp/jepa_mcp_trace.jsonl"
      }
    }
  }
}
```

Exposes all **14 `v1.0.0` symbiotic MCP tools** (with continuous latest-frame-wins `jepa_stream` + `spatial_3d` subpixel ROI / biological $\tau$-TTC / LLM-anchored 3D particle-Fisher tracking, bidirectional `physics_prior` + localized `zones` + `metric_size_m`/`fov_deg` + `text_embed` → `c_sem`, `zero_retrain` / `checkpoint_path` with fail-closed metadata checks, structured `physics_telemetry` + `detail_request` + `belief_trace_var`, `jepa_report_verdict` → bounded ACI, and `regime_mode`: `strict` | `advisory` | `override_reanchor`):
`jepa_start_world`, `jepa_reset_world`, `jepa_status`, `jepa_plan_step` *(fail-closed on `steps <= 0`)*, `jepa_check_action`, `jepa_report_verdict`, `jepa_inject_fault` *(fail-closed on invalid `action` or missing `id`)*, `jepa_snapshot`, `jepa_rollback`, `jepa_reality_gate` *(includes `two_room`, `cube3d`, `visual`, `arm_7dof`, SWM)*, `jepa_analyze_media` *(deterministic 4-modality coarse-to-fine + `spatial_3d` subpixel/$\tau$-TTC/3D particle tracking on video, `photo_spatial` + `roi_bbox`, `fine_zoom`, 8/16/24/32-bit & 48 kHz STFT `refined_desync_sec`, `text_embed`, localized `zones`, `use_slq`, `seed`)*, `jepa_stream` *(zero-backlog latest-frame-wins continuous camera/MuJoCo visual stream emitting `spatial_3d`, adaptive MAD/Weber–Fechner + 2×2 `LatentBeliefFilter` + live `zones`/`metric_size_m` update on `<1 ms` `poll`)*, `jepa_verify_formal` *(live Z3 incl. Joseph belief contraction, SymPy incl. 2×2 Cholesky whitening, pinhole $\tau$-TTC identity & 3-point CTA, Quint + 6-action two-sided ITF replay)*, and `jepa_stop`.

### Continuous Live Camera / MuJoCo Ingestion (`jepa_stream` + `spatial_3d`)

```python
from jepa_core.live_qa import LiveStreamEngine

# Attach once to a live MuJoCo camera file (or watch_dir / push_buffer / ffmpeg camera URL)
stream = LiveStreamEngine(source="watch_file", target="/tmp/sim_cam.png", backbone="visual_conv")
snap = stream.poll(
    physics_prior={"zones": [{"label": "cup", "bbox": [0.5, 0.5, 0.9, 0.9], "fragility": 0.95, "metric_size_m": 0.09, "fov_deg": 60.0}]}
)
print(snap["spatial_3d"], snap["physics_telemetry"]["detail_request"])
stream.stop()
```

Verify both MCP suites offline:
```bash
node --experimental-strip-types --test mcp/test/mcp-server.test.ts mcp/test/helm-missions.test.ts
```

### Option B — Direct Unix-Socket JSON-Line RPC

```bash
PYTHONPATH=src uv run python -m jepa_core.live_qa.daemon --sock /tmp/jepa_qa.sock
```

Supported commands: `start`, `reset-world`, `status`, `plan-step`, `raw-action`, `report-verdict`, `fault`, `snapshot`, `rollback`, `suite`, `reality-gate`, `analyze-media`, `stream`, `verify-formal`, `stop`.

---

## Recipe 5: IntPhys 2 Leaderboard Evaluation (`recipes/intphys2_eval.py`)

Keep the `facebook/IntPhys2` dataset (`--data-dir`) and generated `.jsonl`/`.json` outputs (`--output`, `--summary-json`) strictly **outside** the `jepa/` repository:

```bash
uv run python -m recipes.intphys2_eval \
  --data-dir /ABS/PATH/TO/benchmarks/intphys2/dataset \
  --split HeldOut \
  --output /ABS/PATH/TO/benchmarks/intphys2/heldout_submission.jsonl \
  --backbone visual_conv --offline --max-frames 32
```

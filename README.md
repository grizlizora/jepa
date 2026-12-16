# Hybrid JEPA Core

**Axiom-Breaking World Model Architecture: Symplectic Control-Affine Dynamics, Self-Supervised 4D Manifold Barrier (`State-SDF`), Fail-Closed Shield, CoW Fast Weights, and 3D `SO(3)` Planning**

**License:** [MIT](LICENSE) · **Integration Guide:** [INTEGRATION.md](INTEGRATION.md) · **Author:** Roman Vaida ([github.com/grizlizora](https://github.com/grizlizora))

---

## 1. Overview & Why Classic JEPA Breaks

Joint Embedding Predictive Architectures (JEPA) avoid pixel-level generation by predicting in an abstract latent space. However, conventional JEPA world models fail in long-horizon physical planning due to four structural flaws:

1. **Representation & Lazy-Encoder Collapse:** Soft heuristics (`EMA`, `stop-gradient`) can allow the backbone representation `h` to collapse or stagnate even when the projection `z` looks statistically healthy.
2. **Latent Drift & Geometry-Momentum Mixing:** Flat latent vectors mix static spatial geometry `q` with fast momentum `p`, causing unbounded error growth over 20–65+ step rollouts.
3. **Multimodal Averaging:** Deterministic single-step MSE predictors average incompatible futures (e.g., going left vs. going right around an obstacle), producing physically impossible trajectories.
4. **Off-Manifold Hallucinations During Planning:** Planners optimize actions blindly in latent space without an explicit physical validity boundary, leading to wall collisions, boundary violations, or 3D tipping.

Instead of patching these symptoms with larger datasets or heuristic regularizers, **Hybrid JEPA Core** replaces the underlying axioms directly in PyTorch (`58` `.py` files, `<= 135L` per source file) plus a zero-dependency TypeScript `stdio` MCP server (`4` `.ts` files, `433` lines).

---

## 2. Market Axioms vs. Axiom-Breaking Core

| Axis | Conventional Market JEPA | Hybrid JEPA Core (This Repository) |
| :--- | :--- | :--- |
| **1. Anti-Collapse** | Heuristic `EMA` + `stop-gradient` | **`SIGReg` + Gradient-Isolated $O(D)$ Sketched `SADL`:** enforces isotropic Gaussian statistics on `z` while penalizing collapsed backbone `h` linearly in `D` (`sketch_dim=64`, tested at `D=4096`) |
| **2. Latent Structure** | Monolithic flat latent vector | **Orthogonal `q/p` Separation + `Port-Hamiltonian Symplectic`:** `V_int(q) - q^T F(a)` with passive dissipation `exp(-gamma(q,p)*dt)` (`gamma >= 0`) and multi-step rollout consistency |
| **3. Uncertain Futures** | Single-point MSE regression (averages branches) | **`ConditionalFlowField` (`CFM`):** captures bimodal/multimodal trajectories without averaging incompatible paths |
| **4. Manifold Validity** | Blind latent planning (no physical barrier) | **Self-Supervised 4D `State-SDF` + Conformal `tau_max` + `Fail-Closed Shield`:** learns hazard boundaries *without* oracle safety labels via anomaly signals + directional Eikonal regularization |
| **5. Inference Adaptation** | Static frozen weights on distribution shift | **`CoW Fast Weights` (Point-A/B Rollback):** guarded local adaptation on high prediction error (`FRICTION_SHIFT`, `OCCLUSION`) with `base_sha256` immutability |
| **6. Long-Horizon Control** | Greedy short-horizon MPC/CEM | **`ExAbs` Latent Subgoal Graph + Iterative Shield:** builds execution-aware subgoal graphs for 65-step maze navigation (`TwoRoom`) |
| **7. 3D Rotations** | Euler angles / unconstrained vectors | **3D `SO(3)` Simulator & Euclidean Latent:** exact `SO(3)` unit quaternions (`exp(0.5 * rotvec)`) & geodesic angle metrics in the 3D physics world, paired with a compact Euclidean $\mathbb{R}^{16}$ phase-space predictor |

---

## 3. Mathematical & Logical Foundations

### A. Anti-Collapse Without Teacher-Student Heuristics (`SIGReg + Sketched SADL`)
- `SIGReg` matches projected latent slices of `z` to an isotropic Gaussian prior, removing `EMA` / `stop-gradient` teacher-student asymmetry.
- `SADL` (*Supply and Demand Loss*) is gradient-isolated so it explicitly prevents backbone `h` collapse even when `z` is artificially Gaussianized, and uses **Johnson–Lindenstrauss random-projection sketching** (`sketch_dim=64`) when `D > 64` to reduce complexity from $O(D^3)$ to **$O(B \cdot D \cdot k + k^3)$** (verified up to `D = 4096`).

### B. Control-Affine Port-Hamiltonian Dynamics ($\dot{q} = M^{-1}(q)p$, Passive Dissipation)
- Instead of unconstrained MLP step transitions `z_{t+1} = z_t + MLP(z_t, a_t)`, the predictor separates generalized coordinates `q` and momenta `p`, combining a control-affine Hamiltonian potential `V_int(q) - q^T F(a)` with a **passive Port-Hamiltonian Strang-splitting dissipation step** `p <- exp(-gamma(q, p) * dt) * p` (`gamma >= 0` via `DissipationNet`).
- This models real-world friction and inelastic contacts passively (zero energy blow-up) while preserving phase-space structure across long horizons (`20–65` steps) and 3D `SO(3)` benchmark rollouts.

### C. Self-Supervised 4D `State-SDF` & Fail-Closed Shield
- Rather than relying on simulator `unsafe` oracle labels during training, `ViabilitySDF` discovers physical hazards **self-supervised** from trajectory discontinuities (e.g., velocity/direction reversals under constant action) and shapes the barrier using a **directional Eikonal loss** (no second-order graph bloat).
- A split-conformal threshold `tau_max` is calibrated on clean validation trajectories (`calibrate_conformal_tau`) providing a finite-sample bound on the **False Positive Rate ($\le \alpha$)** (paired with `update_conformal_tau` ACI under distribution shift), and the iterative **Fail-Closed Shield** rejects any candidate action sequence whose rollout exceeds `tau_max`.

### D. `CoW` Fast Weights & `base_sha256` Immutability
- When runtime physics shifts unexpectedly (e.g. `FRICTION_SHIFT` or `OCCLUSION`), `CoWFastWeights` activates a low-rank/residual fast branch with hysteresis and damped rejection, while keeping base weights cryptographically verifiable (`base_sha256` unchanged after `Point-A/B` rollback).

---

## 4. Reproducible Empirical Benchmarks (`v0.2.0` — Fair 1:1 Baseline vs. Hybrid)

All metrics below were measured directly from deterministic `uv run` executions in **`v0.2.0`** (`CPU/MPS`, equal encoder capacity in 3D, purely latent MPC planning without simulator coordinate probes, held-out `CoW` test split, pure neural `ViabilitySDF` blocking in `reality_gate`, and zero oracle safety labels during training):

| Benchmark | Metric | Baseline (`LeJEPA + MLP`) | Hybrid JEPA Core (`v0.2.0`) | Improvement |
| :--- | :--- | :---: | :---: | :--- |
| **Toy-World (20-step + Bimodal + Held-Out Ice)** (`ablation_toy_world`) | `drift_20` | `1.5411` | **`0.5630`** | **-2.74×** |
| | `bimodal_err` | `0.4173` | **`0.2232`** | **-1.87×** |
| | `ice_mse` *(held-out)* | `0.0076` | **`0.0025`** | **-3.04×** |
| | `violation` | `0.3636` | **`0.2330`** | **-1.56×** |
| **Visual `64×64 RGB` (Distractors + Occlusion)** (`ablation_visual`) | `violation` | `0.6667` | **`0.0`** | **Zero violations** |
| | `drift` | `0.7191` | **`0.6109`** | **-15.0%** |
| | `distractor_mse` | `0.3380` | **`0.2476`** | **-26.7%** |
| | `occlusion_mse` | `0.1907` | **`0.1864`** | Better |
| **TwoRoom 65-Step Maze (`act_dim`-agnostic CEM)** (`ablation_two_room`) | `success_rate` | `0.0` | **`1.0` (`100%`)** | **0% → 100%** |
| | `violation` | `0.8914` | **`0.0`** | **Zero violations** |
| **3D `SO(3)` Cube Push (Equal Encoder, Latent MPC)** (`ablation_3d_push`) | `rot_drift` (rad) | `0.6087` | **`0.2813`** | **-2.16×** |
| | `push_goal_err` | `1.1870` | **`0.6445`** | **-1.84×** |
| | `tilt_violation` | `0.5817` | **`0.0`** | **Zero violations** |
| **Multi-World Randomized Reality Gate (Pure Neural SDF)** (`run_reality_gate`) | `shield_block_rate` / `total_violations` | — | **`1.0` / `0`** | `passed: true`, `sha256_immutable: true` |

### Live Photo & Video Causality Matrix via MCP (`jepa_analyze_media`, `dinov2-small` — 12/12)

Measured across a 12-case external photo/video test matrix (`256×256`, `1024×1024`, `1920×1080`, vertical `1080×1920`) without uploading raw media to git (`visual_conv` fast fallback scores `8/9` on Suite 2 videos, missing `05_abrupt_teleport` & Suite 1 cut):

| Scene / Ground Truth | Expected Break | `rollout_drift` | `cow_surprise_peak` | `source_anomaly_frames` | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Smooth desk mug (`[01..03]`, `1024×1024`) | `[]` | `0.0083` | `0.3016` | **`[]`** | **PASS (`0%` FP)** |
| Broken cup/scene (`[01..04]`) & mixed `.png/.jpg/.webp` | `[3]` | `0.0108–0.0109` | `0.9945–0.9990` | **`[3]`** | **PASS** |
| Normal videos `01..04` (sensor noise, pan, lighting ramp, 3 objects) | `[]` | `0.0137–0.0150` | `0.0083–0.0206` | **`[]`** | **4/4 PASS (`0%` FP)** |
| `05_abrupt_teleport_f6.mp4` | `6` | `0.0171` | `0.0772` | **`[6]`** | **PASS** |
| `06_camera_occlusion_f5_f6.mp4` | `5..6` | `0.0926` | `0.8521` | **`[5, 6, 7, 8]`** | **PASS** |
| `07_collision_reversal_f6.mp4` | `6` | `0.0146` | `0.2698` | **`[6, 7]`** | **PASS** |
| `08_hd_1080p_cut_f5.mp4` (`1920×1080`) | `5` | `1.7192` | `2.2219` | **`[5, 6]`** | **PASS** |
| `09_vertical_phone_1080x1920_cut_f5.mp4` (`1080×1920`) | `5` | `1.7281` | `2.2815` | **`[5, 6]`** | **PASS** |

### What Changed in `v0.2.0` (Self-Audit & Hardening)
- **Unbiased `ViabilitySDF` math:** fixed `directional_eikonal_loss` to target `||g|| = 1.0` on unbounded `raw_sdf` logits (detached `s`), switched `BCEWithLogits` to `raw_sdf`, replaced static `0.85` quantile with an **adaptive MAD outlier threshold**, and added finite-sample `ceil((n+1)(1-alpha))/n` split-conformal calibration.
- **Zero inference autograd leak:** captured `torch.is_grad_enabled()` before `enable_grad()` in `SymplecticPredictor._grad_v`.
- **Resolution- & action-dim-agnostic core:** `VisualConvEncoder` computes its `SpatialSoftmax` grid dynamically for any `(H, W)`; `ExAbsHierarchicalPlanner` uses `self.executor` + continuous `act_dim`-agnostic CEM (boosting `TwoRoom` success from `87.5%` → `100%`).
- **Strict fairness & zero oracle crutches:** `ablation_3d_push` now gives `baseline` the exact same `ResidualEncoder3D(48)` and runs purely latent MPC (`z - z_goal`, no coordinate probes in planning); `eval_ice_adaptation` evaluates on a held-out split; `world_session.raw_action` blocks purely via neural `ViabilitySDF` (`w_val > tau_max`).

### What Changed in `v0.2.1` (Real Media Analyzer & Scale-Free Anomaly Gate)
- **`jepa_analyze_media` (10th MCP tool):** Analyzes local photo sequences (`.png`, `.jpg`, `.webp`, `.pt`) and video files (`.mp4`, `.mov`, arbitrary resolution/aspect ratio via `ffmpeg`) using frozen `facebook/dinov2-small` (`uv sync --extra vision`) or offline `VisualConvEncoder` fallback, while preserving `source_num_frames`, `sampled_frame_indices`, and `source_anomaly_frames`.
- **Scale-free Weber–Fechner + LOO MAD gate (`media_features.py`):** Replaced hardcoded absolute floors in `loo_inliers` with relative Leave-One-Out median/MAD + Weber–Fechner ratio (`> weber_ratio * max(med_t, 1e-6)`), avoiding false positives on static sensor noise, camera pan, or gradual lighting ramps while catching teleports, occlusions, and scene cuts (`12/12` on the external `dinov2-small` live QA matrix).
- **Strict action-dim validation (`world_session.py`):** `raw_action` raises a clear `ValueError` on mismatched action vector dimensions before model execution.

### What Changed in `v0.2.2` (Port-Hamiltonian Dissipation & $O(D)$ Sketched `SADL`)
- **Passive Port-Hamiltonian dissipation (`symplectic.py`):** Added `DissipationNet` (`gamma(q, p) >= 0` via `softplus`, Strang-splitting `p <- exp(-gamma * sub_dt) * p`) to `SymplecticPredictor(dissipative=True)` so friction and inelastic contacts are modeled passively without energy blow-up, while `cycle_residual` continues checking the reversible conservative backbone (`apply_dissipation=False`).
- **Linear-in-`D` Sketched `SADL` (`sadl.py`):** Added `sketch_dim: int | None = 64` (Johnson–Lindenstrauss Gaussian sketch under `torch.no_grad()` when `D > sketch_dim`), removing the $O(D^3)$ bottleneck on large backbones (`D = 1024..8192`) while preserving 100% backward compatibility for `D <= 64` and strict `L2` target gradient isolation.

### What Changed in `v0.3.0` (State-Dependent Control, Flow-Coupled Shield, Reversibility SDF & Zero-Leakage Audits)
- **Zero-leakage causal CoW evaluation (`recipes/ablation_eval.py`):** Removed future `z1_v` surprise lookup from `eval_ice_adaptation`; held-out prediction now strictly uses causal adaptation surprise (`test_held_out_cow_prediction_invariance_to_z1_v`).
- **Adaptive full-rank `SADL` sketching & full-trajectory `SIGReg` (`sadl.py`, recipes):** Clamps `eff_k = min(sketch_dim, max(4, B // 2))` so covariance stays full-rank even on small batches (`B = 16..32`), and regularizes full trajectories `z[:, 0..T]`.
- **State-dependent generalized force $J_g(q)^T F(a)$ & gated discrete jump (`symplectic_nets.py`, `symplectic.py`):** Replaced `-q^T F(a)` with `-g(q)^T F(a)` (`g(q) = q + 0.25 * q_warp(q)`), added optional `JumpGateNet` for non-smooth contact transitions, and removed the raw `skip(x)` affine shortcut from `ResidualEncoder`.
- **Flow-coupled CVaR Shield & symmetric Energy Distance (`intact_shielded.py`, `ablation_eval.py`):** `ShieldedPlanner.plan(..., flow_field=...)` now evaluates worst-case (fail-closed max) `ViabilitySDF` across `M` stochastic `ConditionalFlowField` branches; `eval_bimodal_branching` uses symmetric 2-sample Energy Distance instead of asymmetric `min-of-K`.
- **Reversibility-aware `ViabilitySDF` & pure-latent `live_qa` (`viability_sdf.py`, `session_ops.py`):** Added `reversibility_margin` and `irreversibility` fusion to `self_supervised_sdf_loss` (separating smooth irreversible cliffs from reversible jumps) and removed `apply_probe` from `select_safe_action`.
- **Fair 1:1 latent MPC baselines & $O(K^2)$ Landmark `ExAbs` (`ablation_eval.py`, `two_room_eval.py`, `exabs_graph.py`):** Replaced straight-line PD baselines with latent MPC rollouts and added deterministic farthest-point landmark compression (`max_landmarks=128`) in `graph_subgoals`.

### What Changed in `v0.3.1` (Multi-Sketch `SADL`, Anisotropic Mass $M^{-1}(q)$, Recipe-Wired `Flow` & `Reversibility`, Per-Sample Nonlinear `CoW` & Multi-Step Baselines)
- **Multi-Sketch Ensemble `SADL` (`sadl.py`):** Added `num_sketches=4` independent Gaussian projections when `D > eff_k`, improving subspace coverage at small batch sizes (`B = 16`, `D = 4096`) while keeping $O(D)$ complexity and strict `L2` gradient isolation.
- **State-dependent anisotropic inverse mass $M^{-1}(q)$ (`symplectic_nets.py`, `symplectic.py`):** Added `MassNet` (`0.2 + softplus(fc(q)) > 0`) to `SymplecticPredictor(anisotropic_mass=True)` (`q = q + sub_dt * M_inv(q) * p_half`) for configuration-dependent inertia.
- **Recipe-wired `Flow CVaR` & `reversibility_margin` (`ablation_toy_world.py`, `ablation_eval.py`):** Wired trained `ConditionalFlowField` directly into `eval_planning_violation` and `reversibility_margin` directly into `self_supervised_sdf_loss` during training.
- **Per-sample vector `gate()` & nonlinear `CoWFastLinear` (`cow_fast_weights.py`):** Added independent per-episode `[B, 1]` gating for vector surprises (zero cross-episode leakage) and nonlinear fast-weight residual adaptation (`nonlinear=True`) with immutable `base_sha256` and `Point-A/B` rollback.
- **100% fair multi-step rollout baselines (`ablation_toy_world.py`, `ablation_visual.py`, `ablation_3d_push.py`):** Trained all baseline MLPs on the exact same multi-step rollout MSE objective as Hybrid.

### What Changed in `v0.3.2` (Coriolis Non-Separable Hamiltonian, $O(A)$ 14-DoF Reversibility + ACI, CoW Anchor Replay, SADL Queue & Multi-Step Flow Branches)
- **Non-separable Coriolis Hamiltonian (`symplectic.py`):** Differentiates full $H(q, p, a) = \frac{1}{2} p^T M^{-1}(q) p + V(q, a)$ wrt `q` (capturing exact $-\frac{1}{2} p^T \nabla_q M^{-1}(q) p$ inertial/Coriolis forces) with a 2-iteration symmetric midpoint step.
- **$O(A)$ continuous `reversibility_margin` & Adaptive Conformal Inference (`viability_ops.py`, `viability_sdf.py`):** Added random shooting + Polyak-step gradient refinement for high-DoF (`14-DoF`) action spaces (no $3^A$ grid explosion) plus Gibbs–Candès `update_conformal_tau` for shift-adaptive coverage.
- **Anchor Replay Buffer in `CoWFastLinear` (`cow_anchor.py`, `cow_fast_weights.py`):** Added FIFO clean-transition anchor buffer so `Point-A/B` rollback rejects single-step `IMPULSE_NOISE` spikes that would degrade prior manifold dynamics.
- **FIFO Ring-Buffer Queue in `SADL` (`sadl.py`):** Added optional detached `queue_size` history buffer to expand effective batch covariance rank at small `B = 16` on `D = 4096` while preserving strict `L2` gradient isolation.
- **Multi-step stochastic `rollout_branches` (`flow_matching.py`):** Generates `[B, M, T, D]` cascading stochastic trajectory trees over horizon `T`.

> **Honest Scope Note:** These benchmarks validate the **mathematical core and planning/safety architecture** in compact, deterministic 2D, `64×64 RGB`, 65-step maze, and 3D `SO(3)` simulations (`2–7s` per ablation), plus the `jepa_analyze_media` anomaly pipeline on controlled media sequences. Scaling to real-world hardware robotics control requires training this core directly on the target robot's sensor/action telemetry.

---

## 5. Quick Start & Verification

Requires **Python `>= 3.10`** (`PyTorch >= 2.1.0`) and `uv` (or standard `venv`/`pip`).

```bash
# 1. Run full test suite (41 tests: anti-collapse + 4096D queued multi-sketch SADL, Coriolis Port-Hamiltonian + J(q)^T F(a) + M_inv(q), multi-step Flow CVaR shield, 14-DoF Reversibility + ACI SDF, anchor-guarded nonlinear CoW, 64x64 RGB, Landmark ExAbs TwoRoom, 3D SO(3), live_qa, media_analyzer)
uv run pytest -v

# 2. Static checks (ruff + mypy across all 58 .py files)
uv run ruff check .
uv run mypy src recipes tests

# 3. Verify stdio MCP server (Node.js >= 22.18)
node --experimental-strip-types --test mcp/test/mcp-server.test.ts

# 4. Reproduce 1:1 ablations
uv run python -m recipes.ablation_toy_world
uv run python -m recipes.ablation_visual
uv run python -m recipes.ablation_two_room
uv run python -m recipes.ablation_3d_push
```

### Connect via MCP (Claude, Cursor, Antigravity, Windsurf — Zero `npm install`)

Add these 7 lines to your `mcp_config.json` (requires Node.js `>= 22.18` + local `jepa/.venv`):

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

Exposes 10 native MCP tools (`jepa_start_world`, `jepa_status`, `jepa_plan_step`, `jepa_check_action`, `jepa_inject_fault`, `jepa_snapshot`, `jepa_rollback`, `jepa_reality_gate`, `jepa_analyze_media`, `jepa_stop`). For real-world photo/video analysis with `DINOv2-small` (`Apache-2.0`), install the optional vision extra via `uv sync --extra vision` (otherwise `jepa_analyze_media` runs offline using the built-in `VisualConvEncoder`). Place personal photos/videos you want to test locally in `jepa/local_media/` (gitignored via `.gitignore`) and pass those paths to `jepa_analyze_media` (or verify directly in Python via `uv run python -c "from jepa_core.live_qa import analyze_media; print(analyze_media(['local_media/clip.mp4']))"`). See [INTEGRATION.md](INTEGRATION.md) for Python backbone & robotics recipes.

### Repository Structure
- `mcp/` — Zero-dependency TypeScript `stdio` JSON-RPC 2.0 MCP server (`src/server.ts`, `src/tools.ts`, `src/daemon-client.ts`)
- `src/jepa_core/objectives/` — `SIGReg`, `SADL`, `ConditionalFlowField` (`CFM`)
- `src/jepa_core/dynamics/` — `SymplecticPredictor`, `ViabilitySDF`, `directional_eikonal_loss`, `calibrate_conformal_tau`, `CoWFastWeights`
- `src/jepa_core/planners/` — `IntactShieldedPlanner`, `ExAbsHierarchicalPlanner`, `exabs_graph`
- `src/jepa_core/worlds/` — `StochasticToyWorld`, `VisualToyWorld`, `TwoRoomMaze`, `Cube3DPushWorld`, `so3_math`, `StableWorldModelAdapter`
- `src/jepa_core/live_qa/` — Unix-socket JSON-line daemon (`WorldSession`, `multi_world_suite`, `media_analyzer`, `media_features`, `media_loader`, `daemon`) for interactive agent/tool testing
- `recipes/` & `tests/` — 1:1 ablation runners and `41` deterministic tests

---

## 6. Integrated Research Foundations & Acknowledgments

This work builds on and synthesizes ideas from open academic research in JEPA and world models:

- **I-JEPA / V-JEPA / V-JEPA 2** (Meta FAIR) — [arXiv:2301.08243](https://arxiv.org/abs/2301.08243), [arXiv:2404.08471](https://arxiv.org/abs/2404.08471), [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- **LeJEPA (`SIGReg`)** (Randall Balestriero, Yann LeCun) — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
- **SADL** (*Supply and Demand Loss*) — collapse geometry balancing
- **INTACT-JEPA** (*Isomorphic Intent-to-Action Learning*) — intent-to-action world modeling
- **ExAbs-JEPA** (*Execution-Aware Abstractions*) — [arXiv:2612.07358](https://arxiv.org/abs/2612.07358)
- **CleanJepa** & **Stable-WorldModel** (`galilai-group/stable-worldmodel`) — minimal PyTorch design & world-model benchmarking interface (`swm_adapter.py`)

---

## 7. License & Contact

- **License:** [MIT License](LICENSE)
- **Author:** Roman Vaida
- **GitHub:** <https://github.com/grizlizora>

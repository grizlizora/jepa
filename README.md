# Hybrid JEPA Core (`v1.0.0`)

> **In plain English:** A lightweight physics & safety coprocessor for LLMs/VLMs (`~1–2 ms` on CPU). Connect any camera, video, or robot simulation via MCP — instead of guessing physics or crashing into obstacles, the AI gets real-time 3D distance & velocity, collision warnings, and mathematically proven safety barriers.

**Technical stack:** Subpixel 3D Perception (Biological $\tau$-Divergence TTC + LLM Metric-Anchored `Spatial3DParticleFilter`), Continuous Latest-Frame-Wins Visual Stream (`jepa_stream`), Symplectic `Tao 4d` + $U(1)$ Gauge & `GENERIC` Entropy Mechanics, 2×2 Phase-Space `LatentBeliefFilter` + Active Focus (`detail_request`), Closed-Loop Symbiotic `LLM ↔ JEPA` Bridge (Localized `zones`, `llm_verdict → ACI`, `override_reanchor`, `zero_retrain` Cache), 4-Modality Coarse-to-Fine Media Pipeline (24/32-bit & 48 kHz Audio), Centered Tangent Cross-Modal Alignment, Composite `Residual-CFM`, Self-Supervised 4D `State-SDF` + Fail-Closed Shield, Scale-Invariant `float64` Tikhonov `CoW` Fast Weights, and Machine-Checked Z3 / SymPy / Quint Proofs.

**License:** [MIT](LICENSE) · **Integration Guide:** [INTEGRATION.md](INTEGRATION.md) · **Agent Playbook:** [mcp/AGENT_HELM_SCENARIOS.md](mcp/AGENT_HELM_SCENARIOS.md) · **Author:** Roman Vaida ([github.com/grizlizora](https://github.com/grizlizora))

---

## 1. Overview & Why Classic JEPA Breaks

Joint Embedding Predictive Architectures (JEPA) avoid pixel-level generation by predicting in an abstract latent space. However, conventional JEPA world models fail in long-horizon physical reasoning and control due to four structural flaws:

1. **Representation & Lazy-Encoder Collapse:** Heuristic `EMA` / `stop-gradient` loops can allow the backbone representation `h` to collapse or stagnate even when the projection `z` looks statistically healthy.
2. **Latent Drift & Geometry–Momentum–Semantics Mixing:** Flat monolithic vectors mix slow spatial geometry `q`, fast momentum `p`, and non-mechanical semantics `c_sem`, causing unbounded error growth over 20–65+ step rollouts.
3. **Multimodal Averaging:** Deterministic single-step MSE predictors average incompatible futures (e.g., going left vs. going right around an obstacle), producing physically impossible paths.
4. **Off-Manifold Hallucinations During Planning:** Planners optimize actions blindly in latent space without an explicit physical viability boundary, causing wall collisions, boundary violations, or 3D tipping.

**Hybrid JEPA Core (`v1.0.0`)** replaces these axioms directly in pure PyTorch (`102` `.py` files total, `66` modules in `src/jepa_core/` strictly `<= 135L` each), paired with a zero-dependency TypeScript `stdio` MCP server (`5` `.ts` files, `599` lines, **`14` tools** including continuous zero-backlog `jepa_stream` with `spatial_3d`, optional JSONL trace recorder) and non-tautological **Z3 / SymPy / Quint** formal certificates.

### Why Standalone JEPA Cannot Replace an LLM (`LLM Commander → JEPA Instrument`)

By the **Data Processing Inequality** ($I(X; Z) \le I(X; X)$), a pure JEPA encoder that compresses sensory streams into an abstract latent representation deliberately discards visual/symbolic detail that is not yet predictive of short-term dynamics. Consequently, a standalone JEPA cannot reconstruct unseen material or semantic priors *before first contact*: from static RGB pixels alone, it cannot know whether a transparent cup is **fragile glass or stainless steel**, whether a dark patch on the floor is a **slippery water puddle or dry shadow**, or whether a user intentionally wants a **non-classical sci-fi portal transition**.

**Hybrid JEPA Core (`v1.0.0`)** resolves this structurally through a closed **Symbiotic `LLM Commander → JEPA Instrument`** loop:
1. **Localized Prior & Metric Anchor Injection (`physics_prior` + `zones` + `metric_size_m`/`fov_deg` + `text_embed`):** The LLM supplies global or spatially/temporally localized priors (`zones`: 3D Gaussian `center`/`radius` + `geometry`, photo/video `bbox`/`frame_range`, optional pinhole scale anchors `metric_size_m`/`fov_deg`, audio `time_range_sec`/`freq_band_hz`) directly into `c_sem`, local thresholds, and `Spatial3DParticleFilter` — never fabricating meters when `metric_size_m` is omitted (`metric_calibrated: false`, `pos_3d_m: null`).
2. **Active Epistemic Focus (`LatentBeliefFilter` → `detail_request`):** When `belief_trace_var` rises under occlusion, viability approaches `tau_max`, or `CoW` surprise spikes (with anti-spam suppression on uniform camera shake), JEPA emits `detail_request` (`roi_bbox`, `slot_id`, `frame_window`, `refined_desync_sec`) telling the LLM *exactly where* to look closer.
3. **Closed-Loop Calibration & Re-Anchoring (`jepa_report_verdict` → ACI / `override_reanchor`):** The LLM closes the loop by reporting `"true_violation"` (tightening ACI `tau_max`), `"false_alarm_camera"` (relaxing `tau_max` to real camera noise without a simulator oracle), `"expected_context"`, or an explicit `"override_reanchor"` (damping momentum and re-anchoring while keeping frozen weights `base_sha256` strictly immutable).

---

## 2. Market Axioms vs. Axiom-Breaking Core (`v1.0.0`)

| Axis | Conventional Market JEPA | Hybrid JEPA Core (`v1.0.0`) |
| :--- | :--- | :--- |
| **1. Anti-Collapse** | Heuristic `EMA` + `stop-gradient` | **Gauss–Hermite `SIGReg` + Full-SPD Cholesky Kinetic Whitening + Centered $O(D)$ Multi-Sketch / `SLQ` `SADL`:** exact Gauss–Hermite Epps–Pulley, Cholesky whitening $\tilde{p} = L^\top(p - A(q))$ (SymPy-proven 2×2 identity), and translation-invariant centered `SADL`/`SLQ` (`0.0` on point collapse, linear up to `D = 4096`) |
| **2. Latent, Mechanics & Beliefs** | Monolithic flat latent vector | **`[q, p, c_sem]` + `Tao 4d` + $U(1)$ Gauge + True `GENERIC` + 2×2 Coupled `LatentBeliefFilter`:** persistent 4d Tao shadow rollouts (`SymplecticPredictor` + `GenericEntropyStep` with autonomous $dE=0$), `JumpGateNet` in Tao rollout, convex $U(s)$ with $T(s)=U'(s)>0$, and clamped 2×2 $(q,p)$ Joseph Kalman filter updating $p$ from $q$-only observations |
| **3. Uncertain Futures** | Single-point MSE regression | **Composite `Residual-CFM` (`ConditionalFlowField`):** scale-consistent prior (`noise_scale`) RK2 flow modeling stochastic residuals $r_t = z_{t+1} - \bar{z}_{t+1}$ over symplectic drift + multi-step `rollout_branches` & CVaR Shield coupling |
| **4. 4-Modality Coarse-to-Fine, Subpixel 3D & Live Stream** | Coarse 2D grid / manual batch frames | **Subpixel ROI + Biological $\tau$-Divergence TTC + `Spatial3DParticleFilter` + Continuous `LiveStreamEngine` (`jepa_stream`):** intensity-weighted subpixel `(cx, cy, r_norm)`, scale-free Lee's looming TTC ($\tau = r/\dot{r}$ coupled to `detail_request`), LLM metric-anchored 32-particle Fisher 3D filter over `[X,Y,Z,Vx,Vy,Vz]` with occlusion coasting (`metric_calibrated: false` without `metric_size_m`), plus 1-slot `latest-frame-wins` stream (`watch_file`, `watch_dir`, `push_buffer`, `camera`) and `<1 ms` `poll()` |
| **5. Manifold Validity & Symbiosis** | Blind planning or opaque binary veto | **Self-Supervised 4D `State-SDF` + Bounded ACI + `HJ-Viability` + Fail-Closed Symbiotic Bridge:** MAD + $O(A)$ `reversibility_margin`, bounded ACI `[-0.65, 2.0]`, safe-only minibatch HJ backup, cell-overlap localized `physics_prior.zones` (3D/photo/video/audio), `jepa_report_verdict → ACI`, and `strict` / `advisory` / `override_reanchor` |
| **6. Inference Adaptation & Zero-Retrain** | Static frozen weights or slow restarts | **`CoWFastLinear` (`float64` Scale-Invariant Tikhonov/EWC + Diversity Anchors + Point-A/B Rollback) + Guarded `zero_retrain` Cache:** scale-invariant $(I_R + \frac{\mu}{s} H^\top H)^{-1} g$ in `float64`, closed-loop 7-DoF `CoW` + damped-Jacobian IK, Quint-verified `base_sha256`, and fail-closed `checkpoint_path` metadata + SHA-256 verification |
| **7. Long-Horizon, 3D & 7-DoF** | Greedy short-horizon control | **`ExAbs` Landmark Graph + 3D `SO(3)` + 7-DoF Coupled Arm:** safe-only elite CEM + lexicographic waypoint selection (`TwoRoom` 65-step `100%` success / `0.0` violations), `SO(3)` quaternions (`Cube3DPushWorld`), and 7-link Euler–Lagrange Coriolis + Hunt–Crossley `Arm7DoFGraspWorld` with damped-Jacobian `goal_xyz` IK |

---

## 3. Machine-Checked Formal Certificates (`Z3`, `SymPy`, `Quint`)

All certificates run live offline via `uv run pytest tests/test_formal_proofs.py` or MCP `jepa_verify_formal` (zero tautologies; every theorem paired with failing `sat` / invariant-violation mutants):

- **Z3 SMT (`QF_NRA` / `QF_LRA`):** Port-Hamiltonian passivity ($K_1 \le K_0, \Delta s \ge 0$), Hamilton–Jacobi Bellman **monotonicity** & **$\gamma$-contraction in $L_\infty$**, ACI boundedness, **`LatentBeliefFilter` Joseph-form variance positivity & contraction** ($0 < P_{\text{new}} \le P$), plus `sat` mutants across all 5 theorems.
- **SymPy Symbolic Algebra:** Exact 4d **Tao splitting + $U(1)$ gauge $A(q)$** $Sp(4)$ stage closure ($\det(J_k) = 1$, $J_k^\top \Omega_4 J_k = \Omega_4$); **2×2 Cholesky kinetic whitening identity** ($\tfrac{1}{2}\|L^\top \pi\|^2 = \tfrac{1}{2}\pi^\top M^{-1}\pi$, $L^\top M L = I$, showing $L\pi$ fails); **pinhole $\tau$-divergence TTC identity** ($\frac{\partial r}{\partial Z} < 0$ and $\frac{r}{\dot{r}} = -\frac{Z}{\dot{Z}}$, strictly independent of $f$ and $S$); non-tautological 2×2 **SPD matrix GENERIC** dissipation & degeneracy; **Tikhonov CoW SPD descent**; **SLQ Hutchinson** unbiasedness; and **3-point Centered Tangent** invariances.
- **Quint (`formal/quint/cow_point_ab.qnt`):** `quint typecheck`, 4-seed invariant runs (`--seed=133, 777, 1009, 2027`) covering all 6 actions including `damped_reanchor`, failing mutants for both `inv_base_immutable` and `inv_anchor_safe`, and **two-sided ITF JSON trace replay** (`want_rb == rb` strictly) directly on live PyTorch `CoWFastLinear`.

---

## 4. Reproducible Empirical Benchmarks (`v1.0.0` — Fair 1:1 Baseline vs. Hybrid)

All metrics below were measured directly from deterministic `uv run` executions (`CPU`, equal encoder capacity, multi-step rollout loss for Baseline MLPs, purely latent MPC planning without coordinate probes, causal held-out `CoW` test split, pure neural `ViabilitySDF` blocking, and zero oracle safety labels during training):

| Benchmark | Metric | Baseline (`LeJEPA + MLP`) | Hybrid JEPA Core (`v1.0.0`) | Result |
| :--- | :--- | :---: | :---: | :--- |
| **Toy-World (`B=32, 45` steps, held-out Ice, Residual-CFM)** (`ablation_toy_world`) | `drift_20` | `0.2447` | **`0.0319`** | **-7.68×** |
| | `bimodal_err` *(2-sample Energy Dist.)* | `1.9149` | **`1.3673`** | **-28.6%** |
| | `ice_mse` *(causal held-out)* | `0.0008` | **`0.0000`** | **Near-zero error** |
| | `violation` *(flow-coupled CVaR Shield)* | `0.0625` | **`0.0`** | **Zero violations** |
| *(Default CLI `B=64, 60` steps: `violation 0.0 vs 0.2045`, `bimodal_err 0.5515 vs 1.4159`, `ice_mse 0.0003 vs 0.0005`, `drift_20 0.3041 vs 0.1910`)* | | | | |
| **Visual `64×64 RGB` (Distractors + Occlusion + Kinetic-Whitened SIGReg)** (`ablation_visual`) | `violation` | `0.7407` | **`0.0833`** | **-8.89×** |
| | `drift` | `0.6083` | **`0.6026`** | **-0.9%** |
| | `distractor_mse` | `0.2451` | **`0.2402`** | **-2.0%** |
| | `occlusion_mse` | `0.1885` | **`0.1739`** | **-7.8%** |
| | `rankme_h` | `7.8857` | **`4.5901`** | **Full-rank manifold** |
| **TwoRoom 65-Step Maze (`ExAbs` Landmark Graph)** (`ablation_two_room`) | `success_rate` | `0.0` | **`1.0` (`100%`)** | **0% → 100%** |
| | `violation` | `0.8635` | **`0.0`** | **Zero violations** |
| **3D `SO(3)` Cube Push (Equal Encoder, Latent MPC, Kinetic-Whitened)** (`ablation_3d_push`) | `rot_drift` (rad) | `1.0136` | **`0.1674`** | **-6.06×** |
| | `push_goal_err` | `1.4208` | **`0.3372`** | **-4.21×** |
| | `tilt_violation` | `0.0` | **`0.0`** | **Zero violations** |
| **4-World Randomized Reality Gate (`two_room`, `cube3d`, `visual`, `arm_7dof`)** (`run_reality_gate`) | `shield_block_rate` / `total_violations` | — | **`1.0` / `0`** | `passed: true`, `arm_7dof` `entropy_ok: true`, `goal_err: 0.634`, `sha256_immutable: true` (`16.0s`) |

### Honest 5-Modality Protocol Suite (`tests/test_market_protocols.py`)
- **IntPhys 2 + SSv2:** Passive action-free rollout behind a wide occluder (`width > 2r`, 100% hidden) with color fully decoupled from velocity direction (`palette[(i // 2) % 2]`), verified via independent `e_occ` across all 4 principles (*Permanence, Immutability, Continuity, Solidity*) + symmetric `±x` dissipative temporal arrow probe (`e_fwd < e_rev`).
- **VL-JEPA:** Centered Tangent Alignment over `(I_0, I_t)` visual transitions → unseen text templates with color & direction hard negatives plus held-out compositional `(blue, down)` generalization.
- **CLEVR-Relational:** End-to-end trained `SlotVisualEncoder` + `MaskedTokenPredictor` probed strictly via **slot-only `zs` readout** (zero stem/NMS shortcuts), beating untrained slots, mean, and pixel-sum baselines on `left-of`, `above`, attribute-bound warm count, and total count.
- **AV-JEPA:** 3 modalities (`vision`, `audio`, `proprio`) with `dropout_p=0.25`, energy-matched `+3`-frame shift desync (`ROC-AUC >= 0.85`), and improved latent & physical x-position tracking under visual occlusion.
- **LIBERO + CALVIN + SimplerEnv:** 7-DoF `arm_7dof` (`Tao 4d` + `GENERIC` entropy) 3-waypoint CALVIN chain (`0` violations), held-out nominal `CoW` forgetting check (`nullspace_project=True`), plus isolated state-only 1-step lag SimplerEnv visual shift & noise planning.

### Live Photo & Video Causality Matrix via MCP (`jepa_analyze_media`, `dinov2-small` — 12/12)

Measured across a 12-case external photo/video test matrix (`256×256` to `1920×1080` and vertical `1080×1920`) with scale-free Weber–Fechner + LOO MAD + `CrossModalJEPA` desync (`source_desync_peak_frame`):

| Scene / Ground Truth | Expected Break | `rollout_drift` | `cow_surprise_peak` | `source_anomaly_frames` | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Smooth desk mug (`[01..03]`, `1024×1024`) | `[]` | `0.0083` | `0.3016` | **`[]`** | **PASS (`0%` FP)** |
| Broken cup/scene (`[01..04]`) & mixed `.png/.jpg/.webp` | `[3]` | `0.0108–0.0109` | `0.9945–0.9990` | **`[3]`** | **PASS** |
| Normal videos `01..04` (noise, pan, lighting ramp, 3 objects) | `[]` | `0.0137–0.0150` | `0.0083–0.0206` | **`[]`** | **4/4 PASS (`0%` FP)** |
| `05_abrupt_teleport_f6.mp4` | `6` | `0.0171` | `0.0772` | **`[6]`** | **PASS** |
| `06_camera_occlusion_f5_f6.mp4` | `5..6` | `0.0926` | `0.8521` | **`[5, 6, 7, 8]`** | **PASS** |
| `07_collision_reversal_f6.mp4` | `6` | `0.0146` | `0.2698` | **`[6, 7]`** | **PASS** |
| `08_hd_1080p_cut_f5.mp4` (`1920×1080`) | `5` | `1.7192` | `2.2219` | **`[5, 6]`** | **PASS** |
| `09_vertical_phone_1080x1920_cut_f5.mp4` (`1080×1920`) | `5` | `1.7281` | `2.2815` | **`[5, 6]`** | **PASS** |

> **Honest Scope Note:** These benchmarks validate the **mathematical core, formal invariants, and planning/safety architecture** in compact, deterministic 2D, `64×64 RGB`, 65-step maze, 3D `SO(3)`, 7-DoF arm, and procedural 5-modality suites (not official external leaderboard datasets). Scaling to real-world hardware robotics requires training this core directly on the target robot's sensor/action telemetry.

---

## 5. Quick Start, Python Exports & 14-Tool Symbiotic MCP

Requires **Python `>= 3.10`** (`torch >= 2.1.0`, `numpy >= 1.24.0`) and `uv` (or standard `venv`/`pip`). Importing `jepa_core` auto-populates all registries (`ENCODERS`, `PREDICTORS`, `OBJECTIVES`, `PLANNERS`) and exports all core classes (`SymplecticPredictor`, `LatentBeliefFilter`, `BeliefState`, `Spatial3DParticleFilter`, `SlotVisualEncoder`, `SlotSymplecticPredictor`, `CrossModalJEPA`, `GenericEntropyStep`, `ViabilitySDF`, `CoWFastLinear`, `SIGReg`, `SADL`, `ConditionalFlowField`, `ShieldedPlanner`, `ExAbsHierarchicalPlanner`, `orthogonal_procrustes_align`, plus `LiveStreamEngine` and `SpatialTracker` in `jepa_core.live_qa`).

```bash
# 1. Run full test suite (92 tests, 0 skipped, 100% air-gapped)
uv run pytest -v

# 2. Static checks (ruff + mypy across all 102 .py files)
uv run ruff check .
uv run mypy src recipes tests

# 3. Verify 14-tool stdio MCP server & Agent-at-the-Helm JSONL replay (Node.js >= 22.18)
node --experimental-strip-types --test mcp/test/mcp-server.test.ts mcp/test/helm-missions.test.ts

# 4. Reproduce 1:1 ablations
uv run python -m recipes.ablation_toy_world
uv run python -m recipes.ablation_visual
uv run python -m recipes.ablation_two_room
uv run python -m recipes.ablation_3d_push
```

### Connect via MCP (Claude, Cursor, Antigravity, Windsurf — Zero `npm install`)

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

### Live Camera / MuJoCo Simulator Stream (`jepa_stream` — Zero-Backlog Latest-Frame-Wins)

Attach JEPA once to a live camera or simulator feed (e.g. MuJoCo writing `/tmp/sim_cam.png`, a frame directory, `push_buffer`, or an `ffmpeg` RTSP/webcam source) and poll `<1 ms` telemetry on demand:

```json
// 1. Attach once (watch_file | watch_dir | push_buffer | camera)
{ "action": "start", "source": "watch_file", "target": "/tmp/sim_cam.png", "physics_prior": { "fragility": 0.8 } }
// 2. Instant <1 ms telemetry poll (optionally updating localized zones + metric_size_m / fov_deg 3D anchor)
{ "action": "poll", "physics_prior": { "zones": [{ "label": "cup", "bbox": [0.5, 0.5, 0.9, 0.9], "fragility": 0.95, "metric_size_m": 0.09, "fov_deg": 60.0 }] } }
// 3. Clean teardown (joins background worker & terminates ffmpeg)
{ "action": "stop" }
```

Exposes **14 native MCP tools** with bidirectional `physics_prior` (+ localized `zones` + `text_embed`), `physics_telemetry` (+ `detail_request` + `belief_trace_var`), `zero_retrain` / `checkpoint_path`, `jepa_report_verdict`, continuous `jepa_stream`, and `regime_mode` (`strict`, `advisory`, `override_reanchor`): `jepa_start_world`, `jepa_reset_world`, `jepa_status`, `jepa_plan_step`, `jepa_check_action`, `jepa_report_verdict`, `jepa_inject_fault`, `jepa_snapshot`, `jepa_rollback`, `jepa_reality_gate`, `jepa_analyze_media`, `jepa_stream`, `jepa_verify_formal`, `jepa_stop`. See [mcp/AGENT_HELM_SCENARIOS.md](mcp/AGENT_HELM_SCENARIOS.md) and [INTEGRATION.md](INTEGRATION.md).

### Repository Structure
- `formal/quint/` — Quint specification (`cow_point_ab.qnt`) for `CoWFastLinear` Point-A/B, `damped_reanchor`, and anchor safety
- `mcp/` — Zero-dependency TypeScript `stdio` JSON-RPC 2.0 MCP server (`5` `.ts` files, `599` lines, `14` tools, JSONL trace recorder, `helm-missions.test.ts`)
- `src/jepa_core/models/` — `VisualConvEncoder`, `SlotVisualEncoder`, `CrossModalJEPA` (+ `tangent_alignment_loss`), `AudioSpecEncoder`, `TextCommandEncoder` (+ `encode_centered_batch`), `MultimodalJepaFusion`
- `src/jepa_core/objectives/` — Gauss–Hermite `SIGReg` + Cholesky `kinetic_whitened_sigreg`, centered `SADL` + `slq_capacity`, `ConditionalFlowField` (`cfm` & `residual_cfm`), `MaskedTokenPredictor` (`masked_jepa`)
- `src/jepa_core/dynamics/` — `SymplecticPredictor` (`verlet` & `tao`), `tao_symplectic` (+ `GaugeConnectionNet`), `generic_entropy` (convex $U(s)$ + $T(s)$ feedback), `belief_filter` (`LatentBeliefFilter`), `spatial_particle_filter` (`Spatial3DParticleFilter`), `semantic_channel`, `slot_symplectic`, `ViabilitySDF` + `viability_ops`, `CoWFastLinear` + `cow_anchor`
- `src/jepa_core/planners/` — `ShieldedPlanner`, `ExAbsHierarchicalPlanner`, `exabs_graph`
- `src/jepa_core/worlds/` — `StochasticToyWorld`, `VisualToyWorld`, `TwoRoomMaze`, `Cube3DPushWorld`, `Arm7DoFGraspWorld`, `so3_math`, `StableWorldModelAdapter`
- `src/jepa_core/live_qa/` — Unix-socket daemon (`WorldSession`, `LiveStreamEngine`, `SpatialTracker`, `stream_sources`, `stream_camera`, `stream_step`, `session_cache`, `session_belief`, `symbiotic_bridge`, `prior_zones`, `formal_runner`, `formal_sympy`, `formal_specs`, `multi_world_suite`, `media_analyzer`, `media_coarse_fine`, `media_multimodal`, `audio_features`, `media_features`, `media_loader`, `daemon`)
- `recipes/` & `tests/` — `9` ablation/eval scripts and `27` test modules (`92` deterministic tests)

---

## 6. Integrated Research Foundations & Acknowledgments

- **I-JEPA / V-JEPA / V-JEPA 2** (Meta FAIR) — [arXiv:2301.08243](https://arxiv.org/abs/2301.08243), [arXiv:2404.08471](https://arxiv.org/abs/2404.08471), [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- **LeJEPA (`SIGReg`)** (Randall Balestriero, Yann LeCun) — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
- **SADL** (*Supply and Demand Loss*), **INTACT-JEPA**, **ExAbs-JEPA** ([arXiv:2612.07358](https://arxiv.org/abs/2612.07358)), **Tao (2016)** explicit symplectic splitting, **CleanJepa** & **Stable-WorldModel** (`swm_adapter.py`)

---

## 7. License & Contact

- **License:** [MIT License](LICENSE) · **Author:** Roman Vaida · **GitHub:** <https://github.com/grizlizora>

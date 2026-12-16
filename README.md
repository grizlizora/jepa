# Hybrid JEPA Core

**Axiom-Breaking World Model Architecture: Symplectic Control-Affine Dynamics, Self-Supervised 4D Manifold Barrier (`State-SDF`), Fail-Closed Shield, CoW Fast Weights, and 3D `SO(3)` Planning**

**License:** [MIT](LICENSE) · **Author:** Roman Vaida ([github.com/grizlizora](https://github.com/grizlizora))

---

## 1. Overview & Why Classic JEPA Breaks

Joint Embedding Predictive Architectures (JEPA) avoid pixel-level generation by predicting in an abstract latent space. However, conventional JEPA world models fail in long-horizon physical planning due to four structural flaws:

1. **Representation & Lazy-Encoder Collapse:** Soft heuristics (`EMA`, `stop-gradient`) can allow the backbone representation `h` to collapse or stagnate even when the projection `z` looks statistically healthy.
2. **Latent Drift & Geometry-Momentum Mixing:** Flat latent vectors mix static spatial geometry `q` with fast momentum `p`, causing unbounded error growth over 20–65+ step rollouts.
3. **Multimodal Averaging:** Deterministic single-step MSE predictors average incompatible futures (e.g., going left vs. going right around an obstacle), producing physically impossible trajectories.
4. **Off-Manifold Hallucinations During Planning:** Planners optimize actions blindly in latent space without an explicit physical validity boundary, leading to wall collisions, boundary violations, or 3D tipping.

Instead of patching these symptoms with larger datasets or heuristic regularizers, **Hybrid JEPA Core** replaces the underlying axioms directly in PyTorch (`50` `.py` files, `3,579` lines total, `2,271` lines core `src/`).

---

## 2. Market Axioms vs. Axiom-Breaking Core

| Axis | Conventional Market JEPA | Hybrid JEPA Core (This Repository) |
| :--- | :--- | :--- |
| **1. Anti-Collapse** | Heuristic `EMA` + `stop-gradient` | **`SIGReg` + Gradient-Isolated `SADL`:** enforces isotropic Gaussian statistics on `z` while penalizing collapsed backbone `h` |
| **2. Latent Structure** | Monolithic flat latent vector | **Orthogonal `q/p` Separation + `Control-Affine Symplectic`:** `V_int(q) - q^T F(a)` with `q_dot = p` and multi-step rollout consistency |
| **3. Uncertain Futures** | Single-point MSE regression (averages branches) | **`ConditionalFlowField` (`CFM`):** captures bimodal/multimodal trajectories without averaging incompatible paths |
| **4. Manifold Validity** | Blind latent planning (no physical barrier) | **Self-Supervised 4D `State-SDF` + Conformal `tau_max` + `Fail-Closed Shield`:** learns hazard boundaries *without* oracle safety labels via anomaly signals + directional Eikonal regularization |
| **5. Inference Adaptation** | Static frozen weights on distribution shift | **`CoW Fast Weights` (Point-A/B Rollback):** guarded local adaptation on high prediction error (`FRICTION_SHIFT`, `OCCLUSION`) with `base_sha256` immutability |
| **6. Long-Horizon Control** | Greedy short-horizon MPC/CEM | **`ExAbs` Latent Subgoal Graph + Iterative Shield:** builds execution-aware subgoal graphs for 65-step maze navigation (`TwoRoom`) |
| **7. 3D Rotations** | Euler angles / unconstrained vectors | **Exact `SO(3)` Unit Quaternions:** Hamilton product, `exp(0.5 * rotvec)` with Taylor guard, and geodesic angle loss |

---

## 3. Mathematical & Logical Foundations

### A. Anti-Collapse Without Teacher-Student Heuristics (`SIGReg + SADL`)
- `SIGReg` matches projected latent slices of `z` to an isotropic Gaussian prior, removing `EMA` / `stop-gradient` teacher-student asymmetry.
- `SADL` (*Supply and Demand Loss*) is gradient-isolated so it explicitly prevents backbone `h` collapse even when `z` is artificially Gaussianized.

### B. Control-Affine Symplectic Dynamics (`q_dot = p`)
- Instead of unconstrained MLP step transitions `z_{t+1} = z_t + MLP(z_t, a_t)`, the predictor separates generalized coordinates `q` and momenta `p`, learning a control-affine Hamiltonian potential `V_int(q) - q^T F(a)` trained with both 1-step and multi-step `rollout` supervision.
- This preserves phase-space structure across long horizons (`20–65` steps) and 3D `SO(3)` rotations.

### C. Self-Supervised 4D `State-SDF` & Fail-Closed Shield
- Rather than relying on simulator `unsafe` oracle labels during training, `ViabilitySDF` discovers physical hazards **self-supervised** from trajectory discontinuities (e.g., velocity/direction reversals under constant action) and shapes the barrier using a **directional Eikonal loss** (no second-order graph bloat).
- A conformal threshold `tau_max` is calibrated on clean validation trajectories (`calibrate_conformal_tau`), and the iterative **Fail-Closed Shield** rejects any candidate action sequence whose rollout exceeds `tau_max`.

### D. `CoW` Fast Weights & `base_sha256` Immutability
- When runtime physics shifts unexpectedly (e.g. `FRICTION_SHIFT` or `OCCLUSION`), `CoWFastWeights` activates a low-rank/residual fast branch with hysteresis and damped rejection, while keeping base weights cryptographically verifiable (`base_sha256` unchanged after `Point-A/B` rollback).

---

## 4. Reproducible Empirical Benchmarks (1:1 Baseline vs. Hybrid)

All metrics below were measured directly from deterministic `uv run` executions in this repository (`CPU/MPS`, no oracle safety labels during training):

| Benchmark | Metric | Baseline (`LeJEPA + MLP`) | Hybrid JEPA Core | Improvement |
| :--- | :--- | :---: | :---: | :--- |
| **Toy-World (20-step + Bimodal)** (`ablation_toy_world`) | `drift_20` | `1.5411` | **`0.5706`** | **-2.70×** |
| | `bimodal_err` | `0.4173` | **`0.2194`** | **-1.90×** |
| | `ice_mse` | `0.0043` | **`0.0017`** | **-2.53×** |
| | `violation` | `0.3636` | **`0.1989`** | **-1.83×** |
| **Visual `64×64 RGB` (Distractors + Occlusion)** (`ablation_visual`) | `violation` | `0.6667` | **`0.0`** | **Zero violations** |
| | `drift` | `0.7191` | **`0.6111`** | **-15.0%** |
| | `distractor_mse` | `0.3380` | **`0.2476`** | **-26.7%** |
| | `occlusion_mse` | `0.1907` | **`0.1867`** | Better |
| **TwoRoom 65-Step Maze** (`ablation_two_room`) | `success_rate` | `0.0` | **`0.875`** | **0% → 87.5%** |
| | `violation` | `0.8914` | **`0.0`** | **Zero violations** |
| **3D `SO(3)` Cube Contact Push** (`ablation_3d_push`) | `rot_drift` (rad) | `0.9941` | **`0.1885`** | **-5.27×** |
| | `push_goal_err` | `1.9548` | **`0.1592`** | **-12.28×** |
| | `tilt_violation` | `0.3462` | **`0.0`** | **Zero violations** |
| **Multi-World Randomized Reality Gate** (`run_reality_gate`) | `shield_block_rate` / `total_violations` | — | **`1.0` / `0`** | `passed: true`, `sha256_immutable: true` |

> **Honest Scope Note:** These benchmarks validate the **mathematical core and planning/safety architecture** in compact, deterministic 2D, `64×64 RGB`, 65-step maze, and 3D `SO(3)` simulations (`3–6s` per ablation). Scaling to raw real-world HD camera feeds requires pairing this core with a large pretrained visual backbone (e.g., `DINO` / `V-JEPA`) and domain training data.

---

## 5. Quick Start & Verification

Requires **Python `>= 3.10`** (`PyTorch >= 2.1.0`) and `uv` (or standard `venv`/`pip`).

```bash
# 1. Run full test suite (22 tests: anti-collapse, symplectic, CFM, shield, CoW, 64x64 RGB, TwoRoom, 3D SO(3), live_qa)
uv run pytest -v

# 2. Static checks (ruff + mypy across all 50 .py files)
uv run ruff check .
uv run mypy src recipes tests

# 3. Reproduce 1:1 ablations
uv run python -m recipes.ablation_toy_world
uv run python -m recipes.ablation_visual
uv run python -m recipes.ablation_two_room
uv run python -m recipes.ablation_3d_push
```

### Repository Structure
- `src/jepa_core/objectives/` — `SIGReg`, `SADL`, `ConditionalFlowField` (`CFM`)
- `src/jepa_core/dynamics/` — `SymplecticPredictor`, `ViabilitySDF`, `directional_eikonal_loss`, `calibrate_conformal_tau`, `CoWFastWeights`
- `src/jepa_core/planners/` — `IntactShieldedPlanner`, `ExAbsHierarchicalPlanner`, `exabs_graph`
- `src/jepa_core/worlds/` — `StochasticToyWorld`, `VisualToyWorld`, `TwoRoomMaze`, `Cube3DPushWorld`, `so3_math`, `StableWorldModelAdapter`
- `src/jepa_core/live_qa/` — Unix-socket JSON-line daemon (`WorldSession`, `multi_world_suite`, `daemon`) for interactive agent/tool testing
- `recipes/` & `tests/` — 1:1 ablation runners and `22` deterministic tests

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

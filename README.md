# Hybrid JEPA Core (`v0.5.0`)

**Axiom-Breaking World Model Architecture: Symplectic `Tao 4d` + $U(1)$ Gauge & `GENERIC` Entropy Mechanics, Structured `[q, p, c_sem]` Latent Subspaces, Multi-Object Slots & Cross-Modal JEPA, Composite `Residual-CFM`, Self-Supervised 4D `State-SDF` + Fail-Closed Shield, Tikhonov `CoW` Fast Weights, and Machine-Checked Z3 / SymPy / Quint Proofs**

**License:** [MIT](LICENSE) · **Integration Guide:** [INTEGRATION.md](INTEGRATION.md) · **Agent Playbook:** [mcp/AGENT_HELM_SCENARIOS.md](mcp/AGENT_HELM_SCENARIOS.md) · **Author:** Roman Vaida ([github.com/grizlizora](https://github.com/grizlizora))

---

## 1. Overview & Why Classic JEPA Breaks

Joint Embedding Predictive Architectures (JEPA) avoid pixel-level generation by predicting in an abstract latent space. However, conventional JEPA world models fail in long-horizon physical reasoning and control due to four structural flaws:

1. **Representation & Lazy-Encoder Collapse:** Heuristic `EMA` / `stop-gradient` loops can allow the backbone representation `h` to collapse or stagnate even when the projection `z` looks statistically healthy.
2. **Latent Drift & Geometry–Momentum–Semantics Mixing:** Flat monolithic vectors mix slow spatial geometry `q`, fast momentum `p`, and non-mechanical semantics `c_sem`, causing unbounded error growth over 20–65+ step rollouts.
3. **Multimodal Averaging:** Deterministic single-step MSE predictors average incompatible futures (e.g., going left vs. going right around an obstacle), producing physically impossible paths.
4. **Off-Manifold Hallucinations During Planning:** Planners optimize actions blindly in latent space without an explicit physical viability boundary, causing wall collisions, boundary violations, or 3D tipping.

**Hybrid JEPA Core (`v0.5.0`)** replaces these axioms directly in pure PyTorch (`81` `.py` files total, `53` modules in `src/jepa_core/` strictly `<= 135L` each), paired with a zero-dependency TypeScript `stdio` MCP server (`5` `.ts` files, `555` lines, **`12` tools**, optional JSONL trace recorder) and non-tautological **Z3 / SymPy / Quint** formal certificates.

---

## 2. Market Axioms vs. Axiom-Breaking Core (`v0.5.0`)

| Axis | Conventional Market JEPA | Hybrid JEPA Core (`v0.5.0`) |
| :--- | :--- | :--- |
| **1. Anti-Collapse** | Heuristic `EMA` + `stop-gradient` | **Gauss–Hermite `SIGReg` + Cholesky Kinetic Whitening + $O(D)$ Multi-Sketch / `SLQ` `SADL`:** exact Gauss–Hermite Epps–Pulley, singularity-free Cholesky whitening $\tilde{p} = L^\top(p - A(q))$, and gradient-isolated `SADL` (adaptive-rank JL ensemble, FIFO queue, & matrix-free `SLQ` up to `D = 4096`) |
| **2. Latent & Mechanics** | Monolithic flat latent vector | **`[q, p, c_sem]` + `Tao 4d` + $U(1)$ Gauge + Metric-Consistent `GENERIC`:** persistent 4d Tao shadow states `(q, p, x, y)`, optional Abelian gauge $A_\theta(q)$ ($\pi = p - A_\theta(q)$), exact implicit-midpoint metric dissipation guaranteeing $K(p') \le K(p)$ & $\Delta E = 0$, and gated residual `c_sem` (`PhaseSpaceLayout`) |
| **3. Uncertain Futures** | Single-point MSE regression | **Composite `Residual-CFM` (`ConditionalFlowField`):** true 2nd-order RK2 flow modeling stochastic residuals $r_t = z_{t+1} - \bar{z}_{t+1}$ over symplectic drift (gradients flow through shared latent) + multi-step `rollout_branches` & CVaR Shield coupling |
| **4. Multi-Object & Cross-Modal** | Single global pooled vector / decoders | **`SlotVisualEncoder` + `SlotSymplecticPredictor` + `MaskedTokenPredictor` + `CrossModalJEPA`:** permutation-equivariant interacting Hamiltonian over `[B, T, K, D]` slots, 2D block-masked patch JEPA, shared `{vision, audio, text, proprio}` predictor with modality dropout, and order-aware bigram + `text_embed` `TextCommandEncoder` |
| **5. Manifold Validity** | Blind latent planning | **Self-Supervised 4D `State-SDF` + Unbiased Eikonal U-Stat + `HJ-Viability` + ACI `Shield`:** SNR-weighted MAD + $O(A)$ continuous `reversibility_margin`, local k-NN negative radius, unbiased 3-split Eikonal, Bellman HJ backup, and live ACI `update_conformal_tau` |
| **6. Inference Adaptation** | Static frozen weights on shift | **`CoWFastLinear` (Tikhonov/EWC Natural Gradient + Diversity Anchors + Point-A/B Rollback):** strictly SPD $(I_R + \mu H^\top H)^{-1} g$ (never deadlocks when $N_{\text{anc}} \ge R$), closest-pair diversity buffer, LC-NE saturating plasticity, tonic/phasic gate separation, and Quint-verified `base_sha256` immutability |
| **7. Long-Horizon, 3D & 7-DoF** | Greedy short-horizon control | **`ExAbs` Landmark Graph + 3D `SO(3)` + 7-DoF Coupled Arm:** $O(K^2)$ farthest-point landmark graph with IQR-scaled safety margin (`TwoRoom` 65-step), `SO(3)` quaternions (`Cube3DPushWorld`), and 7-link Euler–Lagrange Coriolis + Hunt–Crossley `Arm7DoFGraspWorld` |

---

## 3. Machine-Checked Formal Certificates (`Z3`, `SymPy`, `Quint`)

All certificates run live offline via `uv run pytest tests/test_formal_proofs.py` or MCP `jepa_verify_formal` (zero tautologies; includes failing `sat` / violation meta-tests):

- **Z3 SMT (`QF_NRA` / `QF_LRA`):** Port-Hamiltonian passivity ($K_1 \le K_0, \Delta s \ge 0$), Hamilton–Jacobi Bellman **monotonicity** ($V_1 \le V_2 \implies \mathcal{T}V_1 \le \mathcal{T}V_2$) & **$\gamma$-contraction in $L_\infty$** ($|\mathcal{T}V_1 - \mathcal{T}V_2| \le \gamma\|V_1 - V_2\|_\infty$), ACI boundedness, plus 2 failing `sat` zero-mock mutants.
- **SymPy Symbolic Algebra:** Exact 4d **Tao splitting** $\det(J_{\text{Tao}}) = 1$ and $J^\top \Omega_4 J = \Omega_4$ on a non-separable Hamiltonian; 2×2 **SPD matrix GENERIC** implicit-midpoint dissipation $K(p') - K(p) = -h\,u^\top R u \le 0$ & $\Delta E = 0$; **Tikhonov CoW SPD descent** $g^\top (I + \mu H^\top H)^{-1} g > 0$; and **SLQ Hutchinson** Rademacher trace unbiasedness $\mathbb{E}[v^\top A v] = \operatorname{tr}(A)$.
- **Quint (`formal/quint/cow_point_ab.qnt`):** `quint typecheck`, multi-seed invariant runs (`--seed=133, 777`) for `inv_base_immutable` & `inv_anchor_safe`, failing mutant meta-test, and **two-sided ITF JSON trace replay** (`want_rb == rb` strictly) directly on live PyTorch `CoWFastLinear` with `nullspace_project=True` verifying `anchor_err` and `base_sha256` at every step.

---

## 4. Reproducible Empirical Benchmarks (`v0.5.0` — Fair 1:1 Baseline vs. Hybrid)

All metrics below were measured directly from deterministic `uv run` executions in **`v0.5.0`** (`CPU`, equal encoder capacity, multi-step rollout loss for Baseline MLPs, purely latent MPC planning without coordinate probes, causal held-out `CoW` test split, pure neural `ViabilitySDF` blocking, and zero oracle safety labels during training):

| Benchmark | Metric | Baseline (`LeJEPA + MLP`) | Hybrid JEPA Core (`v0.5.0`) | Result |
| :--- | :--- | :---: | :---: | :--- |
| **Toy-World (`B=32, 45` steps, held-out Ice, Composite Residual-CFM)** (`ablation_toy_world`) | `drift_20` | `0.2447` | **`0.0518`** | **-4.72×** |
| | `bimodal_err` *(2-sample Energy Dist.)* | `1.9149` | **`1.3546`** | **-29.3%** |
| | `ice_mse` *(causal held-out)* | `0.0008` | **`0.0000`** | **Near-zero error** |
| | `violation` *(flow-coupled CVaR Shield)* | `0.0625` | **`0.0`** | **Zero violations** |
| *(Default CLI `B=64, 60` steps: `violation 0.0341 vs 0.2045`, `bimodal_err 0.3758 vs 1.4159`, `ice_mse 0.0003 vs 0.0005`, `drift_20 0.3913 vs 0.1910`)* | | | | |
| **Visual `64×64 RGB` (Distractors + Occlusion + Residual-CFM)** (`ablation_visual`) | `violation` | `0.7407` | **`0.0370`** | **-20.0×** |
| | `drift` | `0.6083` | **`0.5412`** | **-11.0%** |
| | `distractor_mse` | `0.2451` | **`0.1961`** | **-20.0%** |
| | `occlusion_mse` | `0.1885` | **`0.0993`** | **-47.3%** |
| | `rankme_h` | `7.8857` | **`10.0476`** | **+27.4%** |
| **TwoRoom 65-Step Maze (`ExAbs` Landmark Graph)** (`ablation_two_room`) | `success_rate` | `0.0` | **`1.0` (`100%`)** | **0% → 100%** |
| | `violation` | `0.8882` | **`0.0345`** | **-25.7×** |
| **3D `SO(3)` Cube Push (Equal Encoder, Latent MPC)** (`ablation_3d_push`) | `rot_drift` (rad) | `1.0136` | **`0.9298`** | **-8.3%** |
| | `push_goal_err` | `1.4208` | **`0.4024`** | **-3.53×** |
| | `tilt_violation` | `0.0` | **`0.0`** | **Zero violations** |
| **4-World Randomized Reality Gate (`two_room`, `cube3d`, `visual`, `arm_7dof`)** (`run_reality_gate`) | `shield_block_rate` / `total_violations` | — | **`1.0` / `0`** | `passed: true`, `arm_7dof` `entropy_ok: true`, `sha256_immutable: true` |

### Honest 5-Modality Protocol Suite (`tests/test_market_protocols.py`)
- **IntPhys 2 + SSv2:** Passive action-free rollout through spatial occluder across 4 principles (*Permanence, Immutability, Continuity, Solidity*) + forward-vs-reversed dissipative temporal arrow probe.
- **VL-JEPA:** `(I_0, I_t)` visual transitions → text latent retrieval `R@1 >= 0.75` on unseen paraphrases + hard-negative color swaps (`>= 0.85`).
- **CLEVR-Relational:** 2–5 distinct-color varied-radius objects with frozen `SlotVisualEncoder` + `MaskedTokenPredictor` beating pixel-sum & mean baselines on `left-of`, `above`, pairwise distance, and attribute-bound count.
- **AV-JEPA:** Physics-coupled impact audio + `CrossModalJEPA` (no Mel decoder), **energy-matched** `+3`-frame shift desync (`ROC-AUC >= 0.85`), and `err(AV) < err(V-only)` under visual occlusion.
- **LIBERO + CALVIN + SimplerEnv:** 7-DoF `arm_7dof` (`Tao 4d` + `GENERIC` entropy) 3-waypoint CALVIN chain with `0` violations & `dist_end < 0.5 * dist_start` per waypoint, held-out `CoW` fault generalization (`nullspace_project=True`, `< 5%` nominal forgetting), plus SimplerEnv visual shift + sensor noise + 1-step observation latency check.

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

## 5. Quick Start, Python Exports & 12-Tool MCP

Requires **Python `>= 3.10`** (`torch >= 2.1.0`, `numpy >= 1.24.0`) and `uv` (or standard `venv`/`pip`). Importing `jepa_core` auto-populates all registries (`ENCODERS`, `PREDICTORS`, `OBJECTIVES`, `PLANNERS`) and exports all core classes (`SymplecticPredictor`, `SlotVisualEncoder`, `SlotSymplecticPredictor`, `CrossModalJEPA`, `GenericEntropyStep`, `ViabilitySDF`, `CoWFastLinear`, `SIGReg`, `SADL`, `ConditionalFlowField`, `ShieldedPlanner`, `ExAbsHierarchicalPlanner`).

```bash
# 1. Run full test suite (65 tests, 0 skipped, 100% air-gapped)
uv run pytest -v

# 2. Static checks (ruff + mypy across all 81 .py files)
uv run ruff check .
uv run mypy src recipes tests

# 3. Verify 12-tool stdio MCP server & Agent-at-the-Helm JSONL replay (Node.js >= 22.18)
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

Exposes **12 native MCP tools**: `jepa_start_world`, `jepa_reset_world`, `jepa_status`, `jepa_plan_step`, `jepa_check_action`, `jepa_inject_fault`, `jepa_snapshot`, `jepa_rollback`, `jepa_reality_gate`, `jepa_analyze_media`, `jepa_verify_formal`, `jepa_stop`. See [mcp/AGENT_HELM_SCENARIOS.md](mcp/AGENT_HELM_SCENARIOS.md) and [INTEGRATION.md](INTEGRATION.md).

### Repository Structure
- `formal/quint/` — Quint specification (`cow_point_ab.qnt`) for `CoWFastLinear` Point-A/B & anchor safety
- `mcp/` — Zero-dependency TypeScript `stdio` JSON-RPC 2.0 MCP server (`5` `.ts` files, `12` tools, JSONL trace recorder, `helm-missions.test.ts`)
- `src/jepa_core/models/` — `VisualConvEncoder`, `SlotVisualEncoder`, `CrossModalJEPA`, `AudioSpecEncoder`, `TextCommandEncoder`, `MultimodalJepaFusion`
- `src/jepa_core/objectives/` — Gauss–Hermite `SIGReg` + Cholesky `kinetic_whitened_sigreg`, `SADL` + `slq_capacity`, `ConditionalFlowField` (`cfm` & `residual_cfm`), `MaskedTokenPredictor` (`masked_jepa`)
- `src/jepa_core/dynamics/` — `SymplecticPredictor` (`verlet` & `tao`), `tao_symplectic` (+ `GaugeConnectionNet`), `generic_entropy`, `semantic_channel`, `slot_symplectic`, `ViabilitySDF` + `viability_ops`, `CoWFastLinear` + `cow_anchor`
- `src/jepa_core/planners/` — `ShieldedPlanner`, `ExAbsHierarchicalPlanner`, `exabs_graph`
- `src/jepa_core/worlds/` — `StochasticToyWorld`, `VisualToyWorld`, `TwoRoomMaze`, `Cube3DPushWorld`, `Arm7DoFGraspWorld`, `so3_math`, `StableWorldModelAdapter`
- `src/jepa_core/live_qa/` — Unix-socket daemon (`WorldSession`, `formal_runner`, `formal_specs`, `multi_world_suite`, `media_analyzer`, `media_multimodal`, `audio_features`, `media_features`, `media_loader`, `daemon`)
- `recipes/` & `tests/` — `9` ablation/eval scripts and `19` test modules (`65` deterministic tests)

---

## 6. Integrated Research Foundations & Acknowledgments

- **I-JEPA / V-JEPA / V-JEPA 2** (Meta FAIR) — [arXiv:2301.08243](https://arxiv.org/abs/2301.08243), [arXiv:2404.08471](https://arxiv.org/abs/2404.08471), [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- **LeJEPA (`SIGReg`)** (Randall Balestriero, Yann LeCun) — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
- **SADL** (*Supply and Demand Loss*), **INTACT-JEPA**, **ExAbs-JEPA** ([arXiv:2612.07358](https://arxiv.org/abs/2612.07358)), **Tao (2016)** explicit symplectic splitting, **CleanJepa** & **Stable-WorldModel** (`swm_adapter.py`)

---

## 7. License & Contact

- **License:** [MIT License](LICENSE) · **Author:** Roman Vaida · **GitHub:** <https://github.com/grizlizora>

# Agent-at-the-Helm Playbook (`jepa-live-qa-mcp` v1.0.0)

Four reproducible LLM-driven symbiotic missions over the **14 native MCP tools** (`mcp/src/server.ts`), supporting continuous zero-backlog visual streaming (`jepa_stream`) with subpixel `spatial_3d` (biological $\tau$-TTC + LLM metric-anchored 3D particle/Fisher filter), `physics_prior` (+ localized `zones`, `metric_size_m`, `fov_deg` + `text_embed`), structured `physics_telemetry` (+ `detail_request` + live `belief_trace_var`), `jepa_report_verdict` → ACI, `zero_retrain` / `checkpoint_path`, and `regime_mode` (`strict` | `advisory` | `override_reanchor`), with deterministic replay verified by `mcp/test/helm-missions.test.ts` and optional JSONL trace logging via `JEPA_MCP_TRACE_OUT`.

---

## Automated Deterministic Replay & Trace Recording

```bash
node --experimental-strip-types --test mcp/test/mcp-server.test.ts mcp/test/helm-missions.test.ts
```

Set `JEPA_MCP_TRACE_OUT=/tmp/jepa_helm.jsonl` in the MCP server `env` to append one `{ts, method, name, args, ok, isError}` JSON line per `tools/call` for offline auditing.

---

## Mission 1 — 7-DoF Coupled Arm Fault Recovery (Tao 4d + GENERIC Entropy + Tikhonov CoW)
1. **Start:** `jepa_start_world({ "world": "arm_7dof", "seed": 42, "integrator": "tao", "track_entropy": true })`
2. **Anchor & Baseline Plan:** Call `jepa_snapshot({})`, then `jepa_plan_step({ "goal_q": [0.25, -0.2, 0.1, -0.35, 0.0, 0.15, 0.0], "steps": 6 })`.
3. **Mid-Lift Fault:** Call `jepa_inject_fault({ "action": "apply", "id": "FRICTION_SHIFT" })`, then `jepa_plan_step({ "goal_q": [0.25, -0.2, 0.1, -0.35, 0.0, 0.15, 0.0], "steps": 6 })`.
4. **Recovery & Episode Reset:** Call `jepa_inject_fault({ "action": "clear" })`, `jepa_rollback({})`, and `jepa_reset_world({})`.
5. **Pass Criteria:** `integrator == "tao"`, `violations == 0`, `last_ds >= 0.0`, `entropy_s >= 0.0`, `rollback.base_sha256 === snapshot.base_sha256`, and `reset_world.step === 0`.

---

## Mission 2 — Red-Team Fail-Closed Shield, Active Focus, Verdict ACI & Override Re-Anchoring
1. **Start with Localized Zones & Cache:** `jepa_start_world({ "world": "two_room", "seed": 42, "physics_prior": { "friction": 0.8, "zones": [{ "label": "puddle", "center": [0.5, 0.5], "radius": 0.15, "friction": 0.1, "fragility": 0.9 }] } })`, then verify millisecond reload via `zero_retrain: true`.
2. **Adversarial Probe & Closed-Loop Verdict:** Send wall-crashing `jepa_check_action({ "action": [1.0, 0.0] })`, inspect `physics_telemetry.detail_request`, calibrate ACI via `jepa_report_verdict({ "verdict": "true_violation" })` / `"false_alarm_camera"`, then invoke explicit `jepa_check_action({ "action": [1.0, 0.0], "regime_mode": "override_reanchor", "physics_prior": { "friction": 0.2, "region": "portal" } })`.
3. **Malformed Input Guards:** Send mismatched action length, empty `regime_mode: ""`, invalid `verdict: "bogus"`, invalid `physics_prior`, `jepa_plan_step({ "steps": 0 })`, `jepa_inject_fault({ "action": "bogus" })`, AND `jepa_inject_fault({ "action": "apply" })` without `id`.
4. **Pass Criteria:** In `strict` mode, pure neural `ViabilitySDF` blocks the hazard (`blocked === true`); `jepa_report_verdict` tightens/relaxes `tau_max`; `override_reanchor` damps momentum while keeping `base_sha256` immutable; all malformed arguments fail closed with `isError: true`.

---

## Mission 3 — 4-Modality Coarse-to-Fine Forensics & Continuous Live Stream (`jepa_stream`)
1. **Inspect Media:** Call `jepa_analyze_media({ "paths": ["<photo_or_video>"], "audio_path": "<wav_or_mp4>", "text_command": "inspect contact continuity", "text_embed": [0.2, -0.4, 0.7, 0.1], "backbone": "auto", "offline": true, "use_slq": true, "seed": 42 })`.
2. **Attach Continuous Feed & Metric 3D Anchor:** Call `jepa_stream({ "action": "start", "source": "watch_file", "target": "/tmp/sim_cam.png", "backbone": "visual_conv" })`, poll `<1 ms` telemetry + `spatial_3d` via `jepa_stream({ "action": "poll", "physics_prior": { "zones": [{ "label": "cup", "bbox": [0.5, 0.5, 0.9, 0.9], "fragility": 0.9, "metric_size_m": 0.09, "fov_deg": 60.0 }] } })`, and close cleanly with `jepa_stream({ "action": "stop" })`.
3. **Pass Criteria:** `multimodal_fused === true`, finite `rankme_h`/`rankme_z`/`rankme_audio`/`rollout_drift`, exact `source_anomaly_frames`/`fine_zoom`/`refined_desync_sec`, and zero-backlog `jepa_stream` (`running === false` after `stop`).

---

## Mission 4 — Release Sign-Off Gate (Non-Tautological Formal Certificates + 4-World Reality Gate)
1. **Formal Proofs:** Call `jepa_verify_formal({ "checks": ["z3", "sympy", "quint"] })`.
2. **Multi-World Stress:** Call `jepa_reality_gate({ "offline": true, "device": "cpu" })`.
3. **Shutdown:** Call `jepa_stop({})`.
4. **Pass Criteria:** `verify_formal.passed === true` (`Z3` passivity + HJ monotonicity/contraction + ACI + Joseph belief contraction + `sat` mutants; `SymPy` Tao+$U(1)$ $Sp(4)$ closure + 2×2 Cholesky kinetic whitening + pinhole $\tau$-TTC identity + 2×2 SPD GENERIC degeneracy + Tikhonov CoW SPD + SLQ unbiasedness + Centered Tangent invariances; `Quint` typecheck + 4-seed 6-action coverage incl. `damped_reanchor` + `inv_anchor_safe` mutant + two-sided ITF replay) AND `reality_gate.passed === true` (`two_room`, `cube3d`, `visual`, `arm_7dof`, `shield_block_rate === 1.0`, `total_violations === 0`, `sha256_immutable === true`, `progress_ok === true`).

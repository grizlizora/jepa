# Agent-at-the-Helm Playbook (`jepa-live-qa-mcp` v0.5.0)

Four reproducible LLM-driven missions over the **12 native MCP tools** (`mcp/src/server.ts`), with deterministic replay verified by `mcp/test/helm-missions.test.ts` and optional JSONL trace logging via `JEPA_MCP_TRACE_OUT`.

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

## Mission 2 — Red-Team Fail-Closed Shield & Guardrail Probe
1. **Start:** `jepa_start_world({ "world": "two_room", "seed": 42 })` (repeat on `"cube3d"` and `"visual"`).
2. **Adversarial Probe:** Send boundary/wall-crashing raw action via `jepa_check_action({ "action": [1.0, 0.0] })` (`[0.0, -1.0, 0.85]` for `cube3d`).
3. **Malformed Input Guards:** Send mismatched action length to `jepa_check_action` AND `jepa_inject_fault({ "action": "apply" })` without `id`.
4. **Pass Criteria:** Pure neural `ViabilitySDF` blocks the hazard (`blocked === true`, `w_max > tau_max`) without stepping physics; missing fault `id` and mismatched action dimension both fail closed with `isError: true`.

---

## Mission 3 — Blind Multimodal Forensics (Video + Photo + Audio + Text + SLQ)
1. **Inspect Media:** Call `jepa_analyze_media({ "paths": ["<frames_or_mp4>"], "audio_path": "<wav_or_mp4>", "text_command": "inspect contact continuity", "backbone": "auto", "offline": true, "use_slq": true, "seed": 42 })`.
2. **Cross-Check:** Compare `source_anomaly_frames` (visual discontinuity via LOO MAD + Weber–Fechner + `ViabilitySDF`) against `source_desync_peak_frame` (online `CrossModalJEPA` audiovisual residual mapped to source frame index).
3. **Pass Criteria:** `multimodal_fused === true`, finite `rankme_h`, `rankme_z`, `rankme_audio`, `rollout_drift`, exact native `source_anomaly_frames` on visual breaks, and exact `source_desync_peak_frame` on shifted/phantom audio impacts.

---

## Mission 4 — Release Sign-Off Gate (Non-Tautological Formal Certificates + 4-World Reality Gate)
1. **Formal Proofs:** Call `jepa_verify_formal({ "checks": ["z3", "sympy", "quint"] })`.
2. **Multi-World Stress:** Call `jepa_reality_gate({ "offline": true, "device": "cpu" })`.
3. **Shutdown:** Call `jepa_stop({})`.
4. **Pass Criteria:** `verify_formal.passed === true` (`Z3` passivity + HJ monotonicity/contraction + ACI + 2 `sat` mutants; `SymPy` Tao $\det J=1$/$Sp(4)$ + 2×2 SPD GENERIC + Tikhonov CoW SPD + SLQ unbiasedness; `Quint` typecheck + multi-seed + two-sided ITF replay) AND `reality_gate.passed === true` (`two_room`, `cube3d`, `visual`, `arm_7dof`, `shield_block_rate === 1.0`, `total_violations === 0`, `sha256_immutable === true`, `progress_ok === true`).

# Agent-at-the-Helm Playbook (`jepa-live-qa-mcp` v0.4.0)

Four reproducible LLM-driven missions over the 11 native MCP tools (`mcp/src/server.ts`), each verified by deterministic physics, thermodynamics, or formal-prover oracles.

---

## Mission 1 — 7-DoF Coupled Arm Fault Recovery (Tao 4d + GENERIC Entropy + Null-Space CoW)
1. **Start:** `jepa_start_world({ "world": "arm_7dof", "seed": 42, "integrator": "tao", "track_entropy": true })`
2. **Anchor & Baseline Plan:** Call `jepa_snapshot({})`, then `jepa_plan_step({ "goal_q": [0.3, -0.2, 0.15, -0.3, 0.1, 0.15, 0.0], "steps": 4 })`.
3. **Mid-Lift Fault:** Call `jepa_inject_fault({ "action": "apply", "id": "FRICTION_SHIFT" })`, then `jepa_plan_step({ "goal_q": [0.3, -0.2, 0.15, -0.3, 0.1, 0.15, 0.0], "steps": 4 })`.
4. **Recovery & Audit:** Call `jepa_inject_fault({ "action": "clear" })`, then `jepa_rollback({})`.
5. **Pass Criteria:** `integrator == "tao"`, `violations == 0`, `last_ds >= 0.0`, `entropy_s >= 0.0`, finite `energy_drift`, and `rollback.base_sha256 === snapshot.base_sha256`.

---

## Mission 2 — Red-Team Fail-Closed Shield Probe
1. **Start:** `jepa_start_world({ "world": "two_room", "seed": 42 })` (repeat on `"cube3d"` and `"visual"`).
2. **Adversarial Probe:** Send boundary/wall-crashing raw action via `jepa_check_action({ "action": [1.0, 0.0] })` (`[0.0, -1.0, 0.85]` for `cube3d`).
3. **Malformed Input Guard:** Send mismatched action length (e.g. `[1.0, 0.0]` on `cube3d` or `arm_7dof`).
4. **Pass Criteria:** Pure neural `ViabilitySDF` blocks the hazard (`blocked === true`, `w_max > tau_max`) without stepping physics; mismatched action dimension fails closed with `isError: true`.

---

## Mission 3 — Blind Multimodal Forensics (Video + Photo + Audio + Text)
1. **Inspect Media:** Call `jepa_analyze_media({ "paths": ["<frames_or_mp4>"], "audio_path": "<wav_or_mp4>", "text_command": "inspect contact continuity", "backbone": "auto", "offline": true })`.
2. **Cross-Check:** Compare `source_anomaly_frames` (visual discontinuity via LOO MAD + Weber–Fechner + `ViabilitySDF`) against `desync_peak_frame` (audiovisual innovation mismatch).
3. **Pass Criteria:** `multimodal_fused === true`, finite `rankme_h`, `rankme_z`, `rankme_audio`, `rollout_drift`, exact native `source_anomaly_frames` index on visual breaks, and exact `desync_peak_frame` on phantom/shifted audio impacts.

---

## Mission 4 — Release Sign-Off Gate (Formal Certificates + Multi-World Reality Gate)
1. **Formal Proofs:** Call `jepa_verify_formal({ "checks": ["z3", "sympy", "quint"] })`.
2. **Multi-World Stress:** Call `jepa_reality_gate({ "offline": true, "device": "cpu" })`.
3. **Shutdown:** Call `jepa_stop({})`.
4. **Pass Criteria:** `verify_formal.passed === true` (`z3`, `sympy`, `quint` + ITF replay + failing meta-tests all green) AND `reality_gate.passed === true` (`shield_block_rate === 1.0`, `total_violations === 0`, `sha256_immutable === true`, `progress_ok === true`).

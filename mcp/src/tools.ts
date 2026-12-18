// SPDX-License-Identifier: MIT
export interface McpToolSpec { readonly name: string; readonly description: string; readonly inputSchema: Record<string, unknown>; }
export interface MappedDaemonCall { readonly cmd: string; readonly args: Record<string, unknown>; }
const REGIMES = new Set(['strict', 'advisory', 'override_reanchor']);
const VERDICTS = new Set(['true_violation', 'false_alarm_camera', 'expected_context']);
const STREAM_ACTIONS = new Set(['start', 'poll', 'push', 'stop']);
const STREAM_SOURCES = new Set(['watch_file', 'watch_dir', 'push_buffer', 'camera']);
const numArr = (desc: string): Record<string, unknown> => ({ type: 'array', items: { type: 'number' }, description: desc });
const ZONE_SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    label: { type: 'string' }, bbox: numArr('[x0,y0,x1,y1]'), center: numArr('[x,y(,z)]'), radius: { type: 'number' },
    frame_range: numArr('[t0,t1]'), time_range_sec: numArr('[s0,s1]'), freq_band_hz: numArr('[f0,f1]'),
    geometry: { type: 'object', properties: { indent: { type: 'number' }, tilt: { type: 'number' }, curvature: { type: 'number' }, asymmetry: { type: 'number' } }, additionalProperties: false },
    friction: { type: 'number' }, mass_scale: { type: 'number' }, restitution: { type: 'number' }, fragility: { type: 'number' },
    metric_size_m: { type: 'number' }, fov_deg: { type: 'number' },
  },
  additionalProperties: false,
};
const PRIOR_SCHEMA: Record<string, unknown> = {
  oneOf: [{ type: 'string' }, { type: 'object', properties: { friction: { type: 'number' }, mass_scale: { type: 'number' }, restitution: { type: 'number' }, fragility: { type: 'number' }, region: { type: 'string' }, zones: { type: 'array', items: ZONE_SCHEMA } }, additionalProperties: false }],
  description: 'Optional semantic physical prior (natural language or dict, with optional localized zones) encoded into c_sem.',
};
const REGIME_SCHEMA: Record<string, unknown> = { type: 'string', enum: ['strict', 'advisory', 'override_reanchor'], description: 'Execution regime: strict (fail-closed), advisory (warn only), or override_reanchor (damped re-anchor).' };
const VERDICT_SCHEMA: Record<string, unknown> = { type: 'string', enum: ['true_violation', 'false_alarm_camera', 'expected_context'], description: 'Closed-loop LLM verdict updating ACI tau_max (true_violation tightens, false_alarm_camera relaxes).' };

export const JEPA_TOOLS: readonly McpToolSpec[] = [
  {
    name: 'jepa_start_world',
    description: 'Start a live JEPA WorldSession (two_room, cube3d, visual, swm_two_room, arm_7dof) with optional physics_prior, text_embed, zero_retrain & checkpoint_path.',
    inputSchema: {
      type: 'object',
      properties: {
        world: { type: 'string', enum: ['two_room', 'cube3d', 'visual', 'swm_two_room', 'arm_7dof'] },
        seed: { type: 'integer' }, offline: { type: 'boolean' }, device: { type: 'string' },
        integrator: { type: 'string', enum: ['verlet', 'tao'] }, track_entropy: { type: 'boolean' },
        physics_prior: PRIOR_SCHEMA, regime_mode: REGIME_SCHEMA, text_embed: numArr('Optional LLM text embedding vector'),
        checkpoint_path: { type: 'string' }, zero_retrain: { type: 'boolean' },
      },
    },
  },
  { name: 'jepa_reset_world', description: 'Reset WorldSession episode state, belief filter, counters, surprise, ACI tau_max & entropy without retraining.', inputSchema: { type: 'object', properties: {} } },
  { name: 'jepa_status', description: 'Inspect WorldSession state, belief_trace_var, integrator, fault, CoW, SHA-256, physics_telemetry & optional entropy.', inputSchema: { type: 'object', properties: {} } },
  {
    name: 'jepa_plan_step',
    description: 'Execute shielded latent MPC steps toward goal_xy, goal_xyz, or goal_q with optional physics_prior, text_embed, llm_verdict & regime_mode.',
    inputSchema: {
      type: 'object',
      properties: {
        goal_xy: numArr('Target [x, y]'), goal_xyz: numArr('Target [x, y, z] for arm_7dof'),
        goal_q: numArr('Target 7-DoF joints [q1..q7]'), goal_yaw: { type: 'number' },
        steps: { type: 'integer', minimum: 1 }, physics_prior: PRIOR_SCHEMA, regime_mode: REGIME_SCHEMA,
        llm_verdict: VERDICT_SCHEMA, text_embed: numArr('Optional LLM text embedding vector'),
      },
    },
  },
  { name: 'jepa_check_action', description: 'Probe a raw continuous action through ViabilitySDF Shield (strict, advisory, or override_reanchor) with optional llm_verdict.', inputSchema: { type: 'object', properties: { action: numArr('Raw continuous action vector'), physics_prior: PRIOR_SCHEMA, regime_mode: REGIME_SCHEMA, llm_verdict: VERDICT_SCHEMA }, required: ['action'] } },
  { name: 'jepa_report_verdict', description: 'Report closed-loop LLM commander verdict (true_violation, false_alarm_camera, expected_context) to calibrate ACI tau_max.', inputSchema: { type: 'object', properties: { verdict: VERDICT_SCHEMA }, required: ['verdict'] } },
  { name: 'jepa_inject_fault', description: 'Apply or clear a physics fault (FRICTION_SHIFT, OCCLUSION, IMPULSE_NOISE, DOOR_SHIFT).', inputSchema: { type: 'object', properties: { action: { type: 'string', enum: ['apply', 'clear'] }, id: { type: 'string', enum: ['FRICTION_SHIFT', 'OCCLUSION', 'IMPULSE_NOISE', 'DOOR_SHIFT'] } }, required: ['action'] } },
  { name: 'jepa_snapshot', description: 'Take a Point-A snapshot of CoW fast weights and record frozen base_sha256 + physics_telemetry.', inputSchema: { type: 'object', properties: {} } },
  { name: 'jepa_rollback', description: 'Roll back CoW fast weights to the last Point-A snapshot and verify base_sha256 + physics_telemetry.', inputSchema: { type: 'object', properties: {} } },
  { name: 'jepa_reality_gate', description: 'Run the multi-world randomized Reality Gate stress suite.', inputSchema: { type: 'object', properties: { offline: { type: 'boolean' }, device: { type: 'string' } } } },
  {
    name: 'jepa_analyze_media',
    description: '4-modality coarse-to-fine media analysis (photo_spatial ROI, video slot/fine_zoom, high-res audio STFT, text_embed) returning physics_telemetry & detail_request.',
    inputSchema: {
      type: 'object',
      properties: {
        paths: { type: 'array', items: { type: 'string' } }, backbone: { type: 'string', enum: ['auto', 'dinov2', 'visual_conv'] },
        offline: { type: 'boolean' }, device: { type: 'string' }, seed: { type: 'integer' },
        audio_path: { type: 'string' }, extract_video_audio: { type: 'boolean' }, text_command: { type: 'string' },
        text_embed: numArr('Optional LLM text embedding vector'), use_slq: { type: 'boolean' },
        physics_prior: PRIOR_SCHEMA, align_steps: { type: 'integer', minimum: 1 },
      },
      required: ['paths'],
    },
  },
  {
    name: 'jepa_stream',
    description: 'Continuous latest-frame-wins visual stream (watch_file, watch_dir, push_buffer, camera) with background belief/slot tracking and <1 ms poll.',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['start', 'poll', 'push', 'stop'] },
        source: { type: 'string', enum: ['watch_file', 'watch_dir', 'push_buffer', 'camera'] },
        target: { type: 'string' }, path: { type: 'string' }, physics_prior: PRIOR_SCHEMA,
        text_embed: numArr('Optional LLM text embedding vector'),
        backbone: { type: 'string', enum: ['auto', 'dinov2', 'visual_conv'] },
        offline: { type: 'boolean' }, device: { type: 'string' },
      },
      required: ['action'],
    },
  },
  { name: 'jepa_verify_formal', description: 'Run live machine-checked Z3 SMT, SymPy symbolic, and Quint (+ ITF replay) formal proof certificates.', inputSchema: { type: 'object', properties: { checks: { type: 'array', items: { type: 'string', enum: ['z3', 'sympy', 'quint'] } } } } },
  { name: 'jepa_stop', description: 'Shut down the live JEPA QA Python daemon cleanly.', inputSchema: { type: 'object', properties: {} } },
];

const TOOL_CMD: Readonly<Record<string, string>> = {
  jepa_start_world: 'start', jepa_reset_world: 'reset-world', jepa_status: 'status',
  jepa_plan_step: 'plan-step', jepa_check_action: 'raw-action', jepa_report_verdict: 'report-verdict',
  jepa_inject_fault: 'fault', jepa_snapshot: 'snapshot', jepa_rollback: 'rollback',
  jepa_reality_gate: 'reality-gate', jepa_analyze_media: 'analyze-media',
  jepa_stream: 'stream', jepa_verify_formal: 'verify-formal', jepa_stop: 'stop',
};

function isValidPrior(p: unknown): boolean {
  return typeof p === 'string' || (typeof p === 'object' && p !== null && !Array.isArray(p));
}

export function mapToolCall(name: string, rawArgs: Record<string, unknown> = {}): MappedDaemonCall {
  const cmd = TOOL_CMD[name];
  if (cmd === undefined) throw new Error(`UNKNOWN_TOOL:${name}`);
  if (rawArgs['regime_mode'] !== undefined && (typeof rawArgs['regime_mode'] !== 'string' || !REGIMES.has(rawArgs['regime_mode']))) throw new Error('INVALID_ARG:regime_mode');
  if (rawArgs['physics_prior'] !== undefined && !isValidPrior(rawArgs['physics_prior'])) throw new Error('INVALID_ARG:physics_prior');
  if (rawArgs['llm_verdict'] !== undefined && (typeof rawArgs['llm_verdict'] !== 'string' || !VERDICTS.has(rawArgs['llm_verdict']))) throw new Error('INVALID_ARG:llm_verdict');
  if (name === 'jepa_report_verdict' && (typeof rawArgs['verdict'] !== 'string' || !VERDICTS.has(rawArgs['verdict']))) throw new Error('INVALID_ARG:verdict');
  const hasGoal = Array.isArray(rawArgs['goal_xy']) || Array.isArray(rawArgs['goal_xyz']) || Array.isArray(rawArgs['goal_q']);
  if (name === 'jepa_plan_step' && !hasGoal) throw new Error('INVALID_ARG:goal_xy|goal_xyz|goal_q');
  if (name === 'jepa_plan_step' && rawArgs['steps'] !== undefined && (typeof rawArgs['steps'] !== 'number' || !Number.isInteger(rawArgs['steps']) || rawArgs['steps'] < 1)) throw new Error('INVALID_ARG:steps');
  if (name === 'jepa_check_action' && !Array.isArray(rawArgs['action'])) throw new Error('INVALID_ARG:action');
  if (name === 'jepa_analyze_media' && !Array.isArray(rawArgs['paths'])) throw new Error('INVALID_ARG:paths');
  if (name === 'jepa_inject_fault' && rawArgs['action'] !== 'apply' && rawArgs['action'] !== 'clear') throw new Error('INVALID_ARG:action');
  if (name === 'jepa_inject_fault' && rawArgs['action'] === 'apply' && (typeof rawArgs['id'] !== 'string' || rawArgs['id'].length === 0)) throw new Error('INVALID_ARG:id');
  if (name === 'jepa_stream') {
    const act = rawArgs['action'], src = rawArgs['source'];
    if (typeof act !== 'string' || !STREAM_ACTIONS.has(act)) throw new Error('INVALID_ARG:action');
    if (act === 'start' && (typeof src !== 'string' || !STREAM_SOURCES.has(src))) throw new Error('INVALID_ARG:source');
    if (act === 'start' && src !== 'push_buffer' && (typeof rawArgs['target'] !== 'string' || rawArgs['target'].trim().length === 0)) throw new Error('INVALID_ARG:target');
    if (act === 'push' && (typeof rawArgs['path'] !== 'string' || rawArgs['path'].trim().length === 0)) throw new Error('INVALID_ARG:path');
  }
  return { cmd, args: rawArgs };
}

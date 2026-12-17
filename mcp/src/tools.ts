// SPDX-License-Identifier: MIT
export interface McpToolSpec {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export interface MappedDaemonCall {
  readonly cmd: string;
  readonly args: Record<string, unknown>;
}

const numArr = (desc: string): Record<string, unknown> => ({
  type: 'array', items: { type: 'number' }, description: desc,
});

export const JEPA_TOOLS: readonly McpToolSpec[] = [
  {
    name: 'jepa_start_world',
    description: 'Start or reset a live JEPA WorldSession (two_room, cube3d, visual, swm_two_room, arm_7dof) with Verlet/Tao & optional GENERIC entropy.',
    inputSchema: {
      type: 'object',
      properties: {
        world: { type: 'string', enum: ['two_room', 'cube3d', 'visual', 'swm_two_room', 'arm_7dof'] },
        seed: { type: 'integer' },
        offline: { type: 'boolean' },
        device: { type: 'string' },
        integrator: { type: 'string', enum: ['verlet', 'tao'] },
        track_entropy: { type: 'boolean' },
      },
    },
  },
  { name: 'jepa_status', description: 'Inspect WorldSession state, integrator, fault, CoW, SHA-256 & optional entropy_s/last_ds/energy_drift.', inputSchema: { type: 'object', properties: {} } },
  {
    name: 'jepa_plan_step',
    description: 'Execute shielded latent MPC steps toward goal_xy, goal_xyz, or goal_q (plus optional goal_yaw).',
    inputSchema: {
      type: 'object',
      properties: {
        goal_xy: numArr('Target [x, y]'), goal_xyz: numArr('Target [x, y, z] for arm_7dof'),
        goal_q: numArr('Target 7-DoF joints [q1..q7]'), goal_yaw: { type: 'number' },
        steps: { type: 'integer', minimum: 1 },
      },
    },
  },
  { name: 'jepa_check_action', description: 'Probe a raw continuous action through pure neural ViabilitySDF Shield (fail-closed).', inputSchema: { type: 'object', properties: { action: numArr('Raw continuous action vector') }, required: ['action'] } },
  {
    name: 'jepa_inject_fault',
    description: 'Apply or clear a physics fault (FRICTION_SHIFT, OCCLUSION, IMPULSE_NOISE, DOOR_SHIFT).',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['apply', 'clear'] },
        id: { type: 'string', enum: ['FRICTION_SHIFT', 'OCCLUSION', 'IMPULSE_NOISE', 'DOOR_SHIFT'] },
      },
      required: ['action'],
    },
  },
  { name: 'jepa_snapshot', description: 'Take a Point-A snapshot of CoW fast weights and record frozen base_sha256.', inputSchema: { type: 'object', properties: {} } },
  { name: 'jepa_rollback', description: 'Roll back CoW fast weights to the last Point-A snapshot and verify base_sha256.', inputSchema: { type: 'object', properties: {} } },
  { name: 'jepa_reality_gate', description: 'Run the multi-world randomized Reality Gate stress suite.', inputSchema: { type: 'object', properties: { offline: { type: 'boolean' }, device: { type: 'string' } } } },
  {
    name: 'jepa_analyze_media',
    description: 'Analyze local photo/video frames (plus optional audio_path, extract_video_audio, text_command) with Hybrid JEPA Core.',
    inputSchema: {
      type: 'object',
      properties: {
        paths: { type: 'array', items: { type: 'string' } },
        backbone: { type: 'string', enum: ['auto', 'dinov2', 'visual_conv'] },
        offline: { type: 'boolean' },
        device: { type: 'string' },
        audio_path: { type: 'string' },
        extract_video_audio: { type: 'boolean' },
        text_command: { type: 'string' },
      },
      required: ['paths'],
    },
  },
  {
    name: 'jepa_verify_formal',
    description: 'Run live machine-checked Z3 SMT, SymPy symbolic, and Quint (+ ITF replay) formal proof certificates.',
    inputSchema: {
      type: 'object',
      properties: {
        checks: { type: 'array', items: { type: 'string', enum: ['z3', 'sympy', 'quint'] } },
      },
    },
  },
  {
    name: 'jepa_stop',
    description: 'Shut down the live JEPA QA Python daemon cleanly.',
    inputSchema: { type: 'object', properties: {} },
  },
];

const TOOL_CMD: Readonly<Record<string, string>> = {
  jepa_start_world: 'start', jepa_status: 'status', jepa_plan_step: 'plan-step',
  jepa_check_action: 'raw-action', jepa_inject_fault: 'fault', jepa_snapshot: 'snapshot',
  jepa_rollback: 'rollback', jepa_reality_gate: 'reality-gate',
  jepa_analyze_media: 'analyze-media', jepa_verify_formal: 'verify-formal', jepa_stop: 'stop',
};

export function mapToolCall(name: string, rawArgs: Record<string, unknown> = {}): MappedDaemonCall {
  const cmd = TOOL_CMD[name];
  if (cmd === undefined) throw new Error(`UNKNOWN_TOOL:${name}`);
  const hasGoal = Array.isArray(rawArgs['goal_xy']) || Array.isArray(rawArgs['goal_xyz']) || Array.isArray(rawArgs['goal_q']);
  if (name === 'jepa_plan_step' && !hasGoal) throw new Error('INVALID_ARG:goal_xy|goal_xyz|goal_q');
  if (name === 'jepa_check_action' && !Array.isArray(rawArgs['action'])) throw new Error('INVALID_ARG:action');
  if (name === 'jepa_analyze_media' && !Array.isArray(rawArgs['paths'])) throw new Error('INVALID_ARG:paths');
  return { cmd, args: rawArgs };
}

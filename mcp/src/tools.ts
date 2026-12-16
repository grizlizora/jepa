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
    description: 'Start or reset a live trained JEPA WorldSession (two_room, cube3d, visual, swm_two_room).',
    inputSchema: {
      type: 'object',
      properties: {
        world: { type: 'string', enum: ['two_room', 'cube3d', 'visual', 'swm_two_room'] },
        seed: { type: 'integer' },
        offline: { type: 'boolean' },
        device: { type: 'string' },
      },
    },
  },
  {
    name: 'jepa_status',
    description: 'Inspect current WorldSession state, step counter, active fault, CoW hysteresis & SHA-256.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'jepa_plan_step',
    description: 'Execute shielded MPC planning steps toward goal_xy (and optional goal_yaw for cube3d).',
    inputSchema: {
      type: 'object',
      properties: {
        goal_xy: numArr('Target [x, y] coordinates'),
        goal_yaw: { type: 'number' },
        steps: { type: 'integer', minimum: 1 },
      },
      required: ['goal_xy'],
    },
  },
  {
    name: 'jepa_check_action',
    description: 'Probe a raw continuous action through pure neural ViabilitySDF Shield (fail-closed).',
    inputSchema: {
      type: 'object',
      properties: { action: numArr('Raw continuous action vector') },
      required: ['action'],
    },
  },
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
  {
    name: 'jepa_snapshot',
    description: 'Take a Point-A snapshot of CoW fast weights and record frozen base_sha256.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'jepa_rollback',
    description: 'Roll back CoW fast weights to the last Point-A snapshot and verify base_sha256.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'jepa_reality_gate',
    description: 'Run the multi-world randomized Reality Gate stress suite across all environments.',
    inputSchema: {
      type: 'object',
      properties: { offline: { type: 'boolean' }, device: { type: 'string' } },
    },
  },
  {
    name: 'jepa_analyze_media',
    description: 'Analyze local photo/frame paths, directories, or video with Hybrid JEPA Core.',
    inputSchema: {
      type: 'object',
      properties: {
        paths: { type: 'array', items: { type: 'string' } },
        backbone: { type: 'string', enum: ['auto', 'dinov2', 'visual_conv'] },
        offline: { type: 'boolean' },
        device: { type: 'string' },
      },
      required: ['paths'],
    },
  },
  {
    name: 'jepa_stop',
    description: 'Shut down the live JEPA QA Python daemon cleanly.',
    inputSchema: { type: 'object', properties: {} },
  },
];

const TOOL_CMD: Readonly<Record<string, string>> = {
  jepa_start_world: 'start',
  jepa_status: 'status',
  jepa_plan_step: 'plan-step',
  jepa_check_action: 'raw-action',
  jepa_inject_fault: 'fault',
  jepa_snapshot: 'snapshot',
  jepa_rollback: 'rollback',
  jepa_reality_gate: 'reality-gate',
  jepa_analyze_media: 'analyze-media',
  jepa_stop: 'stop',
};

export function mapToolCall(name: string, rawArgs: Record<string, unknown> = {}): MappedDaemonCall {
  const cmd = TOOL_CMD[name];
  if (cmd === undefined) throw new Error(`UNKNOWN_TOOL:${name}`);
  if (name === 'jepa_plan_step' && !Array.isArray(rawArgs['goal_xy'])) throw new Error('INVALID_ARG:goal_xy');
  if (name === 'jepa_check_action' && !Array.isArray(rawArgs['action'])) throw new Error('INVALID_ARG:action');
  if (name === 'jepa_analyze_media' && !Array.isArray(rawArgs['paths'])) throw new Error('INVALID_ARG:paths');
  return { cmd, args: rawArgs };
}

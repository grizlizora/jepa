// SPDX-License-Identifier: MIT
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { describe, it } from 'node:test';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

interface RpcRes {
  readonly id?: number;
  readonly result?: Record<string, unknown>;
}

const here = dirname(fileURLToPath(import.meta.url));
const serverPath = resolve(here, '../src/server.ts');

function parseData(res: RpcRes): Record<string, unknown> {
  const content = res.result?.['content'] as Array<{ type: string; text: string }>;
  const body = JSON.parse(content[0]!.text) as { ok: boolean; data?: Record<string, unknown> };
  assert.equal(body.ok, true);
  return body.data ?? {};
}

describe('Agent-at-the-Helm deterministic MCP replay & JSONL trace recorder', () => {
  it('runs shield, 7-DoF Tao+CoW+rollback, reset & formal proofs and writes JSONL trace', async () => {
    const traceOut = `/tmp/jmcp-helm-trace-${process.pid}.jsonl`;
    rmSync(traceOut, { force: true });
    const proc = spawn(process.execPath, ['--experimental-strip-types', serverPath], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, JEPA_MCP_SOCK: `/tmp/jmcp-helm-${process.pid}.sock`, JEPA_MCP_TRACE_OUT: traceOut },
    });
    const rl = createInterface({ input: proc.stdout });
    const pending = new Map<number, (r: RpcRes) => void>();
    rl.on('line', (line: string) => {
      const msg = JSON.parse(line) as RpcRes;
      if (typeof msg.id === 'number') pending.get(msg.id)?.(msg);
    });
    let nextId = 1;
    const call = (name: string, args: Record<string, unknown> = {}): Promise<RpcRes> => {
      const id = nextId++;
      return new Promise((res) => {
        pending.set(id, (msg) => { pending.delete(id); res(msg); });
        proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } })}\n`);
      });
    };

    try {
      // Mission 1: two_room adversarial wall block + safe navigate + reset
      const st0 = parseData(await call('jepa_start_world', { world: 'two_room', seed: 42 }));
      const sha0 = st0['base_sha256'];
      assert.equal(parseData(await call('jepa_check_action', { action: [1.0, 0.0] }))['blocked'], true);
      const nav = parseData(await call('jepa_plan_step', { goal_xy: [0.38, 0.4], steps: 5 }));
      assert.equal(nav['violations'], 0);
      assert.ok((nav['goal_err'] as number) < (nav['goal_err_before'] as number));
      assert.equal(parseData(await call('jepa_reset_world'))['step'], 0);

      // Mission 2: Point-A snapshot -> FRICTION_SHIFT CoW -> verdict ACI -> rollback SHA-256
      const snap = parseData(await call('jepa_snapshot'));
      assert.equal(snap['base_sha256'], sha0);
      assert.ok((snap['physics_telemetry'] as Record<string, unknown>)['detail_request']);
      await call('jepa_inject_fault', { action: 'apply', id: 'FRICTION_SHIFT' });
      const ad = parseData(await call('jepa_plan_step', { goal_xy: [0.38, 0.4], steps: 6 }));
      assert.equal(ad['cow_active'], true);
      const vd = parseData(await call('jepa_report_verdict', { verdict: 'false_alarm_camera' }));
      assert.ok((vd['tau_max'] as number) > (vd['tau_before'] as number));
      await call('jepa_inject_fault', { action: 'clear' });
      const rb = parseData(await call('jepa_rollback'));
      assert.equal(rb['rolled_back'], true);
      assert.equal(rb['base_sha256'], sha0);
      assert.ok((rb['physics_telemetry'] as Record<string, unknown>)['detail_request']);

      // Mission 3: 7-DoF manipulator Tao + GENERIC entropy
      await call('jepa_start_world', { world: 'arm_7dof', seed: 42, integrator: 'tao', track_entropy: true });
      const arm = parseData(await call('jepa_plan_step', { goal_q: [0.25, -0.2, 0.1, -0.35, 0.0, 0.15, 0.0], steps: 6 }));
      assert.equal(arm['violations'], 0);
      assert.ok((arm['entropy_s'] as number) >= 0 && (arm['last_ds'] as number) >= 0);

      // Mission 4: Continuous visual stream (push_buffer) + live formal certificate
      const stDir = `/tmp/jmcp-helm-stream-${process.pid}`;
      mkdirSync(stDir, { recursive: true });
      const stPpm = resolve(stDir, 'f0.ppm');
      writeFileSync(stPpm, Buffer.concat([Buffer.from('P6\n16 16\n255\n', 'ascii'), Buffer.alloc(16 * 16 * 3, 40)]));
      assert.equal(parseData(await call('jepa_stream', { action: 'start', source: 'push_buffer', backbone: 'visual_conv', offline: true }))['running'], true);
      assert.equal(parseData(await call('jepa_stream', { action: 'push', path: stPpm }))['pushed_seq'], 1);
      assert.equal(parseData(await call('jepa_stream', { action: 'stop' }))['running'], false);
      rmSync(stDir, { recursive: true, force: true });
      assert.equal(parseData(await call('jepa_verify_formal', { checks: ['z3', 'sympy'] }))['passed'], true);
      assert.equal(parseData(await call('jepa_stop'))['stopped'], true);
    } finally {
      rl.close();
      proc.stdin.end();
    }
    assert.equal(await new Promise<number | null>((res) => proc.once('exit', res)), 0);
    assert.equal(existsSync(traceOut), true);
    const lines = readFileSync(traceOut, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as Record<string, unknown>);
    assert.ok(lines.length >= 12);
    assert.ok(lines.every((e) => e['ok'] === true && e['isError'] === false));
    rmSync(traceOut, { force: true });
  });
});

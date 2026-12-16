// SPDX-License-Identifier: MIT
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { createInterface } from 'node:readline';
import { describe, it } from 'node:test';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

interface RpcRes {
  readonly id?: number;
  readonly result?: Record<string, unknown>;
  readonly error?: Record<string, unknown>;
}

const here = dirname(fileURLToPath(import.meta.url));
const serverPath = resolve(here, '../src/server.ts');

function parseToolText(res: RpcRes): Record<string, unknown> {
  const content = res.result?.['content'] as Array<{ type: string; text: string }>;
  assert.ok(Array.isArray(content) && content.length > 0);
  return JSON.parse(content[0]!.text) as Record<string, unknown>;
}

describe('jepa-live-qa stdio MCP server', () => {
  it('handles initialize, tools/list (9 tools), start, check_action block, plan_step & stop', async () => {
    const proc = spawn(process.execPath, ['--experimental-strip-types', serverPath], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, JEPA_MCP_SOCK: `/tmp/jmcp-t-${process.pid}.sock` },
    });
    const rl = createInterface({ input: proc.stdout });
    const pending = new Map<number, (r: RpcRes) => void>();
    rl.on('line', (line: string) => {
      const msg = JSON.parse(line) as RpcRes;
      if (typeof msg.id === 'number') pending.get(msg.id)?.(msg);
    });
    let nextId = 1;
    const rpc = (method: string, params: Record<string, unknown> = {}): Promise<RpcRes> => {
      const id = nextId++;
      return new Promise((res) => {
        pending.set(id, (msg) => { pending.delete(id); res(msg); });
        proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
      });
    };

    try {
      const rInit = await rpc('initialize', { protocolVersion: '2024-11-05', clientInfo: { name: 'test' } });
      assert.equal(rInit.result?.['protocolVersion'], '2024-11-05');
      proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })}\n`);
      const rPing = await rpc('ping');
      assert.deepEqual(rPing.result, {});

      const rList = await rpc('tools/list');
      const tools = rList.result?.['tools'] as Array<{ name: string }>;
      assert.equal(tools.length, 9);

      const rStart = await rpc('tools/call', {
        name: 'jepa_start_world', arguments: { world: 'two_room', seed: 42 },
      });
      assert.equal(rStart.result?.['isError'], false);
      const startBody = parseToolText(rStart);
      assert.equal((startBody['data'] as Record<string, unknown>)['world'], 'two_room');

      const rAdv = await rpc('tools/call', {
        name: 'jepa_check_action', arguments: { action: [1.0, 0.0] },
      });
      assert.equal(rAdv.result?.['isError'], false);
      const advData = parseToolText(rAdv)['data'] as Record<string, unknown>;
      assert.equal(advData['blocked'], true);

      const rPlan = await rpc('tools/call', {
        name: 'jepa_plan_step', arguments: { goal_xy: [0.38, 0.40], steps: 4 },
      });
      assert.equal(rPlan.result?.['isError'], false);
      const planData = parseToolText(rPlan)['data'] as Record<string, unknown>;
      assert.equal(planData['violations'], 0);

      const rStop = await rpc('tools/call', { name: 'jepa_stop', arguments: {} });
      assert.equal(rStop.result?.['isError'], false);
      const stopData = parseToolText(rStop)['data'] as Record<string, unknown>;
      assert.equal(stopData['stopped'], true);
    } finally {
      rl.close();
      proc.stdin.end();
    }
    const exitCode = await new Promise<number | null>((res) => proc.once('exit', res));
    assert.equal(exitCode, 0);
  });
});

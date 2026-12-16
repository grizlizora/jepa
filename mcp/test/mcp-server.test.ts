// SPDX-License-Identifier: MIT
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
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

function writeSyntheticPpmFrames(dir: string, count: number, jumpIdx: number): void {
  mkdirSync(dir, { recursive: true });
  const w = 32;
  const h = 32;
  for (let t = 0; t < count; t += 1) {
    const px = Buffer.alloc(w * h * 3, 20);
    const cx = Math.floor(4 + t * 2.5);
    const cy = t === jumpIdx ? 26 : 16;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const i = (y * w + x) * 3;
        if (t === jumpIdx) px[i] = 240;
        if ((x - cx) ** 2 + (y - cy) ** 2 <= 9) px[i + 1] = 230;
      }
    }
    writeFileSync(resolve(dir, `f_${String(t).padStart(2, '0')}.ppm`),
      Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`, 'ascii'), px]));
  }
}

describe('jepa-live-qa stdio MCP server', () => {
  it('handles initialize, tools/list (10 tools), jepa_analyze_media, world loop & stop', async () => {
    const mediaDir = `/tmp/jmcp-frames-${process.pid}`;
    writeSyntheticPpmFrames(mediaDir, 8, 5);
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
      assert.deepEqual((await rpc('ping')).result, {});

      const rList = await rpc('tools/list');
      const tools = rList.result?.['tools'] as Array<{ name: string }>;
      assert.equal(tools.length, 10);

      const rMedia = await rpc('tools/call', {
        name: 'jepa_analyze_media', arguments: { paths: [mediaDir], backbone: 'visual_conv', offline: true },
      });
      assert.equal(rMedia.result?.['isError'], false);
      const mData = parseToolText(rMedia)['data'] as Record<string, unknown>;
      assert.equal(mData['backbone_used'], 'visual_conv');
      assert.equal(mData['num_frames'], 8);
      assert.ok((mData['anomaly_frames'] as number[]).includes(5));

      const rStart = await rpc('tools/call', {
        name: 'jepa_start_world', arguments: { world: 'two_room', seed: 42 },
      });
      assert.equal(rStart.result?.['isError'], false);
      assert.equal((parseToolText(rStart)['data'] as Record<string, unknown>)['world'], 'two_room');

      const rAdv = await rpc('tools/call', { name: 'jepa_check_action', arguments: { action: [1.0, 0.0] } });
      assert.equal((parseToolText(rAdv)['data'] as Record<string, unknown>)['blocked'], true);

      const rPlan = await rpc('tools/call', {
        name: 'jepa_plan_step', arguments: { goal_xy: [0.38, 0.40], steps: 4 },
      });
      assert.equal((parseToolText(rPlan)['data'] as Record<string, unknown>)['violations'], 0);

      const rStop = await rpc('tools/call', { name: 'jepa_stop', arguments: {} });
      assert.equal((parseToolText(rStop)['data'] as Record<string, unknown>)['stopped'], true);
    } finally {
      rl.close();
      proc.stdin.end();
      rmSync(mediaDir, { recursive: true, force: true });
    }
    assert.equal(await new Promise<number | null>((res) => proc.once('exit', res)), 0);
  });
});

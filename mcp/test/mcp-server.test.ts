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
  const w = 32, h = 32;
  for (let t = 0; t < count; t += 1) {
    const px = Buffer.alloc(w * h * 3, 20), cx = Math.floor(4 + t * 2.5), cy = t === jumpIdx ? 26 : 16;
    for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) {
      const i = (y * w + x) * 3;
      if (t === jumpIdx) px[i] = 240;
      if ((x - cx) ** 2 + (y - cy) ** 2 <= 9) px[i + 1] = 230;
    }
    writeFileSync(resolve(dir, `f_${String(t).padStart(2, '0')}.ppm`), Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`, 'ascii'), px]));
  }
}

function writeSyntheticWav(path: string, sr = 8000): void {
  const data = Buffer.alloc(sr * 2);
  for (let i = 0; i < sr; i += 1) {
    const burst = i >= Math.floor(0.6 * sr) && i < Math.floor(0.7 * sr) ? 0.85 : 0.05;
    const val = Math.max(-1, Math.min(1, burst * Math.sin((2 * Math.PI * 660 * i) / sr)));
    data.writeInt16LE(Math.round(val * 32767), i * 2);
  }
  const hdr = Buffer.alloc(44);
  hdr.write('RIFF', 0); hdr.writeUInt32LE(36 + data.length, 4); hdr.write('WAVE', 8);
  hdr.write('fmt ', 12); hdr.writeUInt32LE(16, 16); hdr.writeUInt16LE(1, 20);
  hdr.writeUInt16LE(1, 22); hdr.writeUInt32LE(sr, 24); hdr.writeUInt32LE(sr * 2, 28);
  hdr.writeUInt16LE(2, 32); hdr.writeUInt16LE(16, 34); hdr.write('data', 36);
  hdr.writeUInt32LE(data.length, 40);
  writeFileSync(path, Buffer.concat([hdr, data]));
}

describe('jepa-live-qa stdio MCP server (v1.0.0)', () => {
  it('verifies 14 tools, jepa_stream, verdicts, detail_request, zero_retrain, formal & multimodal', async () => {
    const mediaDir = `/tmp/jmcp-frames-${process.pid}`;
    const wavPath = resolve(mediaDir, 'burst.wav');
    writeSyntheticPpmFrames(mediaDir, 8, 5);
    writeSyntheticWav(wavPath);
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
      assert.equal((rInit.result?.['serverInfo'] as Record<string, unknown>)['version'], '1.0.0');
      proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })}\n`);
      assert.deepEqual((await rpc('ping')).result, {});

      const tools = (await rpc('tools/list')).result?.['tools'] as Array<{ name: string }>;
      assert.equal(tools.length, 14);
      assert.ok(tools.some((t) => t.name === 'jepa_report_verdict'));
      assert.ok(tools.some((t) => t.name === 'jepa_stream'));
      assert.ok(tools.some((t) => t.name === 'jepa_verify_formal'));

      const rBadFault = await rpc('tools/call', { name: 'jepa_inject_fault', arguments: { action: 'apply' } });
      assert.equal(rBadFault.result?.['isError'], true);
      assert.equal((await rpc('tools/call', { name: 'jepa_inject_fault', arguments: { action: 'bogus', id: 'OCCLUSION' } })).result?.['isError'], true);
      assert.equal((await rpc('tools/call', { name: 'jepa_plan_step', arguments: { goal_xy: [0.2, 0.2], steps: 0 } })).result?.['isError'], true);
      assert.equal((await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'bogus' } })).result?.['isError'], true);
      assert.equal((await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'start', source: 'watch_dir' } })).result?.['isError'], true);
      assert.equal((await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'push' } })).result?.['isError'], true);
      const rBadRegime = await rpc('tools/call', { name: 'jepa_check_action', arguments: { action: [1.0, 0.0], regime_mode: '' } });
      assert.equal(rBadRegime.result?.['isError'], true);
      assert.match(String(parseToolText(rBadRegime)['error']), /INVALID_ARG:regime_mode/);
      const rBadVerdict = await rpc('tools/call', { name: 'jepa_report_verdict', arguments: { verdict: 'bogus' } });
      assert.equal(rBadVerdict.result?.['isError'], true);
      assert.match(String(parseToolText(rBadVerdict)['error']), /INVALID_ARG:verdict/);
      const rBadPrior = await rpc('tools/call', { name: 'jepa_start_world', arguments: { world: 'two_room', physics_prior: [1, 2, 3] } });
      assert.equal(rBadPrior.result?.['isError'], true);
      assert.match(String(parseToolText(rBadPrior)['error']), /INVALID_ARG:physics_prior/);

      const rFormal = await rpc('tools/call', { name: 'jepa_verify_formal', arguments: { checks: ['z3', 'sympy', 'quint'] } });
      assert.equal(rFormal.result?.['isError'], false);
      assert.equal((parseToolText(rFormal)['data'] as Record<string, unknown>)['passed'], true);
      const rMedia = await rpc('tools/call', { name: 'jepa_analyze_media', arguments: { paths: [mediaDir], audio_path: wavPath, text_command: 'detect jump', text_embed: [0.3, -0.4, 0.5, 0.1], backbone: 'visual_conv', offline: true, use_slq: true, seed: 42 } });
      assert.equal(rMedia.result?.['isError'], false);
      const mData = parseToolText(rMedia)['data'] as Record<string, unknown>;
      assert.equal(mData['multimodal_fused'], true); assert.equal(mData['text_embed_dim'], 4);
      assert.equal(typeof mData['refined_desync_sec'], 'number');
      assert.ok(Array.isArray(mData['desync_scores']) && (mData['anomaly_frames'] as number[]).includes(5));

      // Live jepa_stream: watch_dir -> poll -> push_buffer -> push -> stop
      const rSwd = await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'start', source: 'watch_dir', target: mediaDir, backbone: 'visual_conv', offline: true } });
      assert.equal(rSwd.result?.['isError'], false);
      await new Promise((r) => setTimeout(r, 80));
      const pWd = parseToolText(await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'poll', physics_prior: { fragility: 0.7, zones: [{ label: 'ball', metric_size_m: 0.2, fov_deg: 60.0 }] } } }))['data'] as Record<string, unknown>;
      assert.ok((pWd['frames_processed'] as number) >= 1 && pWd['running'] === true && typeof pWd['spatial_3d'] === 'object');
      const rSpb = await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'start', source: 'push_buffer', backbone: 'visual_conv', offline: true } });
      assert.equal(rSpb.result?.['isError'], false);
      const pPush = parseToolText(await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'push', path: resolve(mediaDir, 'f_00.ppm') } }))['data'] as Record<string, unknown>;
      assert.equal(pPush['pushed_seq'], 1);
      assert.equal((parseToolText(await rpc('tools/call', { name: 'jepa_stream', arguments: { action: 'stop' } }))['data'] as Record<string, unknown>)['running'], false);
      const rArm = await rpc('tools/call', { name: 'jepa_start_world', arguments: { world: 'arm_7dof', seed: 42, integrator: 'tao', track_entropy: true } });
      assert.equal(rArm.result?.['isError'], false);
      const apData = parseToolText(await rpc('tools/call', { name: 'jepa_plan_step', arguments: { goal_q: [0.3, -0.2, 0.15, -0.3, 0.1, 0.15, 0.0], steps: 3 } }))['data'] as Record<string, unknown>;
      assert.equal(apData['violations'], 0); assert.ok(typeof apData['entropy_s'] === 'number' && (apData['last_ds'] as number) >= 0);
      assert.equal((parseToolText(await rpc('tools/call', { name: 'jepa_reset_world', arguments: {} }))['data'] as Record<string, unknown>)['step'], 0);

      const rStart2 = await rpc('tools/call', { name: 'jepa_start_world', arguments: { world: 'two_room', seed: 42, physics_prior: { friction: 0.8, zones: [{ label: 'puddle', center: [0.5, 0.5], radius: 0.15, friction: 0.08, fragility: 0.9 }] }, text_embed: [0.1, 0.2, -0.3, 0.4] } });
      const s2Data = parseToolText(rStart2)['data'] as Record<string, unknown>, sha0 = s2Data['base_sha256'];
      const dr = (s2Data['physics_telemetry'] as Record<string, unknown>)['detail_request'] as Record<string, unknown>;
      assert.equal(typeof dr['need_detail'], 'boolean'); assert.equal(typeof dr['reason'], 'string'); assert.equal(typeof dr['focus'], 'object');
      const rBadZone = await rpc('tools/call', { name: 'jepa_check_action', arguments: { action: [0.0, 0.0], physics_prior: { zones: [{ center: [0.0, 0.0], radius: -1.0 }] } } });
      assert.equal(rBadZone.result?.['isError'], true);
      const relData = parseToolText(await rpc('tools/call', { name: 'jepa_start_world', arguments: { world: 'two_room', seed: 42, zero_retrain: true } }))['data'] as Record<string, unknown>;
      assert.equal(relData['zero_retrain_used'], true); assert.equal(relData['base_sha256'], sha0);
      const vData = parseToolText(await rpc('tools/call', { name: 'jepa_report_verdict', arguments: { verdict: 'true_violation' } }))['data'] as Record<string, unknown>;
      assert.ok((vData['tau_max'] as number) < (vData['tau_before'] as number));
      assert.equal((parseToolText(await rpc('tools/call', { name: 'jepa_check_action', arguments: { action: [1.0, 0.0] } }))['data'] as Record<string, unknown>)['blocked'], true);
      const ovData = parseToolText(await rpc('tools/call', { name: 'jepa_check_action', arguments: { action: [1.0, 0.0], regime_mode: 'override_reanchor', physics_prior: { friction: 0.2, region: 'portal' } } }))['data'] as Record<string, unknown>;
      assert.equal(ovData['blocked'], false); assert.equal(ovData['reanchored'], true);
      assert.equal((ovData['physics_telemetry'] as Record<string, unknown>)['violated_law'], 'REANCHOR_OVERRIDE');
      assert.equal((parseToolText(await rpc('tools/call', { name: 'jepa_status', arguments: {} }))['data'] as Record<string, unknown>)['base_sha256'], sha0);
      const gateData = parseToolText(await rpc('tools/call', { name: 'jepa_reality_gate', arguments: { offline: true, device: 'cpu' } }))['data'] as Record<string, unknown>;
      assert.equal(gateData['passed'], true);
      assert.equal((parseToolText(await rpc('tools/call', { name: 'jepa_stop', arguments: {} }))['data'] as Record<string, unknown>)['stopped'], true);
    } finally {
      rl.close();
      proc.stdin.end();
      rmSync(mediaDir, { recursive: true, force: true });
    }
    assert.equal(await new Promise<number | null>((res) => proc.once('exit', res)), 0);
  });
});

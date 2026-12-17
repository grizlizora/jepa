// SPDX-License-Identifier: MIT
import { spawn } from 'node:child_process';
import { existsSync, unlinkSync } from 'node:fs';
import { createConnection } from 'node:net';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export interface DaemonResponse {
  readonly ok: boolean;
  readonly cmd: string;
  readonly data?: Record<string, unknown>;
  readonly error?: string;
}

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

const canConnect = (sockPath: string): Promise<boolean> => new Promise((res) => {
  const s = createConnection(sockPath);
  const done = (ok: boolean): void => { s.destroy(); res(ok); };
  s.once('connect', () => done(true));
  s.once('error', () => done(false));
});

export class JepaDaemonClient {
  private readonly sockPath: string;
  private readonly jepaRoot: string;
  private started = false;

  constructor(env: NodeJS.ProcessEnv = process.env) {
    const here = dirname(fileURLToPath(import.meta.url));
    this.jepaRoot = env['JEPA_REPO_DIR'] ?? resolve(here, '../..');
    this.sockPath = env['JEPA_MCP_SOCK'] ?? `/tmp/jepa-mcp-${process.pid}.sock`;
  }

  async ensureStarted(): Promise<void> {
    if (await canConnect(this.sockPath)) {
      this.started = true;
      return;
    }
    const venvPy = resolve(this.jepaRoot, '.venv/bin/python');
    const pyBin = existsSync(venvPy) ? venvPy : 'python3';
    const child = spawn(pyBin, ['-m', 'jepa_core.live_qa.daemon', '--sock', this.sockPath], {
      cwd: this.jepaRoot, detached: true, stdio: 'ignore',
      env: { ...process.env, PYTHONPATH: resolve(this.jepaRoot, 'src') },
    });
    child.unref();
    for (let i = 0; i < 160; i += 1) {
      if (await canConnect(this.sockPath)) { this.started = true; return; }
      await wait(50);
    }
    throw new Error('JEPA_DAEMON_START_TIMEOUT');
  }

  private sendRaw(cmd: string, args: Record<string, unknown>, timeoutMs: number): Promise<DaemonResponse> {
    return new Promise((resolveReq) => {
      const sock = createConnection(this.sockPath);
      let done = false;
      let buf = '';
      const finish = (res: DaemonResponse): void => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        sock.destroy();
        resolveReq(res);
      };
      const timer = setTimeout(() => finish({ ok: false, cmd, error: 'DAEMON_TIMEOUT' }), timeoutMs);
      sock.once('error', (err: NodeJS.ErrnoException) => {
        if (cmd === 'stop' && (err.code === 'ENOENT' || err.code === 'ECONNREFUSED')) {
          finish({ ok: true, cmd: 'stop', data: { stopped: true, alreadyStopped: true } });
          return;
        }
        finish({ ok: false, cmd, error: err.code ?? err.message });
      });
      sock.once('connect', () => sock.write(`${JSON.stringify({ cmd, args })}\n`));
      sock.on('data', (chunk: Buffer | string) => {
        buf += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
        const idx = buf.indexOf('\n');
        if (idx < 0) return;
        try {
          finish(JSON.parse(buf.slice(0, idx).replace(/\r$/, '')) as DaemonResponse);
        } catch {
          finish({ ok: false, cmd, error: 'INVALID_REPLY_JSON' });
        }
      });
      sock.once('end', () => finish({ ok: false, cmd, error: 'SOCKET_CLOSED_BEFORE_REPLY' }));
    });
  }

  async call(cmd: string, args: Record<string, unknown> = {}): Promise<DaemonResponse> {
    if (cmd !== 'stop') await this.ensureStarted();
    const slow = cmd === 'reality-gate' || cmd === 'suite' || cmd === 'analyze-media' || cmd === 'verify-formal';
    const res = await this.sendRaw(cmd, args, slow ? 60_000 : 20_000);
    if (cmd === 'stop') this.started = false;
    return res;
  }

  async shutdown(): Promise<void> {
    if (this.started) {
      await this.sendRaw('stop', {}, 2_000);
      this.started = false;
    }
    if (existsSync(this.sockPath)) {
      try { unlinkSync(this.sockPath); } catch { /* ignore race */ }
    }
  }
}

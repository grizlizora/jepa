// SPDX-License-Identifier: MIT
import { appendFileSync, mkdirSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { JepaDaemonClient } from './daemon-client.ts';
import { JEPA_TOOLS, mapToolCall } from './tools.ts';

interface JsonRpcReq {
  readonly jsonrpc?: string;
  readonly id?: string | number | null;
  readonly method?: string;
  readonly params?: Record<string, unknown>;
}

function recordTrace(entry: Record<string, unknown>): void {
  const tracePath = process.env['JEPA_MCP_TRACE_OUT'];
  if (!tracePath) return;
  mkdirSync(dirname(tracePath), { recursive: true });
  appendFileSync(tracePath, `${JSON.stringify({ ts: new Date().toISOString(), ...entry })}\n`, 'utf8');
}

function reply(id: string | number | null, result: unknown): void {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id, result })}\n`);
}

function replyErr(id: string | number | null, code: number, message: string): void {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id, error: { code, message } })}\n`);
}

async function handleRequest(client: JepaDaemonClient, msg: JsonRpcReq): Promise<void> {
  if (msg.id === undefined) return;
  const id = msg.id;
  const method = msg.method ?? '';
  if (method === 'initialize') {
    reply(id, {
      protocolVersion: '2024-11-05',
      capabilities: { tools: {} },
      serverInfo: { name: 'jepa-live-qa-mcp', version: '0.9.0' },
    });
    return;
  }
  if (method === 'ping') {
    reply(id, {});
    return;
  }
  if (method === 'tools/list') {
    reply(id, { tools: JEPA_TOOLS });
    return;
  }
  if (method === 'tools/call') {
    const params = msg.params ?? {};
    const name = typeof params['name'] === 'string' ? params['name'] : '';
    const rawArgs = (params['arguments'] as Record<string, unknown> | undefined) ?? {};
    try {
      const mapped = mapToolCall(name, rawArgs);
      const res = await client.call(mapped.cmd, mapped.args);
      recordTrace({ method, name, args: rawArgs, ok: res.ok, isError: !res.ok });
      reply(id, { content: [{ type: 'text', text: JSON.stringify(res) }], isError: !res.ok });
    } catch (err: unknown) {
      const msgTxt = err instanceof Error ? err.message : String(err);
      recordTrace({ method, name, args: rawArgs, ok: false, isError: true, error: msgTxt });
      reply(id, { content: [{ type: 'text', text: JSON.stringify({ ok: false, error: msgTxt }) }], isError: true });
    }
    return;
  }
  replyErr(id, -32601, `Method not found: ${method}`);
}

export function startMcpServer(): void {
  const client = new JepaDaemonClient();
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  let chain: Promise<void> = Promise.resolve();
  let closing = false;
  const shutdown = (): void => {
    if (closing) return;
    closing = true;
    chain = chain.then(() => client.shutdown()).finally(() => process.exit(0));
  };
  rl.on('line', (line: string) => {
    const trimmed = line.trim();
    if (trimmed.length === 0) return;
    chain = chain.then(async () => {
      try {
        await handleRequest(client, JSON.parse(trimmed) as JsonRpcReq);
      } catch {
        replyErr(null, -32700, 'Parse error');
      }
    });
  });
  rl.once('close', shutdown);
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  startMcpServer();
}

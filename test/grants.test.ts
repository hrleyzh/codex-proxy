import { afterEach, expect, test } from 'bun:test';
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadGrants, GrantUnavailable } from '../src/backends/grants';
import { assertRoutable } from '../src/backends/registry';
import { DEFAULT_POLICY, SmartRouter, type UsageSnapshot } from '../src/router/smart-route';
import { AutoFailover } from '../src/router/auto-failover';

const dirs: string[] = [];
afterEach(() => { for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true }); });
const policy = { verifiedAt: 100, expiresAt: 500, budgetCents: 400, reserveCents: 100,
  prepaidOnly: true, contextWindow: 200000, maxOutputTokens: 1024, efforts: ['high'] };
function fixture(overrides = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'grants-'));
  dirs.push(dir);
  writeFileSync(join(dir, 'grants.json'), JSON.stringify({ openai: { ...policy, model: 'gpt-fixture', ...overrides },
    xai: { ...policy, model: 'grok-fixture' } }), { mode: 0o600 });
  for (const provider of ['openai', 'xai']) writeFileSync(join(dir, provider + '.key'), provider + '-fixture', { mode: 0o600 });
  return dir;
}
const input = { model: 'gpt-fixture', input: 'ok', prompt_cache_key: 'warm' };
const done = (output: unknown[] = []) => new Response('data: ' + JSON.stringify({ type: 'response.completed',
  response: { status: 'completed', output, usage: { input_tokens: 50, output_tokens: 5, input_tokens_details: { cached_tokens: 44 } } } }) + '\n\n');

test('no ambient enablement, unconfigured aliases never reach upstream, private files required', () => {
  expect(loadGrants(undefined)).toEqual([]);
  expect(() => assertRoutable('grant-openai-gpt-fixture')).toThrow('not configured');
  expect(() => loadGrants(fixture({ prepaidOnly: false }))).toThrow('Invalid prepaid');
  const dir = fixture();
  chmodSync(join(dir, 'xai.key'), 0o644);
  expect(() => loadGrants(dir)).toThrow('private');
});

test('fixed API endpoints, separate auth and cache affinity, translated tool calls and usage', async () => {
  const seen: { url: string; options: RequestInit }[] = [];
  const grants = loadGrants(fixture(), async (url, options) => {
    seen.push({ url, options });
    return done([{ type: 'function_call', name: 'read', call_id: 'call_1', arguments: '{}' }]);
  }, () => 120);
  for (const [i, provider] of ['openai', 'xai'].entries()) {
    const model = i ? 'grok-fixture' : input.model;
    const output = await grants[i]!.backend.run({ ...input, model, tools: [{ type: 'function', name: 'read', parameters: { type: 'object' } }] });
    expect(output.toolCalls[0]?.callId).toBe('call_1');
    expect(output.usage?.cachedTokens).toBe(44);
    const { url, options } = seen[i]!;
    expect(url).toBe(i ? 'https://api.x.ai/v1/responses' : 'https://api.openai.com/v1/responses');
    expect(options.redirect).toBe('error');
    expect(options.headers).toEqual({ authorization: 'Bearer ' + provider + '-fixture', accept: 'text/event-stream', 'content-type': 'application/json' });
    expect(JSON.parse(String(options.body))).toMatchObject({ model, store: false, stream: true, prompt_cache_key: 'warm', max_output_tokens: 1024 });
  }
});

test('a simultaneous last ticket is spent once across processes and restart cannot replenish it', async () => {
  const dir = fixture({ budgetCents: 100 });
  let calls = 0;
  const open = () => loadGrants(dir, async () => { calls++; return done(); }, () => 120)[0]!;
  const attempts = await Promise.allSettled([open().backend.run(input), open().backend.run(input)]);
  expect(attempts.filter(a => a.status === 'fulfilled')).toHaveLength(1);
  expect(open().snapshot().blocked).toBeTruthy();
  expect(calls).toBe(1);
});

test('future, expired and stale authorizations, oversized controls and cancellation never spend', async () => {
  let time = 99, calls = 0;
  const [g] = loadGrants(fixture({ expiresAt: 200000 }), async () => { calls++; return done(); }, () => time);
  for (time of [99, 86500, 200000]) await expect(g!.backend.run(input)).rejects.toThrow(GrantUnavailable);
  time = 120;
  await expect(g!.backend.run({ ...input, max_output_tokens: 1025 })).rejects.toThrow('capabilities');
  await expect(g!.backend.run(input, AbortSignal.abort())).rejects.toThrow();
  expect(calls).toBe(0);
});

test('interrupted requests keep the reservation without replay or exposing provider errors', async () => {
  let n = 0;
  const [g] = loadGrants(fixture(), async () => { n++; throw new Error('sensitive'); }, () => 120);
  await expect(g!.backend.run(input)).rejects.toThrow('interrupted');
  expect(n).toBe(1);
  expect(g!.snapshot().windows[0]?.used).toBe(0.25);
});

test('same-model prepaid fallback before permitted enterprise overage, return to included on reset', async () => {
  const [g] = loadGrants(fixture(), async () => new Response('private', { status: 429 }), () => 120);
  const work: UsageSnapshot = { updatedAt: 120, windows: [{ name: 'week', used: 1, minutes: 10080, resetsAt: 500 }],
    overage: true, creditAccess: { allowed: true, observedAt: 120 } };
  const router = new SmartRouter({ policy: DEFAULT_POLICY, routes: { 'auto-gpt-fixture': [
    { slug: 'work', usage: 'work', tier: 'work', creditWeight: 1 },
    { slug: 'grant-openai-gpt-fixture', usage: 'grant-openai-gpt-fixture', tier: 'pooled' },
  ] } }, () => ({ work, 'grant-openai-gpt-fixture': g!.snapshot() }), () => 120);
  const pick = () => router.resolve('auto-gpt-fixture', 'warm', true).slug;
  expect(pick()).toBe('grant-openai-gpt-fixture');
  const auto = new AutoFailover({ router, authFailed() { throw new Error('unexpected auth failure'); } });
  const body = { model: pick(), input: 'hello' };
  auto.track(body, 'auto-gpt-fixture', 'warm');
  let calls = 0;
  await auto.run(body, undefined, async () => {
    calls++;
    if (body.model === 'work') return;
    return g!.backend.run(input);
  });
  expect(calls).toBe(2);
  expect(pick()).toBe('work');
  work.windows[0]!.used = 0;
  expect(router.resolve('auto-gpt-fixture', 'warm', true).scores[0]?.paid).not.toBe(true);
});

test('provider tool loops keep encrypted continuation local to one grant and preserve the thread key', async () => {
  const bodies: string[] = [];
  const grants = loadGrants(fixture(), async (_url, options) => {
    bodies.push(String(options.body));
    return done([{ type: 'reasoning', encrypted_content: 'fixture-reasoning' },
      { type: 'function_call', call_id: 'call_read', name: 'read', arguments: '{}' }]);
  }, () => 120);
  await grants[0]!.backend.run(input);
  const next = { ...input, input: [
    { type: 'function_call', call_id: 'call_read', name: 'read', arguments: '{}' },
    { type: 'function_call_output', call_id: 'call_read', output: 'ok' },
  ] };
  await grants[0]!.backend.run(next);
  await grants[1]!.backend.run({ ...next, model: 'grok-fixture' });
  expect(bodies[0]).toContain('reasoning.encrypted_content');
  expect(bodies[1]).toContain('fixture-reasoning');
  expect(bodies[1]).toContain('"prompt_cache_key":"warm"');
  expect(bodies[2]).not.toContain('fixture-reasoning');
});

test('auto route serves real HTTP Responses clients and never bills a generate:false warmup', async () => {
  // Load a separate registry with a synthetic provider. Keep ambient logins and network out of the test.
  const now = Math.floor(Date.now() / 1000);
  const dir = fixture({ verifiedAt: now, expiresAt: now + 1000 });
  writeFileSync(join(dir, 'smart-routes.json'), JSON.stringify({ routes: { 'auto-gpt-fixture': [
    { slug: 'grant-openai-gpt-fixture', tier: 'pooled', usage: 'grant-openai-gpt-fixture' },
  ] } }));
  writeFileSync(join(dir, 'summary.key'), Buffer.alloc(32, 1));
  const program = `
    const realFetch = fetch;
    let calls = 0;
    globalThis.fetch = async (url, opts) => {
      if (url !== 'https://api.openai.com/v1/responses' || JSON.parse(opts.body).model !== 'gpt-fixture') throw Error('unexpected target');
      calls++;
      return new Response('data: '+JSON.stringify({type:'response.completed',response:{status:'completed',output:[{type:'message',content:[{type:'output_text',text:'reply'}]}]}})+'\\n\\n');
    };
    const { fixtureRouter, AUTH_HEADERS } = await import('./test/support.ts');
    const app = await fixtureRouter({summaryKeyFile: process.env.PREPAID_RESPONSES_DIR+'/summary.key'});
    try {
      for (const generate of [false,true]) {
        const res = await realFetch(app.url('/v1/responses'), {method:'POST', headers:AUTH_HEADERS,
          body:JSON.stringify({model:'auto-gpt-fixture',input:'hello',generate,stream:true})});
        const text = await res.text();
        if (!res.ok || calls !== Number(generate) || !text.includes('response.completed') || (generate && !text.includes('reply'))) throw Error(text);
      }
    } finally { await app.close(); }
  `;
  const run = Bun.spawn([process.execPath, '-e', program], {
    env: { PATH: process.env.PATH, HOME: dir, PREPAID_RESPONSES_DIR: dir }, stderr: 'pipe', stdout: 'ignore',
  });
  const err = await new Response(run.stderr).text();
  expect(await run.exited, err).toBe(0);
});

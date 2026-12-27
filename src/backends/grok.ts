// Grok through xAI's Responses endpoint, signed in with the Grok Build login (its auth.json in GROK_HOME,
// refreshed here). Codex's tools become function tools, so Grok makes real tool calls; requests and
// replies are the Responses format Codex already speaks, translated only where names and item types differ.
import { readFileSync, renameSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { positiveInt } from '../env';
import { isRecord, type JsonRecord } from '../json';
import { validateControls } from '../protocol/prompt';
import type { ProxyOutput, ResponsesRequest, OutputSink } from '../protocol/types';
import { ReasoningReplay, responsesTurn } from './responses';
import { logSafe } from '../log';
import { abortable, sleep } from '../transport';
import { RetryBudget } from './retries';
import { Admission } from './admission';
import { BackendError, CONTEXT_OVERFLOW_TEXT, contextOverflowError, OVERLOADED_TEXT, overloadedError, retryOnce, type SubscriptionBackend } from './contract';

const MODEL = 'grok-4.7';
const EFFORTS = ['low', 'medium', 'high', 'xhigh'] as const;
/** Grok Build's public OAuth client; the login in auth.json was issued to it. */
const CLIENT_ID = 'b1a00492-073a-47ea-816f-4c329264a828';
const REFRESH_LEAD_MS = 5 * 60_000;
/** Native Codex retries a 5xx four times with a doubling 200 ms backoff. */
const SERVER_RETRIES = 4;

type GrokOptions = {
  /** The Grok Build home holding auth.json. */
  home: string;
  baseUrl?: string;
  issuer?: string;
  /** Where the current Grok Build version is looked up after the server rejects ours as too old. */
  versionUrl?: string;
};

class GrokError extends BackendError {
  constructor(message: string, retryable = false) {
    super(message, { retryable });
    this.name = 'GrokError';
  }
}

const signedOut = (home: string) =>
  new GrokError(`Grok is signed out: its login expired or was rejected. Sign in again with \`GROK_HOME=${JSON.stringify(home)} grok login\`; no automatic fallback`);

/**
 * The Grok Build login. The access token lasts six hours and every refresh rotates the refresh token,
 * so the router is the only thing that refreshes it: concurrent turns share one refresh and the new
 * tokens are written back atomically (other fields untouched), where `grok login` also writes.
 */
class GrokLogin {
  private refreshing?: Promise<string>;
  private tokenEndpoint?: string;
  constructor(private readonly home: string, private readonly issuer: string) {}

  private read(): { file: JsonRecord; entry: JsonRecord } {
    let file: unknown;
    try { file = JSON.parse(readFileSync(join(this.home, 'auth.json'), 'utf8')); } catch { throw signedOut(this.home); }
    const slot = isRecord(file) ? Object.keys(file).find(key => key.startsWith(`${this.issuer}::`)) : undefined;
    const entry = isRecord(file) && slot && isRecord(file[slot]) ? file[slot] : undefined;
    if (!isRecord(file) || !entry || typeof entry.key !== 'string' || typeof entry.refresh_token !== 'string') throw signedOut(this.home);
    return { file, entry };
  }

  /** A token valid for at least the refresh lead. `stale` forces a refresh unless it was already replaced. */
  async token(signal?: AbortSignal, stale?: string): Promise<string> {
    const { entry } = this.read();
    const key = entry.key as string;
    if (key !== stale && Date.parse(String(entry.expires_at)) - Date.now() > REFRESH_LEAD_MS) return key;
    // Shared and not tied to one turn's signal: a cancelled turn must not abandon a rotation mid-flight.
    this.refreshing ??= this.refresh().finally(() => { this.refreshing = undefined; });
    return abortable(this.refreshing, signal);
  }

  private async refresh(): Promise<string> {
    const started = performance.now();
    const { file, entry } = this.read();
    this.tokenEndpoint ??= await this.discover();
    const response = await fetch(this.tokenEndpoint, {
      method: 'POST', signal: AbortSignal.timeout(30_000),
      headers: { 'content-type': 'application/x-www-form-urlencoded', accept: 'application/json' },
      body: new URLSearchParams({ grant_type: 'refresh_token', client_id: CLIENT_ID, refresh_token: entry.refresh_token as string }),
    });
    const body: unknown = await response.json().catch(() => undefined);
    const token = isRecord(body) && typeof body.access_token === 'string' ? body.access_token : undefined;
    if (!response.ok || !token || !isRecord(body)) {
      logSafe('grok-refresh-failed', { status: response.status, error: isRecord(body) ? String(body.error ?? '') : '' });
      if (response.status >= 500) throw new GrokError(`Grok login refresh failed (xAI HTTP ${response.status}); retry the turn`);
      throw signedOut(this.home);
    }
    entry.key = token;
    if (typeof body.refresh_token === 'string') entry.refresh_token = body.refresh_token;
    entry.expires_at = new Date(Date.now() + (typeof body.expires_in === 'number' ? body.expires_in : 3600) * 1000).toISOString();
    const path = join(this.home, 'auth.json');
    writeFileSync(`${path}.tmp-router`, JSON.stringify(file, null, 2), { mode: 0o600 });
    renameSync(`${path}.tmp-router`, path);
    logSafe('grok-login-refreshed', { ms: Math.round(performance.now() - started), expires_in: typeof body.expires_in === 'number' ? body.expires_in : 0 });
    return token;
  }

  private async discover(): Promise<string> {
    const response = await fetch(`${this.issuer}/.well-known/openid-configuration`, { signal: AbortSignal.timeout(30_000) });
    const body: unknown = await response.json().catch(() => undefined);
    const endpoint = isRecord(body) && typeof body.token_endpoint === 'string' ? body.token_endpoint : '';
    if (!response.ok || !endpoint.startsWith(`${new URL(this.issuer).origin}/`)) throw new GrokError(`Grok login discovery failed (HTTP ${response.status}); retry the turn`);
    return endpoint;
  }
}

/** xAI's own error text, short; it never contains the request. */
async function errorDetail(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => undefined);
  const detail = isRecord(body) ? body.error ?? body.message : undefined;
  return (typeof detail === 'string' ? detail : isRecord(detail) && typeof detail.message === 'string' ? detail.message : '').replace(/\s+/g, ' ').slice(0, 300);
}

function refusal(status: number, detail: string, home: string): BackendError {
  if (CONTEXT_OVERFLOW_TEXT.test(detail) || /input_too_large/.test(detail)) return contextOverflowError('Grok');
  if (status === 401 || status === 403) return signedOut(home);
  if (status === 503 || status === 529 || OVERLOADED_TEXT.test(detail)) return overloadedError('Grok');
  if (status === 429) return new GrokError(`Grok usage limit reached${detail ? `: ${detail}` : ''}; no automatic fallback`);
  return new GrokError(`Grok request refused (xAI HTTP ${status}${detail ? `: ${detail}` : ''})`);
}

export function createGrokBackend(options: GrokOptions): SubscriptionBackend {
  const admission = new Admission('Grok', positiveInt('GROK_MAX_ACTIVE', 8), positiveInt('PROVIDER_MAX_QUEUED', 64));
  const baseUrl = options.baseUrl ?? 'https://cli-chat-proxy.grok.com/v1';
  const login = new GrokLogin(options.home, options.issuer ?? 'https://auth.x.ai');
  const replay = new ReasoningReplay();
  // The chat proxy accepts only current Grok Build clients (HTTP 426 otherwise).
  let clientVersion = '1.0.46';

  const headers = (token: string) => ({
    authorization: `Bearer ${token}`, 'content-type': 'application/json', accept: 'text/event-stream',
    'user-agent': `xai-grok-workspace/${clientVersion}`, 'x-grok-client-version': clientVersion,
    'x-xai-token-auth': 'xai-grok-cli', 'x-grok-client-identifier': 'grok-shell', 'x-authenticateresponse': 'authenticate-response',
  });

  async function currentVersion(): Promise<boolean> {
    try {
      const body: unknown = await (await fetch(options.versionUrl ?? 'https://registry.npmjs.org/@xai-official/grok/latest', { signal: AbortSignal.timeout(10_000) })).json();
      if (isRecord(body) && typeof body.version === 'string' && /^\d+\.\d+\.\d+$/.test(body.version) && body.version !== clientVersion) {
        logSafe('grok-client-version', { version: body.version });
        clientVersion = body.version;
        return true;
      }
    } catch {}
    return false;
  }

  /** Opens the stream. Nothing has reached Codex yet, so each retry here is safe. */
  async function open(body: string, signal: AbortSignal, budget: RetryBudget): Promise<Response> {
    let token = await login.token(signal);
    let refreshed = false, upgraded = false;
    for (let attempt = 0; ; attempt++) {
      budget.take();
      const response = await fetch(`${baseUrl}/responses`, { method: 'POST', headers: headers(token), body, signal });
      if (response.ok) return response;
      const detail = await errorDetail(response);
      logSafe('grok-http-refused', { status: response.status, attempt });
      if (response.status === 401 && !refreshed) { refreshed = true; token = await login.token(signal, token); continue; }
      if (response.status === 426 && !upgraded) { upgraded = true; if (await currentVersion()) continue; }
      if (response.status >= 500 && response.status !== 503 && attempt < SERVER_RETRIES && budget.remaining) { await sleep(budget.delay(response.headers), signal); continue; }
      throw refusal(response.status, detail, options.home);
    }
  }

  async function run(request: ResponsesRequest, signal: AbortSignal | undefined, sink: OutputSink | undefined, budget: RetryBudget): Promise<ProxyOutput> {
    signal?.throwIfAborted();
    if (request.model !== MODEL) throw new GrokError('Unsupported Grok model');
    if (!(EFFORTS as readonly string[]).includes(request.reasoning?.effort ?? 'high')) throw new GrokError('Unsupported Grok reasoning effort');
    return responsesTurn(request, signal, sink, replay, 'Grok', 'grok-turn', positiveInt('GROK_TIMEOUT_MS', 300_000),
      (body, live) => open(body, live, budget), detail => new GrokError(`Grok stream failed${detail ? `: ${detail}` : ''}`, true));
  }

  return {
    name: 'Grok',
    models: { [MODEL]: MODEL },
    reservedPrefix: 'grok-',
    catalog: [{
      slug: MODEL, displayName: 'Grok 4.7', description: 'Grok 4.7 through your SuperGrok subscription',
      efforts: EFFORTS, defaultEffort: 'high', inputModalities: ['text', 'image'], contextWindow: 500_000,
    }],
    run: async (request, signal, sink) => {
      validateControls(request);
      const release = await admission.acquire(signal, Array.isArray(request.input) && request.input.at(-1)?.type?.endsWith('_output') ? 1 : 0);
      const budget = new RetryBudget('Grok');
      try { return await retryOnce('Grok', signal, () => run(request, signal, sink, budget), sink); } finally { release(); }
    },
    // A chat opening refreshes the login ahead of its first turn.
    prewarm: () => { void login.token().catch(() => {}); },
  };
}

export const grokBackend = createGrokBackend({ home: process.env.GROK_HOME ?? join(homedir(), '.grok') });

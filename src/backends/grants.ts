// Explicit, prepaid-only Responses accounts. No session login, ambient API keys or remote budget probes.
import { Database } from 'bun:sqlite';
import { lstatSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { isRecord } from '../json';
import { validateControls } from '../protocol/prompt';
import type { UsageSnapshot } from '../router/smart-route';
import { BackendError, contextOverflowError, type SubscriptionBackend } from './contract';
import { ReasoningReplay, responsesTurn } from './responses';

const endpoints = { openai: 'https://api.openai.com/v1/responses', xai: 'https://api.x.ai/v1/responses' };
type Provider = keyof typeof endpoints;
type Grant = { backend: SubscriptionBackend; snapshot: () => UsageSnapshot };
export class GrantUnavailable extends BackendError {}

function privateFile(path: string): string {
  const stat = lstatSync(path);
  if (!stat.isFile() || stat.mode & 0o077 || stat.uid !== process.getuid?.()) throw new Error('Grant files must be private and owned by the router user');
  return readFileSync(path, 'utf8').trim();
}

function positive(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

// One dedicated pool per provider. A ticket covers a worst-case full-context request, including output.
// Never refund ambiguous requests or replenish the budget on restart, reset, key rotation or timeout.
export function loadGrants(directory: string | undefined, send: (url: string, options: RequestInit) => Promise<Response> = fetch, clock = () => Date.now() / 1000): Grant[] {
  if (!directory) return [];
  const dir = lstatSync(directory);
  if (!dir.isDirectory() || dir.mode & 0o077 || dir.uid !== process.getuid?.()) throw new Error('Grant directory must be private');
  const config: unknown = JSON.parse(privateFile(join(directory, 'grants.json')));
  if (!isRecord(config)) throw new Error('Invalid grant configuration');
  const ledger = new Database(join(directory, 'usage.sqlite'));
  ledger.exec('PRAGMA busy_timeout=2000; CREATE TABLE IF NOT EXISTS usage (provider TEXT PRIMARY KEY, held INTEGER NOT NULL)');
  const read = ledger.query<{ held: number }, [string]>('SELECT held FROM usage WHERE provider=?');
  const reserve = ledger.query<{ held: number }, [number, string, number]>('UPDATE usage SET held=held+? WHERE provider=? AND held<=? RETURNING held');
  return Object.entries(config).map(([name, settings]) => {
    if ((name !== 'openai' && name !== 'xai') || !isRecord(settings)) throw new Error('Unknown grant provider');
    const provider: Provider = name;
    const { model, expiresAt, verifiedAt, budgetCents, reserveCents, contextWindow, maxOutputTokens, efforts } = settings;
    if (settings.prepaidOnly !== true || typeof model !== 'string' || !/^[a-z0-9.-]+$/.test(model) ||
        !model.startsWith(provider === 'openai' ? 'gpt-' : 'grok-') ||
        !positive(verifiedAt) || !positive(expiresAt) || expiresAt <= verifiedAt ||
        !positive(budgetCents) || !positive(reserveCents) || reserveCents > budgetCents ||
        !positive(contextWindow) || !positive(maxOutputTokens) || maxOutputTokens > contextWindow ||
        !Array.isArray(efforts) || !efforts.length || !efforts.every(e => typeof e === 'string' && /^(low|medium|high|xhigh)$/.test(e))) {
      throw new Error('Invalid prepaid grant policy');
    }
    const apiKey = privateFile(join(directory, provider + '.key'));
    if (!apiKey || /\s/.test(apiKey)) throw new Error('Invalid grant key');
    const slug = 'grant-' + provider + '-' + model;
    const replay = new ReasoningReplay();
    const until = Math.min(expiresAt, verifiedAt + 86400);
    ledger.run('INSERT OR IGNORE INTO usage VALUES (?,0)', [provider]);
    let blockedUntil = 0;
    const snapshot = (): UsageSnapshot => {
      const now = clock();
      const held = read.get(provider)?.held ?? budgetCents;
      const blocked = now < verifiedAt || now >= until || held > budgetCents - reserveCents || now < blockedUntil;
      return { updatedAt: now, windows: [{ name: 'prepaid', used: held / budgetCents, resetsAt: until, minutes: (until - verifiedAt) / 60 }],
        ...(blocked ? { blocked: 'prepaid allowance unavailable', blockedUntil: null } : {}) };
    };
    const check = () => { if (snapshot().blocked) throw new GrantUnavailable('Prepaid allowance unavailable'); };
    const backend: SubscriptionBackend = {
      name: provider + ' API', reservedPrefix: 'grant-' + provider + '-', models: { [slug]: model },
      catalog: [], // Only the configured auto model should appear in client pickers.
      assertAvailable: check,
      async run(request, signal, sink) {
        signal?.throwIfAborted();
        validateControls(request);
        if (request.model !== model || !efforts.includes(request.reasoning?.effort ?? 'high') ||
            (request.max_output_tokens ?? 0) > maxOutputTokens) throw new BackendError('Request exceeds verified grant capabilities');
        const input = { ...request, max_output_tokens: request.max_output_tokens ?? maxOutputTokens };
        try {
          return await responsesTurn(input, signal, sink, replay, provider, 'prepaid-turn', 300_000, async (body, live) => {
            live.throwIfAborted();
            check();
            if (!reserve.get(reserveCents, provider, budgetCents - reserveCents)) throw new GrantUnavailable('Prepaid allowance reserved');
            const response = await send(endpoints[provider], { method: 'POST', body, signal: live, redirect: 'error',
              headers: { authorization: 'Bearer ' + apiKey, 'content-type': 'application/json', accept: 'text/event-stream' } });
            if (response.ok) return response;
            await response.body?.cancel();
            if ([401, 403, 429].includes(response.status)) {
              blockedUntil = response.status === 429 ? clock() + 60 : until;
              throw new GrantUnavailable('Prepaid provider unavailable');
            }
            if (response.status === 413) throw contextOverflowError(provider);
            throw new BackendError('Prepaid provider refused request (HTTP ' + response.status + ')');
          }, () => new BackendError('Prepaid stream failed'));
        } catch (error) {
          signal?.throwIfAborted();
          if (error instanceof BackendError) throw error;
          throw new BackendError('Prepaid request interrupted. Check usage before retrying.');
        }
      },
    };
    return { backend, snapshot };
  });
}

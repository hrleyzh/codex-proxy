// Keeps a fresh usage snapshot for every account an auto model can use, so the smart router sees usage
// spent anywhere (other Macs, Claude Code, the web), not only through this router. Read-only: GPT
// accounts via native `account/rateLimits/read`, Claude accounts via the OAuth usage endpoint with the
// profile's shared inference authorizer, so polling and inference never rotate separate token copies.
import { createHash } from 'node:crypto';
import { appendFileSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { isRecord } from '../json';
import { logSafe } from '../log';
import { type AccountOptions, nativeAccountRequest } from './account-upstream';
import { AccountAuthenticationError, accountAuthRequired, UsageLookupError } from '../backends/contract';
import type { UsageSnapshot, UsageWindow } from './smart-route';

export type UsageSource =
  | { kind: 'codex'; home: string; binary: string }
  | { kind: 'claude'; configDir: string; routerSnapshot?: string }
  // A supplier with no usage endpoint (a Cursor seat). Always reads as unused, so put it on a route
  // as a `pooled`-tier candidate: it serves only when no work or personal included allowance can.
  | { kind: 'unmetered' };

const MONTH_MIN = 30 * 1440;

/** The constant reading for an unmetered source: one empty window, never blocked by usage. */
export function unmeteredSnapshot(now: number): UsageSnapshot {
  return { updatedAt: now, windows: [{ name: 'monthly', used: 0, resetsAt: null, minutes: MONTH_MIN }] };
}
const num = (v: unknown) => typeof v === 'number' && Number.isFinite(v) ? v : typeof v === 'string' && v.trim() && Number.isFinite(Number(v)) ? Number(v) : undefined;
const epoch = (v: unknown) => num(v) ?? (typeof v === 'string' && !Number.isNaN(Date.parse(v)) ? Math.floor(Date.parse(v) / 1000) : null);

function claudeCredits(body: Record<string, unknown>, now: number): UsageSnapshot['credits'] {
  const spend = isRecord(body.spend) ? body.spend : undefined;
  const extra = isRecord(body.extra_usage) ? body.extra_usage : undefined;
  const amount = (v: unknown, exponent: unknown): number | undefined => {
    const n = num(v), e = num(exponent) ?? 2;
    return n !== undefined && e >= 0 && e <= 6 ? n / 10 ** e : undefined;
  };
  const usedObject = spend && isRecord(spend.used) ? spend.used : undefined;
  const limitObject = spend && isRecord(spend.limit) ? spend.limit : undefined;
  const used = usedObject ? amount(usedObject.amount_minor, usedObject.exponent) : amount(extra?.used_credits, extra?.decimal_places);
  const limit = limitObject ? amount(limitObject.amount_minor, limitObject.exponent) : spend?.limit === null || extra?.monthly_limit === null ? null : amount(extra?.monthly_limit, extra?.decimal_places);
  const enabled = typeof spend?.enabled === 'boolean' ? spend.enabled : extra?.is_enabled;
  if (used === undefined || limit === undefined || typeof enabled !== 'boolean') return undefined;
  const currency = typeof usedObject?.currency === 'string' ? usedObject.currency : typeof extra?.currency === 'string' ? extra.currency : 'USD';
  return { enabled, used, limit, currency, observedAt: now, resetsAt: epoch(spend?.resets_at ?? extra?.resets_at) };
}

/** Native Codex `account/rateLimits/read` result → snapshot. */
export function codexSnapshot(result: unknown, now: number): UsageSnapshot | undefined {
  const limits = isRecord(result) && isRecord(result.rateLimits) ? result.rateLimits : undefined;
  if (!limits) return undefined;
  const windows: UsageWindow[] = [];
  for (const name of ['primary', 'secondary'] as const) {
    const w = limits[name];
    const used = isRecord(w) ? num(w.usedPercent) : undefined;
    if (isRecord(w) && used !== undefined) windows.push({ name: (num(w.windowDurationMins) ?? 0) <= 360 ? 'five_hour' : 'weekly', used: used / 100, resetsAt: epoch(w.resetsAt), minutes: num(w.windowDurationMins) ?? 10_080 });
  }
  const individual = limits.individualLimit;
  if (isRecord(individual)) {
    const remaining = num(individual.remainingPercent);
    const used = remaining !== undefined ? 1 - remaining / 100 : (num(individual.used) ?? 0) / (num(individual.limit) || 1);
    windows.push({ name: 'monthly', used: Math.min(1, Math.max(0, used)), resetsAt: epoch(individual.resetsAt), minutes: MONTH_MIN });
  }
  const credits = isRecord(limits.credits) ? limits.credits : {};
  const snap: UsageSnapshot = { updatedAt: now, windows, overage: credits.hasCredits === true };
  // A seat with credits keeps serving past its included windows, billed to its individual credit limit.
  const paidAllowed = credits.hasCredits === true && limits.spendControlReached !== true;
  if (credits.hasCredits === true) {
    snap.creditAccess = { allowed: paidAllowed, observedAt: now };
    const limit = isRecord(individual) ? num(individual.limit) : undefined;
    const used = isRecord(individual) ? num(individual.used) : undefined;
    if (used !== undefined) snap.credits = { enabled: paidAllowed, used, limit: limit ?? null, currency: isRecord(individual) && typeof individual.unit === 'string' ? individual.unit : 'credit', observedAt: now, resetsAt: isRecord(individual) ? epoch(individual.resetsAt) : null };
  }
  const resets = windows.map(w => w.resetsAt ?? 0);
  if (limits.spendControlReached === true) { snap.blocked = 'spend limit reached'; snap.blockedUntil = isRecord(individual) ? epoch(individual.resetsAt) : null; }
  else if (typeof limits.rateLimitReachedType === 'string') { snap.blocked = `limit reached (${limits.rateLimitReachedType})`; snap.blockedUntil = resets.length ? Math.max(...resets) : null; }
  // Included usage is spent. With credits the seat still serves on paid usage (live Dec 19: weekly 100%,
  // ordinaryUsageAllowed false, a real turn completed and drew from the individual credit limit), so it
  // ranks as an exhausted window that the paid-credit fallback may take. Without credits it is a hard stop.
  if (isRecord(result) && result.ordinaryUsageAllowed === false && !snap.blocked) {
    if (!paidAllowed) { snap.blocked = 'ordinary usage not allowed'; snap.blockedUntil = null; }
    else if (!windows.some(w => w.used >= 1)) windows.push({ name: 'included', used: 1, resetsAt: Math.max(0, ...resets) || null, minutes: MONTH_MIN });
  }
  // A free plan reports usage windows and even a credit balance, but GPT models reject its requests.
  if (limits.planType === 'free' && !snap.blocked) { snap.blocked = 'free plan'; snap.blockedUntil = null; }
  return snap;
}

/** Free full-reset credits are worth the most when an included window is exhausted with a long wait
 * left. Pick the credit that expires first when the account is blocked by usage (not a spend cap) and
 * the window resets more than `minWaitSeconds` away, or the credit would expire before it resets. */
export function resetCreditToUse(result: unknown, now: number, minWaitSeconds = 12 * 3600): string | undefined {
  if (!isRecord(result) || !isRecord(result.rateLimits) || !isRecord(result.rateLimitResetCredits)) return undefined;
  const limits = result.rateLimits;
  if (limits.spendControlReached === true) return undefined;
  const exhausted = (['primary', 'secondary'] as const).map(n => limits[n])
    .filter((w): w is Record<string, unknown> => isRecord(w) && (num(w.usedPercent) ?? 0) >= 100);
  if (!exhausted.length && typeof limits.rateLimitReachedType !== 'string') return undefined;
  const resetsAt = Math.max(0, ...exhausted.map(w => epoch(w.resetsAt) ?? 0)) || null;
  const credits = Array.isArray(result.rateLimitResetCredits.credits) ? result.rateLimitResetCredits.credits : [];
  const usable = credits.filter(isRecord)
    .filter(c => typeof c.id === 'string' && c.status === 'available' && (c.resetType === undefined || c.resetType === 'codexRateLimits'))
    .map(c => ({ id: c.id as string, expiresAt: epoch(c.expiresAt) ?? Infinity }))
    .filter(c => c.expiresAt > now)
    .sort((a, b) => a.expiresAt - b.expiresAt);
  const credit = usable[0];
  if (!credit) return undefined;
  const wait = resetsAt === null ? Infinity : resetsAt - now;
  return wait > minWaitSeconds || resetsAt !== null && credit.expiresAt < resetsAt ? credit.id : undefined;
}

/** Claude OAuth `/api/oauth/usage` body → snapshot (utilization is a percentage). */
export function claudeOauthSnapshot(body: unknown, now: number): UsageSnapshot | undefined {
  if (!isRecord(body)) return undefined;
  const windows: UsageWindow[] = [];
  for (const [key, minutes] of [['five_hour', 300], ['seven_day', 10_080], ['seven_day_opus', 10_080]] as const) {
    const w = body[key];
    const used = isRecord(w) ? num(w.utilization) : undefined;
    if (isRecord(w) && used !== undefined) windows.push({ name: key, used: used / 100, resetsAt: epoch(w.resets_at), minutes });
  }
  const extra = isRecord(body.extra_usage) ? body.extra_usage : {};
  const credits = claudeCredits(body, now);
  const enabled = credits?.enabled ?? (typeof extra.is_enabled === 'boolean' ? extra.is_enabled : undefined);
  return { updatedAt: now, windows, overage: enabled === true,
    ...(enabled !== undefined ? { creditAccess: { allowed: enabled, observedAt: now } } : {}), ...(credits ? { credits } : {}) };
}

/** The router's own per-response Claude snapshot (claude-*-usage.json) → snapshot. */
export function claudeRouterSnapshot(raw: unknown): UsageSnapshot | undefined {
  if (!isRecord(raw)) return undefined;
  const windows: UsageWindow[] = [];
  for (const [key, w] of [['five_hour', raw.five_hour], ['seven_day', raw.seven_day], ...Object.entries(isRecord(raw.model_windows) ? raw.model_windows : {})] as [string, unknown][]) {
    const used = isRecord(w) ? num(w.used_percent) : undefined;
    if (isRecord(w) && used !== undefined) windows.push({ name: key, used: used / 100, resetsAt: epoch(w.resets_at), minutes: num(w.window_minutes) ?? (key === 'five_hour' ? 300 : 10_080) });
  }
  const snap: UsageSnapshot = { updatedAt: num(raw.updated_at) ?? 0, windows, overage: raw.overage_status === 'allowed' };
  if (raw.overage_status === 'allowed' || raw.overage_status === 'rejected') snap.creditAccess = { allowed: raw.overage_status === 'allowed', observedAt: snap.updatedAt };
  if (raw.status === 'rejected' && raw.overage_status !== 'allowed') { snap.blocked = 'rejected'; snap.blockedUntil = Math.max(0, ...windows.map(w => w.resetsAt ?? 0)) || null; }
  return snap;
}

/** Response headers can be rounded or omit windows present in OAuth. Keep the highest same-window
 * reading, preserve billing/blocks, and accept a lower value only for a newly verified reset window. */
export function mergeUsageSnapshots(a: UsageSnapshot, b: UsageSnapshot): UsageSnapshot {
  const [older, newer] = a.updatedAt <= b.updatedAt ? [a, b] : [b, a];
  const windows = new Map(older.windows.filter(w => w.resetsAt == null || w.resetsAt > newer.updatedAt)
    .map(w => [w.name, { ...w, observedAt: w.observedAt ?? older.updatedAt }]));
  for (const w of newer.windows) {
    const old = windows.get(w.name);
    const sameReset = old && (old.resetsAt === w.resetsAt || old.resetsAt != null && w.resetsAt != null && Math.abs(old.resetsAt - w.resetsAt) <= 1);
    windows.set(w.name, { ...w, observedAt: w.observedAt ?? newer.updatedAt, ...(sameReset ? { used: Math.max(old.used, w.used) } : {}) });
  }
  // The newer reading owns open-ended blocks: a provider flag that clears (ordinaryUsageAllowed flips
  // back, a plan returns) must unblock at the next poll. Only a dated older block outlives it.
  const activeBlock = newer.blocked && (newer.blockedUntil == null || newer.blockedUntil > newer.updatedAt) ? newer
    : older.blocked && older.blockedUntil != null && older.blockedUntil > newer.updatedAt ? older : undefined;
  return { ...newer, updatedAt: newer.updatedAt, windows: [...windows.values()],
    overage: a.overage === true || b.overage === true,
    ...(newer.credits ?? older.credits ? { credits: newer.credits ?? older.credits } : {}),
    ...(newer.creditAccess ?? older.creditAccess ? { creditAccess: newer.creditAccess ?? older.creditAccess } : {}),
    ...(activeBlock ? { blocked: activeBlock.blocked, blockedUntil: activeBlock.blockedUntil } : {}),
  };
}

async function claudeToken(configDir: string): Promise<string | undefined> {
  const service = `Claude Code-credentials-${createHash('sha256').update(configDir).digest('hex').slice(0, 8)}`;
  const child = Bun.spawn(['security', 'find-generic-password', '-s', service, '-w'], { stdout: 'pipe', stderr: 'ignore' });
  const text = await new Response(child.stdout).text();
  if ((await child.exited) !== 0) return undefined;
  try { const parsed: unknown = JSON.parse(text.trim()); return isRecord(parsed) && isRecord(parsed.claudeAiOauth) && typeof parsed.claudeAiOauth.accessToken === 'string' ? parsed.claudeAiOauth.accessToken : undefined; }
  catch { return undefined; }
}

type AccountRead = {
  pending?: Promise<void>; admission: boolean; lastAttempt: number; lastAdmission: number;
};

export class UsagePoller {
  private polled: Record<string, UsageSnapshot> = {};
  private unhealthy: Record<string, { failedAt: number }> = {};
  private timer?: ReturnType<typeof setInterval>;
  private readonly reads = new Map<string, AccountRead>();
  private dirty = false;
  private failures = new Map<string, { count: number; retryAt: number }>();
  private probes = new Map<string, number>();
  private routerSnapshotCache = new Map<string, { mtimeMs: number; size: number; snapshot?: UsageSnapshot }>();
  constructor(private sources: Record<string, UsageSource>, private stateDir: string, private intervalMs = 5 * 60_000,
    private options: { readClaudeUsage?: (configDir: string) => Promise<unknown>; probeClaudeLimits?: (configDir: string) => Promise<unknown>; authFailureCommand?: string[]; authRecoveryCommand?: string[] } = {}) {
    try { const saved: unknown = JSON.parse(readFileSync(join(stateDir, 'usage-snapshots.json'), 'utf8')); if (isRecord(saved)) this.polled = saved as Record<string, UsageSnapshot>; } catch {}
    try {
      const saved: unknown = JSON.parse(readFileSync(join(stateDir, 'account-health.json'), 'utf8'));
      if (isRecord(saved)) for (const [id, value] of Object.entries(saved))
        if (Object.hasOwn(sources, id) && isRecord(value) && typeof value.failedAt === 'number') this.unhealthy[id] = { failedAt: value.failedAt };
    } catch {}
  }

  start(): this { void this.poll(); this.timer = setInterval(() => void this.poll(), this.intervalMs); this.timer.unref?.(); return this; }
  stop(): void { clearInterval(this.timer); }

  /** Newest of the polled snapshot and the router's own per-response Claude snapshot. */
  snapshots(): Record<string, UsageSnapshot | undefined> {
    const out: Record<string, UsageSnapshot | undefined> = { ...this.polled };
    for (const [id, source] of Object.entries(this.sources)) {
      if (source.kind !== 'claude' || !source.routerSnapshot) continue;
      const file = join(this.stateDir, source.routerSnapshot);
      let stat;
      try { stat = statSync(file); } catch { this.routerSnapshotCache.delete(file); continue; }
      let cached = this.routerSnapshotCache.get(file);
      if (!cached || cached.mtimeMs !== stat.mtimeMs || cached.size !== stat.size) {
        let snapshot: UsageSnapshot | undefined;
        try { snapshot = claudeRouterSnapshot(JSON.parse(readFileSync(file, 'utf8'))); } catch {}
        cached = { mtimeMs: stat.mtimeMs, size: stat.size, snapshot };
        this.routerSnapshotCache.set(file, cached);
      }
      if (cached.snapshot) out[id] = out[id] ? mergeUsageSnapshots(out[id]!, cached.snapshot) : cached.snapshot;
    }
    // Credential health is independent of usage: a newer quota snapshot cannot revive a bad login.
    for (const id of Object.keys(this.unhealthy)) out[id] = { ...(out[id] ?? { updatedAt: 0, windows: [] }), blocked: 'authentication required', blockedUntil: null };
    return out;
  }

  markAuthFailure(id: string): void {
    if (this.unhealthy[id]) return;
    this.unhealthy[id] = { failedAt: Date.now() / 1000 };
    this.saveHealth();
    logSafe('account-auth-required', { account: id });
    this.notifyAuth(id, false);
  }

  private notifyAuth(id: string, recovered: boolean): void {
    const command = recovered ? this.options.authRecoveryCommand : this.options.authFailureCommand;
    if (command?.length) {
      try {
        const child = Bun.spawn([...command, id], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' });
        void child.exited.then(code => { if (code) logSafe('account-auth-notification-failed', { account: id, exit: code }); });
      } catch { logSafe('account-auth-notification-failed', { account: id }); }
    }
  }

  private saveHealth(): void {
    try { writeFileSync(join(this.stateDir, 'account-health.json'), JSON.stringify(this.unhealthy, null, 2), { mode: 0o600 }); }
    catch { logSafe('account-health-save-failed'); }
  }

  /** Only missing accounts on this route block dispatch. Serve stale while refreshing. */
  async ensureFresh(accounts = Object.keys(this.sources)): Promise<void> {
    const now = Date.now() / 1000;
    const snapshots = this.snapshots();
    const due = accounts.filter(id => !snapshots[id] || now - snapshots[id]!.updatedAt >= 60);
    if (!due.length) return;
    const pending = this.refresh(due, 'routine');
    if (due.some(id => !snapshots[id])) await pending;
  }

  refreshForAdmission(accounts = Object.keys(this.sources)): Promise<void> {
    return this.refresh(accounts, 'admission');
  }

  poll(): Promise<void> {
    return this.refresh(Object.keys(this.sources), 'scheduled');
  }

  /** Share work per account, including when a scheduled poll overlaps two routes.
   * A reservation wait needs a fresh observation even if a routine check could reuse headers. */
  private async refresh(accounts: string[], reason: 'routine' | 'scheduled' | 'admission'): Promise<void> {
    const now = Date.now() / 1000;
    const pending: Promise<void>[] = [];
    for (const id of new Set(accounts)) {
      if (!Object.hasOwn(this.sources, id)) continue;
      const source = this.sources[id]!;
      const state: AccountRead = this.reads.get(id) ?? { lastAttempt: -Infinity, lastAdmission: -Infinity, admission: false };
      if (state.pending) {
        if (reason === 'admission') state.admission = true;
        pending.push(state.pending);
        continue;
      }
      if (reason === 'routine' && now - state.lastAttempt < 30) continue;
      if (reason === 'admission' && now - state.lastAdmission < 5) continue;
      state.lastAttempt = now;
      state.admission = reason === 'admission';
      if (state.admission) state.lastAdmission = now;
      this.reads.set(id, state);
      state.pending = this.refreshAccount(id, source, state);
      pending.push(state.pending);
    }
    if (!pending.length) return;
    await Promise.all(pending);
    if (this.dirty) {
      try {
        writeFileSync(join(this.stateDir, 'usage-snapshots.json'), JSON.stringify(this.polled, null, 2));
        this.dirty = false;
      } catch {}
    }
  }

  /** Only a recent inference reading from this account can replace another inference request.
   * Never extend its age, use merged OAuth state, or suppress a probe across a reset. */
  private recentLimits(file: string, now: number): boolean {
    let raw: unknown;
    try { raw = JSON.parse(readFileSync(join(this.stateDir, file), 'utf8')); } catch { return false; }
    if (!isRecord(raw) || raw.status !== 'allowed' || (raw.overage_status !== 'allowed' && raw.overage_status !== 'rejected')) return false;
    if (typeof raw.updated_at !== 'number' || raw.updated_at > now || now - raw.updated_at >= 60) return false;
    if (raw.model_windows !== undefined && !isRecord(raw.model_windows)) return false;
    return [raw.five_hour, raw.seven_day, ...Object.values(raw.model_windows ?? {})].every(w => isRecord(w)
      && typeof w.used_percent === 'number' && w.used_percent >= 0 && w.used_percent < 100
      && typeof w.resets_at === 'number' && Number.isFinite(w.resets_at) && w.resets_at > now + 60);
  }

  private async refreshAccount(id: string, source: UsageSource, state: AccountRead): Promise<void> {
    try {
      const fallback = await this.readUsage(id, source);
      if (!fallback || source.kind !== 'claude' || !source.routerSnapshot || !this.options.probeClaudeLimits || this.unhealthy[id]) return;
      // A one-token request can still supply limit headers when the usage endpoint is rate limited.
      const now = Date.now();
      if (now - (this.probes.get(id) ?? 0) < 120_000) return;
      if (!state.admission && this.recentLimits(source.routerSnapshot, now / 1000)) {
        logSafe('usage-probe-reused', { account: id });
        return;
      }
      this.probes.set(id, now);
      try { const ok = await this.options.probeClaudeLimits(source.configDir); logSafe('usage-probe', { account: id, ok: ok !== false }); }
      catch (error) { logSafe('usage-probe', { account: id, ok: false, authentication: error instanceof AccountAuthenticationError }); }
    } finally { state.pending = undefined; }
  }

  /** True when the usage endpoint needs an inference-header fallback. */
  private async readUsage(id: string, source: UsageSource): Promise<boolean> {
    if ((this.failures.get(id)?.retryAt ?? 0) > Date.now()) return true;
    const now = Math.floor(Date.now() / 1000);
    const health = this.unhealthy[id];
    try {
      let snap: UsageSnapshot | undefined;
      if (source.kind === 'unmetered') snap = unmeteredSnapshot(now);
      else if (source.kind === 'codex') {
        const options = { home: source.home, binary: source.binary, prefix: id };
        let result = await codexRateLimits(options);
        const creditId = resetCreditToUse(result, now);
        if (creditId) {
          try {
            // The credit id is the idempotency key, so a retried poll can never spend a second credit.
            const consumed = await nativeAccountRequest(options, 'account/rateLimitResetCredit/consume', { creditId, idempotencyKey: creditId });
            const outcome = isRecord(consumed) && typeof consumed.outcome === 'string' ? consumed.outcome : 'unknown';
            logSafe('reset-credit-used', { account: id, outcome });
            appendFileSync(join(this.stateDir, 'reset-credits.jsonl'), JSON.stringify({ at: now, account: id, outcome }) + '\n');
            result = await codexRateLimits(options);
          } catch { logSafe('reset-credit-failed', { account: id }); }
        }
        snap = codexSnapshot(result, now);
      }
      else {
        if (this.options.readClaudeUsage) snap = claudeOauthSnapshot(await this.options.readClaudeUsage(source.configDir), now);
        else {
          const token = await claudeToken(source.configDir);
          if (!token) throw accountAuthRequired('Claude login unavailable');
          const res = await fetch('https://api.anthropic.com/api/oauth/usage', { headers: { authorization: `Bearer ${token}`, 'anthropic-beta': 'oauth-2025-04-20', 'user-agent': 'codex-subscription-proxy-usage/1.0' }, signal: AbortSignal.timeout(15_000) });
          if (res.status === 401) { await res.body?.cancel(); throw accountAuthRequired('Claude login rejected'); }
          if (!res.ok) { await res.body?.cancel(); throw new UsageLookupError(res.status, res.headers.get('retry-after')); }
          snap = claudeOauthSnapshot(await res.json(), now);
        }
      }
      if (!snap?.windows.length) throw new Error('Usage windows unavailable');
      this.failures.delete(id);
      this.dirty = true;
      this.polled[id] = this.polled[id] ? mergeUsageSnapshots(this.polled[id]!, snap) : snap;
      if (health && this.unhealthy[id] === health) { delete this.unhealthy[id]; this.saveHealth(); logSafe('account-auth-recovered', { account: id }); this.notifyAuth(id, true); }
      appendFileSync(join(this.stateDir, 'usage-history.jsonl'), JSON.stringify({ at: now, account: id, snapshot: snap }) + '\n');
      return false;
    } catch (error) {
      if (error instanceof AccountAuthenticationError) this.markAuthFailure(id);
      const count = (this.failures.get(id)?.count ?? 0) + 1;
      // Admission callers share this per-account backoff. A storm of chats must not prolong a 429.
      const delay = Math.max(Math.min(300_000, (error instanceof UsageLookupError && error.status === 429 ? 60_000 : 5000) * 2 ** Math.min(count - 1, 6)), error instanceof UsageLookupError ? error.retryAfterMs ?? 0 : 0);
      this.failures.set(id, { count, retryAt: Date.now() + delay });
      logSafe('usage-poll', { account: id, failed: true, status: error instanceof UsageLookupError ? error.status : undefined,
        failure: error instanceof AccountAuthenticationError ? 'authentication' : error instanceof UsageLookupError ? 'http' : 'unavailable', retry_ms: delay, at: now });
      return error instanceof UsageLookupError;
    }
  }
}

export function loadUsageSources(raw: unknown): Record<string, UsageSource> {
  const out: Record<string, UsageSource> = {};
  if (!isRecord(raw)) return out;
  for (const [id, s] of Object.entries(raw)) {
    if (!isRecord(s)) continue;
    if (s.kind === 'codex' && typeof s.home === 'string') out[id] = { kind: 'codex', home: s.home, binary: typeof s.binary === 'string' ? s.binary : 'codex' };
    else if (s.kind === 'claude' && typeof s.configDir === 'string') out[id] = { kind: 'claude', configDir: s.configDir, routerSnapshot: typeof s.routerSnapshot === 'string' ? s.routerSnapshot : undefined };
    else if (s.kind === 'unmetered') out[id] = { kind: 'unmetered' };
  }
  return out;
}

/** An expired access token fails the read before native Codex gets to rotate it (Dec 16: Whop's seat read
 * "unavailable" for 2h20m and auto Astra left it). Refresh the login once, then read again. */
async function codexRateLimits(options: AccountOptions): Promise<unknown> {
  try { return await nativeAccountRequest(options, 'account/rateLimits/read', {}); }
  catch {
    await nativeAccountRequest(options, 'account/read', { refreshToken: true });
    return nativeAccountRequest(options, 'account/rateLimits/read', {});
  }
}

// Account, admission and speed policies share one request. External JSON is parsed once.
// Router-owned JSON stays structured until the last routing decision or socket delta selection.
import { isRecord, type JsonRecord } from '../json';

type Options = Omit<RequestInit, 'body'>;
type Prepared = { transport: 'socket' | 'http'; value: JsonRecord; encoded?: string };
const pending = new WeakMap<RequestInit, { options: Options; body: Prepared }>();

// Header and signal changes share one encoding. A routing rewrite gets a new body.
function attach(options: Options, body: Prepared): RequestInit {
  const init = { ...options, get body() { return body.encoded ??= JSON.stringify(body.value); } };
  pending.set(init, { options, body });
  return init;
}

/** Only for router-owned JSON. Keep the transport explicit: HTTP must never
 * take the local acknowledgement path for a busy socket warmup. */
export function preparedRequest(options: Options, value: JsonRecord, transport: Prepared['transport']): RequestInit {
  return attach(options, { value, transport });
}

export function isSocketRequest(init: RequestInit): boolean {
  return pending.get(init)?.body.transport === 'socket';
}

type Parsed = { serialized: string; value: JsonRecord | undefined };
const parsed = new WeakMap<RequestInit, Parsed>();

/** External initializers work too; replacing their body invalidates the cached snapshot. */
export function requestJson(init: RequestInit): JsonRecord | undefined {
  const prepared = pending.get(init);
  if (prepared) return prepared.body.value;
  if (typeof init.body !== 'string') return undefined;
  const cached = parsed.get(init);
  if (cached?.serialized === init.body) return cached.value;
  let value: unknown;
  try { value = JSON.parse(init.body); } catch {}
  const object = isRecord(value) ? value : undefined;
  parsed.set(init, { serialized: init.body, value: object });
  return object;
}

/** Copy transport options without losing a matching, already-parsed body snapshot. */
export function requestOptions(init: RequestInit, overrides: Options = {}): RequestInit {
  const prepared = pending.get(init);
  if (prepared) return attach({ ...prepared.options, ...overrides }, prepared.body);
  const copied = { ...init, ...overrides };
  const cached = parsed.get(init);
  if (cached && cached.serialized === copied.body) parsed.set(copied, cached);
  return copied;
}

/** Rewrite only routing fields while preserving the original JSON snapshot and request options. */
export function rewriteJson(init: RequestInit, changes: JsonRecord, overrides: Options = {}): RequestInit {
  const value = { ...requestJson(init), ...changes };
  const prepared = pending.get(init);
  if (prepared) return preparedRequest({ ...prepared.options, ...overrides }, value, prepared.body.transport);
  const serialized = JSON.stringify(value);
  const rewritten: RequestInit = { ...init, ...overrides, body: serialized };
  parsed.set(rewritten, { serialized, value });
  return rewritten;
}

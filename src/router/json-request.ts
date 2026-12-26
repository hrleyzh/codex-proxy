// Account, admission and speed policies share one request. External JSON is parsed once.
// Router-owned socket requests stay structured until the transport knows which items to send.
import { isRecord, type JsonRecord } from '../json';

type Options = Omit<RequestInit, 'body'>;
const pending = new WeakMap<RequestInit, { options: Options; value: JsonRecord }>();

/** Only for router-owned JSON data. A real HTTP fallback can read the full body as usual. */
export function socketRequest(options: Options, value: JsonRecord): RequestInit {
  let encoded: string | undefined;
  const init = { ...options, get body() { return encoded ??= JSON.stringify(value); } };
  pending.set(init, { options, value });
  return init;
}

export function isSocketRequest(init: RequestInit): boolean {
  return pending.has(init);
}

type Parsed = { serialized: string; value: JsonRecord | undefined };
const parsed = new WeakMap<RequestInit, Parsed>();

/** External initializers work too; replacing their body invalidates the cached snapshot. */
export function requestJson(init: RequestInit): JsonRecord | undefined {
  const socket = pending.get(init);
  if (socket) return socket.value;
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
  const socket = pending.get(init);
  if (socket) return socketRequest({ ...socket.options, ...overrides }, socket.value);
  const copied = { ...init, ...overrides };
  const cached = parsed.get(init);
  if (cached && cached.serialized === copied.body) parsed.set(copied, cached);
  return copied;
}

/** Rewrite only routing fields while preserving the original JSON snapshot and request options. */
export function rewriteJson(init: RequestInit, changes: JsonRecord, overrides: Options = {}): RequestInit {
  const value = { ...requestJson(init), ...changes };
  const socket = pending.get(init);
  if (socket) return socketRequest({ ...socket.options, ...overrides }, value);
  const serialized = JSON.stringify(value);
  const rewritten: RequestInit = { ...init, ...overrides, body: serialized };
  parsed.set(rewritten, { serialized, value });
  return rewritten;
}

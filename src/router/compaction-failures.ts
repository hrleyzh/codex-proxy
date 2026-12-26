import { createHash } from 'node:crypto';
import type { ResponsesBody } from '../protocol/types';
import { withoutItemId, type UpstreamErrorFields } from './upstream';

// Providers can put arbitrary text in both fields. Only emit known literal categories.
const known = new Set([
  'server_error', 'internal_error', 'server_is_overloaded', 'slow_down', 'rate_limit_exceeded',
  'overloaded_error', 'previous_response_not_found', 'websocket_connection_limit_reached', 'model_not_found',
  'usage_limit_reached', 'usage_not_included', 'insufficient_quota', 'context_length_exceeded',
  'invalid_request_error', 'invalid_prompt', 'cyber_policy', 'invalid_response', 'request_timeout',
]);
const category = (value: unknown) => value == null ? 'missing'
  : typeof value === 'string' && known.has(value) ? value : 'other';

const WINDOW_MS = 10 * 60_000;

/** Per-router diagnostics only. Never reuse a summary or change how the request retries. */
export class CompactionFailures {
  private readonly recent = new Map<string, number>();

  record(request: ResponsesBody, conversation: string | undefined, fields: UpstreamErrorFields, now = performance.now()) {
    // Only failed generations pay for the comparison. Hash one item at a time, ignoring
    // transient IDs just as the upstream transport does. No inputs or hashes go to logs.
    const hash = createHash('sha256').update(JSON.stringify([conversation, request.model]));
    for (const item of Array.isArray(request.input) ? request.input : []) {
      hash.update(JSON.stringify(request.store === true ? item : withoutItemId(item)));
    }
    const key = hash.digest('hex');
    const previous = this.recent.get(key);
    this.recent.delete(key);
    this.recent.set(key, now);
    if (this.recent.size > 64) this.recent.delete(this.recent.keys().next().value!);
    return {
      providerCode: category(fields.code), providerType: category(fields.type),
      repeatedInput: previous !== undefined && now - previous < WINDOW_MS,
    };
  }
}

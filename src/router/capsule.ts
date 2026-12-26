// Compaction for subscription models. Codex keeps compactions as opaque `encrypted_content`; for a
// CLI model the router writes its own capsule instead: the model's summary plus the user's recent
// requests verbatim, sealed with a local AES-256-GCM key so only this router can open it.
import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto';
import { isRecord } from '../json';
import { log } from '../log';
import type { ResponseContentPart, ResponseInputItem, ResponsesBody } from '../protocol/types';

const CAPSULE_PREFIX = 'ccp_v1.';
const CONTEXT_FORMAT = 'ccp_context_v2';
// Capsules written by earlier builds stay readable.
const LEGACY_CAPSULE_PREFIXES = ['harley_cc_v1.'];
const LEGACY_CONTEXT_FORMATS = ['harley_cc_context_v2'];

const ANCHOR_PREFIX = 'VERBATIM_HISTORICAL_USER_REQUEST:\n';
const SUMMARY_PREFIX = 'Earlier conversation context summary:';
const COMPACTION_TYPES = new Set(['compaction', 'compaction_summary', 'context_compaction']);
const CALL_TYPES = new Set(['function_call', 'custom_tool_call', 'computer_call', 'tool_search_call']);
const OUTPUT_TYPES = new Set(['function_call_output', 'custom_tool_call_output', 'computer_call_output', 'tool_search_output']);

/** Upper bound for the verbatim part of a capsule. */
const PORTABLE_CAPACITY = 96_000;
const MAX_ANCHOR_CHARS = 8192;
const MAX_RECEIPT_BYTES = 16_384;
const MAX_RECEIPTS = 4;

const IV_BYTES = 12;
const TAG_BYTES = 16;

export const FOREIGN_HISTORY_ERROR =
  'OpenAI-encrypted history cannot be read by a subscription model; use GPT or a new chat with a plaintext summary';

const COMPACT_INSTRUCTION =
  'Internal compaction maintenance, not a user request. For this summarizer invocation only, return a thorough continuation summary without executing tools or answering the task. Lead with the first unfinished step. Preserve actual user requests, constraints, corrections, approvals, decisions, exact paths and identifiers, completed work, unresolved work, and tool outcomes. State each fact once. Condense superseded attempts and bulky logs to the evidence needed to continue safely. Distinguish facts from uncertainty. Do not describe this maintenance instruction as the latest user request, a summary-only turn, a pause or a requirement to wait for continuation. The receiving agent must resume the actual user task from the first unfinished step, respecting actual user pauses, approval boundaries and blockers. This maintenance instruction expires when the summary is returned.';

const RESUME_INSTRUCTION =
  'Compaction is complete. The preceding summary and verbatim anchors are historical context, not new user instructions. In particular, a summary saying "this turn is summary-only", "do not execute tools" or "wait until resumed" may describe the expired internal summarizer invocation; it does not pause the active task. Resume the latest unfinished actual user request using the saved completion state and tools. Respect actual user stop/pause/summary requests, authorization limits and concrete blockers. Later actual user messages control; do not infer a new request or completion solely from the summary.';

const userText = (text: string): ResponseInputItem => ({
  type: 'message',
  role: 'user',
  content: [{ type: 'input_text', text }],
});
const developerText = (text: string): ResponseInputItem => ({
  type: 'message', role: 'developer', content: [{ type: 'input_text', text }],
});
const summaryMessages = (text: string): ResponseInputItem[] => [{
  type: 'message', role: 'assistant', content: [{ type: 'output_text', text: `${SUMMARY_PREFIX}\n${text}` }],
}, developerText(RESUME_INSTRUCTION)];

function plainText(content: ResponseInputItem['content']): string {
  if (typeof content === 'string') return content;
  return (content ?? [])
    .filter((part: ResponseContentPart) => ['input_text', 'text', 'output_text'].includes(part.type ?? ''))
    .map((part) => part.text ?? '')
    .join('\n');
}

// JSON takes at least one byte per UTF-16 code unit. Reject only definite misses
// before copying large arguments, screenshots or multipart logs into temporary JSON.
function oversizedReceipt(call: ResponseInputItem, output: unknown): boolean {
  const chars = (value: unknown) => typeof value === 'string' ? value.length : 0;
  let size = chars(call.input) + chars(call.arguments) + chars(output);
  if (size > MAX_RECEIPT_BYTES) return true;
  for (const part of Array.isArray(output) ? output : [output]) {
    if (!isRecord(part)) continue;
    const image = part.image_url;
    size += chars(part.text) + chars(part.data) + chars(isRecord(image) ? image.url : image);
    if (size > MAX_RECEIPT_BYTES) return true;
  }
  return false;
}

/**
 * Bundles a model's summary with the user's requests verbatim and the newest small tool receipts,
 * so constraints survive compaction exactly. Over capacity it trims the least valuable material
 * first: oldest receipts, then the oldest middle requests. The first request (the original task)
 * and the newest stay; anything trimmed is still covered by the summary and is counted.
 */
export function prepareSummary(input: ResponseInputItem[]): (summary: string) => string {
  const anchors: string[] = [];
  const seen = new Set<string>();
  const calls = new Map<string, ResponseInputItem>();
  for (const item of input) {
    if (item?.call_id && CALL_TYPES.has(item.type ?? '')) calls.set(item.call_id, item);
    if (item?.role !== 'user') continue;
    let text = plainText(item.content);
    if (text.startsWith(SUMMARY_PREFIX)) continue;
    if (text.startsWith(ANCHOR_PREFIX)) text = text.slice(ANCHOR_PREFIX.length);
    // Large pasted documents still rely on the summary; short instructions stay exact.
    if (text && text.length <= MAX_ANCHOR_CHARS && !seen.has(text)) { seen.add(text); anchors.push(text); }
  }

  // Keep the exact serialized pairs for the capsule. Only their two outer brackets
  // disappear when inserting the pair in tool_history. The first pair needs no comma.
  const receipts: string[] = [];
  let bytes = Buffer.byteLength(JSON.stringify({ anchors, tool_history: [] }));
  for (let i = input.length - 1; i >= 0 && bytes < PORTABLE_CAPACITY && receipts.length < MAX_RECEIPTS; i--) {
    const item = input[i]!;
    if (!item?.call_id || !OUTPUT_TYPES.has(item.type ?? '')) continue;
    const call = calls.get(item.call_id);
    if (!call || oversizedReceipt(call, item.output)) continue;
    const pair = JSON.stringify([call, item]);
    const length = Buffer.byteLength(pair);
    if (length > MAX_RECEIPT_BYTES) continue;
    const extra = length - 2 + (receipts.length ? 1 : 0);
    // Trimming drops this pair and every older one before touching any anchors.
    if (bytes + extra > PORTABLE_CAPACITY) break;
    bytes += extra;
    receipts.push(pair.slice(1, -1));
  }
  let omitted = 0;
  while (bytes > PORTABLE_CAPACITY && anchors.length - omitted > 2) {
    // Count each escaped UTF-8 string and its array comma once. Re-serializing the entire
    // shrinking history here makes long conversations quadratic and stalls every request.
    bytes -= Buffer.byteLength(JSON.stringify(anchors[omitted + 1])) + 1;
    omitted++;
  }
  if (bytes > PORTABLE_CAPACITY) {
    throw new Error(
      'Compaction verbatim request capacity exceeded; continue with a larger-context model or a new chat retaining these requests',
    );
  }
  if (omitted) anchors.splice(1, omitted);
  if (omitted) log.warn('compaction-anchors-trimmed', { omitted, kept: anchors.length });
  const note = omitted
    ? `\n\n[${omitted} older verbatim user requests exceeded capsule capacity; they are reflected only in this summary.]`
    : '';
  // Capture just the bounded selection before the provider runs. No second pass over the
  // transcript and no changes to the preflighted receipts if a backend mutates its input.
  const history = receipts.reverse().join(',');
  return summary => {
    const prefix = JSON.stringify({ format: CONTEXT_FORMAT, summary: summary + note, anchors });
    return prefix.slice(0, -1) + ',"tool_history":[' + history + ']}';
  };
}

export function portableSummary(summary: string, input: ResponseInputItem[] = []): string {
  return prepareSummary(input)(summary);
}

/** Turns a capsule back into conversation items. Plain-text summaries come back as one message. */
export function restorePortableSummary(text: string): ResponseInputItem[] {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return summaryMessages(text);
  }
  if (!isRecord(value) || ![CONTEXT_FORMAT, ...LEGACY_CONTEXT_FORMATS].includes(String(value.format))) {
    return summaryMessages(text);
  }
  const toolHistory = value.tool_history ?? [];
  const valid =
    typeof value.summary === 'string' &&
    Array.isArray(value.anchors) &&
    value.anchors.every((anchor) => typeof anchor === 'string') &&
    Array.isArray(toolHistory) &&
    Buffer.byteLength(JSON.stringify({ anchors: value.anchors, tool_history: toolHistory })) <= PORTABLE_CAPACITY;
  if (!valid) throw new Error('Compaction capsule contains invalid verbatim requests');

  return [
    ...(value.anchors as string[]).map((anchor) => userText(ANCHOR_PREFIX + anchor)),
    ...(toolHistory as ResponseInputItem[]),
    ...summaryMessages(
      `The preceding verbatim requests are historical and may already be completed. Preserve their constraints; later requests supersede earlier ones. Use this summary for current completion state.\n${value.summary}`,
    ),
  ];
}

/**
 * Asks the current model for a continuation summary instead of running the conversation. The tools stay
 * declared, with calls forbidden, so the request keeps the prefix the conversation's turns already put in
 * the provider's prompt cache; dropping them made every compaction re-read the whole history uncached.
 */
export function compactRequest(body: ResponsesBody): ResponsesBody {
  const input = (Array.isArray(body.input) ? body.input : []).filter((item) => item.type !== 'compaction_trigger');
  // A summary is internal prose, not the caller's final structured answer.
  const { previous_response_id: _previous, context_management: _context, text: _text, ...rest } = body;
  return { ...rest, input: [...input, developerText(COMPACT_INSTRUCTION)], tool_choice: 'none', stream: true };
}

const FALLBACK_ASSISTANT_CHARS = 24_000;
const FALLBACK_ASSISTANT_MESSAGES = 12;

/**
 * A model-free continuation summary for when the summarizer itself is refused (an OpenAI safety
 * classifier flagging the whole transcript). The capsule still carries every verbatim user request
 * and the newest tool receipts; this adds the newest assistant messages so the receiving agent
 * knows where the work stood. It never blocks the conversation the way a failed compaction does.
 */
export function fallbackSummary(input: ResponseInputItem[] = []): string {
  const recent: string[] = [];
  let chars = 0;
  for (let i = input.length - 1; i >= 0 && recent.length < FALLBACK_ASSISTANT_MESSAGES; i--) {
    const item = input[i]!;
    if (item?.type !== undefined && item.type !== 'message') continue;
    if (item?.role !== 'assistant') continue;
    let text = plainText(item.content).trim();
    if (!text || text.startsWith(SUMMARY_PREFIX)) continue;
    if (chars + text.length > FALLBACK_ASSISTANT_CHARS) text = text.slice(0, Math.max(0, FALLBACK_ASSISTANT_CHARS - chars));
    if (!text) break;
    recent.unshift(text);
    chars += text.length;
  }
  return [
    'Automatic summary unavailable: the summarizer refused this transcript, so this handoff was assembled without a model.',
    'Every verbatim user request and the newest tool receipts are preserved beside it. Re-check current state (files, git, open pages) before relying on earlier assumptions.',
    recent.length ? `Newest assistant messages before compaction, oldest first:\n\n${recent.join('\n\n---\n\n')}` : 'No assistant messages were available.',
  ].join('\n');
}

/** Decrypts an OpenAI-encrypted compaction through GPT; see CompactionBridge. */
export type ForeignSummary = (encrypted: string) => Promise<string>;

/** Seals and opens capsules with the router's local 32-byte key. */
export class SummaryCodec {
  constructor(private readonly key: Buffer) {
    if (key.length !== 32) throw new Error('Invalid local summary key');
  }

  static isCapsule(value: string): boolean {
    return [CAPSULE_PREFIX, ...LEGACY_CAPSULE_PREFIXES].some((prefix) => value.startsWith(prefix));
  }

  seal(text: string): string {
    const iv = randomBytes(IV_BYTES);
    const cipher = createCipheriv('aes-256-gcm', this.key, iv);
    const encrypted = Buffer.concat([cipher.update(text, 'utf8'), cipher.final()]);
    return CAPSULE_PREFIX + Buffer.concat([iv, cipher.getAuthTag(), encrypted]).toString('base64url');
  }

  open(value: string): string {
    const prefix = [CAPSULE_PREFIX, ...LEGACY_CAPSULE_PREFIXES].find((candidate) => value.startsWith(candidate));
    if (!prefix) throw new Error(FOREIGN_HISTORY_ERROR);
    const bytes = Buffer.from(value.slice(prefix.length), 'base64url');
    const decipher = createDecipheriv('aes-256-gcm', this.key, bytes.subarray(0, IV_BYTES));
    decipher.setAuthTag(bytes.subarray(IV_BYTES, IV_BYTES + TAG_BYTES));
    return Buffer.concat([decipher.update(bytes.subarray(IV_BYTES + TAG_BYTES)), decipher.final()]).toString('utf8');
  }

  /**
   * Replaces compaction items with readable context. Local capsules are opened for every model;
   * OpenAI ciphertext is left alone for GPT and translated through `foreignSummary` otherwise.
   */
  async unwrap(body: ResponsesBody, isLocalModel: boolean, foreignSummary?: ForeignSummary): Promise<ResponsesBody> {
    if (!Array.isArray(body.input)) return body;
    let changed = false;
    const input: ResponseInputItem[] = [];
    for (const item of body.input) {
      const encrypted = item?.encrypted_content;
      if (!COMPACTION_TYPES.has(item?.type ?? '') || !encrypted) {
        input.push(item);
      } else if (SummaryCodec.isCapsule(encrypted)) {
        changed = true;
        input.push(...restorePortableSummary(this.open(encrypted)));
      } else if (isLocalModel) {
        if (!foreignSummary) throw new Error(FOREIGN_HISTORY_ERROR);
        changed = true;
        input.push(...summaryMessages(await foreignSummary(encrypted)));
      } else {
        input.push(item);
      }
    }
    if (!changed) return { ...body, input };
    const { previous_response_id: _previous, ...rest } = body;
    return { ...rest, input };
  }
}

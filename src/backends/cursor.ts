// Optional Cursor backend through Cursor's own SDK (`@cursor/sdk`), run inside the router: agents
// call Cursor's agent API directly, with no bridge process in between. Agents get no setting sources,
// no subagents and an empty in-memory file tree. Codex's tools are the agent's only tools (SDK custom
// tools behind the `mcp` group; see cursor-native.ts), so Cursor never owns execution: every call is
// validated and executed by Codex.
import { readFileSync, rmSync, statSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { homedir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { nonNegativeInt, positiveInt } from '../env';
import { isRecord, sha256, type JsonRecord } from '../json';
import { logSafe } from '../log';
import { functionTools, rawInputTools } from '../protocol/native-tools';
import { fitImage } from '../protocol/image-fit';
import { responseObject } from '../protocol/output';
import { imageUrl, isImagePart, preparePrompt, requestToPrompt, requestTools, toolDescriptors, validateControls } from '../protocol/prompt';
import type { OutputSink, ProxyOutput, ResponseInputItem, ResponsesBody, ResponsesRequest } from '../protocol/types';
import { abortable, ProxyTransportError, transportError } from '../transport';
import { BackendError, CONTEXT_OVERFLOW_TEXT, contextOverflowError, estimateVisibleTokens, retryOnce, type SubscriptionBackend } from './contract';
import { Admission } from './admission';
import { MemoryCheckpoints } from './cursor-checkpoints';
import { CUSTOM_TOOLS_PROVIDER, NativeRun, nativeToolList, toolResult, type ToolResult } from './cursor-native';

const CURSOR_MODELS = {
  // `context` is the Cursor model parameter requested (the largest each model offers); `window` is what
  // the catalog advertises to Codex so compaction happens at the real limit, not an artificial 200K.
  // Kimi exposes no context parameter and its limit is unverified, so it keeps the 200K default.
  // Kimi K3 reads inline images through the SDK (random-text OCR probe exact at high and max, 2026-12-02);
  // an October 13 probe had only seen an on-disk asset path.
  'kimi-k3': { name: 'Kimi K3', efforts: ['low', 'high', 'max'], parameter: 'reasoning', context: '', window: 200_000, vision: true, fast: false },
  // Grok 4.7: Cursor discovery lists a 500k context, but a run requested at 500k never reaches
  // RUN_LIFECYCLE_STATUS_FINISHED (probed 2026-10-13, text-only prompt); 256k is the largest that works.
  'grok-4.7': { name: 'Grok 4.7', efforts: ['low', 'medium', 'high', 'xhigh'], parameter: 'reasoning_effort', context: '256k', window: 256_000, vision: true, fast: true },
  'claude-opus-5-6': { name: 'Opus 5.6 via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning_effort', context: '1m', window: 1_000_000, vision: true, fast: false },
  'claude-sonnet-5-6': { name: 'Sonnet 5.6 via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning_effort', context: '1m', window: 1_000_000, vision: true, fast: false },
  'claude-opus-5-5': { name: 'Opus 5.5 via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'effort', context: '1m', window: 1_000_000, vision: true, fast: true },
  // Cursor advertises 1m, but currently rejects that selection as invalid parameters; 300k is verified.
  'muse-wonder-1.0': { name: 'Muse Wonder', efforts: ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning_effort', context: '300k', window: 300_000, vision: true, fast: false },
  'gemini-4-neon': { name: 'Gemini 4 Neon', efforts: ['low', 'medium', 'high', 'xhigh'], parameter: 'reasoning_effort', context: '1m', window: 1_000_000, vision: true, fast: false },
  // Same model as the ChatGPT seats serve, billed to Cursor: a second supplier when those seats are out.
  'gpt-6.2-sol': { name: 'GPT-6.2 Sol via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning', context: '1m', window: 1_000_000, vision: true, fast: true },
  // GPT-6.3 Astra (Dec 11, 2026): on the Cursor seat at launch while the ChatGPT seats still refuse it.
  'gpt-6.3-astra': { name: 'GPT-6.3 Astra via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning', context: '1m', window: 1_000_000, vision: true, fast: true },
  // Sonnet 5.5 and Fable 5.2 on the Whop seat: candidates for prose/voice work (voice_bench), Dec 8, 2026.
  'claude-sonnet-5-5': { name: 'Sonnet 5.5 via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'reasoning_effort', context: '1m', window: 1_000_000, vision: true, fast: false },
  'claude-fable-5-2': { name: 'Fable 5.2 via Cursor', efforts: ['low', 'medium', 'high', 'xhigh', 'max'], parameter: 'effort', context: '1m', window: 1_000_000, vision: true, fast: true },
  // GLM 5.3: Cursor lists no context parameter; vision unverified, so text only.
  'glm-5p3': { name: 'GLM 5.3', efforts: ['low', 'high', 'max'], parameter: 'reasoning', context: '', window: 200_000, vision: false, fast: false },
} as const;
type CursorModel = keyof typeof CURSOR_MODELS;

type AgentStore = { readonly agents: unknown; readonly checkpoints: unknown; readonly runs: unknown; readonly runEvents: unknown };
/** The part of `@cursor/sdk` the router uses; tests supply a scripted one. */
export type SdkRun = { readonly id: string; stream(): AsyncIterable<unknown>; wait(): Promise<unknown>; cancel(): Promise<void> };
export type SdkAgent = { readonly agentId: string; send(message: unknown, options?: JsonRecord): Promise<SdkRun>; close(): void };
export type CursorSdk = {
  Agent: { create(options: JsonRecord): Promise<SdkAgent> };
  Cursor: { me(options: { apiKey: string }): Promise<unknown>; models: { list(options: { apiKey: string }): Promise<unknown> } };
  JsonlLocalAgentStore: new (rootDir: string) => AgentStore;
  composeLocalAgentStore(parts: AgentStore): unknown;
  emptyFs(): unknown;
};

export type CursorOptions = {
  authFile: string; cwd: string; expectedEmail: string; expectedUserId: string; prefix: string; label: string; fastest?: boolean;
  /** Loads the SDK; tests pass a scripted one. */
  sdk?: () => Promise<CursorSdk>;
};
export class CursorError extends BackendError {
  /** Cursor refused for spend: the seat's monthly per-user or team limit, not this request. */
  readonly usageLimit: boolean;
  /** A monthly cap lifts at the next UTC month (Cursor's billing reset), not in a minute. */
  readonly resetsAt?: number;
  constructor(message: string, retryable = false, usageLimit = false, now = Date.now()) {
    super(message, { retryable }); this.name = 'CursorError'; this.usageLimit = usageLimit;
    if (usageLimit && /monthly usage limit/i.test(message)) { const d = new Date(now); this.resetsAt = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1) / 1000; }
  }
}

function assertCursorControls(request: ResponsesBody): void {
  if (request.text?.format !== undefined && isRecord(request.text.format) && request.text.format.type !== 'text') throw new CursorError('Unsupported Cursor text.format: the SDK cannot enforce structured output');
  if (request.tool_choice !== undefined && request.tool_choice !== 'auto' && request.tool_choice !== 'none') throw new CursorError('Unsupported Cursor tool_choice: the SDK supports auto or none only');
  if (request.max_output_tokens !== undefined) throw new CursorError('Unsupported Cursor max_output_tokens: the SDK cannot enforce an output token limit');
}

// Provider-side failures that native Codex would retry with backoff (429/5xx/overload). Matched
// against the short reason Cursor attaches to an errored run, never against model output.
const TRANSIENT_RUN_ERROR = /rate.?limit|too many requests|\b429\b|\b50[234]\b|overload|capacity|temporar|unavailable|internal error|try again|timed? ?out|upstream|gateway/i;
const short = (text: string) => text.replace(/\s+/g, ' ').trim().slice(0, 160);

const LADDER = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

export function cursorSelection(model: string, effort = 'high', fastest = false): JsonRecord {
  if (!Object.hasOwn(CURSOR_MODELS, model)) throw new CursorError('Unsupported Cursor model');
  const spec = CURSOR_MODELS[model as CursorModel];
  // Codex can carry another model's effort into the first turns after a model switch (a chat forked from
  // a medium-effort model sent Kimi `medium`, 2026-11-12), and headless callers ask for `medium`/`low`.
  // An effort the model lacks becomes the nearest level at or above it (Kimi medium -> high, not max:
  // max made medium requests the slowest runs); unknown names (`ultra`) still take the strongest.
  const efforts: readonly string[] = spec.efforts;
  if (!efforts.includes(effort)) {
    const at = LADDER.indexOf(effort);
    const used = at < 0 ? efforts.at(-1)! : efforts.find(e => LADDER.indexOf(e) >= at) ?? efforts.at(-1)!;
    logSafe('cursor-effort-coerced', { model, requested: String(effort).replace(/[^a-z]/gi, '').slice(0, 16), used });
    effort = used;
  }
  return { id: model, params: [{ id: spec.parameter, value: effort }, ...(spec.context ? [{ id: 'context', value: spec.context }] : []), ...(spec.fast ? [{ id: 'fast', value: fastest ? 'true' : 'false' }] : [])] };
}

const OPAQUE_ITEM_TYPES = new Set(['compaction', 'compaction_summary', 'context_compaction', 'encrypted_content', 'reasoning']);
const MEDIA_PART_TYPES = new Set(['input_audio', 'audio', 'input_file', 'file']);
const OMITTED_MEDIA = { type: 'input_text', text: '[attachment omitted: Cursor accepts text and inline images only]' };
const isOpaque = (value: JsonRecord): boolean => OPAQUE_ITEM_TYPES.has(String(value.type)) || typeof value.encrypted_content === 'string';
// Inline PNG/JPEG/GIF/WebP data URLs are sent to Cursor as message images (the same path the Cursor app
// uses for pasted screenshots). Share the prompt's typed/MCP/legacy-computer recognition; ordinary tool
// metadata containing image_url or file_id is text, not an attachment.
const isInlineImage = (value: JsonRecord, legacyComputerOutput: boolean): boolean => !value.file_id && /^data:image\/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+$/.test(imageUrl(value, legacyComputerOutput) ?? '');

/**
 * Cursor cannot replay OpenAI-encrypted reasoning, compaction summaries or non-image attachments. Rather
 * than refusing the whole turn (which breaks mid-thread model switches from a GPT backend), drop the opaque
 * history items and replace unsupported media parts with a short text placeholder so the model knows
 * something was omitted. Inline images survive untouched unless mapped for a bounded replay. Returns the sanitized input plus a count of what
 * changed for logging. Copy only changed branches: replaying a long history must not clone all its tool data.
 */
export function sanitizeCursorInput(input: unknown, mapImage?: (part: JsonRecord) => JsonRecord): { input: unknown; dropped: number; replaced: number } {
  const stats = { dropped: 0, replaced: 0 };
  const walk = (value: unknown, legacyComputerOutput = false): unknown => {
    if (Array.isArray(value)) {
      let out: unknown[] | undefined;
      for (let index = 0; index < value.length; index++) {
        const child = walk(value[index], legacyComputerOutput);
        if (child !== value[index]) { out ??= value.slice(); out[index] = child; }
      }
      return out ?? value;
    }
    if (!isRecord(value)) return value;
    if (isImagePart(value, legacyComputerOutput)) {
      if (isInlineImage(value, legacyComputerOutput)) return mapImage?.(value) ?? value;
      stats.replaced++; return OMITTED_MEDIA;
    }
    if (MEDIA_PART_TYPES.has(String(value.type))) { stats.replaced++; return OMITTED_MEDIA; }
    if (isOpaque(value)) { stats.replaced++; return { type: 'input_text', text: '[encrypted or compacted content from a previous model; unreadable here]' }; }
    let out: JsonRecord | undefined;
    for (const key of Object.keys(value)) {
      const child = walk(value[key], value.type === 'computer_call_output' && key === 'output');
      if (child !== value[key]) { out ??= { ...value }; out[key] = child; }
    }
    return out ?? value;
  };
  if (!Array.isArray(input)) return { input: walk(input), ...stats };
  let items: unknown[] | undefined;
  for (let index = 0; index < input.length; index++) {
    const item: unknown = input[index];
    if (isRecord(item) && isOpaque(item)) { stats.dropped++; items ??= input.slice(0, index); continue; }
    const child = walk(item);
    if (child !== item) items ??= input.slice(0, index);
    items?.push(child);
  }
  return { input: items ?? input, ...stats };
}

// Cursor's server reads at most 50,000,000 bytes per message, and the run it builds from one
// append is larger than the append itself: a 31.5 MB base64 replay (29 attachments + 20 tool
// screenshots) was refused with "larger than configured readMaxBytes" while 21.7 MB passed.
// Count base64 as sent, not decoded pixels or a token estimate.
const APPEND_BUDGET = 20 * 1024 * 1024;
// Small encoded images can still exhaust the model's visual context. This is a
// replay policy for tool history, not a provider limit or a cap on user uploads.
const REPLAY_TOOL_IMAGES = 24;
// Code, diffs and JSON tool outputs tokenize denser than 4 bytes/token, and held Cursor runs
// omit usage until the run ends. Estimate conservatively so Codex auto-compacts (~90% window)
// before Cursor triggers its own internal summary (~3.33 bytes * window on 1M models).
const CURSOR_ESTIMATE_BYTES_PER_TOKEN = 2.7;
const TEXT_TRIGGER_BYTES_PER_TOKEN = 2.8;
const TEXT_TARGET_BYTES_PER_TOKEN = 2.2;
const RECENT_TOOL_ITEMS = 12;
const MIN_TRIM_BYTES = 256;
const RECENT_TRUNCATE_EDGE = 2048;
const TEXT_PARTS = new Set(['input_text', 'output_text', 'text']);
const TRIMMABLE_RESULTS = new Set(['function_call_output', 'custom_tool_call_output', 'computer_call_output']);
const TRIMMABLE_CALLS = new Set(['function_call', 'custom_tool_call']);
const OMITTED_TOOL_OUTPUT = '[tool output omitted for Cursor context]';
const OMITTED_TOOL_INPUT = '[tool input omitted for Cursor context]';
const OMITTED_TOOL_ARGS = '{"omitted":"tool arguments omitted for Cursor context"}';
const WIRE_REFUSAL = /append data exceeds maximum size of \d+ bytes|larger than configured readMaxBytes/i;
const cursorOverflow = (reason: string) => CONTEXT_OVERFLOW_TEXT.test(reason) || WIRE_REFUSAL.test(reason);

type TextLimits = { trigger: number; target: number };

function modelWindow(model: string): number {
  return Object.hasOwn(CURSOR_MODELS, model) ? CURSOR_MODELS[model as CursorModel].window : 200_000;
}

function textLimitsFor(model: string, overhead: number, budget: number): TextLimits {
  const window = modelWindow(model);
  const trigger = Math.max(1, Math.min(budget, Math.floor(window * TEXT_TRIGGER_BYTES_PER_TOKEN) - overhead));
  const target = Math.max(1, Math.min(trigger, Math.floor(window * TEXT_TARGET_BYTES_PER_TOKEN) - overhead));
  return { trigger, target };
}

function trimTextValue(text: string, keepEdges: boolean): { text: string; saved: number } | undefined {
  const bytes = Buffer.byteLength(text, 'utf8');
  if (!keepEdges) {
    if (bytes <= MIN_TRIM_BYTES) return undefined;
    const saved = bytes - Buffer.byteLength(OMITTED_TOOL_OUTPUT, 'utf8');
    return saved > 0 ? { text: OMITTED_TOOL_OUTPUT, saved } : undefined;
  }
  if (text.length <= RECENT_TRUNCATE_EDGE * 2 + 128) return undefined;
  const clipped = `${text.slice(0, RECENT_TRUNCATE_EDGE)}\n...[tool output truncated for Cursor context]...\n${text.slice(-RECENT_TRUNCATE_EDGE)}`;
  const saved = bytes - Buffer.byteLength(clipped, 'utf8');
  return saved > 0 ? { text: clipped, saved } : undefined;
}

function trimResultItem(item: ResponseInputItem, keepEdges: boolean): { item: ResponseInputItem; saved: number } | undefined {
  if (!TRIMMABLE_RESULTS.has(item.type ?? '')) return undefined;
  const legacy = item.type === 'computer_call_output';
  if (typeof item.output === 'string') {
    const trimmed = trimTextValue(item.output, keepEdges);
    return trimmed ? { item: { ...item, output: trimmed.text }, saved: trimmed.saved } : undefined;
  }
  if (Array.isArray(item.output)) {
    let saved = 0;
    let next: unknown[] | undefined;
    for (let index = 0; index < item.output.length; index++) {
      const part = item.output[index];
      if (typeof part === 'string') {
        const trimmed = trimTextValue(part, keepEdges);
        if (trimmed) { next ??= item.output.slice(); next[index] = trimmed.text; saved += trimmed.saved; }
      } else if (isRecord(part) && !isImagePart(part, legacy) && TEXT_PARTS.has(String(part.type)) && typeof part.text === 'string') {
        const trimmed = trimTextValue(part.text, keepEdges);
        if (trimmed) { next ??= item.output.slice(); next[index] = { ...part, text: trimmed.text }; saved += trimmed.saved; }
      }
    }
    return next && saved > 0 ? { item: { ...item, output: next }, saved } : undefined;
  }
  if (isRecord(item.output) && !isImagePart(item.output, legacy)) {
    const trimmed = trimTextValue(JSON.stringify(item.output), keepEdges);
    return trimmed ? { item: { ...item, output: trimmed.text }, saved: trimmed.saved } : undefined;
  }
  return undefined;
}

function trimCallItem(item: ResponseInputItem): { item: ResponseInputItem; saved: number } | undefined {
  if (item.type === 'custom_tool_call' && typeof item.input === 'string') {
    const bytes = Buffer.byteLength(item.input, 'utf8');
    if (bytes <= MIN_TRIM_BYTES) return undefined;
    const saved = bytes - Buffer.byteLength(OMITTED_TOOL_INPUT, 'utf8');
    return saved > 0 ? { item: { ...item, input: OMITTED_TOOL_INPUT }, saved } : undefined;
  }
  if (item.type === 'function_call' && typeof item.arguments === 'string') {
    const bytes = Buffer.byteLength(item.arguments, 'utf8');
    if (bytes <= MIN_TRIM_BYTES) return undefined;
    const saved = bytes - Buffer.byteLength(OMITTED_TOOL_ARGS, 'utf8');
    return saved > 0 ? { item: { ...item, arguments: OMITTED_TOOL_ARGS }, saved } : undefined;
  }
  return undefined;
}

function hasTrimmableToolHistory(input: ResponsesRequest['input']): boolean {
  if (!Array.isArray(input)) return false;
  return input.some(item => !!trimResultItem(item, false) || !!trimCallItem(item));
}

/** Fit only the SDK copy. The original history still identifies continuations and remains replayable. */
export async function cursorPrompt(request: ResponsesRequest, budget: number, signal: AbortSignal, textLimits?: TextLimits) {
  const prepared = preparePrompt(request);
  const size = (prompt: typeof prepared) => Buffer.byteLength(JSON.stringify(prompt.prompt))
    + prompt.images.reduce((sum, image) => sum + image.source.data.length + 64, 0);
  const before = size(prepared);
  const limits = textLimits ?? textLimitsFor(request.model, 0, budget);
  let workingInput = request.input;
  let working = prepared;

  if (prepared.images.length > REPLAY_TOOL_IMAGES || (before > budget && prepared.images.length > 0)) {
    if (!Array.isArray(request.input)) throw contextOverflowError('Cursor');
    // The sanitizer and preparePrompt visit the same inline parts in transcript order. Keep
    // replacements positional: two occurrences of the same screenshot can have different priority.
    const tools: number[] = [], references: number[] = [];
    let index = 0;
    for (const item of request.input) {
      const group = TOOL_RESULTS.has(item.type ?? '') ? tools : references;
      sanitizeCursorInput(item, part => { group.push(index++); return part; });
    }
    const replacements = new Map<number, JsonRecord>();
    const lengths = prepared.images.map(image => image.source.data.length);
    let remaining = before, omitted = 0;
    const omitToolImage = (i: number) => {
      remaining -= lengths[i]!;
      replacements.set(i, { type: 'input_text', text: '[tool image omitted for Cursor context]' });
      omitted++;
    };
    // Remove old screenshots before spending time converting them. The indices
    // still refer to the full, unmodified transcript, including user attachments.
    for (const i of tools.splice(0, Math.max(0, tools.length - REPLAY_TOOL_IMAGES))) omitToolImage(i);
    if (omitted || remaining > budget) {
      const preview = 192 * 1024;
      // Try older tool screenshots first. Bound submissions to the shared image converter even
      // when a replay includes hundreds of images. A failed conversion keeps the original for now.
      for (const group of [tools, references]) {
        const large = group.filter(i => lengths[i]! > preview);
        for (let at = 0; remaining > budget && at < large.length; at += 4) {
          await Promise.all(large.slice(at, at + 4).map(async i => {
            const { media_type, data } = prepared.images[i]!.source;
            const fitted = await fitImage(media_type, data, preview, undefined, signal);
            if ('data' in fitted) {
              remaining -= data.length - fitted.data.length;
              lengths[i] = fitted.data.length;
              replacements.set(i, { type: 'input_image', image_url: 'data:' + fitted.mediaType + ';base64,' + fitted.data });
            }
          }));
        }
      }
      // Omit more tool images only if previews still do not fit. A tool result retains
      // its text and position; a user attachment is never removed to make a replay fit.
      for (const i of tools) {
        if (remaining <= budget) break;
        omitToolImage(i);
      }
      index = 0;
      workingInput = sanitizeCursorInput(request.input, part => replacements.get(index++) ?? part).input as ResponsesRequest['input'];
      working = preparePrompt({ ...request, input: workingInput });
      const after = size(working);
      logSafe('cursor-replay-fit', { before, after, resized: replacements.size - omitted, omitted });
    }
  }

  const textBefore = Buffer.byteLength(working.prompt, 'utf8');
  const encodedBefore = Buffer.byteLength(JSON.stringify(working.prompt));
  const imageBytes = working.images.reduce((sum, image) => sum + image.source.data.length + 64, 0);
  const overText = textBefore > limits.trigger;
  const overWire = encodedBefore + imageBytes > budget;
  if (!overText && !overWire) return { ...working, trimmed: false };
  if (!Array.isArray(workingInput)) throw contextOverflowError('Cursor');

  // Fit an oversized text replay by omitting oldest bulky tool outputs (then tool call inputs)
  // while keeping user, assistant, developer, subagent messages and the newest tool turns intact.
  const wireTextTarget = Math.max(1, budget - imageBytes - Math.max(0, encodedBefore - textBefore));
  const target = Math.min(limits.target, wireTextTarget);
  const copy = workingInput.slice();
  const resultIndices: number[] = [], callIndices: number[] = [];
  for (let i = 0; i < copy.length; i++) {
    const type = copy[i]?.type ?? '';
    if (TRIMMABLE_RESULTS.has(type)) resultIndices.push(i);
    else if (TRIMMABLE_CALLS.has(type)) callIndices.push(i);
  }
  const oldResults = resultIndices.slice(0, Math.max(0, resultIndices.length - RECENT_TOOL_ITEMS));
  const recentResults = resultIndices.slice(Math.max(0, resultIndices.length - RECENT_TOOL_ITEMS));
  const oldCalls = callIndices.slice(0, Math.max(0, callIndices.length - RECENT_TOOL_ITEMS));
  const recentCalls = callIndices.slice(Math.max(0, callIndices.length - RECENT_TOOL_ITEMS));
  let remaining = textBefore, omitted = 0, truncated = 0;
  const applyTrim = (indices: number[], trim: (item: ResponseInputItem) => { item: ResponseInputItem; saved: number } | undefined, kind: 'omitted' | 'truncated') => {
    for (const i of indices) {
      if (remaining <= target) break;
      const next = trim(copy[i]!);
      if (!next) continue;
      copy[i] = next.item;
      remaining -= next.saved;
      if (kind === 'omitted') omitted++;
      else truncated++;
    }
  };
  applyTrim(oldResults, item => trimResultItem(item, false), 'omitted');
  applyTrim(oldCalls, trimCallItem, 'omitted');
  applyTrim(recentResults, item => trimResultItem(item, true), 'truncated');
  applyTrim(recentResults, item => trimResultItem(item, false), 'omitted');
  applyTrim(recentCalls, trimCallItem, 'omitted');
  const fitted = preparePrompt({ ...request, input: copy });
  const textAfter = Buffer.byteLength(fitted.prompt, 'utf8');
  const totalAfter = size(fitted);
  if (omitted || truncated) logSafe('cursor-replay-text-fit', { before: textBefore, after: textAfter, omitted, truncated });
  if (textAfter > limits.target || totalAfter > budget) throw contextOverflowError('Cursor');
  return { ...fitted, trimmed: omitted > 0 || truncated > 0 };
}

// Native tool calls: Codex's tools are the only callable tools, so the prompt only says who runs them.
const nativeRules = (raw: string[], serial = false) => `You are the model inside a Codex agent loop. Your tools are the Codex tools on the "${CUSTOM_TOOLS_PROVIDER}" MCP server; Codex executes every call on the user's machine and returns the result to you. Their input schemas are listed in <tool_schemas>, so call them directly through the MCP tool call without a discovery step, with arguments exactly matching each schema.${raw.length ? ` Only ${raw.join(', ')} ${raw.length === 1 ? 'takes' : 'take'} one raw string, in the field "input"; every other tool takes the fields of its own schema.` : ''} A tool name that starts with "mcp__" is still one tool on "${CUSTOM_TOOLS_PROVIDER}": call it there by its full listed name, never on a server named after its prefix. You have no other tools.${serial ? ' Make one tool call at a time and wait for its result before the next.' : ' Independent calls may be made in parallel.'} When the task is done or you need the user, reply with plain text. Never claim an action ran before its result appears.`;

function readCursorKey(options: CursorOptions): string {
  const info = statSync(options.authFile);
  if (!info.isFile() || (info.mode & 0o077) !== 0) throw new CursorError('Cursor SDK credential file must be owner-only');
  let value: unknown;
  try { value = JSON.parse(readFileSync(options.authFile, 'utf8')); } catch { throw new CursorError('Cursor SDK credential file is unreadable or invalid'); }
  if (!isRecord(value) || typeof value.apiKey !== 'string' || !value.apiKey || value.email !== options.expectedEmail || value.backendUrl !== 'https://api2.cursor.sh' || (typeof value.apiKeyExpiresAtMs === 'number' && value.apiKeyExpiresAtMs <= Date.now())) throw new CursorError('Cursor SDK login is missing, expired or belongs to another account');
  return value.apiKey;
}

/**
 * An SDK failure as the router's error. A network failure is an outage (the shared offline policy
 * keeps the request pending); Cursor's own refusal keeps its short message, which never contains the
 * request or the key; only what Cursor marks retryable gets the one fresh attempt.
 */
export function cursorFailure(error: unknown): Error {
  if (error instanceof BackendError || error instanceof ProxyTransportError) return error;
  const record = isRecord(error) ? error : {};
  const name = error instanceof Error ? error.name : String(record.name ?? '');
  const message = short(error instanceof Error ? error.message : String(record.message ?? ''));
  if (cursorOverflow(message)) return contextOverflowError('Cursor');
  if (name === 'NetworkError' || transportError(error)?.reconnectable) return new ProxyTransportError();
  const status = typeof record.status === 'number' ? `HTTP ${record.status}` : '';
  const code = typeof record.code === 'string' ? record.code.replace(/[^a-z_]/gi, '').slice(0, 64) : '';
  const detail = [status, code].filter(Boolean).join(', ');
  logSafe('cursor-refused', { name: name.replace(/[^A-Za-z]/g, '').slice(0, 40), status: record.status ?? null, code: code || null, retryable: record.isRetryable === true });
  if (name === 'AuthenticationError') return new CursorError(`Cursor rejected the SDK login${detail ? ` (${detail})` : ''}; sign in again`);
  if (name === 'RateLimitError') return Object.assign(new CursorError(`Cursor usage limit reached${detail ? ` (${detail})` : ''}${message ? `: ${message}` : ''}`), { rateLimited: true });
  return new CursorError(`Cursor refused the request${detail ? ` (${detail})` : ''}${message ? `: ${message}` : ''}`, record.isRetryable === true || (typeof record.status === 'number' && record.status >= 500));
}

export function assertCursorIdentity(value: unknown, options: Pick<CursorOptions, 'expectedEmail' | 'expectedUserId'>): void {
  if (!isRecord(value) || value.userEmail !== options.expectedEmail || String(value.userId) !== options.expectedUserId) throw new CursorError('Cursor authenticated account differs from the pinned identity');
}

// Account/catalog lookups have a much lower rate limit than agent inference. Validate once per
// credential and pins, share concurrent lookups, and refresh after thirty minutes. A rotated key or
// changed identity pin never reuses another account's proof. Server access policy remains decisive.
type CursorLookups = { me(): Promise<unknown>; models(): Promise<unknown> };
type CursorProfileProof = { expires: number; value: Promise<unknown[]>; cancelled: boolean };
const profileCache = new Map<string, CursorProfileProof>();
// The last verified catalog per credential. A rate-limited refresh keeps serving it (the catalog
// rarely changes) instead of failing every turn and retrying into the same per-minute limit.
const lastGoodProfile = new Map<string, { at: number; models: unknown[] }>();
const PROFILE_TTL_MS = 30 * 60_000;
const PROFILE_STALE_MS = 24 * 60 * 60_000;
export const SDK_CATALOG_ENV = 'CURSOR_SDK_LOCAL_MODEL_CATALOG_JSON';
/**
 * Hands the verified catalog to the SDK. Without it every Agent.create (one per turn, for the spare)
 * calls GET /v1/models itself, which Cursor limits to 30 a minute per key.
 */
function publishSdkCatalog(models: unknown[]): void {
  const items = models.filter(isRecord).filter(item => typeof item.id === 'string');
  if (items.length) process.env[SDK_CATALOG_ENV] = JSON.stringify(items);
}
export async function verifyCursorProfile(options: Pick<CursorOptions, 'expectedEmail' | 'expectedUserId'>, key: string, lookups: CursorLookups, signal?: AbortSignal): Promise<unknown[]> {
  signal?.throwIfAborted();
  const cacheKey = sha256(Buffer.from(key)) + '|' + options.expectedEmail + '|' + options.expectedUserId;
  const previous = profileCache.get(cacheKey);
  let entry: CursorProfileProof;
  if (previous && previous.expires > Date.now()) entry = previous;
  else {
    const value = (async () => {
      assertCursorIdentity(await lookups.me(), options);
      const models = await lookups.models();
      if (!Array.isArray(models)) throw new CursorError('Cursor returned an invalid model catalog');
      lastGoodProfile.set(cacheKey, { at: Date.now(), models });
      publishSdkCatalog(models);
      return models;
    })().catch((error: unknown) => {
      const stale = lastGoodProfile.get(cacheKey);
      if (isRecord(error) && error.rateLimited === true && stale && Date.now() - stale.at < PROFILE_STALE_MS) {
        logSafe('cursor-profile-stale', { age_s: Math.round((Date.now() - stale.at) / 1000) });
        // Retry the lookup after a minute, not on the next turn.
        entry.expires = Date.now() + 60_000;
        return stale.models;
      }
      // A cancelled lookup owner's request must not poison uncancelled waiters. Only an actual abort
      // qualifies: identity/auth/quota/backend refusals retain their original terminal behaviour,
      // even if the owner also happened to cancel before the rejection was observed.
      entry.cancelled = !!signal?.aborted && !(error instanceof BackendError)
        && (error === signal.reason || (error instanceof Error && error.name === 'AbortError'));
      if (profileCache.get(cacheKey) === entry) profileCache.delete(cacheKey);
      throw error;
    });
    entry = { expires: Date.now() + PROFILE_TTL_MS, value, cancelled: false };
    if (profileCache.size >= 32) profileCache.delete(profileCache.keys().next().value!);
    profileCache.set(cacheKey, entry);
  }
  try {
    const result = await abortable(entry.value, signal);
    signal?.throwIfAborted();
    return result;
  } catch (error) {
    signal?.throwIfAborted();
    if (entry.cancelled) return verifyCursorProfile(options, key, lookups, signal);
    throw error;
  }
}

/**
 * A finished run with the requested model and parameters. Anything else throws a named CursorError,
 * retryable only for a provider-side transient failure or a failure Cursor gave no reason for
 * (nothing has executed, so one fresh attempt is safe).
 */
export function finishedRun(result: unknown, selection: JsonRecord): JsonRecord {
  const run = isRecord(result) ? result : {};
  if (run.status !== 'finished') {
    const error = isRecord(run.error) ? run.error : {};
    const reason = typeof error.message === 'string' && error.message.trim() ? short(error.message) : undefined;
    if (reason && cursorOverflow(reason)) throw contextOverflowError('Cursor');
    const cancelled = run.status === 'cancelled';
    const transient = !cancelled && (!reason || TRANSIENT_RUN_ERROR.test(reason));
    logSafe('cursor-unfinished', { status: String(run.status ?? 'missing').slice(0, 20), code: typeof error.code === 'string' ? error.code.slice(0, 40) : null, reason_bytes: reason?.length ?? 0, transient });
    const usageLimit = !transient && typeof error.code === 'string' && error.code.startsWith('RATE_LIMITED');
    throw new CursorError(`Cursor did not finish successfully (run status ${String(run.status ?? 'missing')}${reason ? `: ${reason}` : ' with no reason from Cursor'})`, transient, usageLimit);
  }
  const params = (value: unknown) => JSON.stringify((Array.isArray(value) ? [...value] : []).sort((a, b) => String(isRecord(a) ? a.id : '').localeCompare(String(isRecord(b) ? b.id : ''))));
  if (!isRecord(run.model) || run.model.id !== selection.id || params(run.model.params) !== params(selection.params)) throw new CursorError('Cursor reported a different model or reasoning setting; request refused');
  return run;
}

/** Prompt and output tokens a Cursor usage record describes. */
function usageTokens(usage: JsonRecord | undefined): { input: number; output: number } | undefined {
  if (!usage) return undefined;
  const input = Number(usage.inputTokens ?? 0) + Number(usage.cacheReadTokens ?? 0) + Number(usage.cacheWriteTokens ?? 0), output = Number(usage.outputTokens ?? 0);
  return [input, output].every(n => Number.isSafeInteger(n) && n >= 0) ? { input, output } : undefined;
}

/** An agent with its own working directory; the SDK keeps its state and transcripts per directory. */
type Spare = { agent: SdkAgent; dir: string };
/** A Cursor run that may span several Codex turns while it waits on their tool results. */
type RunSession = {
  run: NativeRun; spare: Spare; key: string; sdkRun?: SdkRun; signature: string; historyHash: string; historyLength: number;
  lastEvent: number; done: boolean; misaddressed?: number; heldSince?: number; expiry?: ReturnType<typeof setTimeout>; ended?: Promise<void>;
  overhead: number; promptBytes: number; trimmed: boolean;
};
export type CursorBackend = SubscriptionBackend & { close(): Promise<void> };

/** Bind a continuation to the exact text and images Cursor can read. Responses metadata
 * (IDs, status, annotations, input_text vs output_text) can be reserialized by Codex. */
function historyHash(items: unknown[]): string {
  return sha256(JSON.stringify(preparePrompt({ model: '', input: items as ResponsesRequest['input'] })));
}
function sessionSignature(request: ResponsesRequest, selection: JsonRecord): string {
  return JSON.stringify({ selection, instructions: request.instructions, tools: requestTools(request), toolChoice: request.tool_choice, parallel: request.parallel_tool_calls, outputLimit: request.max_output_tokens });
}
const TOOL_RESULTS = new Set(['function_call_output', 'custom_tool_call_output', 'computer_call_output', 'tool_search_output']);
/** Cursor's project folder for a working directory, as the SDK names it. */
const projectDir = (dir: string) => join(homedir(), '.cursor', 'projects', dir.replace(/[^a-zA-Z0-9]/g, '-').replace(/-+/g, '-').replace(/^-+|-+$/g, ''));
// A router that exits (a restart, SIGTERM) cannot await cleanup, so live agents' folders go synchronously.
const liveDirs = new Set<string>();
process.once('exit', () => {
  for (const dir of liveDirs) for (const path of [dir, projectDir(dir)]) { try { rmSync(path, { recursive: true, force: true }); } catch {} }
});

class CursorRuntime {
  private readonly admission = new Admission('Cursor', positiveInt('CURSOR_MAX_ACTIVE', 8), positiveInt('PROVIDER_MAX_QUEUED', 64));
  private readonly heldRuns = new Map<string, RunSession>();
  private readonly sessions = new Set<RunSession>();
  private readonly spares = new Map<string, Promise<Spare>[]>();
  private sdkLoad?: Promise<CursorSdk>;
  /** The model the next ready agent starts with; each send names its own, so this only spares a switch. */
  private lastSelection = cursorSelection('kimi-k3');
  readonly options: Readonly<CursorOptions>;
  constructor(options: CursorOptions) { this.options = Object.freeze({ ...options }); }

  private sdk(): Promise<CursorSdk> {
    this.sdkLoad ??= (this.options.sdk ?? (() => import('@cursor/sdk') as unknown as Promise<CursorSdk>))();
    return this.sdkLoad;
  }

  async close(): Promise<void> {
    await Promise.all([...this.sessions].map(session => this.endRun(session, 'Router shutting down')));
    const spares = [...this.spares.values()].flat();
    this.spares.clear();
    await Promise.all(spares.map(spare => spare.then(value => this.dispose(value), () => {})));
  }

  /** Readies warm agents ahead of turns, so parallel or cold turns skip agent setup. Never throws. */
  prewarm(): void {
    try { this.topUpSpares(readCursorKey(this.options)); } catch {}
  }

  /** A new agent with no tools of its own; each turn chooses the model and Codex's tools when it sends. */
  private async createAgent(key: string): Promise<Spare> {
    const sdk = await this.sdk();
    const started = performance.now();
    const dir = await mkdtemp(join(this.options.cwd, 'agent-'));
    liveDirs.add(dir);
    try {
      const { agents, runs, runEvents } = new sdk.JsonlLocalAgentStore(join(dir, 'store'));
      const store = sdk.composeLocalAgentStore({ agents, checkpoints: new MemoryCheckpoints(), runs, runEvents });
      const agent = await sdk.Agent.create({
        apiKey: key, model: this.lastSelection,
        // Only the MCP group is allowed, and its only tools are Codex's: no shell, edit, read, web or
        // subagent tool exists for this agent, and its file tree is empty and in memory.
        tools: ['mcp'], disallowedTools: ['task'],
        local: { cwd: dir, settingSources: [], fs: sdk.emptyFs(), store },
      }).catch((error: unknown) => { throw cursorFailure(error); });
      logSafe('cursor-agent-created', { ms: Math.round(performance.now() - started) });
      return { agent, dir };
    } catch (error) { liveDirs.delete(dir); await rm(dir, { recursive: true, force: true }); throw error; }
  }

  private spareTarget(): number {
    return nonNegativeInt('CURSOR_SPARE_AGENTS', 2);
  }

  private dropStaleSpares(key: string): void {
    for (const stale of [...this.spares.keys()]) {
      if (stale === key) continue;
      const old = this.spares.get(stale) ?? [];
      this.spares.delete(stale);
      for (const spare of old) void spare.then(value => this.dispose(value), () => {});
    }
  }

  /** Fills the warm pool up to CURSOR_SPARE_AGENTS (default 2) for this login. */
  private topUpSpares(key: string): void {
    this.dropStaleSpares(key);
    const target = this.spareTarget();
    if (!target) return;
    let queue = this.spares.get(key);
    if (!queue) { queue = []; this.spares.set(key, queue); }
    while (queue.length < target) {
      const created = this.createAgent(key);
      queue.push(created);
      created.catch(() => {
        const current = this.spares.get(key);
        if (!current) return;
        const idx = current.indexOf(created);
        if (idx !== -1) current.splice(idx, 1);
        if (!current.length) this.spares.delete(key);
      });
    }
  }

  /** Takes the oldest ready agent and immediately tops up the warm pool in the background. */
  private async takeAgent(key: string, signal: AbortSignal): Promise<Spare> {
    this.dropStaleSpares(key);
    const queue = this.spares.get(key);
    const spare = queue?.shift() ?? this.createAgent(key);
    if (queue && !queue.length) this.spares.delete(key);
    const taken = await abortable(spare, signal).catch((error: unknown) => {
      if (signal.aborted) void spare.then(value => this.dispose(value), () => {});
      throw error;
    });
    this.topUpSpares(key);
    return taken;
  }

  private async dispose(spare: Spare): Promise<void> {
    try { spare.agent.close(); } catch {}
    await Promise.all([rm(spare.dir, { recursive: true, force: true }), rm(projectDir(spare.dir), { recursive: true, force: true })]).catch(() => logSafe('cursor-cleanup-failed', { stage: 'directory' }));
    liveDirs.delete(spare.dir);
  }

  /**
   * One Codex turn. A request that carries the results of calls a live run is holding continues that
   * run; anything else starts a fresh agent with the full history. The turn ends when the model has
   * issued its calls (they go to Codex) or the run finishes.
   */
  async run(request: ResponsesRequest, signal?: AbortSignal, sink?: OutputSink): Promise<ProxyOutput> {
    validateControls(request);
    assertCursorControls(request);
    const release = await this.admission.acquire(signal, Array.isArray(request.input) && request.input.some(item => item.call_id && this.heldRuns.has(item.call_id)) ? 1 : 0);
    try { return await this.admittedRun(request, signal, sink); } finally { release(); }
  }

  private async admittedRun(request: ResponsesRequest, signal?: AbortSignal, sink?: OutputSink): Promise<ProxyOutput> {
    const started = performance.now();
    const sanitized = sanitizeCursorInput(request.input);
    if (sanitized.dropped || sanitized.replaced) logSafe('cursor-input-sanitized', { dropped: sanitized.dropped, replaced: sanitized.replaced });
    request = { ...request, input: sanitized.input as ResponsesRequest['input'] };
    const selection = cursorSelection(request.model, request.reasoning?.effort, this.options.fastest);
    const signature = sessionSignature(request, selection);
    const controller = new AbortController();
    const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
    const idleMs = positiveInt('CURSOR_TIMEOUT_MS', 300_000);
    let session: RunSession | undefined, timedOut = false, setupMs = 0, calls = 0, success = false;
    let firstUsefulMs: number | undefined;
    if (sink) {
      const original = sink;
      sink = {
        get started() { return original.started; },
        snapshot: original.snapshot?.bind(original),
        text(delta) { if (delta) firstUsefulMs ??= performance.now() - started; original.text(delta); },
        call(call) { firstUsefulMs ??= performance.now() - started; original.call?.(call); },
        reasoning: original.reasoning?.bind(original),
      };
    }
    const continuation = this.continuation(request, signature);
    // Silence is measured from the request start until the run streams, so a hung setup is cut too.
    const idle = setInterval(() => { if (performance.now() - (session?.lastEvent ?? started) > idleMs) { timedOut = true; controller.abort(); } }, Math.min(1000, idleMs));
    try {
      const isOverflow = (error: unknown) => error instanceof BackendError && error.code === 'context_length_exceeded';
      const runFresh = async (): Promise<{ active: RunSession; step: Awaited<ReturnType<NativeRun['next']>> }> => {
        let sentBytes = 0, sentWire = 0;
        try {
          const active = await this.startRun(request, selection, signature, combined, sink, undefined, (bytes, wire) => { sentBytes = bytes; sentWire = wire; });
          session = active;
          if (!setupMs) setupMs = performance.now() - started;
          return { active, step: await active.run.next(combined) };
        } catch (error) {
          // An oversized replay is retried once, smaller: older tool text is trimmed and, through the
          // halved wire budget, images are previewed or (tool screenshots only) omitted.
          const imageHeavy = sentWire - sentBytes > MIN_TRIM_BYTES;
          if (!isOverflow(error) || sink?.started || signal?.aborted || (!imageHeavy && (!hasTrimmableToolHistory(request.input) || sentBytes <= MIN_TRIM_BYTES))) throw error;
          const target = Math.max(1, Math.floor(sentBytes * 0.6));
          const wire = Math.max(1, Math.floor(sentWire * 0.5));
          logSafe('cursor-overflow-trim', { before: sentBytes, target, wire_before: sentWire, wire });
          if (session) { await this.endRun(session, 'Cursor run exceeded context; trimming tool history'); session = undefined; }
          const active = await this.startRun(request, selection, signature, combined, sink, { trigger: target, target }, undefined, wire);
          session = active;
          return { active, step: await active.run.next(combined) };
        }
      };
      let active: RunSession;
      let step: Awaited<ReturnType<NativeRun['next']>>;
      if (continuation) {
        active = continuation.session;
        session = active;
        clearTimeout(active.expiry);
        for (const id of continuation.results.keys()) this.heldRuns.delete(id);
        active.lastEvent = performance.now();
        active.run.attach(sink);
        active.run.answer(continuation.results);
        setupMs = performance.now() - started;
        try { step = await active.run.next(combined); } catch (error) {
          // A held run keeps everything Cursor saw (its thinking, unsanitized results), so it can reach
          // Cursor's own summarization while Codex's history still fits. Replay that history in a fresh run;
          // if that still overflows with trimmable tool history, runFresh retries once trimmed.
          if (!isOverflow(error) || sink?.started || signal?.aborted) throw error;
          logSafe('cursor-overflow-replay', {});
          await this.endRun(active, 'Cursor run reached its context limit; replaying');
          session = undefined;
          ({ active, step } = await runFresh());
        }
      } else {
        ({ active, step } = await runFresh());
      }
      calls = step.calls.length;
      const rawPrompt = requestToPrompt(request);
      const estimatedInput = Math.max(estimateVisibleTokens(rawPrompt), Math.ceil((Buffer.byteLength(rawPrompt, 'utf8') + active.overhead) / CURSOR_ESTIMATE_BYTES_PER_TOKEN));
      const trimFloor = active.trimmed ? Math.ceil(modelWindow(request.model) * 0.92) : 0;
      const inputTokens = Math.max(estimatedInput, trimFloor, usageTokens(step.usage)?.input ?? 0);
      const outputTokens = Math.max(estimateVisibleTokens(step.text + JSON.stringify(step.calls)), usageTokens(step.usage)?.output ?? 0);
      const cachedTokens = typeof step.usage?.cacheReadTokens === 'number' ? step.usage.cacheReadTokens : undefined;
      const reasoningTokens = typeof step.usage?.reasoningTokens === 'number' ? step.usage.reasoningTokens : undefined;
      const output: ProxyOutput = { text: step.text, toolCalls: step.calls, usage: { inputTokens, outputTokens, totalTokens: inputTokens + outputTokens, ...(cachedTokens === undefined ? {} : { cachedTokens }), ...(reasoningTokens === undefined ? {} : { reasoningTokens }) } };
      if (step.calls.length && Array.isArray(request.input)) this.holdRun(active, request, output, signature, sink);
      else void this.endRun(active, 'Cursor turn finished');
      success = true;
      return output;
    } catch (error) {
      if (session) await this.endRun(session, 'Cursor turn failed');
      if (timedOut) throw new CursorError(`Cursor request timed out after ${Math.round(idleMs / 1000)}s without output`, true);
      throw error;
    } finally {
      clearInterval(idle);
      logSafe('cursor-turn', { model: request.model, continued: !!continuation, success, calls, setup_ms: Math.round(setupMs), elapsed_ms: Math.round(performance.now() - started), first_useful_ms: firstUsefulMs === undefined ? null : Math.round(firstUsefulMs) });
    }
  }

  /** The held run this request continues: its history is unchanged and it answers exactly the held calls. */
  private continuation(request: ResponsesRequest, signature: string): { session: RunSession; results: Map<string, ToolResult> } | undefined {
    if (!Array.isArray(request.input)) return undefined;
    let session: RunSession | undefined;
    for (let index = request.input.length - 1; index >= 0 && !session; index--) {
      const callId = request.input[index]?.call_id;
      if (callId) session = this.heldRuns.get(callId);
    }
    // A fresh turn (no tool results) is not a miss; only results whose run is gone are worth logging.
    if (!session) { if (request.input.some(item => TOOL_RESULTS.has(item.type ?? ''))) logSafe('cursor-continuation-miss', { reason: 'no-held-call' }); return undefined; }
    // A rotated or unreadable credential never continues a run started under another login.
    let key: string | undefined;
    try { key = readCursorKey(this.options); } catch (error) { void this.endRun(session, 'The Cursor credential changed'); throw error; }
    const pending = session.run.pending();
    const suffix = request.input.slice(session.historyLength);
    const answers = suffix.every(item => TOOL_RESULTS.has(item.type ?? '') && item.type !== 'tool_search_output' && pending.includes(item.call_id ?? ''));
    const matches = key === session.key && session.signature === signature && suffix.length > 0 && answers && pending.every(id => suffix.some(item => item.call_id === id))
      && historyHash(request.input.slice(0, session.historyLength)) === session.historyHash;
    if (!matches) {
      // A changed history, a tool search (new tools) or a user message mid-run: replay instead.
      logSafe('cursor-replay', { signature: session.signature === signature, answers, reason: key !== session.key ? 'credential' : session.signature !== signature ? 'signature' : !answers ? 'results-or-interjection' : 'history' });
      void this.endRun(session, 'The conversation changed; this run was replaced');
      return undefined;
    }
    const results = new Map(suffix.map(item => [item.call_id!, toolResult(item)]));
    // A single parallel batch can also exceed the append cap. Replay the completed calls
    // and their results through the same fitter before answering any SDK callback.
    let bytes = 0;
    for (const result of results.values()) {
      bytes += 32;
      for (const part of result.content) {
        bytes += part.type === 'image' ? part.data.length + 64 : Buffer.byteLength(JSON.stringify(part));
      }
    }
    if (bytes > APPEND_BUDGET) {
      void this.endRun(session, 'Tool results need a bounded replay');
      return undefined;
    }
    return { session, results };
  }

  private async startRun(request: ResponsesRequest, selection: JsonRecord, signature: string, signal: AbortSignal, sink: OutputSink | undefined, textLimits?: TextLimits, onPrepared?: (promptBytes: number, wireBytes: number) => void, wireLimit = APPEND_BUDGET): Promise<RunSession> {
    await this.reclaimHeld();
    const key = readCursorKey(this.options);
    const sdk = await this.sdk();
    const lookups = { me: () => sdk.Cursor.me({ apiKey: key }).catch((error: unknown) => { throw cursorFailure(error); }), models: () => sdk.Cursor.models.list({ apiKey: key }).catch((error: unknown) => { throw cursorFailure(error); }) };
    this.lastSelection = selection;
    // The identity check (usually cached) and the agent run side by side; a failed check closes the agent.
    const [proof, taken] = await Promise.allSettled([verifyCursorProfile(this.options, key, lookups, signal), this.takeAgent(key, signal)]);
    if (proof.status === 'rejected' || taken.status === 'rejected') {
      if (taken.status === 'fulfilled') await this.dispose(taken.value);
      throw proof.status === 'rejected' ? proof.reason : (taken as PromiseRejectedResult).reason;
    }
    const [models, spare] = [proof.value, taken.value];
    let session: RunSession | undefined;
    try {
      const discovered = models.find(item => isRecord(item) && item.id === request.model);
      if (!isRecord(discovered) || !Array.isArray(discovered.parameters)) throw new CursorError('Requested model is unavailable on the pinned Cursor account');
      const definitions = discovered.parameters;
      if ((selection.params as Array<{ id: string; value: string }>).some(param => !definitions.some(def => isRecord(def) && def.id === param.id && Array.isArray(def.values) && def.values.some(v => isRecord(v) && v.value === param.value)))) throw new CursorError('Requested Cursor parameters are unavailable');
      // Cursor has no way to forbid calls, so a turn that allows none gets no tools.
      const tools = functionTools(request.tool_choice === 'none' ? [] : toolDescriptors(requestTools(request)));
      const run = new NativeRun(tools.byKey, nonNegativeInt('CURSOR_TOOL_SETTLE_MS', 25));
      // Attached before the send, so the first thinking reaches Codex too.
      run.attach(sink);
      session = { run, spare, key, signature, historyHash: '', historyLength: 0, lastEvent: performance.now(), done: false, overhead: 0, promptBytes: 0, trimmed: false };
      this.sessions.add(session);
      const customTools = Object.fromEntries(Object.entries(tools.definitions).map(([name, tool]) => [name, {
        description: tool.description, inputSchema: tool.inputSchema, execute: (args: unknown) => run.call(name, args),
      }]));
      const rules = nativeRules(rawInputTools(tools.byKey), request.parallel_tool_calls === false);
      const list = nativeToolList(tools.definitions);
      const reminder = 'Use real MCP tool calls for actions. Never print serialized tool calls or CallDynamicTool markup as assistant text; printed markup does not execute a tool.';
      const overhead = Buffer.byteLength(JSON.stringify([rules, list, reminder, tools.definitions]));
      const wireBudget = Math.max(1, Math.min(APPEND_BUDGET, wireLimit) - overhead);
      const prepared = await cursorPrompt(request, wireBudget, signal, textLimits ?? textLimitsFor(request.model, overhead, wireBudget));
      session.overhead = overhead;
      session.promptBytes = Buffer.byteLength(prepared.prompt, 'utf8');
      session.trimmed = prepared.trimmed;
      const wireBytes = overhead + Buffer.byteLength(JSON.stringify(prepared.prompt)) + prepared.images.reduce((sum, image) => sum + image.source.data.length + 64, 0);
      onPrepared?.(session.promptBytes, wireBytes);
      if (prepared.images.length) logSafe('cursor-wire', { bytes: wireBytes, images: prepared.images.length });
      const images = prepared.images.map(image => ({ data: image.source.data, mimeType: image.source.media_type }));
      if (images.length) logSafe('cursor-images-attached', { count: images.length });
      const text = [rules, list, prepared.prompt, reminder].filter(Boolean).join('\n\n');
      const current = session;
      const onDelta = ({ update }: { update: unknown }) => {
        if (current.ended || signal.aborted) return;
        current.lastEvent = performance.now();
        if (!isRecord(update)) return;
        if (update.type === 'text-delta' && typeof update.text === 'string') run.appendText(update.text);
        else if (update.type === 'thinking-delta' && typeof update.text === 'string') run.appendReasoning(update.text);
        else if (update.type === 'tool-call-started' && !isCodexTool(update.toolCall)) {
          // A Codex tool named like an MCP server (`mcp__x`) can be called on that imaginary server. No such
          // server exists for this agent, so nothing runs and Cursor tells the model; let it correct itself.
          if (misaddressedCodexTool(update.toolCall, tools.byKey) && (current.misaddressed = (current.misaddressed ?? 0) + 1) <= MISADDRESSED_LIMIT) { logSafe('cursor-tool-misaddressed', { count: current.misaddressed }); return; }
          logNativeAction('delta', update.toolCall);
          run.fail(new CursorError('Cursor attempted a native action; it was stopped and no Codex actions were returned'));
        }
        else if (update.type === 'summary-started') run.fail(contextOverflowError('Cursor'));
      };
      signal.throwIfAborted();
      const sending = spare.agent.send(images.length ? { text, images } : text, { model: selection, local: { customTools }, onDelta })
        .then(async sdkRun => {
          current.sdkRun = sdkRun;
          // The SDK cannot accept an AbortSignal. Own late results even after this waiter left.
          if (signal.aborted || current.ended) { await this.cancelRun(sdkRun); throw signal.reason ?? new DOMException('Cursor turn ended', 'AbortError'); }
          return sdkRun;
        }).catch((error: unknown) => { if (signal.aborted) throw signal.reason; throw cursorFailure(error); });
      current.sdkRun = await abortable(sending, signal);
      void this.readRun(current, selection);
      return current;
    } catch (error) {
      if (session) await this.endRun(session, 'Cursor turn failed');
      else await this.dispose(spare);
      throw error;
    }
  }

  /** Watches a run's messages for anything but Codex's tools, records usage, and settles its result. */
  private async readRun(session: RunSession, selection: JsonRecord): Promise<void> {
    const { run } = session;
    try {
      for await (const message of session.sdkRun!.stream()) {
        session.lastEvent = performance.now();
        if (!isRecord(message)) continue;
        if (message.type === 'tool_call' && !(message.name === 'mcp' && isRecord(message.args) && message.args.providerIdentifier === CUSTOM_TOOLS_PROVIDER)) {
          if (message.name === 'mcp' && misaddressedCodexTool({ type: 'mcp', args: message.args }, run.byKey) && (session.misaddressed ?? 0) <= MISADDRESSED_LIMIT) continue;
          logNativeAction('stream', message);
          throw new CursorError('Cursor attempted a native action; it was stopped and no Codex actions were returned');
        }
        // Cursor summarizes its own context only near the model's limit: Codex compacts instead.
        if (message.type === 'summary') throw contextOverflowError('Cursor');
        if (message.type === 'task') throw new CursorError('Cursor attempted a subagent; it was stopped and no Codex actions were returned');
        if (message.type === 'usage' && isRecord(message.usage)) run.usage = message.usage;
      }
      const result = finishedRun(await session.sdkRun!.wait(), selection);
      if (isRecord(result.usage) && !run.usage) run.usage = result.usage;
      session.done = true;
      run.finish();
    } catch (error) {
      session.done = true;
      run.fail(cursorFailure(error));
    }
  }

  /** Keeps the run until Codex returns these calls' results, or the session expires. */
  private holdRun(session: RunSession, request: ResponsesRequest, output: ProxyOutput, signature: string, sink?: OutputSink): void {
    // Streaming may interleave text/calls. Reconstructing all text before all calls changes both
    // the prefix and item count. Use the client-visible sequence, sanitized just like the next input.
    const rendered = sink?.snapshot?.() ?? responseObject(request, output).output;
    const prior = sanitizeCursorInput([...(request.input as unknown[]), ...rendered]).input as unknown[];
    session.signature = signature;
    session.historyHash = historyHash(prior);
    session.historyLength = prior.length;
    session.heldSince = Date.now();
    for (const call of output.toolCalls) if (call.callId) this.heldRuns.set(call.callId, session);
    void this.reclaimHeld(0);
    session.expiry = setTimeout(() => void this.endRun(session, 'Codex did not return the tool results in time'), positiveInt('CURSOR_SESSION_IDLE_MS', 900_000));
    session.expiry.unref?.();
  }

  /** Held runs wait on Codex; past the cap, the one waiting longest is ended and replays if continued. */
  private async reclaimHeld(incoming = 1): Promise<void> {
    const held = [...new Set(this.heldRuns.values())].filter(session => session.heldSince !== undefined && !session.ended);
    if (held.length + incoming <= positiveInt('CURSOR_MAX_HELD_RUNS', 16)) return;
    const oldest = held.reduce((a, b) => (a.heldSince! <= b.heldSince! ? a : b));
    logSafe('cursor-reclaimed', { held: held.length, held_ms: Date.now() - oldest.heldSince! });
    await this.endRun(oldest, 'Too many Cursor runs were waiting on Codex; this run will be replayed if continued');
  }

  /** Ends a run: held callbacks are released, an unfinished run is cancelled, the agent is closed. */
  private async cancelRun(run: SdkRun): Promise<void> {
    try { await abortable(Promise.resolve().then(() => run.cancel()), AbortSignal.timeout(positiveInt('CURSOR_CLEANUP_TIMEOUT_MS', 2000))); }
    catch { logSafe('cursor-cleanup-failed', { stage: 'cancel' }); }
  }

  private endRun(session: RunSession, reason: string): Promise<void> {
    if (session.ended) return session.ended;
    clearTimeout(session.expiry);
    for (const [callId, owner] of this.heldRuns) if (owner === session) this.heldRuns.delete(callId);
    session.run.close(reason);
    session.ended = (async () => {
      try { if (!session.done && session.sdkRun) await this.cancelRun(session.sdkRun); }
      finally { await this.dispose(session.spare); this.sessions.delete(session); }
    })();
    return session.ended;
  }
}

/** How many times one run may aim a Codex tool at a server that does not exist before the turn fails. */
const MISADDRESSED_LIMIT = 3;

/**
 * An MCP call that names one of this turn's Codex tools but not the custom-tools server, typically a
 * `mcp__server.tool` name split into server and tool. The agent has no other MCP server, so the call
 * cannot run anything.
 */
export function misaddressedCodexTool(call: unknown, byKey: ReadonlyMap<string, { proxyName: string }>): boolean {
  if (!isRecord(call) || call.type !== 'mcp' || !isRecord(call.args)) return false;
  const { providerIdentifier: provider, toolName } = call.args;
  if (typeof provider !== 'string' || typeof toolName !== 'string' || provider === CUSTOM_TOOLS_PROVIDER) return false;
  if (byKey.has(toolName)) return true;
  for (const descriptor of byKey.values()) if (descriptor.proxyName === toolName || descriptor.proxyName === `${provider}.${toolName}`) return true;
  return false;
}

/** Which Cursor-owned tool a model reached for: tool and provider names only, never arguments. */
function logNativeAction(source: string, call: unknown): void {
  const record = isRecord(call) ? call : {}, args = isRecord(record.args) ? record.args : {};
  const label = (value: unknown) => typeof value === 'string' ? value.replace(/[^A-Za-z0-9_.-]/g, '').slice(0, 48) : null;
  logSafe('cursor-native-action', { source, tool: label(record.type) ?? label(record.name), provider: label(args.providerIdentifier), name: label(args.toolName) ?? label(args.name), keys: Object.keys(args).slice(0, 8).join(',').slice(0, 96) });
}

/** A tool call aimed at Codex's tools: the SDK's custom-tools MCP provider, and nothing else. */
function isCodexTool(call: unknown): boolean {
  return isRecord(call) && call.type === 'mcp' && isRecord(call.args) && call.args.providerIdentifier === CUSTOM_TOOLS_PROVIDER;
}

export function createCursorBackend(options: CursorOptions): CursorBackend {
  if (![options.authFile, options.cwd].every(isAbsolute) || !/^[a-z][a-z0-9-]*$/.test(options.prefix) || ['gpt', 'grok', 'claude'].includes(options.prefix) || !options.expectedEmail || !options.expectedUserId) throw new Error('Cursor requires absolute paths, account identity and a model namespace');
  const exposed = Object.keys(CURSOR_MODELS) as CursorModel[];
  const runtime = new CursorRuntime(options);
  return {
    name: `Cursor (${options.label})`, reservedPrefix: `${options.prefix}-`,
    models: Object.fromEntries(exposed.map(model => [`${options.prefix}-${model}`, model])),
    catalog: exposed.map(model => ({ slug: `${options.prefix}-${model}`, displayName: `${CURSOR_MODELS[model].name} (${options.label})`, description: 'Your subscription through Cursor; Codex executes tools.', efforts: CURSOR_MODELS[model].efforts, defaultEffort: 'high', inputModalities: CURSOR_MODELS[model].vision ? ['text', 'image'] : ['text'], contextWindow: CURSOR_MODELS[model].window })),
    assertRequestControls: assertCursorControls,
    // Transient provider failures (an errored run, a dropped stream) get one fresh attempt.
    run: (request, signal, sink) => retryOnce('Cursor', signal, () => runtime.run(request, signal, sink), sink),
    prewarm: () => runtime.prewarm(),
    close: () => runtime.close(),
  };
}

export function configuredCursorBackend(env: Readonly<Record<string, string | undefined>> = process.env): CursorBackend | undefined {
  if (!env.CURSOR_AUTH_FILE) return undefined;
  return createCursorBackend({ authFile: env.CURSOR_AUTH_FILE, cwd: env.CURSOR_CWD ?? '', expectedEmail: env.CURSOR_EXPECTED_EMAIL ?? '', expectedUserId: env.CURSOR_EXPECTED_USER_ID ?? '', prefix: env.CURSOR_MODEL_PREFIX || 'cursor', label: env.CURSOR_LABEL || 'Cursor', fastest: env.CURSOR_SPEED_POLICY === 'fastest' });
}

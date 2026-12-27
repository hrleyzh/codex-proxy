import { isRecord, type JsonRecord } from '../json';
import { logSafe } from '../log';
import { codexToolCall, functionTools, HISTORY_CALL_TYPES, HISTORY_OUTPUT_TYPES, historyCallArguments, historyToolName, keyLookup } from '../protocol/native-tools';
import { imageUrl, isImagePart, requestTools, toolDescriptors, type ToolDescriptor } from '../protocol/prompt';
import { sseEvents } from '../protocol/stream';
import { idleDeadline, watchBody } from '../protocol/idle';
import type { ProxyOutput, ResponsesRequest, StreamEvent, OutputSink, ToolCall } from '../protocol/types';
import { ProxyTransportError } from '../transport';
import { CONTEXT_OVERFLOW_TEXT, contextOverflowError, estimateVisibleTokens } from './contract';

/**
 * The provider's encrypted reasoning for the calls it made, put back in front of those calls when the history
 * returns, so a tool loop keeps its train of thought. Codex never sees it, and other models never get it.
 */
export class ReasoningReplay {
  private readonly byCall = new Map<string, unknown[]>();
  remember(callId: string, items: unknown[]): void {
    this.byCall.delete(callId);
    this.byCall.set(callId, items);
    while (this.byCall.size > 512) this.byCall.delete(this.byCall.keys().next().value!);
  }
  before(callId: string | undefined): unknown[] { return (callId && this.byCall.get(callId)) || []; }
}

const TEXT_PARTS = new Set(['input_text', 'output_text', 'text']);

/** An image part the provider can read (inline data or a web URL); anything else becomes a short note. */
function imagePart(value: JsonRecord, legacy: boolean): JsonRecord {
  const url = imageUrl(value, legacy);
  return url && /^(data:image\/|https:\/\/)/.test(url) ? { type: 'input_image', image_url: url } : { type: 'input_text', text: '[image omitted: only inline or web images can be shown]' };
}

/** Message or tool-output content as Responses parts: text and images keep their kind, anything else is JSON text. */
function parts(value: unknown, textType: 'input_text' | 'output_text', legacy = false): JsonRecord[] {
  if (typeof value === 'string') return value ? [{ type: textType, text: value }] : [];
  if (Array.isArray(value)) return value.flatMap(part => parts(part, textType, legacy));
  if (!isRecord(value)) return value === undefined || value === null ? [] : [{ type: textType, text: JSON.stringify(value) }];
  if (isImagePart(value, legacy)) return [imagePart(value, legacy)];
  if (TEXT_PARTS.has(String(value.type)) && typeof value.text === 'string') return value.text ? [{ type: textType, text: value.text }] : [];
  if (value.type === 'encrypted_content') return [{ type: textType, text: '[encrypted content from a GPT agent; unreadable here]' }];
  return [{ type: textType, text: JSON.stringify(value) }];
}

/** Codex's history as Responses input items. Calls use the flattened tool names the request declares. */
function responsesInput(request: ResponsesRequest, keyFor: (name: string) => string, replay?: ReasoningReplay): unknown[] {
  if (typeof request.input === 'string') return [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: request.input }] }];
  const input: unknown[] = [];
  for (const item of request.input) {
    const type = item.type ?? 'message';
    if (HISTORY_CALL_TYPES.has(type)) {
      input.push(...(replay?.before(item.call_id) ?? []));
      input.push({ type: 'function_call', call_id: item.call_id, name: keyFor(historyToolName(item)), arguments: historyCallArguments(item) });
    } else if (HISTORY_OUTPUT_TYPES.has(type)) {
      const output = type === 'tool_search_output' ? [{ type: 'input_text', text: JSON.stringify(item.tools ?? []) }] : parts(item.output, 'input_text', type === 'computer_call_output');
      // Plain text stays a string; text with images stays a part list, which the provider shows the model as an image.
      input.push({ type: 'function_call_output', call_id: item.call_id, output: output.every(part => part.type === 'input_text') ? output.map(part => part.text).join('\n') : output });
    } else if (type === 'agent_message') {
      const text = parts(item.content, 'input_text').map(part => part.text ?? '').join('\n');
      input.push({ type: 'message', role: 'user', content: [{ type: 'input_text', text: `<agent_message author=${JSON.stringify(item.author ?? 'unknown')} recipient=${JSON.stringify(item.recipient ?? 'unknown')}>\n${text}\n</agent_message>` }] });
    } else if (type === 'message') {
      const role = item.role === 'assistant' || item.role === 'developer' || item.role === 'system' ? item.role : 'user';
      const content = parts(item.content, role === 'assistant' ? 'output_text' : 'input_text');
      if (content.length) input.push({ type: 'message', role, content });
    } else if (type !== 'reasoning' && !item.encrypted_content) {
      // Reasoning and other encrypted items belong to another provider; anything else readable stays as text.
      input.push({ type: 'message', role: 'user', content: [{ type: 'input_text', text: JSON.stringify(item) }] });
    }
  }
  return input;
}

function toolChoice(choice: unknown, keyFor: (name: string) => string): unknown {
  if (choice === 'auto' || choice === 'none' || choice === 'required') return choice;
  if (isRecord(choice) && typeof choice.name === 'string') return { type: 'function', name: keyFor(choice.namespace ? `${String(choice.namespace)}.${choice.name}` : choice.name) };
  return undefined;
}

type Prepared = { body: JsonRecord; byKey: Map<string, ToolDescriptor> };

function responsesRequest(request: ResponsesRequest, replay: ReasoningReplay, openai: boolean): Prepared {
  const { definitions, byKey } = functionTools(toolDescriptors(requestTools(request)));
  const keyFor = keyLookup(byKey);
  const tools = Object.entries(definitions).map(([name, tool]) => ({ type: 'function', name, description: tool.description, parameters: tool.inputSchema, ...(openai ? { strict: false } : {}) }));
  const extra = request as ResponsesRequest & JsonRecord;
  return {
    byKey,
    body: {
      model: request.model,
      ...(openai ? { include: ['reasoning.encrypted_content'] } : {}),
      instructions: request.instructions,
      input: responsesInput(request, keyFor, replay),
      ...(tools.length ? { tools, tool_choice: toolChoice(request.tool_choice, keyFor), parallel_tool_calls: request.parallel_tool_calls ?? true } : {}),
      // `summary` makes the provider stream a readable summary of the model’s thinking, which Codex shows as it thinks.
      reasoning: { effort: request.reasoning?.effort ?? 'high', summary: 'auto' },
      max_output_tokens: request.max_output_tokens,
      text: request.text,
      // Codex's per-thread key; the provider caches the shared prefix under it.
      prompt_cache_key: typeof extra.prompt_cache_key === 'string' ? extra.prompt_cache_key : undefined,
      stream: true,
      store: false,
    },
  };
}

/** Provider reply as Codex output: text, and calls named and shaped as the Codex tools they stand for. */
function responsesOutput(output: unknown[], byKey: Map<string, ToolDescriptor>): { text: string; toolCalls: ToolCall[]; reasoning: unknown[] } {
  let text = '';
  const toolCalls: ToolCall[] = [];
  const reasoning: unknown[] = [];
  for (const item of output) {
    if (!isRecord(item)) continue;
    if (item.type === 'reasoning') reasoning.push(item);
    if (item.type === 'message' && Array.isArray(item.content)) {
      for (const part of item.content) if (isRecord(part) && typeof part.text === 'string') text += part.text;
    }
    if (item.type !== 'function_call' || typeof item.name !== 'string') continue;
    toolCalls.push(codexToolCall(byKey, item.name, typeof item.arguments === 'string' ? item.arguments : JSON.stringify(item.arguments ?? {}), typeof item.call_id === 'string' ? item.call_id : undefined));
  }
  return { text, toolCalls, reasoning };
}

// Each account owns its replay cache and transport. Never share credentials or reasoning across them.
export async function responsesTurn(
  request: ResponsesRequest, signal: AbortSignal | undefined, sink: OutputSink | undefined,
  replay: ReasoningReplay, provider: string, eventName: string, timeoutMs: number,
  open: (body: string, signal: AbortSignal) => Promise<Response>, streamError: (detail: string) => Error,
): Promise<ProxyOutput> {
  const started = performance.now();
  const { body, byKey } = responsesRequest(request, replay, provider === 'openai');
  // Bound silence, like native Codex's stream idle timeout; every chunk restarts the window.
  const idle = idleDeadline(signal ?? new AbortController().signal, timeoutMs, 'Responses stream idle');
  let firstEventMs = 0, firstUsefulMs: number | undefined, completed: JsonRecord | undefined, failed: StreamEvent | undefined;
  try {
    const response = await open(JSON.stringify(body), idle.signal);
    if (!response.body) throw new ProxyTransportError();
    const watched = watchBody(response, idle);
    await sseEvents(watched, event => {
      firstEventMs ||= performance.now() - started;
      if (event.type === 'response.output_text.delta' && typeof event.delta === 'string') { firstUsefulMs ??= performance.now() - started; sink?.text(event.delta); }
      if (event.type === 'response.reasoning_summary_text.delta' && typeof event.delta === 'string') sink?.reasoning?.(event.delta);
      // A finished call goes to Codex now, so it starts running while the model writes the next one.
      if (event.type === 'response.output_item.done' && isRecord(event.item) && event.item.type === 'function_call') {
        const call = responsesOutput([event.item], byKey).toolCalls[0];
        if (call) { firstUsefulMs ??= performance.now() - started; sink?.call?.(call); }
      }
      if ((event.type === 'response.completed' || event.type === 'response.incomplete') && isRecord(event.response)) completed = event.response;
      if (event.type === 'response.failed' || event.type === 'error') failed = event;
    });
  } finally { idle.done(); }
  if (failed) {
    const error = isRecord(failed.error) ? failed.error : isRecord(failed.response) && isRecord(failed.response.error) ? failed.response.error : {};
    const detail = String(error.message ?? '').slice(0, 300);
    if (CONTEXT_OVERFLOW_TEXT.test(detail)) throw contextOverflowError(provider);
    // The transport owner decides whether retry is safe.
    throw streamError(detail);
  }
  // Never report success for a truncated stream.
  if (!completed) throw new ProxyTransportError();
  const { text, toolCalls, reasoning } = responsesOutput(Array.isArray(completed.output) ? completed.output : [], byKey);
  if (reasoning.length && toolCalls[0]?.callId) replay.remember(toolCalls[0].callId, reasoning);
  const usage = isRecord(completed.usage) ? completed.usage : {};
  const inputTokens = typeof usage.input_tokens === 'number' ? usage.input_tokens : estimateVisibleTokens(JSON.stringify(body.input));
  const outputTokens = typeof usage.output_tokens === 'number' ? usage.output_tokens : estimateVisibleTokens(text + JSON.stringify(toolCalls));
  const cached = isRecord(usage.input_tokens_details) && typeof usage.input_tokens_details.cached_tokens === 'number' ? usage.input_tokens_details.cached_tokens : 0;
  logSafe(eventName, { ms: Math.round(performance.now() - started), first_event_ms: Math.round(firstEventMs), first_useful_ms: firstUsefulMs === undefined ? null : Math.round(firstUsefulMs), calls: toolCalls.length, input_tokens: inputTokens, cached_tokens: cached, status: String(completed.status ?? '') });
  const incomplete = completed.status === 'incomplete';
  const detail = isRecord(completed.incomplete_details) ? completed.incomplete_details : {};
  const outputDetails = isRecord(usage.output_tokens_details) ? usage.output_tokens_details : {};
  return { text, toolCalls, ...(incomplete ? { status: 'incomplete' as const, incompleteReason: typeof detail.reason === 'string' ? detail.reason : 'max_output_tokens' } : {}), usage: { inputTokens, outputTokens, totalTokens: inputTokens + outputTokens, cachedTokens: cached, ...(typeof outputDetails.reasoning_tokens === 'number' ? { reasoningTokens: outputDetails.reasoning_tokens } : {}) } };
}

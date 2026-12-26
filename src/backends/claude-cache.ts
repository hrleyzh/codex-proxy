// Compare what the provider actually saw, after tool mapping, image fitting and thinking replay.
// Fingerprints are process-local diagnostics only. Never use them to decide what to send or log them.
import { isRecord, type JsonRecord } from '../json';

type Block = { kind: string; role: 'user' | 'assistant'; hash: bigint };
type Snapshot = {
  account: symbol; started: number; input: number; model: unknown;
  tools: bigint; system: bigint; settings: bigint; blocks: Block[]; checkpoint?: number;
};
const fingerprint = (value: unknown) => Bun.hash.xxHash64(JSON.stringify(value) ?? '');
const kinds = new Set(['text', 'image', 'tool_use', 'tool_result', 'thinking', 'redacted_thinking']);

function describe(body: JsonRecord, account: symbol, started: number, input: number): Snapshot | undefined {
  if (!Array.isArray(body.messages)) return;
  const blocks: Block[] = [];
  let firstMarker: number | undefined;
  for (const turn of body.messages) {
    if (!isRecord(turn) || (turn.role !== 'user' && turn.role !== 'assistant') || !Array.isArray(turn.content)) return;
    for (const part of turn.content) {
      if (!isRecord(part) || blocks.length >= 4096) return;
      // The final cache marker moves forward as new turns arrive. It is not prompt content.
      const { cache_control, ...content } = part;
      if (cache_control) firstMarker ??= blocks.length + 1;
      const kind = typeof part.type === 'string' && kinds.has(part.type) ? part.type : 'other';
      blocks.push({ kind, role: turn.role, hash: fingerprint(content) });
    }
  }
  return { account, started, input, model: body.model, blocks,
    checkpoint: firstMarker === blocks.length ? undefined : firstMarker,
    tools: fingerprint(body.tools), system: fingerprint(body.system),
    settings: fingerprint([body.tool_choice, body.thinking, body.output_config, body.speed]) };
}

function compare(previous: Snapshot, current: Snapshot) {
  if (previous.model !== current.model) return { prefix: 'model' };
  if (previous.tools !== current.tools) return { prefix: 'tools' };
  if (previous.system !== current.system) return { prefix: 'system' };
  const before = previous.blocks, after = current.blocks;
  for (let i = 0; i < before.length; i++) {
    const a = before[i]!, b = after[i];
    if (!b || a.hash !== b.hash || a.role !== b.role)
      return { prefix: 'history', common_blocks: i, old_kind: a.kind, new_kind: b?.kind ?? 'end', old_role: a.role, new_role: b?.role ?? 'end' };
  }
  return { prefix: 'matched', common_blocks: before.length, added_blocks: after.length - before.length };
}

export class ClaudeCacheTrace {
  private readonly recent = new Map<bigint, Snapshot>();

  private blockCount = 0;

  private forget(id: bigint): void {
    this.blockCount -= this.recent.get(id)?.blocks.length ?? 0;
    this.recent.delete(id);
  }

  // Commit only completed requests. A late parallel result must not replace a newer baseline.
  record(key: unknown, account: symbol, body: JsonRecord, started: number, input: number): JsonRecord {
    if (typeof key !== 'string' || !key) return { prefix: 'unkeyed' };
    const id = Bun.hash.xxHash64(key);
    const previous = this.recent.get(id);
    if (previous && started <= previous.started) return { prefix: 'out_of_order' };
    // An unexpected provider shape must never fail a successful turn.
    let current: Snapshot | undefined;
    try { current = describe(body, account, started, input); } catch { current = undefined; }
    this.forget(id);
    if (!current) return { prefix: 'untracked' };
    while (this.recent.size >= 128 || this.blockCount + current.blocks.length > 65_536)
      this.forget(this.recent.keys().next().value!);
    this.blockCount += current.blocks.length;
    this.recent.set(id, current);
    const marker = current.checkpoint ? { checkpoint_blocks: current.checkpoint } : {};
    if (!previous) return { prefix: 'first', ...marker };
    return { ...compare(previous, current), ...marker,
      ...(current.checkpoint ? { same_checkpoint: current.checkpoint === previous.checkpoint } : {}),
      previous_input: previous.input, gap_ms: Math.round(started - previous.started),
      account_changed: previous.account !== current.account, settings_changed: previous.settings !== current.settings };
  }
}

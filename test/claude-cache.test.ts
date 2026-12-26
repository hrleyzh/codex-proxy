import { expect, test } from 'bun:test';
import { ClaudeCacheTrace } from '../src/backends/claude-cache';
import type { JsonRecord } from '../src/json';

const account = Symbol();
const text = { type: 'text', text: 'private message' };
const thinking = { type: 'thinking', signature: 'private signature' };
const call = { type: 'tool_use', id: 'private call', input: { query: 'private value' } };
const marked = { ...text, cache_control: { type: 'ephemeral' } };
const body = (content: JsonRecord[], extra: JsonRecord = {}) => ({
  model: 'opus', tools: [{ name: 'private tool' }], system: ['private instructions'],
  messages: [{ role: 'assistant', content }], ...extra,
});

test('moving the last breakpoint preserves the entire prior prefix without logging values or identifiers', () => {
  const trace = new ClaudeCacheTrace();
  const key = 'private key';
  expect(trace.record(key, account, body([marked]), 10, 50000)).toEqual({ prefix: 'first' });
  expect(trace.record(key, account, body([text, call]), 20, 52000)).toEqual({
    prefix: 'matched', common_blocks: 1, added_blocks: 1,
    previous_input: 50000, gap_ms: 10, account_changed: false, settings_changed: false,
  });
  expect(trace.record(key, Symbol(), body([text, thinking, call], { tool_choice: 'none' }), 35, 53000)).toEqual({
    prefix: 'history', common_blocks: 1, old_kind: 'tool_use', new_kind: 'thinking', old_role: 'assistant', new_role: 'assistant',
    previous_input: 52000, gap_ms: 15, account_changed: true, settings_changed: true,
  });
  expect(trace.record(key, account, body([text, call]), 40, 54000)).toMatchObject({ old_kind: 'thinking', new_kind: 'tool_use' });
});

test('model, tools, system, role, changed tool arguments and shorter history are distinguished', () => {
  for (const [prefix, next] of [
    ['model', body([call], { model: 'sonnet' })],
    ['tools', body([call], { tools: [{ name: 'another' }] })],
    ['system', body([call], { system: ['other'] })],
    ['history', body([{ ...call, input: { query: 'different' } }])],
    ['history', body([call], { messages: [{ role: 'user', content: [call] }] })],
    ['history', body([])],
  ] as const) {
    const trace = new ClaudeCacheTrace();
    trace.record('a', account, body([call]), 10, 800);
    expect(trace.record('a', account, next, 20, 900).prefix).toBe(prefix);
  }
});

test('unkeyed, stale, oversized and unrelated turns cannot pollute a comparison', () => {
  const trace = new ClaudeCacheTrace();
  const record = (key: string, start: number, content = [text]) => trace.record(key, account, body(content), start, 1);
  expect(record('', 1).prefix).toBe('unkeyed');
  expect(record('first', 5).prefix).toBe('first');
  expect(record('second', 6).prefix).toBe('first');
  expect(record('first', 4, []).prefix).toBe('out_of_order');
  expect(record('first', 8).prefix).toBe('matched');
  expect(record('first', 9, Array(4097).fill(text)).prefix).toBe('untracked');
  expect(record('first', 10).prefix).toBe('first');
  for (let i = 0; i < 128; i++) record(String(i), i);
  expect(record('first', 11).prefix).toBe('first');
});

test('a few very large histories cannot exhaust the block budget or pin stale comparisons', () => {
  const trace = new ClaudeCacheTrace();
  const long = body(Array(4096).fill(text));
  for (let i = 0; i <= 16; i++) trace.record(String(i), account, long, i, 100000);
  expect(trace.record('1', account, long, 17, 100000).prefix).toBe('matched');
  expect(trace.record('0', account, long, 18, 100000).prefix).toBe('first');
});

test('the intermediate marker is a position only and never hides changed content', () => {
  const trace = new ClaudeCacheTrace();
  const first = trace.record('thread', account, body([text, marked, text, marked]), 10, 5000);
  expect(first).toMatchObject({ checkpoint_blocks: 2 });
  const edited = trace.record('thread', account, body([text, marked, call, marked]), 20, 5000);
  expect(edited).toMatchObject({ prefix: 'history', common_blocks: 2, checkpoint_blocks: 2, same_checkpoint: true });
  const moved = trace.record('thread', account, body([marked, text, call, marked]), 30, 5000);
  expect(moved).toMatchObject({ prefix: 'matched', checkpoint_blocks: 1, same_checkpoint: false });
  expect(JSON.stringify([first, edited, moved])).not.toContain('private');
});

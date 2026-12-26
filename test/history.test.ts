import { expect, test } from 'bun:test';
import { HistoryCache, HistoryMiss } from '../src/router/history';
import type { ResponseInputItem } from '../src/protocol/types';

test('incremental histories charge shared immutable items once, including across replacement and eviction', () => {
  const cache = new HistoryCache({ maxBytes: 20_000, maxEntries: 3 });
  const shared = { role: 'user', content: [{ type: 'input_text', text: 'x'.repeat(8000) }] };
  try {
    let input: ResponseInputItem[] = [shared];
    for (let i = 0; i < 10; i++) {
      input = [...input, { role: 'user', content: String(i) }];
      cache.remember({ input }, { id: `r${i}`, output: [] });
    }
    expect(cache.size).toBe(3);
    expect(cache.retainedBytes).toBeGreaterThan(8000);
    expect(cache.retainedBytes).toBeLessThan(15_000);
    const before = cache.retainedBytes;
    cache.remember({ input }, { id: 'r9', output: [] });
    expect(cache.retainedBytes).toBe(before);
    expect(() => cache.expand({ previous_response_id: 'r0', input: [] })).toThrow(HistoryMiss);
    expect(cache.expand({ previous_response_id: 'r9', input: [] }).input).toEqual(input);
    expect(Object.isFrozen(shared)).toBe(true);
    expect(Object.isFrozen(shared.content[0])).toBe(true);
    // The cache owns its arrays; extending the caller's array cannot change a retained history.
    input.push({ role: 'user', content: 'not retained' });
    expect((cache.expand({ previous_response_id: 'r9', input: [] }).input as unknown[]).length).toBe(11);
  } finally { cache.close(); }
  expect(cache.retainedBytes).toBe(0);
});

test('independent full replays stay independently charged and oversized entries release every reference', () => {
  const cache = new HistoryCache({ maxBytes: 3500, maxEntries: 10 });
  try {
    for (let i = 0; i < 5; i++) cache.remember({ input: [{ role: 'user', content: 'x'.repeat(1000) }] }, { id: `r${i}`, output: [] });
    expect(cache.size).toBe(2);
    expect(cache.retainedBytes).toBeLessThanOrEqual(3500);
    cache.remember({ input: [{ role: 'user', content: 'x'.repeat(5000) }] }, { id: 'huge', output: [] });
    expect(cache.size).toBe(0);
    expect(cache.retainedBytes).toBe(0);
    expect(() => cache.expand({ previous_response_id: 'huge', input: [] })).toThrow(HistoryMiss);
    cache.remember({ input: [{ role: 'user', content: 'full replay' }] }, { id: 'fresh', output: [] });
    expect(cache.expand({ previous_response_id: 'fresh', input: [] }).input).toEqual([{ role: 'user', content: 'full replay' }]);
  } finally { cache.close(); }
});

test('expiry transfers no charge away from a surviving owner, and compaction releases historical input', () => {
  let now = 0;
  const cache = new HistoryCache({ ttlMs: 10, now: () => now });
  const input = [{ role: 'user', content: 'x'.repeat(5000) }];
  try {
    cache.remember({ input }, { id: 'old', output: [] });
    now = 5; cache.remember({ input }, { id: 'new', output: [] });
    now = 11;
    expect(cache.expand({ previous_response_id: 'new', input: [] }).input).toEqual(input);
    expect(cache.size).toBe(1); expect(cache.retainedBytes).toBeGreaterThan(5000);
    cache.remember({ input }, { id: 'new', output: [{ type: 'compaction', encrypted_content: 'sealed' }] });
    expect(cache.retainedBytes).toBeLessThan(1000);
    expect(cache.expand({ previous_response_id: 'new', input: [] }).input).toEqual([{ type: 'compaction', encrypted_content: 'sealed' }]);
  } finally { cache.close(); }
});

test.each(['function_call', 'custom_tool_call', 'computer_call', 'tool_search_call'])(
  'a waiting %s survives entry pressure until a newer response owns its output', type => {
    const cache = new HistoryCache({ maxEntries: 2 });
    const call = { type, call_id: 'pending' };
    try {
      cache.remember({ input: [{ role: 'user', content: 'long task' }] }, { id: 'waiting', output: [call] });
      cache.remember({ input: [] }, { id: 'other', output: [] });
      cache.remember({ input: [] }, { id: 'newest', output: [] });
      expect(cache.size).toBe(2);
      expect(() => cache.expand({ previous_response_id: 'other', input: [] })).toThrow(HistoryMiss);
      const result = { type: type + '_output', call_id: 'pending', output: 'done' };
      const child = cache.expand({ previous_response_id: 'waiting', input: [result] });
      expect(child.input).toEqual([{ role: 'user', content: 'long task' }, call, result]);
      cache.remember(child, { id: 'continued', output: [] });
      expect(() => cache.expand({ previous_response_id: 'waiting', input: [] })).toThrow(HistoryMiss);
      expect(cache.expand({ previous_response_id: 'continued', input: [] }).input).toEqual(child.input);
      expect(cache.expand({ previous_response_id: 'newest', input: [] }).input).toEqual([]);
    } finally { cache.close(); }
  },
);

test('waiting tools never displace the newest response, bypass byte limits, or extend expiry', () => {
  let now = 0;
  const cache = new HistoryCache({ maxEntries: 2, maxBytes: 2400, ttlMs: 100, now: () => now });
  const add = (id: string) => cache.remember({ input: [] }, { id, output: [{ type: 'function_call', call_id: id }] });
  try {
    add('a'); add('b');
    cache.remember({ input: [] }, { id: 'next', output: [] });
    expect(() => cache.expand({ previous_response_id: 'a', input: [] })).toThrow(HistoryMiss);
    expect(cache.expand({ previous_response_id: 'next', input: [] }).input).toEqual([]);
    cache.remember({ input: [{ role: 'user', content: 'x'.repeat(1350) }] }, { id: 'large', output: [] });
    expect(cache.retainedBytes).toBeLessThanOrEqual(2400);
    expect(() => cache.expand({ previous_response_id: 'b', input: [] })).toThrow(HistoryMiss);
    add('expires');
    now = 100;
    expect(() => cache.expand({ previous_response_id: 'expires', input: [] })).toThrow(HistoryMiss);
    expect(cache.retainedBytes).toBe(0);
  } finally { cache.close(); }
});

test('an old tool call loses priority, and hosted searches have no pending client result', () => {
  for (const [type, age] of [['function_call', 3600000], ['web_search_call', 1], ['tool_search_call', 1]] as const) {
    let now = 0;
    const cache = new HistoryCache({ maxEntries: 2, now: () => now });
    try {
      cache.remember({ input: [] }, { id: 'first', output: [{ type, call_id: 'a', execution: type === 'tool_search_call' ? 'server' : 'client' }] });
      now = age;
      cache.remember({ input: [] }, { id: 'second', output: [] });
      cache.remember({ input: [] }, { id: 'third', output: [] });
      expect(() => cache.expand({ previous_response_id: 'first', input: [] })).toThrow(HistoryMiss);
    } finally { cache.close(); }
  }
});

test('a backlog of waiting calls cannot evict a recent answer outside the bounded scan', () => {
  const cache = new HistoryCache();
  try {
    for (let i = 0; i < 513; i++) {
      const output = i < 128 ? [{ type: 'function_call', call_id: String(i) }] : [];
      cache.remember({ input: [] }, { id: String(i), output });
    }
    expect(cache.size).toBe(512);
    expect(() => cache.expand({ previous_response_id: '0', input: [] })).toThrow(HistoryMiss);
    expect(cache.expand({ previous_response_id: '128', input: [] }).input).toEqual([]);
    expect(cache.expand({ previous_response_id: '512', input: [] }).input).toEqual([]);
  } finally { cache.close(); }
});

import { expect, test } from 'bun:test';
import { CompactionFailures } from '../src/router/compaction-failures';

const request = { model: 'example', input: [{ id: 'old', role: 'user', content: 'private' }] };

test('failure reports contain only allowlisted categories and a repeat flag', () => {
  const failures = new CompactionFailures();
  expect(failures.record(request, 'chat', { code: 'private', type: 'server_error' }, 0))
    .toEqual({ providerCode: 'other', providerType: 'server_error', repeatedInput: false });
  const retry = { ...request, input: [{ ...request.input[0], id: 'new' }] };
  expect(failures.record(retry, 'chat', { code: 'server_is_overloaded' }, 5))
    .toEqual({ providerCode: 'server_is_overloaded', providerType: 'missing', repeatedInput: true });
  expect(failures.record(request, 'chat', {}, 600_005).repeatedInput).toBe(false);
});

test('failure history distinguishes conversations, models and inputs and evicts old entries', () => {
  const failures = new CompactionFailures();
  failures.record(request, 'chat', {});
  expect(failures.record(request, 'another', {}).repeatedInput).toBe(false);
  expect(failures.record({ ...request, model: 'other' }, 'chat', {}).repeatedInput).toBe(false);
  expect(failures.record({ ...request, input: [{ role: 'user', content: 'changed' }] }, 'chat', {}).repeatedInput).toBe(false);
  for (let i = 0; i < 64; i++) failures.record(request, String(i), {});
  expect(failures.record(request, 'chat', {}).repeatedInput).toBe(false);
});

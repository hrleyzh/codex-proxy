import { expect, test } from 'bun:test';
import { businessFastCheck } from '../src/router/business-fast';

const offer = '<p>Through December 31, 2026, Business Standard and Premium seats can use Fast on supported models at the Standard rate for both included usage and workspace credits.</p>';

test('Business Fast expires even within the cache window and rechecks for renewals', async () => {
  let now = Date.parse('2026-12-31T23:59:59Z'), calls = 0;
  const check = businessFastCheck(async () => ++calls === 1 ? offer : offer.replace('2026', '2027'), () => now);
  expect(await Promise.all([check(), check()])).toEqual([true, true]);
  now += 1000;
  expect(await check()).toBe(false);
  expect(calls).toBe(1);
  now += 3_600_000;
  expect(await check()).toBe(true);
  expect(calls).toBe(2);
});

test('unreadable, partial or withdrawn offers cannot keep Fast active', async () => {
  let now = Date.parse('2026-12-10T12:00:00Z');
  let html = offer;
  const check = businessFastCheck(async () => {
    if (!html) throw new Error('timeout');
    return html;
  }, () => now);
  expect(await check()).toBe(true);
  for (html of ['', offer.replace(' and workspace credits', ''), offer.replace('December', 'February'), 'no discount']) {
    now += 3_600_000;
    expect(await check()).toBe(false);
  }
});

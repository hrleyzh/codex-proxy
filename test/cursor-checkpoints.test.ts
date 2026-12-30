import { expect, test } from 'bun:test';
import { composeLocalAgentStore, JsonlLocalAgentStore } from '@cursor/sdk';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryCheckpoints } from '../src/backends/cursor-checkpoints';

const bytes = (text: string) => new TextEncoder().encode(text);

test('memory checkpoints answer exactly like the SDK file store', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'checkpoints-'));
  try {
    const file = new JsonlLocalAgentStore(dir);
    const memory = composeLocalAgentStore({ agents: file.agents, checkpoints: new MemoryCheckpoints(), runs: file.runs, runEvents: file.runEvents });
    const answers = [];
    for (const { checkpoints } of [file, memory]) {
      const seen: unknown[] = [];
      for (const [agentId, blobId] of [['a', 'c'], ['a', 'b'], ['b', 'd'], ['b', 'b']] as const) await checkpoints.create({ agentId, blobId, data: bytes(agentId + blobId) });
      await checkpoints.update({ agentId: 'a', blobId: 'b', data: bytes('new') });
      const text = async (agentId: string, blobId: string) => { const data = await checkpoints.get({ agentId, blobId }); return data && new TextDecoder().decode(data); };
      seen.push(await text('a', 'b'), await text('b', 'b'), await text('a', 'missing'));
      seen.push((await checkpoints.list({ filter: { agentIds: ['a'] } })).items);
      const page = await checkpoints.list({ filter: { agentIds: ['a'], limit: 1 } });
      seen.push(page.items, (await checkpoints.list({ filter: { agentIds: ['a'], ...(page.nextCursor === undefined ? {} : { cursor: page.nextCursor }) } })).items);
      await checkpoints.delete({ filter: { agentIds: ['a'], blobIds: ['b'] } });
      seen.push(await text('a', 'b'), await text('b', 'b'));
      answers.push(seen);
    }
    expect(answers[1]).toEqual(answers[0]);
  } finally { await rm(dir, { recursive: true, force: true }); }
});

test('a stored blob does not change with the caller\'s buffer', async () => {
  const checkpoints = new MemoryCheckpoints();
  const data = bytes('kept');
  await checkpoints.create({ agentId: 'a', blobId: 'b', data });
  data.fill(0);
  expect(await checkpoints.get({ agentId: 'a', blobId: 'b' })).toEqual(bytes('kept'));
});

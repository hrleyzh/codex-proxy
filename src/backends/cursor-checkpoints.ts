/** The slice of the SDK's checkpoint filter an agent store has to honour. */
type Filter = { readonly agentIds?: readonly string[]; readonly blobIds?: readonly string[]; readonly cursor?: string; readonly limit?: number };
type Key = { readonly agentId: string; readonly blobId: string };

/**
 * Checkpoint blobs of one agent, kept in memory. The agent's directory is deleted with it, so nothing is lost;
 * the SDK's JSONL store rewrites and syncs its whole file for every blob, several megabytes a second during a turn.
 */
export class MemoryCheckpoints {
  private readonly blobs = new Map<string, Key & { data: Uint8Array }>();

  get({ agentId, blobId }: Key): Promise<Uint8Array | null> {
    return Promise.resolve(this.blobs.get(keyOf(agentId, blobId))?.data ?? null);
  }

  create({ agentId, blobId, data }: Key & { readonly data: Uint8Array }): Promise<void> {
    // Copied: the caller may reuse its buffer once this resolves.
    this.blobs.set(keyOf(agentId, blobId), { agentId, blobId, data: data.slice() });
    return Promise.resolve();
  }

  update(input: Key & { readonly data: Uint8Array }): Promise<void> {
    return this.create(input);
  }

  delete({ filter }: { readonly filter: Filter }): Promise<void> {
    for (const [key, blob] of this.blobs) if (matches(blob, filter)) this.blobs.delete(key);
    return Promise.resolve();
  }

  list({ filter }: { readonly filter?: Filter } = {}): Promise<{ items: string[]; nextCursor?: string }> {
    const cursor = filter?.cursor;
    const ids = [...new Set([...this.blobs.values()].filter(blob => matches(blob, filter)).map(blob => blob.blobId))]
      .sort().filter(id => cursor === undefined || id > cursor);
    const items = ids.slice(0, filter?.limit);
    const last = items.at(-1);
    return Promise.resolve(items.length < ids.length && last !== undefined ? { items, nextCursor: last } : { items });
  }
}

const keyOf = (agentId: string, blobId: string): string => `${agentId}\0${blobId}`;

function matches(key: Key, filter?: Filter): boolean {
  return (!filter?.agentIds?.length || filter.agentIds.includes(key.agentId))
    && (!filter?.blobIds?.length || filter.blobIds.includes(key.blobId));
}

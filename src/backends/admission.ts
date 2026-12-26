import { logSafe } from '../log';
import { BackendError } from './contract';

// A tool result can jump ahead of recent work, never an indefinitely growing backlog.
const CONTINUATION_HEAD_START_MS = 12_000;
type Waiter = { priority: number; resolve(release: () => void): void; reject(reason: unknown): void; signal?: AbortSignal; abort(): void; started: number };
/** Bounded per-account model work. A lease ends at a tool yield, so its continuation can always
 * enter again. Cancelled waiters never consume a permit. Equal ranks keep arrival order. */
export class Admission {
  private active = 0;
  private readonly queue: Waiter[] = [];
  constructor(private readonly provider: string, private readonly capacity: number, private readonly maxQueued = 64,
    private readonly now = () => performance.now()) {}

  /** Speculative work can use a free slot but must never queue ahead of a generation. */
  tryAcquire(signal?: AbortSignal): (() => void) | undefined {
    signal?.throwIfAborted();
    if (this.active >= this.capacity || this.queue.length) return;
    this.active++;
    return this.lease();
  }

  async acquire(signal?: AbortSignal, priority = 0): Promise<() => void> {
    const release = this.tryAcquire(signal);
    if (release) return release;
    if (this.queue.length >= this.maxQueued) throw new BackendError(`${this.provider} request queue is full; retry when other turns finish`, { code: 'server_is_overloaded' });
    return new Promise((resolve, reject) => {
      const waiter: Waiter = { priority, resolve, reject, signal, started: this.now(), abort: () => {
        const index = this.queue.indexOf(waiter);
        if (index >= 0) this.queue.splice(index, 1);
        reject(signal?.reason);
      } };
      this.queue.push(waiter);
      this.queue.sort((a, b) => (a.started - a.priority * CONTINUATION_HEAD_START_MS)
        - (b.started - b.priority * CONTINUATION_HEAD_START_MS));
      signal?.addEventListener('abort', waiter.abort, { once: true });
    });
  }
  private lease(): () => void {
    let released = false;
    return () => {
      if (released) return;
      released = true; this.active--;
      const waiter = this.queue.shift();
      if (!waiter) return;
      waiter.signal?.removeEventListener('abort', waiter.abort);
      this.active++;
      logSafe('provider-admission', { provider: this.provider, queue_ms: Math.round(this.now() - waiter.started), active: this.active, queued: this.queue.length, continuation: waiter.priority > 0 });
      waiter.resolve(this.lease());
    };
  }
}

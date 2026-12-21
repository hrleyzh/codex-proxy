import { logSafe } from '../log';

const RATE_CARD = 'https://help.openai.com/en/articles/12642688-chatgpt-rate-card-for-plus-pro-and-business';
const HOUR = 3_600_000;

// Only recognize the explicit, dated offer covering BOTH quota and credits. A changed
// rate card, a missing date or an unavailable page leaves requests at Standard.
function offerEnd(html: string): number {
  const match = html.match(/<p>Through ([A-Z][a-z]+ [0-9]{1,2}, [0-9]{4}), Business Standard and Premium seats can use Fast on supported models at the Standard rate for both included usage and workspace credits\.<\/p>/);
  if (!match) return 0;
  const day = new Date(match[1] + ' 00:00:00 UTC');
  if (!Number.isFinite(day.getTime()) || day.toLocaleDateString('en-US', { dateStyle: 'long', timeZone: 'UTC' }) !== match[1]) return 0;
  return day.getTime() + 24 * HOUR;
}

export function businessFastCheck(read = async () => {
  const response = await fetch(RATE_CARD, { redirect: 'error', signal: AbortSignal.timeout(3000) });
  return response.ok ? response.text() : '';
}, now = Date.now) {
  let until = 0, refreshAt = 0;
  let pending: Promise<void> | undefined;
  async function refresh() {
    try {
      until = offerEnd(await read());
      refreshAt = now() + HOUR;
    } catch {
      until = 0;
      refreshAt = now() + 60_000;
    }
    logSafe('business-fast-rate', { until, refreshAt });
  }
  return async () => {
    if (now() >= refreshAt) {
      pending ??= refresh().finally(() => { pending = undefined; });
      await pending;
    }
    return now() < until;
  };
}

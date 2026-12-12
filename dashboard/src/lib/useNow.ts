import { useEffect, useState } from 'react';

/**
 * Ticking clock for the Agents stopwatch ticker.
 *
 * Returns the current epoch ms, refreshed once per second while mounted.
 * Purely a display tick — no storage, no network.
 */
export function useNow(): number {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  return nowMs;
}

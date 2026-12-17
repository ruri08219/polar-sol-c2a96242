// Entrypoint for Polar Night. Trading logic lives in strategy.ts; the
// stdin/stdout wire protocol is the vendored kit SDK under vendor/.

import { runBars } from './vendor/makefun-bars.ts';
import { onBatch } from './strategy.ts';

await runBars({
  onBatch(state, batch) {
    return onBatch(state, batch);
  },
});

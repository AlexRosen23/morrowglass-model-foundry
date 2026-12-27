// Runs the model off the page's own thread, so the page stays responsive while it writes.
import { Engine, widen, write, type ModelFile } from './engine.ts';

export type Ask = { kind: 'write'; run: number; prompt: number[]; count: number; heat: number } | { kind: 'stop'; run: number };
export type Tell =
  | { kind: 'loading'; share: number } | { kind: 'step'; run: number; byte: number; top: [number, number][]; looked: Float32Array; windowStart: number }
  | { kind: 'done'; run: number } | { kind: 'failed'; run: number };

declare const __MODEL__: ModelFile & { weights_bytes: number };
const tell = (m: Tell): void => postMessage(m);
const pause = (): Promise<void> => new Promise((done) => setTimeout(done));
let engine: Promise<Engine> | undefined;
let run = 0;

async function load(): Promise<Engine> {
  const reply = await fetch('/model/weights.bin');
  if (!reply.ok || !reply.body) throw new Error(`weights: ${reply.status}`);
  const data = new Uint8Array(__MODEL__.weights_bytes);
  let got = 0;
  for (const reader = reply.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    data.set(value, got); // throws if the file is longer than it should be
    tell({ kind: 'loading', share: (got += value.length) / data.length });
  }
  if (got !== data.length) throw new Error('the weights stopped short');
  return new Engine(__MODEL__, widen(data.buffer));
}

onmessage = async ({ data }: MessageEvent<Ask>) => {
  const mine = (run = data.run); // a newer message, stop included, ends the older run
  if (data.kind === 'stop') return;
  try {
    engine ??= load(); // one download, even if a second run is asked for while it lasts
    const ready = await engine;
    if (mine !== run) return;
    let n = 0;
    for (const { byte, top, looked, windowStart } of write(ready, data.prompt, data.count, data.heat, Math.random)) {
      tell({ kind: 'step', run: mine, byte, top, looked, windowStart });
      if (++n % 3) continue;
      await pause();
      if (mine !== run) return; // before the next letter: both runs use one engine, and reading would disturb the newer run
    }
    if (mine === run) tell({ kind: 'done', run: mine });
  } catch (error) {
    console.error(error);
    if (mine === run) tell({ kind: 'failed', run: mine });
  }
};

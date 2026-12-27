// The forward pass of src/morrowglass/model/transformer.py in plain TypeScript, one byte at a time with a key/value cache.
// site/tests/engine.test.ts holds it to PyTorch's own answers for the same weights.

export interface Config { vocab_size: number; block_size: number; n_layer: number; n_head: number; d_model: number; d_ff: number }
export interface ModelFile { config: Config; tensors: Record<string, { shape: number[]; start: number }> }
interface Layer { ln1: Float32Array; qkv: Float32Array; proj: Float32Array; ln2: Float32Array; fc: Float32Array; out: Float32Array; keys: Float32Array; values: Float32Array }

/** Little-endian float16 to float32. */
export function widen(buffer: ArrayBuffer): Float32Array {
  const view = new DataView(buffer);
  const out = new Float32Array(buffer.byteLength / 2);
  for (let i = 0; i < out.length; i++) {
    const h = view.getUint16(i * 2, true);
    const exp = (h >> 10) & 31;
    const frac = h & 1023;
    const size = exp === 0 ? frac * 2 ** -24 : exp === 31 ? (frac ? NaN : Infinity) : (1 + frac / 1024) * 2 ** (exp - 15);
    out[i] = h & 0x8000 ? -size : size;
  }
  return out;
}

/** erf, to about 1.2e-7 (Numerical Recipes' erfc fit). PyTorch's default GELU uses the exact erf, not the tanh shortcut. */
function erf(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const c = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - c : c - 1;
}

/** out = matrix · x, for a matrix stored row by row. */
function multiply(matrix: Float32Array, x: Float32Array, out: Float32Array): void {
  const n = x.length;
  for (let r = 0, at = 0; r < out.length; r++, at += n) {
    let a = 0, b = 0, c = 0, d = 0, i = 0;
    for (; i + 3 < n; i += 4) {
      a += matrix[at + i]! * x[i]!;
      b += matrix[at + i + 1]! * x[i + 1]!;
      c += matrix[at + i + 2]! * x[i + 2]!;
      d += matrix[at + i + 3]! * x[i + 3]!;
    }
    for (; i < n; i++) a += matrix[at + i]! * x[i]!;
    out[r] = a + b + c + d;
  }
}

function layerNorm(x: Float32Array, scale: Float32Array, out: Float32Array): void {
  let mean = 0;
  for (const v of x) mean += v;
  mean /= x.length;
  let spread = 0;
  for (const v of x) spread += (v - mean) ** 2;
  const by = 1 / Math.sqrt(spread / x.length + 1e-5);
  for (let i = 0; i < x.length; i++) out[i] = (x[i]! - mean) * by * scale[i]!;
}

export function softmax(scores: Float32Array | number[]): Float32Array {
  let top = -Infinity;
  for (const s of scores) if (s > top) top = s;
  const out = Float32Array.from(scores, (s) => Math.exp(s - top));
  let sum = 0;
  for (const p of out) sum += p;
  return out.map((p) => p / sum);
}

export class Engine {
  readonly config: Config;
  /** How many bytes are in the window. */
  length = 0;
  /** For the byte just read: how much the model looked at each byte in the window, averaged over every head of every layer. */
  looked: Float32Array = new Float32Array(0);
  private readonly bytes: Float32Array;
  private readonly places: Float32Array;
  private readonly last: Float32Array;
  private readonly layers: Layer[];

  constructor(file: ModelFile, weights: Float32Array) {
    this.config = file.config;
    const { n_layer, block_size, d_model } = file.config;
    const get = (name: string): Float32Array => {
      const t = file.tensors[name];
      if (!t) throw new Error(`the model file has no ${name}`);
      return weights.subarray(t.start, t.start + t.shape.reduce((a, b) => a * b, 1));
    };
    this.bytes = get('tok_emb.weight');
    this.places = get('pos_emb.weight');
    this.last = get('ln_f.weight');
    this.layers = Array.from({ length: n_layer }, (_, i) => ({
      ln1: get(`blocks.${i}.ln1.weight`), qkv: get(`blocks.${i}.attn.qkv.weight`), proj: get(`blocks.${i}.attn.proj.weight`),
      ln2: get(`blocks.${i}.ln2.weight`), fc: get(`blocks.${i}.mlp.fc.weight`), out: get(`blocks.${i}.mlp.out.weight`),
      keys: new Float32Array(block_size * d_model), values: new Float32Array(block_size * d_model),
    }));
  }

  reset(): void { this.length = 0; }

  /** Reads one more byte and returns a score for each of the 256 bytes that could come next. */
  read(byte: number): Float32Array {
    const { d_model: d, n_head, d_ff, vocab_size, block_size, n_layer } = this.config;
    const at = this.length;
    if (at >= block_size) throw new Error('the window is full');
    const size = d / n_head;
    const x = new Float32Array(d);
    for (let i = 0; i < d; i++) x[i] = this.bytes[byte * d + i]! + this.places[at * d + i]!;
    const normed = new Float32Array(d), qkv = new Float32Array(3 * d), mixed = new Float32Array(d), back = new Float32Array(d), wide = new Float32Array(d_ff);
    const looked = new Float32Array(at + 1);
    for (const layer of this.layers) {
      layerNorm(x, layer.ln1, normed);
      multiply(layer.qkv, normed, qkv);
      layer.keys.set(qkv.subarray(d, 2 * d), at * d);
      layer.values.set(qkv.subarray(2 * d), at * d);
      mixed.fill(0);
      for (let head = 0; head < n_head; head++) {
        const from = head * size;
        const scores = new Float32Array(at + 1); // only bytes already read: this is the causal mask
        for (let p = 0; p <= at; p++) {
          let s = 0;
          for (let i = 0; i < size; i++) s += qkv[from + i]! * layer.keys[p * d + from + i]!;
          scores[p] = s / Math.sqrt(size);
        }
        const share = softmax(scores);
        for (let p = 0; p <= at; p++) {
          const w = share[p]!;
          looked[p]! += w / (n_head * n_layer);
          for (let i = 0; i < size; i++) mixed[from + i]! += w * layer.values[p * d + from + i]!;
        }
      }
      multiply(layer.proj, mixed, back);
      for (let i = 0; i < d; i++) x[i]! += back[i]!;
      layerNorm(x, layer.ln2, normed);
      multiply(layer.fc, normed, wide);
      for (let i = 0; i < d_ff; i++) wide[i] = wide[i]! * 0.5 * (1 + erf(wide[i]! / Math.SQRT2));
      multiply(layer.out, wide, back);
      for (let i = 0; i < d; i++) x[i]! += back[i]!;
    }
    layerNorm(x, this.last, normed);
    const scores = new Float32Array(vocab_size);
    multiply(this.bytes, normed, scores);
    this.length = at + 1;
    this.looked = looked;
    return scores;
  }
}

/** Picks the next byte: the `keep` likeliest ones, sharpened or flattened by `heat`, then a draw. Heat 0 takes the likeliest. */
export function pick(scores: Float32Array, heat: number, keep: number, draw: number): number {
  const ranked = Array.from(scores.keys()).sort((a, b) => scores[b]! - scores[a]!).slice(0, Math.max(1, keep));
  if (heat <= 0) return ranked[0]!;
  const share = softmax(ranked.map((b) => scores[b]! / heat));
  let left = draw;
  for (let i = 0; i < ranked.length; i++) if ((left -= share[i]!) < 0) return ranked[i]!;
  return ranked[0]!;
}

/** Longest stretch of text the page asks for. */
export const MOST = 600;

export interface Step { byte: number; chance: number; top: [number, number][]; looked: Float32Array; windowStart: number }

/** Writes `count` more bytes after `prompt`. When the window fills up, it starts again from its newer half. */
export function* write(engine: Engine, prompt: number[], count: number, heat: number, random: () => number): Generator<Step> {
  const { block_size } = engine.config;
  const ids = prompt.length ? [...prompt] : [10];
  let windowStart = Math.max(0, ids.length - block_size / 2);
  const readFrom = (start: number): Float32Array => {
    engine.reset();
    let scores: Float32Array = new Float32Array(0);
    for (let i = start; i < ids.length; i++) scores = engine.read(ids[i]!);
    return scores;
  };
  let scores = readFrom(windowStart);
  for (let n = 0; n < Math.min(count, MOST); n++) {
    const chances = softmax(scores);
    const byte = pick(scores, heat, 40, random());
    const top = Array.from(chances.keys()).sort((a, b) => chances[b]! - chances[a]!).slice(0, 5).map((b): [number, number] => [b, chances[b]!]);
    yield { byte, chance: chances[byte]!, top, looked: engine.looked, windowStart };
    ids.push(byte);
    if (engine.length === block_size) scores = readFrom((windowStart = ids.length - block_size / 2));
    else scores = engine.read(byte);
  }
}

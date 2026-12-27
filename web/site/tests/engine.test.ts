// The browser engine against PyTorch. Run with `npm run site:test`.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { Engine, pick, softmax, widen, write, type ModelFile } from '../client/engine.ts';

interface Answers { answers: { prompt: string; picked: number[]; bits: number[] }[] }
const HERE = import.meta.dirname;
const load = (json: string, bin: string) => {
  const file = JSON.parse(readFileSync(json, 'utf8')) as ModelFile & Answers & { weights_sha256: string };
  const data = readFileSync(bin);
  return { file, data, engine: new Engine(file, widen(data.buffer.slice(data.byteOffset, data.byteOffset + data.length) as ArrayBuffer)) };
};

function sameAsPyTorch(engine: Engine, answers: Answers['answers']): void {
  for (const { prompt, picked, bits } of answers) {
    engine.reset();
    let scores = new Float32Array(0);
    for (const b of new TextEncoder().encode(prompt)) scores = engine.read(b);
    picked.forEach((byte, i) => {
      assert.equal(pick(scores, 0, 40, 0), byte, `${JSON.stringify(prompt)}: byte ${i}`);
      assert.ok(Math.abs(-Math.log2(softmax(scores)[byte]!) - bits[i]!) < 1e-3, `${JSON.stringify(prompt)}: chance of byte ${i}`);
      if (engine.length < engine.config.block_size) scores = engine.read(byte);
    });
  }
}

const tiny = load(join(HERE, 'tiny.json'), join(HERE, 'tiny.bin'));
test('a small random model gives the same answers as PyTorch', () => sameAsPyTorch(tiny.engine, tiny.file.answers));

const real = join(HERE, '../static/model/weights.bin');
test('the published model gives the same answers as PyTorch', { skip: existsSync(real) ? false : 'no weights here: run `make site-model`' }, () => {
  const { file, data, engine } = load(join(HERE, '../model.json'), real);
  assert.equal(createHash('sha256').update(data).digest('hex'), file.weights_sha256);
  sameAsPyTorch(engine, file.answers);
});

test('float16 numbers widen exactly', () => {
  assert.deepEqual([...widen(new Uint16Array([0x3c00, 0xc000, 0x0001, 0x7bff, 0x8000]).buffer)], [1, -2, 2 ** -24, 65504, -0]);
});

test('writing past the window carries on from its newer half, and only looks at bytes in the window', () => {
  const { block_size } = tiny.file.config;
  const steps = [...write(tiny.engine, [65, 66, 67], block_size * 3, 0.8, () => 0.4)];
  assert.equal(steps.length, block_size * 3);
  assert.ok(steps.some((s) => s.windowStart > 0));
  steps.forEach((s, i) => {
    assert.equal(s.windowStart + s.looked.length, 3 + i);
    assert.ok(Math.abs(s.looked.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  });
});

test('heat 0 takes the likeliest byte, and a draw never leaves the kept ones', () => {
  const scores = new Float32Array([0, 5, 1, 4]);
  assert.equal(pick(scores, 0, 4, 0.99), 1);
  for (let d = 0; d < 1; d += 0.05) assert.ok([1, 3].includes(pick(scores, 2, 2, d)));
});

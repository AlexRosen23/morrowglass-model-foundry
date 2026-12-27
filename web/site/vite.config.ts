// Builds the public page into web/dist-site. Static files only. Every score on the page is read from reports/ here, so the page
// can't drift from the records. Needs the weights from `make site-model`. Usage: npm run build:site
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import { Engine, widen, write } from './client/engine.ts';

const HERE = import.meta.dirname;
const REPORTS = join(HERE, '../../reports');
const ORIGIN = 'https://morrowglass.alextrosen.dev';
const json = (path: string) => JSON.parse(readFileSync(path, 'utf8'));

const model = json(join(HERE, 'model.json'));
const weights = join(HERE, 'static/model/weights.bin');
if (!existsSync(weights)) throw new Error('no weights: run `make site-model` first');
const data = readFileSync(weights);
if (createHash('sha256').update(data).digest('hex') !== model.weights_sha256) throw new Error('weights.bin is not the file model.json describes: run `make site-model`');

const val = (run: string): number => json(join(REPORTS, 'runs', run, 'summary.json')).final.val.bits_per_byte;
const counting = json(join(REPORTS, 'baselines-shakespeare.json'));
const letters = counting.results.find((r: { order: number; tokenizer: string }) => r.tokenizer === 'byte' && r.order === 1).val.bits_per_byte;
const tests = {
  model: json(join(REPORTS, 'runs', model.run_id, 'test_eval.json')).results.test.bits_per_byte,
  counting: json(join(REPORTS, 'baselines-shakespeare-test.json')).test.bits_per_byte,
};
const verdicts = ['break-lr', 'break-mask-long', 'break-mask', 'break-overfit', 'capacity', 'digitsum-scratchpad-seeds', 'digitsum-scratchpad', 'digitsum', 'lora', 'optimization', 'scratch-extended', 'scratch-seeds', 'scratch', 'tokenization']
  .map((name) => [name, json(join(REPORTS, 'experiments', name, 'result.json')).verdict as string] as const);
const missed = verdicts.filter(([, v]) => v !== 'supported').map(([name]) => name).join();
if (missed !== 'break-mask,digitsum,optimization,scratch') throw new Error(`the page describes four misses, but the records say: ${missed}`);

function scores(): string {
  const rows: [string, number, boolean?][] = [
    ['Knows only how common each letter is', letters],
    ['Best counting program', counting.best_val_bpb],
    ['This model, first run', val('lm-byte-small-2822813d-s0')],
    ['This model, trained four times longer', val(model.run_id), true],
  ];
  const bar = (s: number) => `<svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect width="${((s / letters) * 100).toFixed(1)}" height="10"/></svg>`;
  return `<table class="scores"><tbody>\n${rows.map(([name, s, best]) => `<tr${best ? ' class="this"' : ''}><th scope="row">${name}</th><td>${bar(s)}</td><td>${s.toFixed(2)}</td></tr>`).join('\n')}\n</tbody></table>`;
}

/** Written by the model while the page is built, always with the same draws, so the page has something to show before the first click. */
function example(): string {
  let seed = 1616;
  const draw = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const opening = 'JULIET.\n';
  const engine = new Engine(model, widen(data.buffer.slice(data.byteOffset, data.byteOffset + data.length) as ArrayBuffer));
  const text = opening + String.fromCharCode(...[...write(engine, [...Buffer.from(opening)], 420, 0.7, draw)].map((s) => s.byte));
  return text.slice(0, text.lastIndexOf('\n')).trimEnd().replace(/&/g, '&amp;').replace(/</g, '&lt;');
}

const PARTS: Record<string, string> = {
  HEADER: '<a class="skip" href="#main">Skip to the page</a>\n<header class="bar"><a class="brand" href="/">Morrowglass</a><nav aria-label="Pages"><a href="/about/">About</a><a href="https://github.com/AlexRosen23/morrowglass-model-foundry">Code</a></nav></header>',
  FOOTER: '<footer>© 2026 Alex T. Rosen · <a href="/about/">About, privacy and terms</a> · <a href="https://alextrosen.dev/services/">Services for small businesses</a></footer>',
  SHARE: `<meta property="og:type" content="website">
<meta property="og:image" content="${ORIGIN}/share.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="The Morrowglass page with a scene the model wrote and its guesses for one letter">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<link rel="preload" href="/fonts/grenze-gotisch.woff2" as="font" type="font/woff2" crossorigin>
<meta name="theme-color" content="#1b1a26">`,
  SCORES: scores(),
  EXAMPLE: example(),
};
const WORDS: Record<string, string> = {
  ORIGIN, SIZE: `${(data.length / 1e6).toFixed(1)} MB`, PARAMS: model.params.toLocaleString('en-US'),
  TEST_MODEL: tests.model.toFixed(2), TEST_COUNTING: tests.counting.toFixed(2), TRIED: '14', HELD: 'Ten',
};

const pages = (): Plugin => ({
  name: 'pages',
  transformIndexHtml: {
    order: 'pre',
    handler: (html) => html.replace(/<!--([A-Z]+)-->/g, (_, part: string) => PARTS[part]!).replace(/__([A-Z_]+)__/g, (_, word: string) => WORDS[word]!),
  },
});

export default defineConfig({
  root: join(HERE, 'pages'),
  publicDir: join(HERE, 'static'),
  define: { __MODEL__: JSON.stringify({ config: model.config, tensors: model.tensors, weights_bytes: model.weights_bytes }) },
  plugins: [pages()],
  worker: { format: 'es' },
  build: {
    outDir: join(HERE, '../dist-site'), emptyOutDir: true, assetsInlineLimit: 0, modulePreload: false, target: 'es2022',
    rollupOptions: { input: ['index.html', 'about/index.html', '404.html'].map((p) => join(HERE, 'pages', p)) },
  },
});

// Turns web/dist-site (from npm run build:site) into the Build Output that `cf deploy --prebuilt` uploads: one assets-only Worker
// (no server code, no bindings, no logs) on Cloudflare's free plan. It is also the last check before an upload.
import { cp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const ROOT = join(import.meta.dirname, '..');
const DIST = join(ROOT, 'dist-site');
const OUT = join(ROOT, '.cloudflare', 'output', 'v0');
const WORKER = {
  name: 'morrowglass', // https://morrowglass.alextrosen.dev
  compatibilityDate: '2026-11-01',
  assets: { htmlHandling: 'auto-trailing-slash', notFoundHandling: '404-page' },
  workersDev: false, // only the alextrosen.dev address, attached once in Cloudflare (Workers custom domain)
  previewUrls: false,
};

const files = (await readdir(DIST, { recursive: true, withFileTypes: true })).filter((f) => f.isFile()).map((f) => join(f.parentPath, f.name));
const problems = [];
for (const need of ['index.html', 'about/index.html', '404.html', '_headers', 'robots.txt', 'share.jpg', 'dawn.svg', 'crack.svg', 'fonts/grenze-gotisch.woff2', 'model/weights.bin'])
  if (!files.includes(join(DIST, need))) problems.push(`missing ${need}`);
for (const f of files) {
  const text = await readFile(f, 'latin1');
  if (f.endsWith('.html')) for (const [, link] of text.matchAll(/(?:src|href)="(\/[^"]*)"/g)) if (!files.includes(join(DIST, link.endsWith('/') ? `${link}index.html` : link))) problems.push(`${f} points to ${link}, which is not there`);
  if (f.endsWith('.map') || text.includes('sourceMappingURL=')) problems.push(`source map: ${f}`);
  if (text.includes(homedir())) problems.push(`home folder path in ${f}`);
  if (f.endsWith('.html') && text.includes('127.0.0.1')) problems.push(`local address in ${f}`);
}
if (problems.length) {
  console.error(`Not ready to deploy:\n  ${problems.join('\n  ')}`);
  process.exit(1);
}
await rm(OUT, { recursive: true, force: true });
await mkdir(join(OUT, 'workers', 'default'), { recursive: true });
await cp(DIST, join(OUT, 'workers', 'default', 'assets'), { recursive: true });
await writeFile(join(OUT, 'config.json'), JSON.stringify({ buildContext: { isPreview: false, mode: 'production' } }) + '\n');
await writeFile(join(OUT, 'workers', 'default', 'worker.config.json'), JSON.stringify(WORKER) + '\n');
console.log(`${files.length} files ready for Worker "${WORKER.name}"`);

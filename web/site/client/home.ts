import type { Ask, Tell } from './worker.ts';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const form = $<HTMLFormElement>('desk'), opening = $<HTMLTextAreaElement>('opening'), heat = $<HTMLInputElement>('heat');
const go = $<HTMLButtonElement>('go'), stop = $<HTMLButtonElement>('stop'), status = $('status'), script = $('script');
const look = $('look'), guesses = $('guesses'), chosen = $('chosen'), before = $<HTMLButtonElement>('before'), after = $<HTMLButtonElement>('after');
const LENGTH = 400;

type Step = Extract<Tell, { kind: 'step' }>;
let letters: HTMLElement[] = []; // one per byte: the opening, then everything written
let steps: Step[] = [];
let openingLength = 0;
let current = -1;
let run = 0; // answers from an older run are dropped, because some are still on their way after a stop
let worker: Worker | undefined;

const ask = (m: Ask): void => worker!.postMessage(m);
const nameOf = (byte: number): string =>
  byte === 10 ? 'new line' : byte === 32 ? 'space' : byte > 32 && byte < 127 ? String.fromCharCode(byte) : 'part of a special character';
const percent = (p: number): string => (p < 0.01 ? 'under 1%' : `${Math.round(p * 100)}%`);

/** Adds text one byte at a time. A character of several bytes gets one box, shared by its bytes. */
let decoder = new TextDecoder();
let waiting = 0;
function add(byte: number, kind: string): void {
  const text = decoder.decode(new Uint8Array([byte]), { stream: true });
  waiting++;
  if (!text) return;
  const box = document.createElement('span');
  box.className = kind;
  box.textContent = text;
  script.append(box);
  for (; waiting; waiting--) letters.push(box);
}

function busy(on: boolean): void {
  go.disabled = on;
  stop.hidden = !on;
}

function show(n: number): void {
  const step = steps[n];
  if (!step) return;
  for (const box of script.querySelectorAll('.now, .l1, .l2, .l3')) box.classList.remove('now', 'l1', 'l2', 'l3');
  current = n;
  letters[openingLength + n]?.classList.add('now');
  const most = Math.max(...step.looked);
  step.looked.forEach((share, i) => {
    const level = Math.ceil((share / most) * 4) - 1;
    if (level > 0) letters[step.windowStart + i]?.classList.add(`l${level}`);
  });
  chosen.textContent = `It wrote: ${nameOf(step.byte)}`;
  guesses.replaceChildren(...step.top.map(([byte, chance]) => {
    const row = document.createElement('li');
    const name = document.createElement('span');
    const bar = document.createElement('span');
    const share = document.createElement('span');
    name.textContent = nameOf(byte);
    bar.className = 'chance';
    bar.append(document.createElement('i'));
    (bar.firstChild as HTMLElement).style.width = `${chance * 100}%`;
    share.textContent = percent(chance);
    if (byte === step.byte) row.className = 'took';
    row.append(name, bar, share);
    return row;
  }));
  look.hidden = false;
  before.disabled = n === 0;
  after.disabled = n === steps.length - 1;
}

function finish(message: string): void {
  busy(false);
  status.textContent = message;
  if (steps.length && current < 0) show(Math.min(steps.length - 1, 40));
}

function hear({ data }: MessageEvent<Tell>): void {
  if (data.kind === 'loading') {
    if (go.disabled) status.textContent = `Fetching the model, ${Math.round(data.share * 100)}%`;
  } else if (data.run !== run) return;
  else if (data.kind === 'step') {
    if (!steps.length) status.textContent = 'Writing…';
    steps.push(data);
    add(data.byte, 'new');
  } else if (data.kind === 'done') finish('Done. Click any letter to see what else it might have written.');
  else {
    worker?.terminate();
    worker = undefined;
    finish('That did not work. Check your connection and try again.');
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (go.disabled) return;
  if (!worker) {
    worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = hear;
    worker.onerror = () => hear({ data: { kind: 'failed', run } } as MessageEvent<Tell>);
  }
  const prompt = [...new TextEncoder().encode(opening.value.replace(/\r\n?/g, '\n') || '\n')];
  script.replaceChildren();
  $('example').hidden = true;
  look.hidden = true;
  letters = []; steps = []; current = -1; waiting = 0; decoder = new TextDecoder();
  openingLength = prompt.length;
  for (const byte of prompt) add(byte, 'given');
  busy(true);
  status.textContent = 'Starting…';
  ask({ kind: 'write', run: ++run, prompt, count: LENGTH, heat: Number(heat.value) });
});

stop.addEventListener('click', () => {
  ask({ kind: 'stop', run: ++run });
  finish(steps.length ? 'Stopped. Click any letter to see what else it might have written.' : 'Stopped.');
});
script.addEventListener('click', (event) => {
  const at = letters.indexOf(event.target as HTMLElement) - openingLength;
  if (at >= 0) show(at);
});
before.addEventListener('click', () => show(current - 1));
after.addEventListener('click', () => show(current + 1));
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-opening]'))
  button.addEventListener('click', () => { opening.value = button.dataset.opening!; if (!go.disabled) form.requestSubmit(); });
form.hidden = false;

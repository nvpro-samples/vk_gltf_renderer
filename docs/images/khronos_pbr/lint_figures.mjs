// Checks the generated figures: finite numbers, and every coordinate inside the viewBox: the x and y attributes, the points of polylines and
// polygons, and the absolute commands of path data (relative commands are not checked). Text extents are estimated, not measured.
// Exits with a nonzero status when a figure has an issue. Usage: node lint_figures.mjs [files...]
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = dirname(fileURLToPath(import.meta.url));
const files = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(dir).filter((f) => f.endsWith('.svg'));
let bad = 0;
for (const f of files) {
  const s = readFileSync(join(dir, f), 'utf8');
  const vb = s.match(/viewBox="0 0 (\d+) (\d+)"/);
  if (!vb) { console.log(`${f}: no viewBox`); bad++; continue; }
  const [W, H] = [+vb[1], +vb[2]];
  const issues = [];
  if (/NaN|undefined|Infinity/.test(s)) issues.push('NaN/undefined/Infinity');
  for (const m of s.matchAll(/\b(?:x|cx|x1|x2)="(-?[\d.]+)"/g)) if (+m[1] < -1 || +m[1] > W + 1) issues.push(`x=${m[1]}`);
  for (const m of s.matchAll(/\b(?:y|cy|y1|y2)="(-?[\d.]+)"/g)) if (+m[1] < -1 || +m[1] > H + 1) issues.push(`y=${m[1]}`);
  for (const m of s.matchAll(/points="([^"]*)"/g)) for (const p of m[1].trim().split(/\s+/)) { const [x, y] = p.split(',').map(Number); if (!(x >= -1 && x <= W + 1 && y >= -1 && y <= H + 1)) { issues.push(`point ${p}`); break; } }
  // path data: the end points of the absolute commands (M L T, H, V, C S Q, and the end point of A)
  for (const m of s.matchAll(/\bd="([^"]*)"/g)) {
    const arity = { M: 2, L: 2, T: 2, C: 6, S: 4, Q: 4, A: 7, H: 1, V: 1 };
    for (const seg of m[1].matchAll(/([MLTCSQAHVZmltcsqahvz])([^MLTCSQAHVZmltcsqahvz]*)/g)) {
      const cmd = seg[1], nums = (seg[2].match(/-?\d*\.?\d+(?:e[-+]?\d+)?/gi) || []).map(Number);
      if (!(cmd in arity)) continue;
      const n = arity[cmd];
      for (let k = 0; k + n <= nums.length; k += n) {
        const a = nums.slice(k, k + n);
        const xy = cmd === 'H' ? [[a[0], null]] : cmd === 'V' ? [[null, a[0]]] : cmd === 'A' ? [[a[5], a[6]]] : a.reduce((acc, v, i) => (i % 2 ? (acc[acc.length - 1][1] = v, acc) : (acc.push([v, null]), acc)), []);
        for (const [x, y] of xy) if ((x !== null && !(x >= -1 && x <= W + 1)) || (y !== null && !(y >= -1 && y <= H + 1))) issues.push(`path ${cmd} ${x ?? ''},${y ?? ''}`);
      }
    }
  }
  // rough text extents: 0.5 em per character (real text is narrower, so a flagged line is worth a look, not always a defect)
  for (const m of s.matchAll(/<text ([^>]*)>([^<]*)<\/text>/g)) {
    const at = (n) => (m[1].match(new RegExp(`${n}="([^"]*)"`)) || [])[1];
    if (m[1].includes('transform=')) continue;
    const x = +at('x'), size = +(at('font-size') || 15), anchor = at('text-anchor') || 'start', w = m[2].length * size * 0.5;
    const x0 = anchor === 'middle' ? x - w / 2 : anchor === 'end' ? x - w : x, x1 = x0 + w;
    if (x0 < -1 || x1 > W + 1) issues.push(`text "${m[2].slice(0, 28)}" spans ${Math.round(x0)}..${Math.round(x1)}`);
  }
  if (issues.length) { console.log(`${f}: ${[...new Set(issues)].slice(0, 6).join(', ')}`); bad++; }
}
console.log(bad ? `${bad} figure(s) with issues` : `${files.length} figures ok`);
process.exitCode = bad ? 1 : 0;

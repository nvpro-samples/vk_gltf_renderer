// Shared helpers of the figure scripts of docs/khronos_pbr_*.md: the visual language (colors, arrows, text) and swatches.

import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const OUT = dirname(fileURLToPath(import.meta.url));

// ---------------------------------------------------------------------------------------------
// Visual language (shared with the math companion): one color per vector, one per lobe.
// ---------------------------------------------------------------------------------------------
export const C = {
  bg: '#ffffff',
  ink: '#1f2937',
  muted: '#6b7280',
  grid: '#e5e7eb',
  normal: '#111827',
  V: '#2563eb',      // view direction
  L: '#d97706',      // light / next direction (warm: light energy)
  diffuse: '#b91c1c',
  ggx: '#0891b2',    // glossy specular
};
export const FONT = "font-family=\"system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif\"";

export const f1 = (x) => (Math.round(x * 10) / 10).toString();
export const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');

export function svg(w, h, body, title, desc) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-labelledby="t d">
<title id="t">${esc(title)}</title><desc id="d">${esc(desc)}</desc>
<defs>
  <marker id="aV" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${C.V}"/></marker>
  <marker id="aL" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${C.L}"/></marker>
  <marker id="aS" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${C.ink}"/></marker>
  <marker id="aN" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${C.normal}"/></marker>
</defs>
<rect width="${w}" height="${h}" rx="10" fill="${C.bg}"/>
${body}
</svg>
`;
}
export const text = (x, y, s, o = {}) =>
  `<text x="${f1(x)}" y="${f1(y)}" ${FONT} font-size="${o.size ?? 15}" fill="${o.fill ?? C.ink}" text-anchor="${o.anchor ?? 'start'}"${o.weight ? ` font-weight="${o.weight}"` : ''}${o.italic ? ' font-style="italic"' : ''}>${esc(s)}</text>`;
export const line = (x1, y1, x2, y2, o = {}) =>
  `<line x1="${f1(x1)}" y1="${f1(y1)}" x2="${f1(x2)}" y2="${f1(y2)}" stroke="${o.stroke ?? C.ink}" stroke-width="${o.w ?? 1.5}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}${o.marker ? ` marker-end="url(#${o.marker})"` : ''}/>`;

// Linear RGB in [0,1] -> sRGB hex, for swatches.
export const enc = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);
export const hex = (rgb) => rgb.map((c) => Math.round(255 * Math.min(1, Math.max(0, enc(c)))).toString(16).padStart(2, '0')).join('');

export const swatchRect = (x, y, rgb, s = 22) =>
  `<rect x="${f1(x)}" y="${f1(y)}" width="${s}" height="${s}" rx="4" fill="#${hex(rgb)}" stroke="${C.muted}"/>`;


// ---------------------------------------------------------------------------------------------
// Drawing helpers shared by the figure scripts.
// ---------------------------------------------------------------------------------------------
export const write = (name, content) => writeFileSync(join(OUT, name), content);

// More lobe and medium colors (one color per lobe, one per medium: the shared visual language).
export const K = {
  coat: '#7c3aed', sheen: '#db2777', ggx: C.ggx, diffuse: C.diffuse, btdf: '#0d9488', dt: '#65a30d',
  airBg: '#ffffff', glassBg: '#cffafe', fogBg: '#e5e7eb',
  accent: '#16a34a',
};

export const rect = (x, y, w, h, o = {}) =>
  `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" rx="${o.r ?? 0}" fill="${o.fill ?? 'none'}"${o.op ? ` fill-opacity="${o.op}"` : ''} stroke="${o.stroke ?? 'none'}" stroke-width="${o.w ?? 1.5}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}/>`;
export const circle = (x, y, r, o = {}) =>
  `<circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(r)}" fill="${o.fill ?? 'none'}"${o.op ? ` fill-opacity="${o.op}"` : ''} stroke="${o.stroke ?? 'none'}" stroke-width="${o.w ?? 1.5}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}/>`;
export const poly = (pts, o = {}) =>
  `<polyline points="${pts.map((p) => `${f1(p[0])},${f1(p[1])}`).join(' ')}" fill="${o.fill ?? 'none'}"${o.op ? ` fill-opacity="${o.op}"` : ''} stroke="${o.stroke ?? C.ink}" stroke-width="${o.w ?? 2}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}${o.marker ? ` marker-end="url(#${o.marker})"` : ''} stroke-linejoin="round" stroke-linecap="round"/>`;
export const polygon = (pts, o = {}) =>
  `<polygon points="${pts.map((p) => `${f1(p[0])},${f1(p[1])}`).join(' ')}" fill="${o.fill ?? 'none'}"${o.op ? ` fill-opacity="${o.op}"` : ''} stroke="${o.stroke ?? 'none'}" stroke-width="${o.w ?? 1.5}"/>`;

// A numbered title strip at the top of a figure.
export const title = (W, s) => text(W / 2, 28, s, { anchor: 'middle', size: 18, weight: 700 });

// A graph frame: axes with ticks and labels. Returns the svg fragment and the mappings to pixels.
export function frame(x0, y0, w, h, xr, yr, o = {}) {
  const X = (v) => x0 + ((v - xr[0]) / (xr[1] - xr[0])) * w;
  const Y = (v) => y0 + h - ((v - yr[0]) / (yr[1] - yr[0])) * h;
  let b = '';
  for (const t of o.yticks ?? []) {
    b += line(x0, Y(t), x0 + w, Y(t), { stroke: C.grid, w: 1 });
    b += text(x0 - 8, Y(t) + 5, o.yfmt ? o.yfmt(t) : String(t), { anchor: 'end', size: 13, fill: C.muted });
  }
  for (const t of o.xticks ?? []) {
    b += line(X(t), y0, X(t), y0 + h, { stroke: C.grid, w: 1 });
    b += text(X(t), y0 + h + 20, o.xfmt ? o.xfmt(t) : String(t), { anchor: 'middle', size: 13, fill: C.muted });
  }
  b += line(x0, y0 + h, x0 + w, y0 + h, { stroke: C.ink, w: 1.5 });
  b += line(x0, y0, x0, y0 + h, { stroke: C.ink, w: 1.5 });
  if (o.xlabel) b += text(x0 + w / 2, y0 + h + 42, o.xlabel, { anchor: 'middle', size: 14 });
  if (o.ylabel) b += `<text transform="translate(${x0 - 48},${y0 + h / 2}) rotate(-90)" ${FONT} font-size="14" fill="${C.ink}" text-anchor="middle">${esc(o.ylabel)}</text>`;
  return { b, X, Y };
}

// A curve y(x) sampled on n points.
export function curve(fr, f, xr, n, o = {}) {
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const x = xr[0] + ((xr[1] - xr[0]) * i) / n;
    pts.push([fr.X(x), fr.Y(f(x))]);
  }
  return poly(pts, o);
}

// A dot with a label, to mark a worked example on a graph.
export const mark = (x, y, s, o = {}) =>
  circle(x, y, 6, { fill: o.fill ?? C.L, stroke: '#fff', w: 2 }) +
  (s ? text(x + (o.dx ?? 10), y + (o.dy ?? -10), s, { size: 13, weight: 600, anchor: o.anchor ?? 'start', fill: o.tfill ?? C.ink }) : '');

// An arc from angle a0 to a1 (radians, measured from the +x axis, y up) around (cx, cy), as an svg path.
export function arc(cx, cy, r, a0, a1, o = {}) {
  const p = (a) => [cx + r * Math.cos(a), cy - r * Math.sin(a)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  const large = Math.abs(a1 - a0) > Math.PI ? 1 : 0;
  const sweep = a1 > a0 ? 0 : 1;
  return `<path d="M${f1(x0)},${f1(y0)} A${r},${r} 0 ${large} ${sweep} ${f1(x1)},${f1(y1)}" fill="none" stroke="${o.stroke ?? C.ink}" stroke-width="${o.w ?? 1.5}"/>`;
}

// Arrows of the visual language: V blue, L amber, normals black.
export const arrowV = (x1, y1, x2, y2) => line(x1, y1, x2, y2, { stroke: C.V, w: 3, marker: 'aV' });
export const arrowL = (x1, y1, x2, y2) => line(x1, y1, x2, y2, { stroke: C.L, w: 3, marker: 'aL' });
export const arrowN = (x1, y1, x2, y2) => line(x1, y1, x2, y2, { stroke: C.normal, w: 3, marker: 'aN' });
export const arrowS = (x1, y1, x2, y2, dash) => line(x1, y1, x2, y2, { stroke: C.ink, w: 2.2, dash, marker: 'aS' });

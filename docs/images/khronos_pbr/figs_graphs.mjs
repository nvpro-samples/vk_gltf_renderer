// Graphs of docs/pathtracer_walkthrough.md (and the companion): every curve is computed from the formula the text quotes,
// and the worked example of the text is marked as a dot. Run through generate_figures.mjs.
//
// S08 cos, S11 polar slice, S18 inverse square, S23 throughput, S25 MIS weights, S27 roulette, S28 tone curve, S33 Fresnel,
// S34 lobe slices, S37 coat and sheen, S39 budget, S40 budget flow, S44 Snell, S47 transmittance, S50 scatter chance, S52 phase function.

import { C, K, FONT, f1, esc, svg, text, line, hex, swatchRect, write, rect, circle, poly, polygon, title, frame, curve, mark, arrowV, arrowL } from './figlib.mjs';

const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const RGBC = ['#dc2626', '#16a34a', '#2563eb'];

// ------------------------------------------------------------------------------------------ S23
{
  const W = 760, H = 440;
  const stages = [['start', [1, 1, 1]], ['after the paint\n× (0.8, 0.2, 0.2)', [0.8, 0.2, 0.2]], ['after a gray wall\n× (0.9, 0.9, 0.9)', [0.72, 0.18, 0.18]], ['after another\n× (0.9, 0.9, 0.9)', [0.648, 0.162, 0.162]]];
  const fr = frame(90, 60, 620, 270, [0, 4], [0, 1], { yticks: [0, 0.25, 0.5, 0.75, 1], ylabel: 'what the path carries' });
  let b = title(W, 'Throughput multiplies at every bounce') + fr.b;
  stages.forEach(([name, rgb], i) => {
    const gx = fr.X(i) + 18, bw = 36;
    rgb.forEach((v, c) => {
      const x = gx + c * (bw + 4);
      b += rect(x, fr.Y(v), bw, fr.Y(0) - fr.Y(v), { fill: RGBC[c], r: 3 });
      b += text(x + bw / 2, fr.Y(v) - 6, String(+v.toFixed(3)), { anchor: 'middle', size: 12, weight: 600 });
    });
    name.split('\n').forEach((ln, k) => { b += text(gx + 58, fr.Y(0) + 24 + k * 16, ln, { anchor: 'middle', size: 13 }); });
    b += swatchRect(gx + 47, fr.Y(0) + 58, rgb, 22);
  });
  write('S23_throughput.svg', svg(W, H + 40, b, 'S23 Throughput across bounces', 'Grouped bars of the red, green and blue throughput: 1,1,1 at the start; 0.8, 0.2, 0.2 after the paint; 0.72, 0.18, 0.18 after a gray bounce; 0.648, 0.162, 0.162 after another.'));
}

// ------------------------------------------------------------------------------------------ S25
// The two MIS weights at the mirror direction of the glossy lobe, for a light that covers 0.05 sr, as roughness grows.
{
  const W = 760, H = 460;
  const NV = 0.6, pl = 20;
  const T = (mu, al) => Math.sqrt(1 + (al * al * (1 - mu * mu)) / (mu * mu));
  const dens = (r) => { const al = r * r; const G1 = 2 / (T(NV, al) + 1); return (1 / (Math.PI * al * al)) * G1 / (4 * NV); };
  const lg = (v) => Math.log10(v);
  const fr = frame(90, 60, 600, 290, [lg(0.05), 0], [0, 1], { xticks: [lg(0.05), lg(0.1), lg(0.2), lg(0.5), 0], xfmt: (t) => (10 ** t).toFixed(2).replace(/0$/, ''), yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'roughness of the glossy surface (log scale): sharp → rough', ylabel: 'share of the work' });
  const wl = (r) => pl / (pl + dens(r)), wb = (r) => dens(r) / (pl + dens(r));
  const f = (g) => (t) => g(10 ** t);
  let b = title(W, 'Two ways to find a lamp: who counts where') + fr.b;
  b += curve(fr, f(wl), [lg(0.05), 0], 200, { stroke: C.L, w: 3.5 });
  b += curve(fr, f(wb), [lg(0.05), 0], 200, { stroke: C.V, w: 3.5 });
  let rc = 0.05; for (let r = 0.05; r < 1; r += 0.0005) if (wl(r) >= wb(r)) { rc = r; break; }
  b += mark(fr.X(lg(rc)), fr.Y(0.5), `equal near roughness ${rc.toFixed(2)}`, { dx: 12, dy: -14 });
  b += text(fr.X(lg(0.055)), fr.Y(0.4), 'the surface\'s own bounce wins', { size: 15, fill: C.V, weight: 700 });
  b += text(fr.X(0), fr.Y(0.4), 'asking the lamp wins', { anchor: 'end', size: 15, fill: C.L, weight: 700 });
  b += text(W / 2, H - 14, 'A lamp of 0.05 sr, seen at 53°, in the mirror direction. The shares add to 1.', { anchor: 'middle', size: 13, fill: C.muted });
  console.log(`S25: the shares cross at roughness ${rc.toFixed(3)}`);
  write('S25_mis_weights.svg', svg(W, H, b, 'S25 MIS weights against roughness', `The share of the light technique rises from nearly 0 to nearly 1 and the share of the bounce technique falls from nearly 1 to nearly 0 as the surface gets rougher, crossing near roughness ${rc.toFixed(2)}.`));
}

// ------------------------------------------------------------------------------------------ S27
{
  const W = 760, H = 420;
  let b = title(W, 'Russian roulette changes the paths, not the average');
  const panel = (x0, q, val, label1, label2, avgLabel) => {
    const fr = frame(x0, 70, 270, 230, [0, 2], [0, Math.max(2.2, val * 1.1)], { yticks: [0, 1, 2], ylabel: 'what the surviving path carries' });
    let s = fr.b;
    const bw = 70;
    s += rect(fr.X(0.5) - bw / 2, fr.Y(0) - 2, bw, 4, { fill: C.muted });
    s += rect(fr.X(1.5) - bw / 2, fr.Y(val), bw, fr.Y(0) - fr.Y(val), { fill: K.btdf, r: 3 });
    s += text(fr.X(0.5), fr.Y(0) + 22, label1, { anchor: 'middle', size: 13 });
    s += text(fr.X(1.5), fr.Y(0) + 22, label2, { anchor: 'middle', size: 13 });
    s += text(fr.X(0.5), fr.Y(0) - 12, `chance ${(1 - q).toFixed(2).replace(/0+$/, '')}`, { anchor: 'middle', size: 12, fill: C.muted });
    s += text(fr.X(1.5), fr.Y(val) - 8, `chance ${q}`, { anchor: 'middle', size: 12, fill: C.muted });
    s += line(fr.X(0), fr.Y(q * val), fr.X(2), fr.Y(q * val), { stroke: C.L, w: 2.5, dash: '7 5' });
    s += text(fr.X(0.5), fr.Y(q * val) - 8, avgLabel, { anchor: 'middle', size: 14, fill: C.L, weight: 700 });
    return s;
  };
  b += panel(70, 0.5, 2, 'stopped: 0', 'continues: ×2', 'average = 1');
  b += panel(440, 0.72, 1 / 0.72, 'stopped: 0', 'continues: ×1.39', 'average = 1');
  b += text(205, 372, 'q = 0.5', { anchor: 'middle', size: 15, weight: 700 });
  b += text(575, 372, 'q = 0.72 (an example chance to continue)', { anchor: 'middle', size: 15, weight: 700 });
  b += text(W / 2, 404, 'Survivors carry 1 ÷ q times as much, so the average of all paths, stopped ones included, is unchanged.', { anchor: 'middle', size: 13, fill: C.muted });
  write('S27_roulette.svg', svg(W, H, b, 'S27 Russian roulette', 'Two panels of bars. With a continue probability of 0.5, half the paths carry 0 and half carry 2, and the dashed average is 1. With 0.72, 28 percent carry 0 and 72 percent carry 1.39, and the average is 1.'));
}

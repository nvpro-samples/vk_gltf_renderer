// Generates the figures of docs/pathtracer_walkthrough.md that are computed or drawn from numbers.
//
//   node docs/images/khronos_pbr/generate_figures.mjs
//
// No dependencies. Output is written next to this script. Graphs are computed from the same formulas the
// text quotes (the plastic example of docs/khronos_pbr_implementation.md, section 3.2) so the numbers cannot drift; the
// script prints the values it checks against the text.
//
// Figures: S01, S03, S13, S14, S15 here; the others are in figs_graphs.mjs and figs_sketches.mjs.

import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { OUT, C, FONT, f1, esc, svg, text, line, enc, hex, swatchRect } from './figlib.mjs';

// ---------------------------------------------------------------------------------------------
// The plastic example of math §27.1: base color (0.8,0.2,0.2), roughness 0.5 (alpha 0.25), view at
// 53.13 degrees, light at the mirror direction.
// ---------------------------------------------------------------------------------------------
const ALPHA = 0.25;
const NV = 0.6;
const THETA_V = Math.acos(NV);                 // 53.13 degrees
const V = [-Math.sin(THETA_V), 0, Math.cos(THETA_V)]; // view, on the left
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

const ggxD = (hz) => (ALPHA * ALPHA) / (Math.PI * (hz * hz * (ALPHA * ALPHA - 1) + 1) ** 2);
const ggxG1 = (nv) => (2 * nv) / (nv + Math.sqrt(ALPHA * ALPHA + (1 - ALPHA * ALPHA) * nv * nv));

// Densities (per unit solid angle) of the two lobe samplers, for a direction L (local frame, N = +z).
const pdfDiffuse = (L) => (L[2] > 0 ? L[2] / Math.PI : 0);
const pdfGloss = (L) => {
  if (L[2] <= 0) return 0;
  const H = norm([V[0] + L[0], V[1] + L[1], V[2] + L[2]]);
  return (ggxD(H[2]) * ggxG1(NV)) / (4 * NV);
};

// Seeded random numbers so the figures are reproducible.
function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sampleDiffuse = (u1, u2) => {
  const r = Math.sqrt(u1), phi = 2 * Math.PI * u2;
  return [r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(1 - u1)];
};
// Visible-normal sampling of GGX (Heitz), then mirror V about the sampled half vector.
const sampleGloss = (u1, u2) => {
  const Vh = norm([ALPHA * V[0], ALPHA * V[1], V[2]]);
  const lensq = Vh[0] * Vh[0] + Vh[1] * Vh[1];
  const T1 = lensq > 0 ? [-Vh[1] / Math.sqrt(lensq), Vh[0] / Math.sqrt(lensq), 0] : [1, 0, 0];
  const T2 = cross(Vh, T1);
  const r = Math.sqrt(u1), phi = 2 * Math.PI * u2;
  const t1 = r * Math.cos(phi);
  let t2 = r * Math.sin(phi);
  const s = 0.5 * (1 + Vh[2]);
  t2 = (1 - s) * Math.sqrt(1 - t1 * t1) + s * t2;
  const z = Math.sqrt(Math.max(0, 1 - t1 * t1 - t2 * t2));
  const Nh = [0, 1, 2].map((i) => t1 * T1[i] + t2 * T2[i] + z * Vh[i]);
  const H = norm([ALPHA * Nh[0], ALPHA * Nh[1], Math.max(0, Nh[2])]);
  const vh = dot(V, H);
  return [2 * vh * H[0] - V[0], 2 * vh * H[1] - V[1], 2 * vh * H[2] - V[2]];
};

// Values the chapter quotes (math §27.1), recomputed here as a check.
const L_MIRROR = [Math.sin(THETA_V), 0, Math.cos(THETA_V)];
const pDiff = pdfDiffuse(L_MIRROR);
const pGloss = pdfGloss(L_MIRROR);
console.log(`diffuse density at L: ${pDiff.toFixed(4)}  (text: 0.19; math §27.1: 0.190986)`);
console.log(`glossy density at L : ${pGloss.toFixed(4)}  (text: 2.07; math §27.1: 2.06618)`);

// ---------------------------------------------------------------------------------------------
// Swatches used by the tables of chapter 5.
// ---------------------------------------------------------------------------------------------
const swatches = {
  diffuseValue: [0.145175, 0.036294, 0.036294],
  specularValue: [0.100317, 0.100317, 0.100317],
  sum: [0.245492, 0.136611, 0.136611],
  weight: [0.8, 0.2, 0.2],
  // chapter 1 mini ledger: the sky bounce
  white: [1, 1, 1],
  sky: [0.5, 0.6, 0.9],
  skyContribution: [0.4, 0.12, 0.18],
  black: [0, 0, 0],
  // chapters 6 to 10: the lamp, the sky by the bounce (MIS share 0.83), one sample, the tone mapped pixel
  lampContribution: [0.490984, 0.273222, 0.273222],
  skyByBounce: [0.331039, 0.099312, 0.148967],
  oneSample: [0.822023, 0.372534, 0.422189],
  oneSampleToneMapped: [0.451159, 0.27142, 0.296859],
  // chapter 11: the 30 % metallic mix at the pair of directions of chapter 5
  metallicMix: [0.656242, 0.221365, 0.221365],
  // chapters 14 and 15: the amber glass over two units, and the sky seen through it
  amberGlass2: [0.81, 0.25, 0.04],
  skyThroughAmber: [0.405, 0.15, 0.036],
  // chapter 18: the coated plastic (lamp, one sample) and the milky glass
  coatedLamp: [0.667152, 0.460241, 0.460241],
  coatedSample: [0.99819, 0.559553, 0.609209],
  milkyGlass: [0.35, 0.42, 0.63],
  // chapter 4: the ledger of light and surface
  yellow: [1, 1, 0],
  redUnderYellow: [0.8, 0.2, 0],
};

// ---------------------------------------------------------------------------------------------
// S13 Sketch: the same hit twice, evaluation and sampling.
// ---------------------------------------------------------------------------------------------
function figS13() {
  const W = 920, H = 495;
  const R = 175;
  const sx = Math.sin(THETA_V), cz = Math.cos(THETA_V);
  let b = '';

  const panel = (x0, title, subtitle) => {
    const cx = x0 + 215, cy = 318;
    b += text(x0 + 215, 34, title, { anchor: 'middle', size: 20, weight: 600 });
    b += text(x0 + 215, 58, subtitle, { anchor: 'middle', size: 14, fill: C.muted });
    // surface
    b += `<rect x="${x0 + 20}" y="${cy}" width="390" height="14" rx="3" fill="#d6d3d1"/>`;
    b += line(cx, cy, cx, cy - R, { stroke: C.normal, w: 2, marker: 'aN' });
    b += text(cx + 8, cy - R + 8, 'N', { weight: 700, size: 16 });
    // view arrow (leaves the hit toward the camera)
    b += line(cx, cy, cx - R * sx, cy - R * cz, { stroke: C.V, w: 3, marker: 'aV' });
    b += text(cx - R * sx - 8, cy - R * cz - 8, 'V', { fill: C.V, weight: 700, size: 18, anchor: 'end' });
    return { cx, cy };
  };
  const arc = (cx, cy, sign, rad = 52) => {
    const x2 = cx + sign * rad * sx, y2 = cy - rad * cz;
    const sweep = sign > 0 ? 1 : 0;
    return `<path d="M ${f1(cx)} ${f1(cy - rad)} A ${rad} ${rad} 0 0 ${sweep} ${f1(x2)} ${f1(y2)}" fill="none" stroke="${C.muted}" stroke-width="1.5"/>`;
  };

  // Left: evaluation.
  {
    const { cx, cy } = panel(20, 'Evaluation', 'both directions known: two arrows in, one number out');
    b += line(cx, cy, cx + R * sx, cy - R * cz, { stroke: C.L, w: 3, marker: 'aL' });
    b += text(cx + R * sx + 8, cy - R * cz - 8, 'L', { fill: C.L, weight: 700, size: 18 });
    b += arc(cx, cy, -1) + arc(cx, cy, 1);
    b += text(cx - 80, cy - 70, '53°', { fill: C.muted, size: 14, anchor: 'middle' });
    b += text(cx + 80, cy - 70, '53°', { fill: C.muted, size: 14, anchor: 'middle' });
    // output box
    b += `<rect x="40" y="386" width="350" height="68" rx="8" fill="#f9fafb" stroke="${C.grid}"/>`;
    b += text(56, 410, 'The surface answers with one RGB:', { size: 14, fill: C.muted });
    b += swatchRect(56, 420, swatches.sum, 26);
    b += text(92, 439, '(0.245, 0.137, 0.137)', { size: 17, weight: 600 });
    b += text(300, 439, 'no dice', { size: 14, fill: C.muted, italic: true });
  }

  // Right: sampling.
  {
    const x0 = 480;
    const { cx, cy } = panel(x0, 'Sampling', 'only V known: one arrow in, a new arrow and a weight out');
    // lobes drawn first, behind the arrows
    // paint (cosine) lobe: a circle tangent to the surface, diameter 0.9 R
    const rp = 0.30 * R;
    b += `<circle cx="${f1(cx)}" cy="${f1(cy - rp)}" r="${f1(rp)}" fill="${C.diffuse}" fill-opacity="0.13" stroke="${C.diffuse}" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    // glossy lobe: a teardrop along the mirror direction
    const ang = Math.atan2(cz, sx); // direction angle of mirror, measured from +x
    const gl = 0.92 * R, gw = 0.075 * R;
    b += `<ellipse cx="${f1(cx + 0.5 * gl * Math.cos(ang) * 1)}" cy="${f1(cy - 0.5 * gl * Math.sin(ang) * 1)}" rx="${f1(0.5 * gl)}" ry="${f1(gw)}" transform="rotate(${f1(-ang * 180 / Math.PI)} ${f1(cx + 0.5 * gl * Math.cos(ang))} ${f1(cy - 0.5 * gl * Math.sin(ang))})" fill="${C.ggx}" fill-opacity="0.22" stroke="${C.ggx}" stroke-width="1.5"/>`;
    b += text(cx, cy - 2 * rp - 8, 'paint lobe', { size: 13, fill: C.diffuse, anchor: 'middle' });
    b += text(cx + 0.6 * R * sx + 22, cy - 0.6 * R * cz + 30, 'glossy lobe', { size: 13, fill: C.ggx });
    // chosen L
    b += line(cx, cy, cx + R * sx, cy - R * cz, { stroke: C.L, w: 3, marker: 'aL', dash: '9 5' });
    b += text(cx + R * sx + 8, cy - R * cz - 8, 'L', { fill: C.L, weight: 700, size: 18 });
    b += text(cx + R * sx + 6, cy - R * cz + 12, 'picked', { fill: C.L, size: 12, italic: true });
    // output box
    b += `<rect x="${x0 + 20}" y="386" width="390" height="80" rx="8" fill="#f9fafb" stroke="${C.grid}"/>`;
    b += text(x0 + 36, 406, 'Dice choose a lobe, then L. The answer:', { size: 14, fill: C.muted });
    b += swatchRect(x0 + 36, 414, swatches.weight, 22);
    b += text(x0 + 68, 431, 'weight (0.8, 0.2, 0.2) if paint   ·   0.974 if glossy', { size: 14, weight: 600 });
    b += text(x0 + 36, 455, 'density 0.19 (paint)   ·   2.07 (glossy)', { size: 14, weight: 600 });
  }

  // divider
  b += line(460, 80, 460, 470, { stroke: C.grid, w: 1.5, dash: '4 4' });
  b += text(
    W / 2, H - 10,
    'V (blue) and L (amber) point away from the surface. Angles from the normal N are 53°, so cos 53° = 0.6. L is where a mirror would send V.',
    { size: 12.5, fill: C.muted, anchor: 'middle' },
  );
  return svg(W, H, b,
    'S13 Evaluation and sampling at the same hit',
    'Two panels of one surface with the normal N, the view direction V and the light direction L at 53 degrees on either side. Left: evaluation takes both V and L and returns one RGB number. Right: sampling takes only V, shows a wide paint lobe and a narrow glossy lobe, picks L and returns a weight and a density.');
}

// ---------------------------------------------------------------------------------------------
// S14 Graph: darts on a strip. Left the strip and the two dart patterns, right the running averages.
// ---------------------------------------------------------------------------------------------
function figS14() {
  const W = 920, H = 470;
  const heights = [1, 1, 1, 5];
  const uniform = [0.25, 0.25, 0.25, 0.25];
  const favor = [0.125, 0.125, 0.125, 0.625];
  const area = heights.reduce((s, h) => s + h * 0.25, 0); // 2
  let b = '';
  b += text(W / 2, 30, 'Dividing by the probability keeps the average honest', { anchor: 'middle', size: 20, weight: 600 });

  // ---- left: strip with bars
  const bx = 60, by = 250, bw = 80, ys = 28; // baseline y = by, 1 unit = ys px
  b += text(bx, 62, 'A strip cut in four equal sections', { size: 15, weight: 600 });
  b += text(bx, 82, 'true area = ¼ × (1 + 1 + 1 + 5) = 2', { size: 14, fill: C.muted });
  for (let i = 0; i < 4; i++) {
    const h = heights[i] * ys;
    b += `<rect x="${bx + i * bw}" y="${f1(by - h)}" width="${bw}" height="${f1(h)}" fill="${i === 3 ? '#fde68a' : '#e0e7ff'}" stroke="${C.ink}" stroke-width="1.2"/>`;
    b += text(bx + i * bw + bw / 2, by - h - 6, `${heights[i]}`, { anchor: 'middle', size: 14, weight: 600 });
  }
  b += line(bx - 6, by, bx + 4 * bw + 6, by, { w: 1.5 });
  let ty = by + 26;
  const table2 = (title, color, data) => {
    b += text(bx, ty, title, { size: 13, weight: 700, fill: color });
    ty += 20;
    for (const [label, vals] of data) {
      b += text(bx, ty, label, { size: 12, fill: C.muted });
      vals.forEach((v, i) => { b += text(bx + 175 + i * 52, ty, v, { anchor: 'middle', size: 14, weight: 600 }); });
      ty += 19;
    }
    ty += 8;
  };
  table2('Uniform darts', C.muted, [
    ['chance', uniform.map(String)],
    ['density = chance ÷ ¼', uniform.map((x) => String(x * 4))],
    ['estimate = height ÷ density', heights.map((h, i) => String(h / (uniform[i] * 4)))],
  ]);
  table2('Darts that favor the tall section', C.L, [
    ['chance', favor.map(String)],
    ['density = chance ÷ ¼', favor.map((x) => String(x * 4))],
    ['estimate = height ÷ density', heights.map((h, i) => String(h / (favor[i] * 4)))],
  ]);

  // ---- right: running averages
  const gx = 530, gy = 70, gw = 360, gh = 300; // chart box
  b += text(gx, 62, 'Each dart’s estimate, and the running average', { size: 15, weight: 600 });
  const N = 40, ymax = 5.5;
  const X = (n) => gx + 40 + ((n - 1) / (N - 1)) * (gw - 50);
  const Y = (v) => gy + 20 + (1 - v / ymax) * (gh - 30);
  for (const v of [0, 1, 2, 3, 4, 5]) {
    b += line(gx + 34, Y(v), gx + gw, Y(v), { stroke: C.grid, w: 1 });
    b += text(gx + 28, Y(v) + 4, `${v}`, { anchor: 'end', size: 12, fill: C.muted });
  }
  b += line(gx + 34, Y(area), gx + gw, Y(area), { stroke: C.ink, w: 1.5, dash: '6 4' });
  b += text(gx + gw, Y(area) - 6, 'true area 2', { anchor: 'end', size: 12 });
  b += text(gx + 34 + (gw - 34) / 2, gy + gh + 10, 'darts thrown', { anchor: 'middle', size: 12, fill: C.muted });
  for (const n of [1, 10, 20, 30, 40]) b += text(X(n), gy + gh - 8, `${n}`, { anchor: 'middle', size: 11, fill: C.muted });

  // uniform darts: chance 1/4 per section, estimate = height
  const rand = rng(7);
  let sum = 0;
  const est = [], avg = [];
  for (let n = 1; n <= N; n++) {
    const s = Math.min(3, Math.floor(rand() * 4));
    const e = heights[s] / (uniform[s] * 4);
    est.push(e); sum += e; avg.push(sum / n);
  }
  est.forEach((e, i) => { b += `<circle cx="${f1(X(i + 1))}" cy="${f1(Y(e))}" r="3" fill="${C.muted}" fill-opacity="0.55"/>`; });
  b += `<polyline points="${avg.map((v, i) => `${f1(X(i + 1))},${f1(Y(v))}`).join(' ')}" fill="none" stroke="${C.muted}" stroke-width="2.5"/>`;
  // favoring darts: every estimate is 2
  const rand2 = rng(11);
  const est2 = [];
  for (let n = 1; n <= N; n++) {
    const u = rand2();
    const s = u < 0.125 ? 0 : u < 0.25 ? 1 : u < 0.375 ? 2 : 3;
    est2.push(heights[s] / (favor[s] * 4));
  }
  est2.forEach((e, i) => { b += `<circle cx="${f1(X(i + 1))}" cy="${f1(Y(e))}" r="3" fill="${C.L}" fill-opacity="0.8"/>`; });
  b += line(X(1), Y(2), X(N), Y(2), { stroke: C.L, w: 2.5 });

  // legend
  b += `<circle cx="${gx + 50}" cy="${gy + 4}" r="4" fill="${C.muted}"/>`;
  b += text(gx + 60, gy + 8, 'uniform: estimates jump between 1 and 5', { size: 12 });
  b += `<circle cx="${gx + 50}" cy="${gy + 22}" r="4" fill="${C.L}"/>`;
  b += text(gx + 60, gy + 26, 'favoring: every estimate is exactly 2', { size: 12 });
  console.log(`S14: uniform running average after ${N} darts = ${avg[N - 1].toFixed(3)} (target 2); favoring estimates all ${[...new Set(est2)].join(', ')}`);

  b += text(W / 2, H - 14, 'Both patterns average to 2. The better the darts match the shape of the thing measured, the less the answer wobbles.', { anchor: 'middle', size: 13, fill: C.muted });
  return svg(W, H, b,
    'S14 Darts on a strip',
    'Left: a strip of four sections with heights 1, 1, 1 and 5 and a true area of 2, with the chance, density and estimate for uniform darts and for darts that favor the tall section. Right: the estimates of each dart and their running average over 40 darts. Uniform estimates jump between 1 and 5 and settle toward 2; the favoring estimates are all exactly 2.');
}

// ---------------------------------------------------------------------------------------------
// S15 Graph: picks of a lobe sampler (histogram) over the density it draws from, in the V-N plane.
// ---------------------------------------------------------------------------------------------
function figS15() {
  const W = 920, H = 690;
  const N = 200000;
  const DELTA = 0.12; // half-width of the azimuth slab around the V-N plane, radians
  const BIN = 3;      // degrees
  const nbin = 180 / BIN;
  let b = '';
  b += text(W / 2, 30, 'Where the samplers put their picks', { anchor: 'middle', size: 20, weight: 600 });

  const chart = (y0, title, color, sampler, pdf, ymax, ticks, label) => {
    const gx = 90, gw = 770, gh = 220;
    const X = (a) => gx + ((a + 90) / 180) * gw;
    const Y = (v) => y0 + gh - (v / ymax) * gh;
    b += text(gx, y0 - 14, title, { size: 15, weight: 700, fill: color });
    for (const v of ticks) {
      b += line(gx, Y(v), gx + gw, Y(v), { stroke: C.grid, w: 1 });
      b += text(gx - 8, Y(v) + 4, `${v}`, { anchor: 'end', size: 12, fill: C.muted });
    }
    b += line(gx, Y(0), gx + gw, Y(0), { w: 1.5 });
    b += text(18, y0 + gh / 2, 'density', { size: 12, fill: C.muted, anchor: 'middle' }).replace('<text ', `<text transform="rotate(-90 18 ${y0 + gh / 2})" `);
    for (const a of [-90, -60, -30, 0, 30, 60, 90]) {
      b += text(X(a), Y(0) + 18, `${a}°`, { anchor: 'middle', size: 12, fill: C.muted });
    }
    // histogram from picks that fall in the slab around the V-N plane
    const rand = rng(label === 'paint' ? 1 : 2);
    const hist = new Array(nbin).fill(0);
    for (let n = 0; n < N; n++) {
      const L = sampler(rand(), rand());
      if (L[2] <= 0) continue;
      const phi = Math.atan2(L[1], L[0]); // 0 on the L side, +-pi on the V side
      const theta = Math.acos(Math.min(1, L[2]));
      let a;
      if (Math.abs(phi) < DELTA) a = theta * 180 / Math.PI;
      else if (Math.PI - Math.abs(phi) < DELTA) a = -theta * 180 / Math.PI;
      else continue;
      const k = Math.min(nbin - 1, Math.max(0, Math.floor((a + 90) / BIN)));
      hist[k]++;
    }
    let maxErr = 0;
    for (let k = 0; k < nbin; k++) {
      const a0 = -90 + k * BIN, a1 = a0 + BIN;
      const t0 = Math.min(Math.abs(a0), Math.abs(a1)) * Math.PI / 180, t1 = Math.max(Math.abs(a0), Math.abs(a1)) * Math.PI / 180;
      const omega = 2 * DELTA * (Math.cos(t0) - Math.cos(t1));
      const dens = hist[k] / (N * omega);
      b += `<rect x="${f1(X(a0) + 0.5)}" y="${f1(Y(Math.min(dens, ymax)))}" width="${f1(X(a1) - X(a0) - 1)}" height="${f1(Y(0) - Y(Math.min(dens, ymax)))}" fill="${color}" fill-opacity="0.28"/>`;
    }
    // exact density curve in the plane
    const pts = [];
    for (let a = -90; a <= 90; a += 0.5) {
      const r = a * Math.PI / 180;
      pts.push(`${f1(X(a))},${f1(Y(Math.min(pdf([Math.sin(r), 0, Math.cos(r)]), ymax)))}`);
    }
    b += `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
    // our direction
    const a = THETA_V * 180 / Math.PI;
    const dv = pdf(L_MIRROR);
    b += line(X(-a), Y(0), X(-a), Y(0) - 26, { stroke: C.V, w: 2.5, marker: 'aV' });
    b += text(X(-a), Y(0) - 32, 'V', { anchor: 'middle', fill: C.V, weight: 700, size: 15 });
    b += line(X(a), Y(0), X(a), Y(dv), { stroke: C.L, w: 1.5, dash: '4 3' });
    b += `<circle cx="${f1(X(a))}" cy="${f1(Y(dv))}" r="6" fill="${C.L}" stroke="#fff" stroke-width="1.5"/>`;
    b += text(X(a) + 12, Y(dv) + (dv > ymax * 0.5 ? 4 : -8), `at our L: density ${dv.toFixed(dv < 1 ? 2 : 2)}`, { size: 13, weight: 700, fill: C.L });
    return hist;
  };
  chart(70, `Paint lobe: ${N.toLocaleString('en-US')} picks, wide and low`, C.diffuse, sampleDiffuse, pdfDiffuse, 0.35, [0, 0.1, 0.2, 0.3], 'paint');
  chart(380, 'Glossy lobe: the same number of picks, narrow and tall', C.ggx, sampleGloss, pdfGloss, 2.5, [0, 0.5, 1, 1.5, 2, 2.5], 'gloss');
  b += text(W / 2, H - 38, 'Bars: picks that fall in a thin slice around the plane containing V and N, per unit of sky. Line: the exact density.', { anchor: 'middle', size: 12.5, fill: C.muted });
  b += text(W / 2, H - 18, 'Horizontal axis: direction in that plane, measured from the normal (negative on the side of V). Picks below the horizon are not shown.', { anchor: 'middle', size: 12.5, fill: C.muted });
  return svg(W, H, b,
    'S15 Sampled directions over their density',
    'Two histograms of sampled directions in the plane of V and N, each over the exact density curve it was drawn from. The paint lobe is wide and low with density 0.19 at the chosen direction; the glossy lobe is narrow and tall with density 2.07 at the mirror direction.');
}

// ---------------------------------------------------------------------------------------------
// Chapter 1 figures: S01 (the scene with one complete path), S03 (the running average).
// ---------------------------------------------------------------------------------------------
const MEDIUM = { air: '#ffffff', glass: '#a5f3fc', fog: '#9ca3af' };
const numDot = (x, y, n, fill = C.ink) =>
  `<circle cx="${f1(x)}" cy="${f1(y)}" r="11" fill="${fill}" stroke="#fff" stroke-width="1.5"/>` +
  `<text x="${f1(x)}" y="${f1(y + 5)}" ${FONT} font-size="14" font-weight="700" fill="#fff" text-anchor="middle">${n}</text>`;

// A dashed "search" arrow (what we trace) and a solid warm "energy" arrow (what we account for).
const search = (x1, y1, x2, y2) => line(x1, y1, x2, y2, { stroke: C.ink, w: 2.2, dash: '9 6', marker: 'aS' });
const energy = (x1, y1, x2, y2) => line(x1, y1, x2, y2, { stroke: C.L, w: 3, marker: 'aL' });

function figS01() {
  const W = 920, H = 530;
  let b = '';
  b += `<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#93c5fd"/><stop offset="1" stop-color="#f8fafc"/></linearGradient>
<pattern id="weave" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#ffffff" stroke-opacity="0.55" stroke-width="2"/></pattern></defs>`;
  b += `<rect x="0" y="0" width="${W}" height="440" rx="10" fill="url(#sky)"/>`;
  b += `<rect x="0" y="430" width="${W}" height="${H - 430}" fill="#d6d3d1"/>`;
  b += line(0, 430, W, 430, { stroke: '#78716c', w: 2 });
  b += text(W - 30, 28, 'sky (the environment)', { anchor: 'end', size: 14, fill: '#1e3a8a', italic: true });

  // The cast.
  const ball = { x: 470, y: 380, r: 50 };
  b += `<circle cx="${ball.x}" cy="${ball.y}" r="${ball.r}" fill="#dc2626" stroke="#7f1d1d" stroke-width="2"/>`;
  b += `<ellipse cx="${ball.x - 20}" cy="${ball.y - 24}" rx="9" ry="6" transform="rotate(-35 ${ball.x - 20} ${ball.y - 24})" fill="#fff" fill-opacity="0.85"/>`;
  b += `<circle cx="640" cy="385" r="45" fill="#eab308" stroke="#854d0e" stroke-width="2"/><ellipse cx="624" cy="364" rx="10" ry="6" transform="rotate(-35 624 364)" fill="#fff" fill-opacity="0.85"/>`;
  b += `<path d="M190 430 Q200 396 222 404 T262 400 T286 430 Z" fill="#8b5cf6" stroke="#4c1d95" stroke-width="2"/><path d="M190 430 Q200 396 222 404 T262 400 T286 430 Z" fill="url(#weave)"/>`;
  b += `<rect x="740" y="345" width="84" height="85" rx="14" fill="${MEDIUM.glass}" fill-opacity="0.65" stroke="#0891b2" stroke-width="2.5"/><line x1="752" y1="360" x2="752" y2="408" stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-opacity="0.8"/>`;
  b += `<g fill="${MEDIUM.fog}" fill-opacity="0.45"><ellipse cx="690" cy="250" rx="85" ry="34"/><ellipse cx="760" cy="272" rx="70" ry="30"/><ellipse cx="628" cy="268" rx="58" ry="26"/></g>`;
  b += text(690, 255, 'fog', { anchor: 'middle', size: 15, fill: '#374151', italic: true });
  const lamp = { x: 260, y: 112 };
  b += `<circle cx="${lamp.x}" cy="${lamp.y}" r="15" fill="#fde047" stroke="#ca8a04" stroke-width="2.5"/>`;
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4;
    b += line(lamp.x + 21 * Math.cos(a), lamp.y + 21 * Math.sin(a), lamp.x + 30 * Math.cos(a), lamp.y + 30 * Math.sin(a), { stroke: '#ca8a04', w: 2.5 });
  }
  b += text(lamp.x, lamp.y - 38, 'lamp', { anchor: 'middle', size: 14 });
  // object labels on the ground band
  for (const [x, s] of [[238, 'cloth'], [ball.x, 'painted'], [640, 'metal'], [782, 'glass']]) b += text(x, 452, s, { anchor: 'middle', size: 14, weight: 600 });

  // Camera and image plane.
  const O = [78, 300];
  b += `<rect x="40" y="288" width="34" height="24" rx="3" fill="#374151"/><polygon points="74,292 90,284 90,316 74,308" fill="#6b7280"/>`;
  b += text(62, 336, 'camera', { anchor: 'middle', size: 14 });
  b += line(150, 262, 150, 346, { stroke: C.ink, w: 2 });
  for (let y = 262; y <= 346; y += 14) b += line(146, y, 154, y, { stroke: C.ink, w: 1.5 });

  // Geometry of the path.
  const P = [ball.x - 0.6 * ball.r, ball.y - 0.8 * ball.r];           // first hit, (440, 340)
  const d = norm([P[0] - O[0], P[1] - O[1], 0]);
  const n = [-0.6, -0.8, 0];
  const dn = d[0] * n[0] + d[1] * n[1];
  const r = [d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1]];             // mirror bounce (up and slightly right)
  const tSky = (P[1] - 70) / -r[1];
  const S = [P[0] + r[0] * tSky, 70];                                 // where the bounce meets the sky
  const yPix = O[1] + ((150 - O[0]) * (P[1] - O[1])) / (P[0] - O[0]);
  b += `<rect x="144" y="${f1(yPix - 7)}" width="12" height="14" fill="${C.L}" fill-opacity="0.9" stroke="${C.ink}" stroke-width="1.5"/>`;

  // What the path traces: dashed search arrows.
  b += search(O[0] + 12, O[1], P[0] - 2, P[1] - 0.5);
  b += search(P[0], P[1], S[0], S[1] + 6);
  b += search(P[0] - 4, P[1] - 5, lamp.x + 18, lamp.y + 16);
  // What we account for: solid warm arrows, offset beside the dashed ones, pointing toward the camera.
  const perp = (v, k) => [-v[1] * k, v[0] * k];
  const o1 = perp(d, 7), o2 = perp(r, -7);
  b += energy(S[0] + o2[0], S[1] + 10 + o2[1], P[0] + o2[0] - r[0] * 14, P[1] + o2[1] - r[1] * 14);
  b += energy(P[0] + o1[0] - d[0] * 16, P[1] + o1[1] - d[1] * 16, O[0] + 14 + o1[0], O[1] + o1[1]);
  const lampDir = norm([lamp.x - P[0], lamp.y - P[1], 0]);
  const o3 = perp(lampDir, 7);
  b += energy(lamp.x + 14 + o3[0], lamp.y + 14 + o3[1], P[0] + o3[0] + lampDir[0] * 14, P[1] + o3[1] + lampDir[1] * 14);

  // Stops.
  b += numDot(O[0] - 12, 264, 1, C.ink);
  b += numDot(P[0] - 36, P[1] + 30, 2, C.ink);
  b += numDot((P[0] + lamp.x) / 2 + 22, (P[1] + lamp.y) / 2 - 8, 3, C.ink);
  b += numDot((P[0] + S[0]) / 2 + 28, (P[1] + S[1]) / 2, 4, C.ink);
  b += numDot(S[0] + 26, S[1] - 2, 5, '#1d4ed8');
  b += numDot(150, 240, 6, C.ink);
  b += text(S[0] + 42, S[1] + 3, 'sky light arrives', { size: 13, fill: '#1e3a8a' });

  // Legend on the ground band.
  b += text(24, 478, '1 camera ray leaves  ·  2 first hit, on the painted object  ·  3 ask the lamp  ·  4 bounce  ·  5 the sky  ·  6 the pixel', { size: 14 });
  b += `<line x1="24" y1="506" x2="86" y2="506" stroke="${C.ink}" stroke-width="2.2" stroke-dasharray="9 6" marker-end="url(#aS)"/>`;
  b += text(96, 511, 'search: what we trace, in the order 1 to 6, from the camera', { size: 14 });
  b += `<line x1="470" y1="506" x2="532" y2="506" stroke="${C.L}" stroke-width="3" marker-end="url(#aL)"/>`;
  b += text(542, 511, 'light energy: what we count, toward the camera', { size: 14 });
  return svg(W, H, b,
    'S01 One camera path through the scene',
    'A side view of a scene with a camera at the left, an image plane with one pixel highlighted, a lamp, a red painted ball, a purple cloth, a gold metal ball, a glass block and a patch of fog under a blue sky. Dashed arrows show the traced path: the camera ray hits the painted ball, a connection goes to the lamp, and the bounce flies up to the sky. Solid warm arrows show light energy travelling back along the same path to the camera.');
}

// S03: the running average of one pixel, six runs, with the typical wobble band.
function figS03() {
  const W = 920, H = 450;
  const NMAX = 1024, SIGMA = Math.sqrt(1 / 12); // a sample is uniform in [0,1]: mean 0.5, spread 0.289
  const gx = 90, gy = 70, gw = 770, gh = 280;
  const X = (n) => gx + (Math.log(n) / Math.log(NMAX)) * gw;
  const Y = (v) => gy + (1 - v) * gh;
  let b = '';
  b += text(W / 2, 30, 'One pixel, many guesses: the average settles, slowly', { anchor: 'middle', size: 20, weight: 600 });
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    b += line(gx, Y(v), gx + gw, Y(v), { stroke: C.grid, w: 1 });
    b += text(gx - 8, Y(v) + 4, `${v}`, { anchor: 'end', size: 12, fill: C.muted });
  }
  b += text(24, gy + gh / 2, 'pixel value', { size: 12, fill: C.muted, anchor: 'middle' }).replace('<text ', `<text transform="rotate(-90 24 ${gy + gh / 2})" `);
  // typical wobble band: 0.5 +- sigma / sqrt(n)
  const up = [], dn = [];
  for (let n = 1; n <= NMAX; n++) { const w = SIGMA / Math.sqrt(n); up.push(`${f1(X(n))},${f1(Y(Math.min(1, 0.5 + w)))}`); dn.push(`${f1(X(n))},${f1(Y(Math.max(0, 0.5 - w)))}`); }
  b += `<polygon points="${up.join(' ')} ${dn.reverse().join(' ')}" fill="${C.L}" fill-opacity="0.16"/>`;
  b += line(gx, Y(0.5), gx + gw, Y(0.5), { stroke: C.ink, w: 1.5, dash: '6 4' });
  b += text(gx + gw, Y(0.5) - 7, 'the pixel’s true value, 0.5', { anchor: 'end', size: 12 });
  // six runs; run 0 starts with the example of the text
  const colors = ['#2563eb', '#94a3b8', '#94a3b8', '#94a3b8', '#94a3b8', '#94a3b8'];
  for (let run = 0; run < 6; run++) {
    const rand = rng(100 + run);
    let sum = 0;
    const pts = [];
    for (let n = 1; n <= NMAX; n++) {
      const s = run === 0 && n <= 4 ? [0.2, 0.8, 0.4, 0.6][n - 1] : rand();
      sum += s;
      pts.push(`${f1(X(n))},${f1(Y(sum / n))}`);
      if (run === 0 && n === 4) console.log(`S03: example average of 4 samples = ${(sum / 4).toFixed(3)}`);
    }
    b += `<polyline points="${pts.join(' ')}" fill="none" stroke="${colors[run]}" stroke-width="${run === 0 ? 2.5 : 1.3}" stroke-opacity="${run === 0 ? 1 : 0.8}"/>`;
  }
  // the example's four samples
  [[1, 0.2], [2, 0.8], [3, 0.4], [4, 0.6]].forEach(([n, s]) => { b += `<circle cx="${f1(X(n))}" cy="${f1(Y(s))}" r="4" fill="#fff" stroke="#2563eb" stroke-width="2"/>`; });
  b += `<circle cx="${f1(X(4))}" cy="${f1(Y(0.5))}" r="6" fill="#2563eb" stroke="#fff" stroke-width="1.5"/>`;
  b += text(X(4) + 12, Y(0.5) + 30, 'the example: 0.2, 0.8, 0.4, 0.6', { size: 13, fill: '#2563eb', weight: 600 });
  b += text(X(4) + 12, Y(0.5) + 47, 'average of the four = 0.5', { size: 13, fill: '#2563eb' });
  // axis with the wobble at 4x steps
  b += line(gx, Y(0), gx + gw, Y(0), { w: 1.5 });
  [1, 4, 16, 64, 256, 1024].forEach((n) => {
    b += line(X(n), Y(0), X(n), Y(0) + 6, { w: 1.5 });
    b += text(X(n), Y(0) + 22, `${n}`, { anchor: 'middle', size: 13 });
    b += text(X(n), Y(0) + 40, `±${(SIGMA / Math.sqrt(n)).toFixed(2)}`, { anchor: 'middle', size: 12, fill: C.L, weight: 600 });
  });
  b += text(gx - 26, Y(0) + 22, 'samples', { anchor: 'end', size: 12, fill: C.muted });
  b += text(gx - 26, Y(0) + 40, 'wobble', { anchor: 'end', size: 12, fill: C.L });
  b += text(W / 2, H - 14, 'Six pixels, each averaging more and more random guesses. Four times as many samples halve the wobble.', { anchor: 'middle', size: 13, fill: C.muted });
  return svg(W, H, b,
    'S03 The running average of one pixel',
    'A graph of the running average of six pixels against the number of samples on a logarithmic axis from 1 to 1024. All six wander at first and settle toward the true value 0.5; a shaded band shows the typical wobble, 0.29 at one sample, halving each time the sample count is multiplied by four. One highlighted run starts with the example samples 0.2, 0.8, 0.4 and 0.6, whose average is 0.5.');
}

writeFileSync(join(OUT, 'S13_evaluation_vs_sampling.svg'), figS13());
writeFileSync(join(OUT, 'S14_darts_on_a_strip.svg'), figS14());
writeFileSync(join(OUT, 'S15_sampled_directions.svg'), figS15());
writeFileSync(join(OUT, 'S01_one_camera_path.svg'), figS01());
writeFileSync(join(OUT, 'S03_running_average.svg'), figS03());
console.log('wrote S01, S03, S13, S14, S15');

// The other figures live in their own modules, which write their files when imported.
await import('./figs_graphs.mjs');
await import('./figs_sketches.mjs');

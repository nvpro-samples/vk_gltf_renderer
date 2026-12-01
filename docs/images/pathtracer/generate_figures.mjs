// Generates the figures of docs/pathtracer_walkthrough.md.
//
//   node docs/images/pathtracer/generate_figures.mjs
//
// No dependencies. The visual language (colors, arrows, text) is shared with the S figures, from ../khronos_pbr/figlib.mjs, so
// all the figures look the same. Output is written next to this script. Curves follow the formulas of
// shaders/gltf_pathtrace.slang; the constants below are copies for drawing only, labelled in the figures by their names.

import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluate, example, lobes2d, KCOREF0 } from './core_numbers.mjs';
import { C, K, FONT, f1, svg, text, line, rect, circle, poly, polygon, title, frame, curve, arc, mark, arrowV, arrowL, arrowN, arrowS } from '../khronos_pbr/figlib.mjs';

const OUT = dirname(fileURLToPath(import.meta.url));
const write = (name, content) => writeFileSync(join(OUT, name), content);

// Copies of shaders/pathtrace_functions.h.slang, for drawing.
const ANTIALIASING_STANDARD_DEVIATION = 0.4246609;
const RR_PCONT_FLOOR = 0.001;
const RR_PCONT_CAP = 0.95;

// Seeded random numbers so the figures are reproducible.
function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// Box-Muller, as sampleGaussian does.
const gauss = (r) => {
  const u1 = Math.max(1e-7, r()), u2 = r();
  const m = Math.sqrt(-2 * Math.log(u1));
  return [m * Math.cos(2 * Math.PI * u2), m * Math.sin(2 * Math.PI * u2)];
};
const caption = (W, H, s) => text(W / 2, H - 14, s, { anchor: 'middle', size: 13, fill: C.muted });
const label = (x, y, s, o = {}) => text(x, y, s, { size: o.size ?? 14, fill: o.fill ?? C.ink, anchor: o.anchor ?? 'start', weight: o.weight, italic: o.italic });
const n2 = (x) => x.toFixed(2);
const n3 = (x) => x.toFixed(3);
const rgb3 = (v) => `(${v.map(n3).join(', ')})`;
const box = (x, y, w, h, fill, stroke) => rect(x, y, w, h, { r: 8, fill, stroke, w: 1.5 });

// ---------------------------------------------------------------------------------------------
// W01: where in the pixel the camera ray goes. Left: the Gaussian jitter. Right: the DLSS jitter.
// ---------------------------------------------------------------------------------------------
function figW01() {
  const W = 920, H = 520;
  let b = title(W, 'Where in the pixel does the ray go?');

  // Left: one pixel, enlarged, with 200 Gaussian positions.
  const px = 70, py = 90, ps = 280;
  // the neighbors, faint
  b += rect(px - 40, py - 40, ps + 80, ps + 80, { fill: '#f9fafb', stroke: C.grid });
  b += rect(px, py, ps, ps, { fill: '#eef2ff', stroke: C.ink, w: 2 });
  const cx = px + ps / 2, cy = py + ps / 2, s = ANTIALIASING_STANDARD_DEVIATION * ps;
  b += circle(cx, cy, s, { stroke: C.V, w: 1.5, dash: '5 4' });
  const r = rng(3);
  let outside = 0, drawn = 0;
  const N = 200;
  for (let i = 0; i < N; i++) {
    const [gx, gy] = gauss(r);
    const x = 0.5 + ANTIALIASING_STANDARD_DEVIATION * gx, y = 0.5 + ANTIALIASING_STANDARD_DEVIATION * gy;
    if (x < 0 || x > 1 || y < 0 || y > 1) outside++;
    const X = px + x * ps, Y = py + y * ps;
    if (X > px - 40 && X < px + ps + 40 && Y > py - 40 && Y < py + ps + 40) { b += circle(X, Y, 2.6, { fill: C.L, op: 0.85 }); drawn++; }
  }
  console.log(`W01: ${outside} of ${N} Gaussian positions fall in a neighbor pixel; ${drawn} are drawn`);
  // Keep the heading above the neighbor background and dots, which would paint over it.
  b += rect(20, 46, 420, 35, { fill: '#ffffff' });
  b += label(230, 70, 'Standard: a new random spot for each sample', { anchor: 'middle', weight: 600, size: 13 });
  b += circle(cx, cy, 4, { fill: C.ink });
  b += rect(cx - 70, cy - s - 24, 140, 20, { fill: '#ffffff', op: 0.9, r: 4 });
  b += label(cx, cy - s - 9, 'one standard deviation', { size: 12, fill: C.V, anchor: 'middle' });
  b += label(px + ps / 2, py + ps + 66, 'Most spots are near the center,', { anchor: 'middle', size: 13 });
  b += label(px + ps / 2, py + ps + 84, `but ${Math.round((outside / N) * 10)} in 10 land in a neighbor:`, { anchor: 'middle', size: 13 });
  b += label(px + ps / 2, py + ps + 102, 'the pixel is a soft filter, not a hard square.', { anchor: 'middle', size: 13 });

  // Right: a 3x3 block of pixels, two frames of the DLSS sequence.
  const qx = 560, qy = 120, qs = 80;
  b += label(qx + 1.5 * qs, 70, 'With DLSS: one spot for the whole frame', { anchor: 'middle', weight: 600 });
  const frames = [[0.3, 0.7, C.L, 'frame n'], [0.75, 0.35, C.V, 'frame n + 1']];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    b += rect(qx + i * qs, qy + j * qs, qs, qs, { fill: '#eef2ff', stroke: C.ink, w: 1.2 });
    for (const [fx, fy, col] of frames) b += circle(qx + (i + fx) * qs, qy + (j + fy) * qs, 5, { fill: col });
  }
  frames.forEach(([, , col, name], k) => {
    b += circle(qx + 10, qy + 3 * qs + 30 + k * 22, 5, { fill: col });
    b += label(qx + 22, qy + 3 * qs + 35 + k * 22, `${name}: every pixel uses the same offset`, { size: 13 });
  });
  b += label(qx + 1.5 * qs, qy + 3 * qs + 100, 'DLSS knows the offset and combines the frames.', { anchor: 'middle', size: 13 });
  b += line(470, 60, 470, H - 40, { stroke: C.grid, w: 1.5, dash: '4 4' });
  b += caption(W, H, 'Amber dots: where camera rays cross the pixel. The center of the pixel is the black dot.');
  return svg(W, H, b, 'W01 Where in the pixel the ray goes',
    `Left: one enlarged pixel with ${N} amber dots spread around its center by a Gaussian, with a circle at one standard deviation; ${Math.round((outside / N) * 10)} in 10 dots fall in the neighbor pixels. Right: a block of nine pixels where every pixel has its dot at the same offset, one offset for frame n and another for frame n + 1, as DLSS requests.`);
}

// ---------------------------------------------------------------------------------------------
// W02: depth of field. For one pixel direction, lens samples meet at one focus point.
// ---------------------------------------------------------------------------------------------
function figW02() {
  const W = 920, H = 400;
  let b = title(W, 'Depth of field: the ray starts on the lens, not at one point');
  const lx = 140, ly = 200, ap = 70, fx = 640;
  // lens
  b += `<ellipse cx="${lx}" cy="${ly}" rx="12" ry="${ap}" fill="#dbeafe" stroke="${C.V}" stroke-width="2"/>`;
  b += label(lx, ly + ap + 26, 'lens', { anchor: 'middle' });
  b += line(lx + 26, ly - ap, lx + 26, ly + ap, { stroke: C.muted, w: 1 });
  b += line(lx + 20, ly - ap, lx + 32, ly - ap, { stroke: C.muted, w: 1 });
  b += line(lx + 20, ly + ap, lx + 32, ly + ap, { stroke: C.muted, w: 1 });
  b += label(lx + 36, ly - ap + 4, 'aperture', { size: 13, fill: C.muted });
  // One focus point, not a flat plane: samplePixel measures focalDist along each ray.
    b += line(lx, ly, fx, 150, { stroke: C.muted, w: 1, dash: '3 4' });
  b += line(lx, 312, fx, 312, { stroke: C.muted, w: 1 });
  b += line(lx, 306, lx, 318, { stroke: C.muted, w: 1 });
  b += line(fx, 306, fx, 318, { stroke: C.muted, w: 1 });
  b += label((lx + fx) / 2, 334, 'focal distance is measured along the original ray', { anchor: 'middle', size: 13, fill: C.muted });
  // the focus point, sharp
  const P = [fx, 150];
  b += circle(P[0], P[1], 7, { fill: K.accent });
  b += label(P[0], P[1] - 66, "this pixel's focus point", { size: 13, fill: K.accent, weight: 600, anchor: 'middle' });
  b += label(P[0], P[1] - 50, 'sharp: every ray of this pixel meets here', { size: 13, fill: K.accent, anchor: 'middle' });
  // rays from points of the lens through P, and on
  const starts = [ly - ap * 0.85, ly - ap * 0.3, ly + ap * 0.4, ly + ap * 0.9];
  for (const sy of starts) {
    const dx = P[0] - lx, dy = P[1] - sy;
    b += line(lx, sy, P[0] + dx * 0.35, P[1] + dy * 0.35, { stroke: C.ink, w: 1.6, dash: '8 5', marker: 'aS' });
    b += circle(lx, sy, 3.5, { fill: C.L });
  }
  // a near object: the rays cross it at different places
  const nx = 400;
  b += rect(nx - 6, 120, 12, 120, { fill: '#fca5a5', stroke: '#b91c1c', r: 3 });
  const hits = starts.map((sy) => sy + ((nx - lx) / (P[0] - lx)) * (P[1] - sy));
  for (const hy of hits) b += circle(nx, hy, 4, { fill: '#b91c1c' });
  b += label(nx - 14, 268, 'blurred: the rays of one pixel', { anchor: 'middle', size: 13, fill: '#b91c1c', weight: 600 });
  b += label(nx - 14, 285, 'hit it at different places', { anchor: 'middle', size: 13, fill: '#b91c1c' });
  b += caption(W, H, 'Amber: the random start points on the lens. With aperture 0, all rays start at the center and everything is sharp.');
  return svg(W, H, b, 'W02 Depth of field',
    'A lens on the left and one pixel direction\'s focus point on the right. Four lens samples meet at this point. The focal distance is measured along the original ray, not to a flat plane. A nearer red object is crossed at different heights and looks blurred.');
}

// ---------------------------------------------------------------------------------------------
// W03: the two levels of the acceleration structure, and the three numbers a hit returns.
// ---------------------------------------------------------------------------------------------
function figW03() {
  const W = 920, H = 470;
  let b = title(W, 'What the hardware searches, and what a hit tells us');
  // TLAS
  b += box(40, 56, 600, 150, '#f0f9ff', C.V);
  b += label(56, 80, 'TLAS (top level): one entry per instance', { weight: 700, fill: C.V });
  b += label(56, 100, 'an instance = a GltfRenderNode: a world transform and a material', { size: 13, fill: C.muted });
  const inst = [[70, 'chair, left'], [255, 'chair, right'], [440, 'table']];
  for (const [x, s] of inst) {
    b += box(x, 120, 160, 64, '#ffffff', C.ink);
    b += label(x + 80, 146, s, { anchor: 'middle', weight: 600 });
    b += label(x + 80, 168, 'transform + material', { anchor: 'middle', size: 12, fill: C.muted });
  }
  // BLAS
  b += box(40, 270, 600, 160, '#fefce8', '#ca8a04');
  b += label(56, 400, 'BLAS (bottom level): one per primitive', { weight: 700, fill: '#a16207' });
  b += label(56, 420, 'a primitive = a GltfRenderPrimitive: vertices and triangles, in object space', { size: 13, fill: C.muted });
  const prims = [[130, 'chair mesh'], [420, 'table mesh']];
  for (const [x, s] of prims) {
    b += box(x, 286, 160, 70, '#ffffff', C.ink);
    b += label(x + 80, 312, s, { anchor: 'middle', weight: 600 });
    // a few triangles
    b += polygon([[x + 40, 346], [x + 70, 322], [x + 90, 348]], { fill: '#fde68a', stroke: '#a16207', w: 1 });
    b += polygon([[x + 90, 348], [x + 70, 322], [x + 118, 326]], { fill: '#fef3c7', stroke: '#a16207', w: 1 });
  }
  // links: two chairs share one mesh
  b += line(150, 184, 200, 284, { stroke: C.ink, w: 1.8, marker: 'aS' });
  b += line(335, 184, 220, 284, { stroke: C.ink, w: 1.8, marker: 'aS' });
  b += line(520, 184, 500, 284, { stroke: C.ink, w: 1.8, marker: 'aS' });
  b += label(210, 376, 'two chairs, one mesh: stored once', { size: 13, italic: true, anchor: 'middle' });
  // what a hit returns
  b += box(668, 56, 222, 374, '#f9fafb', C.grid);
  b += label(684, 82, 'A hit returns three numbers', { weight: 700 });
  const rows = [
    ['rnodeID', 'which instance', 'InstanceIndex()'],
    ['rprimID', 'which primitive', 'InstanceID()'],
    ['primitiveID', 'which triangle', 'PrimitiveIndex()'],
  ];
  rows.forEach(([n, what, src], i) => {
    const y = 118 + i * 82;
    b += label(684, y, n, { weight: 700, fill: C.L, size: 15 });
    b += label(684, y + 20, what, { size: 13 });
    b += label(684, y + 38, `from ${src}`, { size: 12, fill: C.muted });
  });
  b += label(684, 370, 'plus the barycentrics', { size: 13 });
  b += label(684, 388, 'and the distance hitT', { size: 13 });
  b += caption(W, H, 'The renderer fills the TLAS and BLAS from the glTF scene (SceneRtx). The ray tracing hardware searches both levels.');
  return svg(W, H, b, 'W03 TLAS and BLAS',
    'Top: the TLAS box with three instances, two chairs and a table, each with a transform and a material. Bottom: the BLAS box with two meshes, a chair mesh and a table mesh, made of triangles. Both chairs point to the same chair mesh. On the right, the three numbers a hit returns: rnodeID from InstanceIndex for the instance, rprimID from InstanceID for the primitive, primitiveID for the triangle, plus the barycentrics and the distance.');
}

// ---------------------------------------------------------------------------------------------
// W04: barycentrics. Left the weights as areas, right the interpolated normal in a side view.
// ---------------------------------------------------------------------------------------------
function figW04() {
  const W = 920, H = 460;
  let b = title(W, 'From three numbers to a full hit: the barycentrics');
  // Left: the triangle, the hit point and the three sub-triangles.
  const A = [80, 380], B = [420, 380], Cc = [230, 90];
  const u = 0.3, v = 0.25, w0 = 1 - u - v;
  const P = [w0 * A[0] + u * B[0] + v * Cc[0], w0 * A[1] + u * B[1] + v * Cc[1]];
  b += polygon([P, B, Cc], { fill: '#fde68a', op: 0.85 });
  b += polygon([P, Cc, A], { fill: '#bfdbfe', op: 0.85 });
  b += polygon([P, A, B], { fill: '#fecaca', op: 0.85 });
  b += polygon([A, B, Cc], { stroke: C.ink, w: 2 });
  b += circle(P[0], P[1], 6, { fill: C.ink });
  b += label(P[0] + 10, P[1] + 22, 'hit', { weight: 700 });
  b += label(A[0] - 6, A[1] + 22, `vertex 0: weight ${f1(w0 * 100)}%`, { size: 13, anchor: 'start' });
  b += label(B[0] + 6, B[1] + 22, `vertex 1: ${f1(u * 100)}%`, { size: 13, anchor: 'end' });
  b += label(Cc[0], Cc[1] - 12, `vertex 2: ${f1(v * 100)}%`, { size: 13, anchor: 'middle' });
  b += label(250, 428, 'Each weight is the area of the piece opposite its vertex.', { size: 13, anchor: 'middle' });
  b += label(250, 446 - 2, 'The three weights add up to 1.', { size: 13, anchor: 'middle', fill: C.muted });

  // Right: side view. Two vertex normals, the flat geometric normal, the interpolated shading normal.
  const x0 = 580, x1 = 820, y = 330;
  b += line(x0, y, x1, y, { stroke: C.ink, w: 3 });
  b += label(x0, y + 24, 'vertex 0', { size: 13, anchor: 'middle' });
  b += label(x1, y + 24, 'vertex 1', { size: 13, anchor: 'middle' });
  const n0 = -28 * Math.PI / 180, n1 = 28 * Math.PI / 180, L = 100;
  b += line(x0, y, x0 + L * Math.sin(n0), y - L * Math.cos(n0), { stroke: C.muted, w: 2.5, marker: 'aN' });
  b += line(x1, y, x1 + L * Math.sin(n1), y - L * Math.cos(n1), { stroke: C.muted, w: 2.5, marker: 'aN' });
  const t = 0.35, hx = x0 + t * (x1 - x0);
  const nx = (1 - t) * Math.sin(n0) + t * Math.sin(n1), nz = (1 - t) * Math.cos(n0) + t * Math.cos(n1);
  const nl = Math.hypot(nx, nz);
  b += arrowN(hx, y, hx, y - 150);
  b += label(hx + 8, y - 150, 'geonrm', { weight: 700, size: 14 });
  b += line(hx, y, hx + 160 * nx / nl, y - 160 * nz / nl, { stroke: C.V, w: 3, marker: 'aV' });
  b += label(hx + 160 * nx / nl - 8, y - 160 * nz / nl - 6, 'nrm', { weight: 700, fill: C.V, anchor: 'end' });
  b += circle(hx, y, 6, { fill: C.ink });
  b += `<path d="M ${x0} ${y} Q ${(x0 + x1) / 2} ${y - 70} ${x1} ${y}" fill="none" stroke="${C.muted}" stroke-width="1.5" stroke-dasharray="5 4"/>`;
  b += label(700, 376, 'geonrm: straight out of the flat triangle.', { size: 13, anchor: 'middle' });
  b += label(700, 394, 'nrm: the vertex normals, mixed by the weights.', { size: 13, anchor: 'middle', fill: C.V });
  b += label(700, 412, 'Dashed: the smooth shape the mesh stands for.', { size: 13, anchor: 'middle', fill: C.muted });
  b += line(500, 60, 500, H - 30, { stroke: C.grid, w: 1.5, dash: '4 4' });
  return svg(W, H, b, 'W04 Barycentrics',
    'Left: a triangle with a hit point inside, cut into three colored pieces; each vertex weight is the area of the piece opposite it, here 45, 30 and 25 percent. Right: a side view of the same triangle edge, with a normal at each vertex tilted outward. At the hit, the geometric normal geonrm points straight up from the flat triangle; the shading normal nrm is the mix of the vertex normals and leans toward the smooth shape.');
}

// ---------------------------------------------------------------------------------------------
// W05: the ray offset. The computed hit is a little off the surface; the next ray starts past the error.
// ---------------------------------------------------------------------------------------------
function figW05() {
  const W = 920, H = 430;
  let b = title(W, 'Starting the next ray: step off the surface first');
  const panel = (x0, heading, up) => {
    const cx = x0 + 210, y = 230, band = 22;
    b += label(cx, 70, heading, { anchor: 'middle', weight: 600 });
    b += rect(x0 + 20, y - band, 380, 2 * band, { fill: '#fde68a', op: 0.6 });
    b += line(x0 + 20, y, x0 + 400, y, { stroke: C.ink, w: 2.5 });
    b += label(x0 + 398, y + band + 16, 'rounding error', { size: 12, fill: '#a16207', anchor: 'end' });
    b += label(x0 + 26, y + 16, 'triangle', { size: 12, fill: C.muted });
    const hp = [cx - 30, y + 6];
    b += circle(hp[0], hp[1], 5, { fill: C.ink });
    b += label(hp[0] - 12, up ? hp[1] + 26 : hp[1] - 24, 'hit.pos', { size: 13, anchor: 'end', weight: 600 });
    const s = up ? -1 : 1;
    const o = [hp[0], y + s * (band + 10)];
    b += line(hp[0], hp[1] + (up ? -6 : 6), o[0], o[1] - s * 9, { stroke: K.accent, w: 2.5, marker: 'aS' });
    b += circle(o[0], o[1], 6, { fill: K.accent });
    b += label(o[0] - 14, o[1] + 5, 'new ray.Origin', { size: 13, fill: K.accent, weight: 600, anchor: 'end' });
    const d = up ? [0.75, -0.66] : [0.55, 0.84];
    b += line(o[0] + 6 * d[0], o[1] + 6 * d[1] * (up ? 1 : 0.6), o[0] + 170 * d[0], o[1] + 170 * d[1] * (up ? 1 : 0.6), { stroke: C.ink, w: 2.2, dash: '9 6', marker: 'aS' });
    b += label(o[0] + 170 * d[0] + 8, o[1] + 170 * d[1] * (up ? 1 : 0.6) + 4, up ? 'reflected' : 'refracted', { size: 13 });
    b += arrowN(cx + 90, y, cx + 90, y - 90);
    b += label(cx + 98, y - 82, 'geonrm', { size: 13, weight: 700 });
  };
  panel(20, 'The new ray leaves above: step along +geonrm', true);
  panel(480, 'The new ray goes in: step along −geonrm', false);
  b += line(460, 60, 460, H - 40, { stroke: C.grid, w: 1.5, dash: '4 4' });
  b += label(W / 2, H - 52, 'Floats are not exact. The computed hit can sit just above or below the triangle (the amber band).', { anchor: 'middle', size: 13 });
  b += label(W / 2, H - 32, 'A ray that starts inside the band can hit the same triangle again. safeOffsetRay steps out by hit.offsetDistance.', { anchor: 'middle', size: 13 });
  return svg(W, H, b, 'W05 The ray offset',
    'Two panels of a magnified triangle with an amber band of rounding error around it and the computed hit point inside the band. Left: the new ray reflects, so its origin moves along the geometric normal to just above the band. Right: the new ray refracts into the object, so its origin moves along the opposite of the geometric normal to just below the band.');
}

// ---------------------------------------------------------------------------------------------
// W06: the bounce ray and the shadow ray leave the same hit for two different jobs.
// ---------------------------------------------------------------------------------------------
function figW06() {
  const W = 920, H = 470;
  let b = title(W, 'One hit, two rays with two different jobs');
  // a coarse sphere: facets under the smooth circle
  const cx = 300, cy = 520, R = 280, bottom = 420;
  const facet = [];
  for (let a = 45; a <= 135; a += 30) facet.push([cx + R * Math.cos(a * Math.PI / 180), cy - R * Math.sin(a * Math.PI / 180)]);
  b += polygon([...facet, [facet[facet.length - 1][0], bottom], [facet[0][0], bottom]], { fill: '#fecaca', stroke: '#b91c1c', w: 2 });
  b += `<path d="M ${f1(facet[0][0])} ${f1(facet[0][1])} A ${R} ${R} 0 0 0 ${f1(facet[facet.length - 1][0])} ${f1(facet[facet.length - 1][1])}" fill="none" stroke="${C.muted}" stroke-width="1.5" stroke-dasharray="5 4"/>`;
  // the hit, near the middle of the facet between 45 and 75 degrees; shadowPos, on the smooth circle above it
  const pA = facet[0], pB = facet[1];
  const hit = [pA[0] + 0.45 * (pB[0] - pA[0]), pA[1] + 0.45 * (pB[1] - pA[1])];
  const rl = Math.hypot(hit[0] - cx, hit[1] - cy);
  const shadow = [cx + (R * (hit[0] - cx)) / rl, cy + (R * (hit[1] - cy)) / rl];
  b += circle(hit[0], hit[1], 6, { fill: C.ink });
  b += label(hit[0] - 12, hit[1] + 24, 'hit.pos', { size: 13, weight: 600, anchor: 'end' });
  b += circle(shadow[0], shadow[1], 5, { fill: K.accent });
  b += label(shadow[0] + 46, shadow[1] + 2, 'hit.shadowPos', { size: 13, weight: 600, fill: K.accent });
  // camera ray in
  const ux = (hit[0] - 260) / Math.hypot(hit[0] - 260, hit[1] - 120), uy = (hit[1] - 120) / Math.hypot(hit[0] - 260, hit[1] - 120);
  b += line(260, 120, hit[0] - 12 * ux, hit[1] - 12 * uy, { stroke: C.V, w: 2.2, dash: '9 6', marker: 'aV' });
  b += label(252, 136, 'ray in', { size: 13, fill: C.V, anchor: 'end' });
  // shadow ray to the lamp, fixed length
  const lamp = [690, 90];
  b += circle(lamp[0], lamp[1], 16, { fill: '#fde047', stroke: '#ca8a04', w: 2.5 });
  b += label(lamp[0] + 24, lamp[1] + 5, 'light (sampleLights)', { size: 13 });
  b += line(shadow[0] + 4, shadow[1] - 4, lamp[0] - 16, lamp[1] + 8, { stroke: C.L, w: 3, marker: 'aL' });
  b += label(635, 150, 'shadow ray', { weight: 700, fill: C.L });
  b += label(635, 168, 'known end: the light', { size: 13, fill: C.L });
  b += label(635, 186, 'question: is the way clear?', { size: 13, fill: C.L });
  // bounce ray, unknown end
  b += line(hit[0] + 6, hit[1] - 6, 720, 330, { stroke: C.ink, w: 2.4, dash: '9 6', marker: 'aS' });
  b += label(600, 360, 'bounce ray', { weight: 700 });
  b += label(600, 378, 'direction from the dice (bsdf::sample)', { size: 13 });
  b += label(600, 396, 'question: what is out there?', { size: 13 });
  // side box: when each is traced
  b += box(40, 56, 330, 52, '#f9fafb', C.grid);
  b += label(52, 78, 'shadow ray: traced by pathTrace, right after', { size: 12.5 });
  b += label(52, 96, 'bounce ray: traced at the start of the next loop', { size: 12.5 });
  b += caption(W, H, 'The shadow ray starts from shadowPos, on the smooth shape the facets stand for, so the facets do not shadow themselves.');
  return svg(W, H, b, 'W06 Bounce ray and shadow ray',
    'A coarse red sphere made of flat facets, with the smooth circle it stands for dashed above. A blue ray comes in and hits a facet at hit.pos. A solid amber shadow ray leaves from hit.shadowPos, slightly higher on the smooth shape, and goes straight to a lamp: its end is known and it only asks whether the way is clear. A dashed bounce ray leaves in a direction picked by bsdf::sample, with an unknown end.');
}

// ---------------------------------------------------------------------------------------------
// W07: the firefly clamp. One very bright sample is scaled down to the threshold, its color kept.
// ---------------------------------------------------------------------------------------------
function figW07() {
  const W = 920, H = 420;
  let b = title(W, 'The firefly clamp: cut the rare, huge sample');
  const vals = [0.8, 1.1, 0.6, 0.9, 1.3, 0.7, 9.0, 1.0, 0.5, 1.2, 0.9, 0.8];
  const T = 3;
  const fr = frame(90, 70, 760, 270, [0, vals.length], [0, 10], { yticks: [0, 2, 4, 6, 8, 10], ylabel: 'brightness of one sample' });
  b += fr.b;
  vals.forEach((v, i) => {
    const x = fr.X(i) + 10, w = fr.X(1) - fr.X(0) - 20;
    const kept = Math.min(v, T);
    if (v > T) b += rect(x, fr.Y(v), w, fr.Y(T) - fr.Y(v), { fill: 'none', stroke: '#b91c1c', w: 1.5, dash: '4 3' });
    b += rect(x, fr.Y(kept), w, fr.Y(0) - fr.Y(kept), { fill: v > T ? '#fca5a5' : '#c7d2fe', stroke: v > T ? '#b91c1c' : C.V, w: 1.2 });
  });
  b += line(fr.X(0), fr.Y(T), fr.X(vals.length), fr.Y(T), { stroke: '#b91c1c', w: 2, dash: '7 4' });
  b += label(fr.X(vals.length) - 4, fr.Y(T) - 8, 'fireflyClampThreshold', { anchor: 'end', size: 13, fill: '#b91c1c', weight: 600 });
  const i = 6, xm = fr.X(i) + (fr.X(1) - fr.X(0)) / 2;
  b += label(xm + 40, fr.Y(8.4), 'a lucky path found a tiny, very bright light', { size: 13 });
  b += label(xm + 40, fr.Y(7.6), 'this part is removed; R, G and B scale together', { size: 13, fill: '#b91c1c' });
  b += text(W / 2, H - 34, 'The test reads the mean of R, G and B. A threshold of 0 turns the clamp off.', { anchor: 'middle', size: 13, fill: C.muted });
  b += caption(W, H, 'The clamp removes some real light to reduce noise, so the result can be darker.');
  return svg(W, H, b, 'W07 The firefly clamp',
    'A bar chart of the brightness of twelve samples of one pixel, most between 0.5 and 1.3 and one at 9. A dashed red line marks the threshold at 3. The tall bar is cut at the line; the removed part is drawn dashed.');
}

// ---------------------------------------------------------------------------------------------
// W09: the two lobes of the core material for one view, as shapes: the length of each shape in a direction is the lobe's value
// for a light in that direction (the plane of V and N; same scale for both).
// ---------------------------------------------------------------------------------------------
function figW09() {
  const W = 920, H = 520, e = evaluate();
  let b = title(W, 'The two lobes for this view: the value for a light in each direction');
  const ox = 460, oy = 420, S = 1250; // pixels per unit of value
  const aV = Math.acos(example.cosV), aL = aV;
  const dirs = [];
  for (let t = -89; t <= 89; t += 1) dirs.push(t * Math.PI / 180);
  const diffPts = [[ox, oy]], specPts = [[ox, oy]];
  for (const t of dirs) {
    const v = lobes2d(t);
    diffPts.push([ox + Math.sin(t) * v.diffuse[0] * S, oy - Math.cos(t) * v.diffuse[0] * S]);
    specPts.push([ox + Math.sin(t) * v.specular * S, oy - Math.cos(t) * v.specular * S]);
  }
  diffPts.push([ox, oy]); specPts.push([ox, oy]);
  b += line(ox - 400, oy, ox + 400, oy, { stroke: C.ink, w: 2.5 });
  b += label(ox - 396, oy + 18, 'surface', { size: 12, fill: C.muted });
  b += polygon(diffPts, { fill: K.diffuse, op: 0.3, stroke: K.diffuse, w: 2 });
  b += polygon(specPts, { fill: K.ggx, op: 0.45, stroke: K.ggx, w: 2 });
  b += arrowN(ox, oy, ox, oy - 330);
  b += label(ox + 8, oy - 322, 'N', { weight: 700 });
  b += arrowV(ox, oy, ox - 190 * Math.sin(aV), oy - 190 * Math.cos(aV));
  b += label(ox - 190 * Math.sin(aV) - 6, oy - 190 * Math.cos(aV) - 10, 'V (camera)', { anchor: 'middle', fill: C.V, weight: 600 });
  // the light direction: a dashed ray, with the two values read on it
  const dl = [Math.sin(aL), -Math.cos(aL)];
  b += line(ox, oy, ox + 380 * dl[0], oy + 380 * dl[1], { stroke: C.L, w: 2, dash: '7 5' });
  b += label(ox + 380 * dl[0] + 4, oy + 380 * dl[1] - 8, 'L (light)', { fill: C.L, weight: 600 });
  const pd = [ox + dl[0] * e.diffuse[0] * S, oy + dl[1] * e.diffuse[0] * S];
  const ps = [ox + dl[0] * e.specular * S, oy + dl[1] * e.specular * S];
  b += circle(pd[0], pd[1], 6, { fill: K.diffuse, stroke: '#fff', w: 2 });
  b += circle(ps[0], ps[1], 6, { fill: K.ggx, stroke: '#fff', w: 2 });
  b += line(pd[0], pd[1], ox + 190, oy - 190, { stroke: K.diffuse, w: 1.2 });
  b += label(ox + 196, oy - 186, `diffuse at L: ${n3(e.diffuse[0])} (red channel)`, { size: 13, fill: K.diffuse, weight: 700 });
  b += line(ps[0], ps[1], ox + 190, oy - 40, { stroke: K.ggx, w: 1.2 });
  b += label(ox + 196, oy - 36, `specular at L: ${n3(e.specular)} (white)`, { size: 13, fill: K.ggx, weight: 700 });
  b += label(70, 90, 'Diffuse lobe', { size: 15, weight: 700, fill: K.diffuse });
  b += label(70, 112, 'a round shape: the value is highest for a light', { size: 13 });
  b += label(70, 130, 'straight above (cos θ = 1) and falls to 0 at the', { size: 13 });
  b += label(70, 148, 'horizon. Fresnel also changes it with the view.', { size: 13 });
  b += label(850, 90, 'Specular lobe', { size: 15, weight: 700, fill: K.ggx, anchor: 'end' });
  b += label(850, 112, 'a bump around the mirror direction of V.', { size: 13, anchor: 'end' });
  b += label(850, 130, 'The smoother the surface, the narrower', { size: 13, anchor: 'end' });
  b += label(850, 148, 'and taller it is.', { size: 13, anchor: 'end' });
  b += caption(W, H, 'Red plastic, roughness 0.5, view at 53°. Both lobes use the same scale. Here the light is exactly in the mirror direction.');
  return svg(W, H, b, 'W09 The two lobes of the core material',
    'A surface with the normal, the view direction 53 degrees to the left, and a light direction 53 degrees to the right. Two shapes around the hit point: a red round diffuse lobe and a narrower cyan specular lobe with its peak at the mirror direction of the view. The values at the light direction are marked: diffuse 0.145 and specular 0.100.');
}

// ---------------------------------------------------------------------------------------------
// W10: core sampler's lobe choice, based on view angle and metallic. These are sampling chances, not reflected energy.
// ---------------------------------------------------------------------------------------------
function figW10() {
  const W = 920, H = 650;
  let b = title(W, 'Mirror or paint: which lobe do we pick?');
  const Fd = (cos) => KCOREF0 + (1 - KCOREF0) * Math.pow(1 - cos, 5);
  const share = (m, cos) => m + (1 - m) * Math.min(0.99, Math.max(0.01, Fd(cos))); // coreSpecularShare
  const hexToRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const mix = (a, c, t) => '#' + hexToRgb(a).map((v, i) => Math.round(v + (hexToRgb(c)[i] - v) * t).toString(16).padStart(2, '0')).join('');
  // Top: red means diffuse picks; cyan means specular picks.
  const balls = [[170, 'metallic 0 (plastic)', 0], [460, 'metallic 0.5', 0.5], [750, 'metallic 1 (metal)', 1]];
  const R = 84, cy = 170;
  for (const [cx, name, m] of balls) {
    // Rings of equal steps in the cosine's square root, so that the rim shows the grazing limit (cos near 0) and not a ring's midpoint.
    const N = 70;
    for (let k = 0; k < N; k++) {
      const c0 = Math.pow(k / N, 2), c1 = Math.pow((k + 1) / N, 2); // cos at the outer and the inner edge of ring k
      const cos = (c0 + c1) / 2;
      b += circle(cx, cy, R * Math.sqrt(1 - c0 * c0) + 0.4, { fill: mix('#c43c3c', '#0aa5c9', share(m, cos)) });
    }
    // The outline is the silhouette, where cos is 0: the grazing limit of the chance. The rings themselves are too thin to show it.
    b += circle(cx, cy, R, { stroke: mix('#c43c3c', '#0aa5c9', share(m, 0)), w: 3 });
    b += label(cx, cy + R + 22, name, { anchor: 'middle', weight: 700, size: 14 });
  }
  b += label(170, cy + R + 42, 'mostly paint picks; more mirror picks at the edge', { anchor: 'middle', size: 12 });
  b += label(460, cy + R + 42, 'more mirror picks than plastic', { anchor: 'middle', size: 12 });
  b += label(750, cy + R + 42, 'always specular picks; no paint lobe', { anchor: 'middle', size: 12 });
  b += label(W / 2, 54, 'Red: paint (diffuse) picks. Cyan: mirror-like (specular) picks. Chances, not light energy. The outline: the grazing limit.', { anchor: 'middle', size: 13, fill: C.muted });
  // Bottom left: the share of the specular lobe against the angle of view.
  const fr = frame(70, 380, 340, 190, [0, 90], [0, 1], {
    xticks: [0, 30, 60, 90], yticks: [0, 0.5, 1], xlabel: 'view angle from normal (°)', ylabel: 'chance to pick specular',
  });
  b += fr.b;
  const cosd = (d) => Math.cos((d * Math.PI) / 180);
  b += curve(fr, (d) => share(1, cosd(d)), [0, 90], 120, { stroke: '#0aa5c9', w: 3 });
  b += curve(fr, (d) => share(0.5, cosd(d)), [0, 90], 120, { stroke: '#6f6fa6', w: 3 });
  b += curve(fr, (d) => share(0, cosd(d)), [0, 90], 120, { stroke: '#c43c3c', w: 3 });
  b += label(fr.X(4), fr.Y(1) + 16, 'metallic 1', { size: 12, fill: '#0891b2', weight: 700 });
  b += label(fr.X(4), fr.Y(0.5) - 6, 'metallic 0.5', { size: 12, fill: '#4b4b8a', weight: 700 });
  b += label(fr.X(4), fr.Y(0.04) - 24, 'metallic 0: 4% when', { size: 12, fill: '#b91c1c', weight: 700 });
  b += label(fr.X(4), fr.Y(0.04) - 9, 'you look straight at it', { size: 12, fill: '#b91c1c', weight: 700 });
  b += mark(fr.X(53.13), fr.Y(share(0, 0.6)), '', { fill: '#b91c1c' });
  b += label(fr.X(53.13) - 8, fr.Y(share(0, 0.6)) - 26, '53°: 0.05', { size: 12, anchor: 'end', weight: 600 });
  // Bottom right: each roughness shape is scaled to its own peak.
  b += label(690, 400, 'Roughness changes the specular shape', { anchor: 'middle', weight: 700, size: 13 });
  const rough = [[0.1, 'roughness 0.1'], [0.5, 'roughness 0.5'], [1.0, 'roughness 1']];
  rough.forEach(([ro, name], k) => {
    const cx = 520 + k * 150, oy = 530, S = 84;
    const peak = Math.max(...Array.from({ length: 1781 }, (_, i) => lobes2d(((i / 10 - 89) * Math.PI) / 180, { ...example, roughness: ro }).specular));
    const pts = [[cx, oy]];
    for (let t = -89; t <= 89; t += 0.1) {
      const tt = (t * Math.PI) / 180, v = lobes2d(tt, { ...example, roughness: ro }).specular / peak;
      pts.push([cx + Math.sin(tt) * v * S, oy - Math.cos(tt) * v * S]);
    }
    pts.push([cx, oy]);
    b += line(cx - 66, oy, cx + 80, oy, { stroke: C.ink, w: 1.5 });
    b += polygon(pts, { fill: K.ggx, op: 0.45, stroke: K.ggx, w: 2 });
    b += label(cx + 8, oy + 20, name, { anchor: 'middle', size: 13, weight: 600 });
    b += label(cx + 8, oy + 37, ro < 0.2 ? 'tall and narrow' : ro < 0.9 ? 'wider' : 'flat and wide', { anchor: 'middle', size: 13, fill: C.muted });
  });
  b += label(690, 592, 'Each shape is scaled to its own peak.', { anchor: 'middle', size: 12, fill: C.muted });
  b += label(690, 610, 'Heights and areas cannot be compared.', { anchor: 'middle', size: 12, fill: C.muted });
  b += caption(W, H, 'Core sampling chance = metallic + (1 − metallic) × clamped F. A metal can still absorb light.');
  return svg(W, H, b, 'W10 Who takes the light',
    'Three balls and a graph show the chances to pick the mirror-like lobe, in cyan, and the paint lobe, in red, for metallic 0, 0.5 and 1. The metal ball is all cyan because it has no diffuse lobe; it can still absorb light. Three roughness shapes are each scaled to their own peak, so heights and areas cannot be compared.');
}

// ---------------------------------------------------------------------------------------------
// W11: the specular value, factor by factor: F, D and G as pictures.
// ---------------------------------------------------------------------------------------------
function figW11() {
  const W = 920, H = 610, e = evaluate();
  let b = title(W, 'The specular lobe: value = F × D × G ÷ (4 × cos V)');
  const px = [30, 330, 630], pw = 260;
  // Panel D: tiny mirrors.
  b += label(px[0] + pw / 2, 66, 'D: how many mirrors face along H', { anchor: 'middle', weight: 700, size: 14 });
  const gy = 220, rn = rng(5);
  b += line(px[0], gy, px[0] + pw, gy, { stroke: C.muted, w: 1, dash: '4 3' });
  const nseg = 14;
  for (let i = 0; i < nseg; i++) {
    const cx = px[0] + 12 + (i + 0.5) * ((pw - 24) / nseg);
    const tilt = (rn() - 0.5) * 2 * 0.62 * (i % 5 === 2 ? 0.15 : 1); // radians
    const hl = 8;
    const col = Math.abs(tilt) < 0.1 ? C.ggx : C.muted;
    b += line(cx - hl * Math.cos(tilt), gy + hl * Math.sin(tilt) * -1, cx + hl * Math.cos(tilt), gy - hl * Math.sin(tilt) * -1, { stroke: col, w: Math.abs(tilt) < 0.1 ? 4 : 2.5 });
    if (Math.abs(tilt) < 0.1) b += line(cx, gy, cx, gy - 26, { stroke: C.ggx, w: 1.4 });
  }
  b += arrowV(px[0] + 60, gy - 108, px[0] + 128, gy - 8);
  b += arrowL(px[0] + 196, gy - 108, px[0] + 128, gy - 8);
  b += label(px[0] + 58, gy - 114, 'V', { fill: C.V, weight: 700, anchor: 'end' });
  b += label(px[0] + 200, gy - 114, 'L', { fill: C.L, weight: 700 });
  b += label(px[0] + pw / 2, gy + 26, 'cyan: the mirrors that send L to V', { anchor: 'middle', size: 12, fill: C.ggx, weight: 600 });
  const fd = frame(px[0] + 36, 290, pw - 46, 120, [0, 40], [0, 6], { xticks: [0, 20, 40], yticks: [0, 3, 6], xlabel: 'angle of H from N (°)' });
  b += fd.b;
  const Dd = (a, deg) => { const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180); const d = s * s + c * c * a * a; return a * a / (Math.PI * d * d); };
  b += curve(fd, (d) => Math.min(6, Dd(0.25, d)), [0, 40], 160, { stroke: C.ggx, w: 3 });
  b += curve(fd, (d) => Dd(0.7, d), [0, 40], 160, { stroke: C.muted, w: 2.5, dash: '6 4' });
  b += label(fd.X(11), fd.Y(3.5), 'roughness 0.5', { size: 12, fill: C.ggx, weight: 600 });
  b += label(fd.X(22), fd.Y(1.2), 'rougher: flatter', { size: 12, fill: C.muted });
  b += mark(fd.X(0), fd.Y(e.D), `D = ${n3(e.D)} here`, { dx: 10, dy: 4, fill: C.ggx });
  // Panel G: the mirrors hide each other.
  b += label(px[1] + pw / 2, 66, 'G: how many of them are not hidden', { anchor: 'middle', weight: 700, size: 14 });
  const prof = [[0, 0], [38, 0], [52, -34], [66, 0], [100, 0], [114, -34], [128, 0], [160, 0], [174, -34], [188, 0], [pw, 0]];
  const base = gy + 10;
  b += polygon([...prof.map((p) => [px[1] + p[0], base + p[1]]), [px[1] + pw, base + 40], [px[1], base + 40]], { fill: '#e5e7eb', stroke: C.ink, w: 2 });
  // a ray of the view, coming from the left, stopped by the first bump; a ray of the light from the right reaching a facet
  b += line(px[1] + 4, base - 84, px[1] + 100, base - 4, { stroke: C.V, w: 3, marker: 'aV' });
  b += line(px[1] + 216, base - 100, px[1] + 120, base - 18, { stroke: C.L, w: 3, marker: 'aL' });
  b += line(px[1] + 6, base - 128, px[1] + 56, base - 36, { stroke: C.V, w: 2.4, dash: '5 4' });
  b += circle(px[1] + 56, base - 36, 4, { fill: C.V });
  b += label(px[1] + 62, base - 96, 'blocked by the next bump:', { size: 12, fill: C.V });
  b += label(px[1] + 62, base - 80, 'this mirror is hidden', { size: 12, fill: C.V });
  b += label(px[1] + pw / 2, gy + 62, 'a rough surface hides some of its own mirrors', { anchor: 'middle', size: 12, fill: C.muted });
  b += rect(px[1] + 20, 300, pw - 40, 110, { r: 8, fill: '#f9fafb', stroke: C.grid });
  b += label(px[1] + pw / 2, 336, `G = ${n3(e.G2)}`, { anchor: 'middle', size: 26, weight: 700 });
  b += label(px[1] + pw / 2, 362, 'almost all the mirrors are seen', { anchor: 'middle', size: 13 });
  b += label(px[1] + pw / 2, 382, 'at this angle. G falls toward 0', { anchor: 'middle', size: 13 });
  b += label(px[1] + pw / 2, 400, 'for grazing angles and rough surfaces.', { anchor: 'middle', size: 13 });
  // Panel F.
  b += label(px[2] + pw / 2, 66, 'F: Fresnel (Schlick)', { anchor: 'middle', weight: 700, size: 14 });
  b += rect(px[2] + 20, 100, pw - 40, 26, { fill: '#e5e7eb' });
  b += rect(px[2] + 20, 100, (pw - 40) * e.F, 26, { fill: C.ggx });
  b += label(px[2] + 20, 148, `F = ${n3(e.F)} at 53°`, { size: 14, weight: 700 });
  b += label(px[2] + pw / 2, 190, 'The part of the light that a mirror', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 208, 'would reflect at this angle. For a', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 226, 'plastic it is small, and white.', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 262, 'A metal uses base color as F0,', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 280, 'then applies Schlick at V·H too.', { anchor: 'middle', size: 13 });
  b += rect(px[2] + 20, 300, pw - 40, 110, { r: 8, fill: '#f9fafb', stroke: C.grid });
  b += label(px[2] + pw / 2, 336, '4 × cos V = ' + n3(4 * example.cosV), { anchor: 'middle', size: 20, weight: 700 });
  b += label(px[2] + pw / 2, 362, 'converts from the mirrors to the', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 382, 'directions V and L. The cosine of the', { anchor: 'middle', size: 13 });
  b += label(px[2] + pw / 2, 400, 'light is already inside it.', { anchor: 'middle', size: 13 });
  // The product.
  b += rect(40, 500, 840, 70, { r: 10, fill: '#ecfeff', stroke: C.ggx, w: 2 });
  b += label(W / 2, 530, `${n3(e.F)}  ×  ${n3(e.D)}  ×  ${n3(e.G2)}  ÷  ${n3(4 * example.cosV)}   =   ${n3(e.specular)}`, { anchor: 'middle', size: 24, weight: 700 });
  b += label(W / 2, 556, 'F × D × G ÷ (4 × cos V) = the specular value, the same for red, green and blue (a plastic highlight is white)', { anchor: 'middle', size: 13 });
  return svg(W, H, b, 'W11 The factors of the specular lobe',
    'Three panels and a product. D: a surface of tiny tilted mirrors, with those that send the light to the camera in cyan, and a graph of D against the angle of the half vector, equal to 5.09 at the normal. G: a bumpy profile where a bump hides a mirror, with G equal to 0.949. F: a bar of 0.050. Below, the product 0.050 times 5.093 times 0.949 divided by 2.4 equals 0.100.');
}

// ---------------------------------------------------------------------------------------------
// W12: the balance heuristic for the two lobes: whoever is more likely to find the direction gets the bigger share.
// ---------------------------------------------------------------------------------------------
function figW12() {
  const W = 920, H = 400, e = evaluate();
  let b = title(W, 'The two shares: the likelier technique gets more of the credit');
  const x0 = 110, scale = 200; // pixels per unit of pdf
  b += line(x0, 70, x0, 310, { stroke: C.ink, w: 1.5 });
  for (const t of [0, 0.5, 1, 1.5, 2]) {
    b += line(x0 + t * scale, 70, x0 + t * scale, 310, { stroke: C.grid, w: 1 });
    b += label(x0 + t * scale, 328, String(t), { anchor: 'middle', size: 13, fill: C.muted });
  }
  b += label(x0 + 1.25 * scale, 350, 'pdf (per steradian)', { anchor: 'middle', size: 14 });
  const rows = [
    { y: 90, name: 'diffuse', col: K.diffuse, pdf: e.pdfDiff, w: e.wDiff },
    { y: 210, name: 'specular', col: K.ggx, pdf: e.pdfSpec, w: e.wSpec },
  ];
  b += label(790, 76, 'shares', { anchor: 'middle', size: 13, fill: C.muted });
  for (const r of rows) {
    b += rect(x0, r.y, example.lightPdf * scale, 26, { fill: C.L, op: 0.85 });
    b += label(x0 + example.lightPdf * scale + 8, r.y + 18, `light sample, pdf ${example.lightPdf}`, { size: 13, fill: C.L, weight: 600 });
    b += rect(x0, r.y + 36, r.pdf * scale, 26, { fill: r.col, op: 0.85 });
    b += label(x0 + r.pdf * scale + 8, r.y + 54, `${r.name} lobe, pdf ${n3(r.pdf)}`, { size: 13, fill: r.col, weight: 600 });
    b += label(790, r.y + 20, `light  ${n3(r.w)}`, { size: 14, weight: 700, anchor: 'middle', fill: C.L });
    b += label(790, r.y + 54, `${r.name} lobe  ${n3(1 - r.w)}`, { size: 14, weight: 700, anchor: 'middle', fill: r.col });
  }
  b += label(W / 2, 376, 'share of the light = light pdf ÷ (light pdf + lobe pdf). The two shares add up to 1.', { anchor: 'middle', size: 14, weight: 600 });
  return svg(W, H, b, 'W12 The MIS shares of the core lobes',
    'Two groups of bars. In each, a bar for the light sample pdf of 1 and a bar for the lobe pdf. The diffuse lobe pdf is 0.191, so the light gets a share of 0.84. The specular lobe pdf is 2.066, so the light gets a share of 0.33.');
}

// ---------------------------------------------------------------------------------------------
// W13: sampling the core material: the lobe lottery, and the cosine-weighted direction from two random numbers.
// ---------------------------------------------------------------------------------------------
function figW13() {
  const W = 920, H = 520, e = evaluate();
  let b = title(W, 'Sampling the core material: pick a lobe, then a direction');
  // Top: the lobe lottery as a bar, from the third random number.
  const bx = 60, bw = 800, by = 76;
  b += label(bx, by - 10, 'xi.z picks the lobe', { weight: 600 });
  const sw = bw * e.pSpec;
  b += rect(bx, by, sw, 34, { fill: K.ggx, op: 0.85 });
  b += rect(bx + sw, by, bw - sw, 34, { fill: K.diffuse, op: 0.85 });
  b += label(bx + sw + 4, by + 56, `specular: xi.z < pSpecular = ${n3(e.pSpec)} (the Fresnel at N·V, for a dielectric)`, { size: 13, fill: K.ggx, weight: 600 });
  b += label(bx + bw - 8, by + 22, `diffuse reflection: the rest, ${n3(1 - e.pSpec)}`, { size: 13, fill: '#fff', anchor: 'end', weight: 600 });
  // Bottom left: the two numbers xi.xy as a point of the unit disk (top view). Bottom right: the direction (side view).
  const dcx = 200, dcy = 300, dr = 100;
  b += label(dcx, 190, 'Diffuse: xi.xy is a point of a disk', { anchor: 'middle', weight: 600, size: 14 });
  b += circle(dcx, dcy, dr, { fill: '#fef2f2', stroke: C.ink, w: 1.5 });
  const rnd = rng(11);
  const pts = [];
  for (let i = 0; i < 60; i++) { const u1 = rnd(), u2 = rnd(); pts.push({ rr: Math.sqrt(u1), phi: 2 * Math.PI * u2, z: Math.sqrt(1 - u1) }); }
  for (const p of pts) b += circle(dcx + dr * p.rr * Math.cos(p.phi), dcy - dr * p.rr * Math.sin(p.phi), 2.8, { fill: K.diffuse, op: 0.8 });
  b += label(dcx, dcy + dr + 26, 'r = √xi.x,  φ = 2π · xi.y', { anchor: 'middle', size: 13 });
  b += label(dcx, dcy + dr + 46, 'the points are spread evenly on the disk', { anchor: 'middle', size: 13, fill: C.muted });
  const scx = 640, scy = 400, sr = 180;
  b += label(scx, 190, 'then lifted to the hemisphere: z = √(1 − xi.x)', { anchor: 'middle', weight: 600, size: 14 });
  b += line(scx - sr, scy, scx + sr, scy, { stroke: C.ink, w: 2.5 });
  b += arrowN(scx, scy, scx, scy - sr - 6);
  for (const p of pts) {
    const x = p.rr * Math.cos(p.phi);
    b += line(scx, scy, scx + sr * 0.95 * x, scy - sr * 0.95 * p.z, { stroke: K.diffuse, w: 1.2 });
  }
  b += label(scx + 8, scy + 22, 'More directions near the normal: the pdf is cos θ / π.', { anchor: 'middle', size: 13 });
  b += label(W / 2, H - 30, `At the example direction: diffuse weight = ${rgb3(e.weightDiffuse)}; specular weight = ${n3(e.weightSpecular)}.`, { anchor: 'middle', size: 13, fill: C.muted });
  b += caption(W, H, 'Other directions can give different weights. Weight = lobe value ÷ (sampling chance × pdf).');
  return svg(W, H, b, 'W13 Sampling the core material',
    'Top: a bar split by the specular chance of 0.05 and the diffuse chance of 0.95. Bottom left: sixty points spread evenly on a unit disk. Bottom right: the directions made by lifting those points to the hemisphere, which cluster around the normal.');
}

const figs = { W01_pixel_jitter: figW01, W02_depth_of_field: figW02, W03_tlas_blas: figW03, W04_barycentrics: figW04,
  W05_ray_offset: figW05, W06_bounce_vs_shadow: figW06, W07_firefly_clamp: figW07,
  W09_core_lobes: figW09, W10_who_takes_the_light: figW10, W11_specular_factors: figW11,
  W12_core_mis_shares: figW12, W13_core_sampling: figW13 };
for (const [name, fn] of Object.entries(figs)) write(`${name}.svg`, fn());
console.log(`wrote ${Object.keys(figs).join(', ')}`);

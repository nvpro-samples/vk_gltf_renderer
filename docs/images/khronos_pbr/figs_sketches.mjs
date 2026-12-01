// Sketches of docs/pathtracer_walkthrough.md: geometry drawn with the quantities labeled on it. Run through generate_figures.mjs.
//
// S05 jittered rays, S06 three normals, S07 flashlight on a tilted board, S10 four lobes, S17 a light connection, S20 blockers,
// S21 straight versus bent, S22 selection wheels, S24 two techniques, S32 a lake, S35 a coated surface, S36 sheen,
// S42 thin versus solid, S43 rough transmission and total internal reflection, S46 dispersion, S48 thin and thick glass, S49 a volume event,
// S55 the three replay trips.

import { C, K, FONT, f1, esc, svg, text, line, hex, swatchRect, write, rect, circle, poly, polygon, title, arc, arrowV, arrowL, arrowN, arrowS } from './figlib.mjs';

const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const dirv = (d) => [Math.sin(rad(d)), -Math.cos(rad(d))]; // direction at d degrees from the vertical, tilted right, y down screen
const lbl = (x, y, s, o = {}) => text(x, y, s, { size: 14, ...o });
const surface = (x1, x2, y, o = {}) => rect(x1, y, x2 - x1, o.h ?? 26, { fill: o.fill ?? '#e5e7eb', stroke: C.ink, w: 1.5 }) + line(x1, y, x2, y, { stroke: C.ink, w: 2.5 });
const bulb = (x, y, r = 12) => circle(x, y, r, { fill: '#fde68a', stroke: C.L, w: 2.5 }) + [0, 45, 90, 135, 180, 225, 270, 315].map((a) => line(x + (r + 4) * Math.cos(rad(a)), y + (r + 4) * Math.sin(rad(a)), x + (r + 11) * Math.cos(rad(a)), y + (r + 11) * Math.sin(rad(a)), { stroke: C.L, w: 2 })).join('');
const eye = (x, y) => polygon([[x - 16, y - 10], [x + 12, y - 10], [x + 12, y + 10], [x - 16, y + 10]], { fill: '#d1d5db', stroke: C.ink }) + polygon([[x + 12, y - 10], [x + 26, y - 18], [x + 26, y + 18], [x + 12, y + 10]], { fill: '#9ca3af', stroke: C.ink });

// ------------------------------------------------------------------------------------------ S05
{
  const W = 780, H = 400;
  let b = title(W, 'A camera ray is a point plus a distance along a direction');
  const O = [84, 210];
  b += eye(60, 210) + lbl(56, 250, 'camera', { anchor: 'middle' }) + lbl(56, 268, 'O = (0, 1, 5)', { anchor: 'middle', size: 12, fill: C.muted });
  const px = 230; // image plane
  b += rect(px - 4, 90, 8, 240, { fill: '#e5e7eb', stroke: C.ink });
  for (let i = 0; i <= 12; i++) b += line(px - 10, 90 + i * 20, px + 10, 90 + i * 20, { stroke: C.muted, w: 1 });
  b += rect(px - 10, 210, 20, 20, { fill: C.L, op: 0.35, stroke: C.L, w: 2 });
  b += lbl(px, 80, 'image plane', { anchor: 'middle' });
  const yAtX = (ty, x) => O[1] + ((ty - O[1]) * (x - O[0])) / (px - O[0]);
  [213, 218, 224, 228].forEach((ty, i) => { b += line(O[0], O[1], 470, yAtX(ty, 470), { stroke: i === 1 ? C.ink : C.muted, w: i === 1 ? 2.4 : 1.4, dash: i === 1 ? '9 6' : '5 5' }); });
  [1, 2, 3].forEach((t) => { const x = O[0] + t * 100; const y = yAtX(218, x); b += line(x, y - 8, x, y + 8, { stroke: C.ink, w: 2 }) + lbl(x, y + 26, `t = ${t}`, { anchor: 'middle', size: 13, weight: 700 }); });
  b += lbl(250, 372, 'P(t) = O + t · D', { anchor: 'middle', size: 16, weight: 700 });
  const sx = 520, sy = 100, ss = 220;
  b += rect(sx, sy, ss, ss, { fill: '#fff', stroke: C.L, w: 3 });
  b += line(px + 10, 210, sx, sy, { stroke: C.L, w: 1.2, dash: '3 4' }) + line(px + 10, 230, sx, sy + ss, { stroke: C.L, w: 1.2, dash: '3 4' });
  [[0.2, 0.3], [0.7, 0.2], [0.45, 0.55], [0.85, 0.7], [0.25, 0.85], [0.6, 0.9]].forEach(([u, v]) => { b += circle(sx + u * ss, sy + v * ss, 5.5, { fill: C.V, stroke: '#fff', w: 1.5 }); });
  b += circle(sx + ss / 2, sy + ss / 2, 3.5, { fill: C.muted });
  b += lbl(sx + ss / 2, sy - 12, 'one pixel, enlarged', { anchor: 'middle', weight: 700 });
  b += lbl(sx + ss / 2, sy + ss + 24, 'each blue dot: the jitter of one sample', { anchor: 'middle', size: 13 });
  b += lbl(sx + ss / 2, sy + ss + 42, '(gray dot: the pixel center)', { anchor: 'middle', size: 13, fill: C.muted });
  write('S05_camera_rays.svg', svg(W, H, b, 'S05 Camera rays through one pixel', 'A camera, an image plane with one pixel highlighted, and four rays through that pixel at slightly different positions; ticks at t = 1, 2, 3 on one ray. Right: the pixel enlarged with six jittered sample positions.'));
}

// ------------------------------------------------------------------------------------------ S06
{
  const W = 760, H = 420;
  let b = title(W, 'Three normals at one hit');
  const P = [[120, 330], [230, 250], [380, 215], [530, 250], [640, 330]];
  b += polygon([...P, [640, 400], [120, 400]], { fill: '#e5e7eb' });
  b += poly(P, { stroke: C.ink, w: 3 });
  b += `<path d="M120,330 Q380,60 640,330" fill="none" stroke="${C.muted}" stroke-width="2" stroke-dasharray="6 5"/>`;
  const hx = 255, hy = 244.2; // on the facet, near its left end, where the smooth shape bends away from the facet
  const dx = 150, dy = -35, l = Math.hypot(dx, dy);
  const g = [dy / l, -dx / l]; // geometric normal of the facet (up, a little left)
  const rot = (v, a) => [v[0] * Math.cos(rad(a)) - v[1] * Math.sin(rad(a)), v[0] * Math.sin(rad(a)) + v[1] * Math.cos(rad(a))];
  const sh = rot(g, -26), cc = rot(g, 28); // the shading normal leans toward the smooth shape's normal, the coat normal the other way
  b += arrowN(hx, hy, hx + g[0] * 130, hy + g[1] * 130) + lbl(hx + g[0] * 130 + 10, hy + g[1] * 130 - 18, 'geometric normal', { weight: 700 });
  b += line(hx, hy, hx + sh[0] * 155, hy + sh[1] * 155, { stroke: '#0f766e', w: 3, marker: 'aN' }) + lbl(hx + sh[0] * 155 - 8, hy + sh[1] * 155 + 2, 'shading normal', { anchor: 'end', weight: 700, fill: '#0f766e' });
  b += line(hx, hy, hx + cc[0] * 120, hy + cc[1] * 120, { stroke: K.coat, w: 3, marker: 'aN' }) + lbl(hx + cc[0] * 120 + 10, hy + cc[1] * 120 + 6, 'clearcoat normal', { weight: 700, fill: K.coat });
  b += circle(hx, hy, 6, { fill: C.L, stroke: '#fff', w: 2 });
  b += lbl(380, 392, 'flat triangles (solid), the smooth shape they stand for (dashed)', { anchor: 'middle', size: 13, fill: C.muted });
  write('S06_three_normals.svg', svg(W, H, b, 'S06 Three normals at one hit', 'A surface of flat triangles with a dashed smooth shape above it. At one hit: the geometric normal perpendicular to the triangle, the shading normal tilted toward the smooth shape, and the clearcoat normal tilted the other way.'));
}

// ------------------------------------------------------------------------------------------ S10
{
  const W = 880, H = 380;
  let b = title(W, 'Four kinds of response around one surface');
  const names = ['diffuse', 'glossy', 'mirror', 'transmission'];
  const subs = ['wide and low: matte paint', 'narrow, around the mirror direction', 'a single direction', 'light that passes through'];
  names.forEach((nm, i) => {
    const cx = 110 + i * 220, sy = 190;
    b += surface(cx - 95, cx + 95, sy, { h: 110, fill: i === 3 ? K.glassBg : '#f3f4f6' });
    if (i === 3) b += line(cx - 95, sy, cx + 95, sy, { stroke: C.ink, w: 2.5, dash: '10 6' });
    const pts = [];
    if (i === 0) { for (let d = -90; d <= 90; d += 3) { const r = 85 * Math.cos(rad(d)); pts.push([cx + r * Math.sin(rad(d)), sy - r * Math.cos(rad(d))]); } b += polygon([[cx, sy], ...pts], { fill: K.diffuse, op: 0.25, stroke: K.diffuse, w: 2.5 }); }
    if (i === 1) { for (let d = -90; d <= 90; d += 1) { const r = 110 * Math.exp(-(((d - 45) / 12) ** 2)); pts.push([cx + r * Math.sin(rad(d)), sy - r * Math.cos(rad(d))]); } b += polygon([[cx, sy], ...pts], { fill: K.ggx, op: 0.3, stroke: K.ggx, w: 2.5 }); }
    if (i === 2) b += line(cx, sy, cx + 110 * Math.sin(rad(45)), sy - 110 * Math.cos(rad(45)), { stroke: K.ggx, w: 4, marker: 'aL' });
    if (i === 3) { for (let d = -90; d <= 90; d += 3) { const r = 85 * Math.cos(rad(d)); pts.push([cx + r * Math.sin(rad(d)), sy + r * Math.cos(rad(d))]); } b += polygon([[cx, sy], ...pts], { fill: K.btdf, op: 0.25, stroke: K.btdf, w: 2.5 }); }
    b += arrowV(cx, sy, cx - 66, sy - 66) + lbl(cx - 70, sy - 72, 'V', { fill: C.V, weight: 700, size: 16, anchor: 'end' });
    b += lbl(cx, sy + 142, nm, { anchor: 'middle', weight: 700, size: 16 });
    b += lbl(cx, sy + 162, subs[i], { anchor: 'middle', size: 12, fill: C.muted });
  });
  write('S10_lobes.svg', svg(W, H, b, 'S10 Diffuse, glossy, mirror and transmission lobes', 'Four panels, each a surface with a view arrow pointing away from it to the upper left: a wide low diffuse lobe; a narrow glossy lobe around the mirror direction; a single mirror direction; and a lobe below the surface for transmission.'));
}

// ------------------------------------------------------------------------------------------ S17
{
  const W = 860, H = 420;
  let b = title(W, 'Asking the lamp: the quantities of one light connection');
  const hx = 300, hy = 330;
  b += surface(60, 540, hy, { h: 30, fill: '#fee2e2' });
  const th = rad(53.13), len = 250;
  const Lp = [hx + Math.sin(th) * len, hy - Math.cos(th) * len];
  const Vp = [hx - Math.sin(th) * 200, hy - Math.cos(th) * 200];
  const Bp = [hx + Math.sin(th) * 262, hy - Math.cos(th) * 262], Ae = [hx + Math.sin(th) * 228, hy - Math.cos(th) * 228]; // arrow stops short of the bulb's rays
  b += bulb(Bp[0], Bp[1], 15) + lbl(Bp[0], Bp[1] - 36, 'lamp, I = 4', { weight: 700, anchor: 'middle' });
  b += arrowN(hx, hy, hx, hy - 160) + lbl(hx + 10, hy - 152, 'N', { weight: 700 });
  b += arrowV(hx, hy, Vp[0], Vp[1]) + lbl(Vp[0] - 6, Vp[1] - 8, 'V', { fill: C.V, weight: 700, size: 17, anchor: 'end' });
  b += arrowL(hx, hy, Ae[0], Ae[1]) + lbl(hx + Math.sin(th) * 150 - 12, hy - Math.cos(th) * 150 - 6, 'L', { fill: C.L, weight: 700, size: 17, anchor: 'end' });
  b += arc(hx, hy, 70, rad(90), rad(90 - 53.13), { stroke: C.L }) + lbl(hx + 36, hy - 78, '53°', { fill: C.L, weight: 700 });
  b += arc(hx, hy, 90, rad(90), rad(90 + 53.13), { stroke: C.V }) + lbl(hx - 40, hy - 96, '53°', { fill: C.V, weight: 700, anchor: 'end' });
  b += lbl((hx + Lp[0]) / 2 + 22, (hy + Lp[1]) / 2 + 30, 'd = 2', { weight: 700 });
  b += circle(hx, hy, 6, { fill: C.L, stroke: '#fff', w: 2 });
  const rx = 590;
  b += lbl(rx, 215, 'light that arrives', { weight: 700 }) + lbl(rx, 234, 'I ÷ d² = 4 ÷ 4 = 1', { size: 14 });
  b += lbl(rx, 264, 'response', { weight: 700 }) + lbl(rx, 283, '(0.245, 0.137, 0.137)', { size: 14 });
  b += lbl(rx, 313, 'chance of asking the lamp', { weight: 700 }) + lbl(rx, 332, '0.5 (a coin: lamp or sky)', { size: 14 });
  b += lbl(rx, 362, 'contribution', { weight: 700 }) + lbl(rx, 381, '(0.245, 0.137, 0.137) × 1 ÷ 0.5', { size: 13 }) + lbl(rx, 400, '= (0.491, 0.273, 0.273)', { size: 14, weight: 700, fill: C.L });
  write('S17_light_connection.svg', svg(W, H, b, 'S17 One light connection', 'A hit point with its normal, the view direction V and the direction L to a lamp, both 53 degrees from the normal, and the lamp 2 units away. Right: the factors of the contribution: light 1, response (0.245, 0.137, 0.137), chance 0.5, giving (0.491, 0.273, 0.273).'));
}

// ------------------------------------------------------------------------------------------ S20
{
  const W = 800, H = 400;
  let b = title(W, 'What can be in the way of a shadow ray');
  const panels = [
    ['opaque blocker', '× 0', 'nothing arrives: a shadow', null],
    ['thin tinted sheet', '× (0.9, 0.5, 0.5)', 'a red-tinted light', '#fca5a5'],
    ['absorbing volume', '× e^(−σ·s)', 'colored and softened by distance', K.glassBg],
  ];
  panels.forEach(([nm, fac, res, col], i) => {
    const x0 = 20 + i * 260, hx = x0 + 60, hy = 320, lx = x0 + 210, ly = 90;
    b += surface(x0, x0 + 240, hy, { h: 20, fill: '#fee2e2' });
    b += bulb(lx, ly, 13);
    b += circle(hx, hy, 5, { fill: C.L, stroke: '#fff', w: 2 });
    if (i === 0) { b += rect(x0 + 100, 190, 18, 130, { fill: '#6b7280', stroke: C.ink }); b += arrowS(hx, hy, x0 + 100, hy - 130 * 0.6, '8 5'); b += lbl(x0 + 108, 176, '✕', { anchor: 'middle', size: 22, fill: '#b91c1c', weight: 700 }); }
    if (i === 1) { b += polygon([[x0 + 100, 210], [x0 + 118, 205], [x0 + 118, 300], [x0 + 100, 305]], { fill: col, op: 0.6, stroke: '#b91c1c' }); b += arrowS(hx, hy, lx - 6, ly + 14, '8 5'); }
    if (i === 2) { b += rect(x0 + 80, 190, 80, 130, { fill: col, op: 0.7, stroke: K.btdf, w: 2 }); b += arrowS(hx, hy, lx - 6, ly + 14, '8 5'); }
    b += lbl(x0 + 120, 62, nm, { anchor: 'middle', weight: 700 });
    b += lbl(x0 + 120, 366, fac, { anchor: 'middle', weight: 700, size: 16, fill: C.L });
    b += lbl(x0 + 120, 388, res, { anchor: 'middle', size: 13, fill: C.muted });
  });
  write('S20_shadow_blockers.svg', svg(W, H, b, 'S20 What can be in a shadow ray\'s way', 'Three panels: an opaque wall that multiplies the light by 0, a thin red sheet that multiplies it by (0.9, 0.5, 0.5), and an absorbing block of glass that multiplies it by e to the minus sigma s.'));
}

// ------------------------------------------------------------------------------------------ S22
{
  const W = 800, H = 420;
  let b = title(W, 'The lobe lottery: a wheel sliced by each lobe\'s chance');
  const wheel = (cx, cy, r, slices, name) => {
    let s = '', a = -90;
    for (const [lab, v, col] of slices) {
      const a1 = a + v * 360;
      const p = (t) => [cx + r * Math.cos(rad(t)), cy + r * Math.sin(rad(t))];
      const [x0, y0] = p(a), [x1, y1] = p(a1);
      s += `<path d="M${cx},${cy} L${f1(x0)},${f1(y0)} A${r},${r} 0 ${v > 0.5 ? 1 : 0} 1 ${f1(x1)},${f1(y1)} Z" fill="${col}" stroke="#fff" stroke-width="2"/>`;
      a = a1;
    }
    s += circle(cx, cy, 6, { fill: '#fff', stroke: C.ink });
    s += lbl(cx, cy - r - 16, name, { anchor: 'middle', weight: 700 });
    return s;
  };
  b += wheel(190, 210, 120, [['paint', 0.95017, K.diffuse], ['glossy', 0.04983, K.ggx]], 'the painted ball');
  b += lbl(190, 355, 'paint 95.0 %  ·  glossy 5.0 %', { anchor: 'middle', size: 14, weight: 600 });
  b += wheel(590, 210, 120, [['coat', 0.04983, K.coat], ['sheen', 0.142525, K.sheen], ['ggx', 0.270465, K.ggx], ['diffuse', 0.537179, K.diffuse]], 'a lacquered velvet');
  b += lbl(590, 355, 'coat 5 · sheen 14 · glossy 27 · diffuse 54 %', { anchor: 'middle', size: 14, weight: 600 });
  b += lbl(400, 396, 'The dice land on a lobe in proportion to its slice; then the lobe\'s own sampler picks the direction.', { anchor: 'middle', size: 13, fill: C.muted });
  const ly = 100;
  [['coat', K.coat], ['sheen', K.sheen], ['glossy (ggx)', K.ggx], ['diffuse', K.diffuse]].forEach(([n, c], i) => { b += rect(375, ly + i * 24, 14, 14, { fill: c }) + lbl(396, ly + 12 + i * 24, n, { size: 13 }); });
  write('S22_selection_wheel.svg', svg(W, H, b, 'S22 The lobe lottery', 'Two wheels sliced by lobe probability. The painted ball: paint 95 percent, glossy 5 percent. A lacquered velvet: coat 5, sheen 14, glossy 27, diffuse 54 percent.'));
}

// ------------------------------------------------------------------------------------------ S24
{
  const W = 800, H = 440;
  let b = title(W, 'Two techniques, one light');
  const hx = 260, hy = 360;
  b += surface(60, 460, hy, { h: 30, fill: '#fee2e2' });
  b += rect(560, 80, 150, 40, { fill: '#fde68a', stroke: C.L, w: 3, r: 4 }) + lbl(635, 106, 'a glowing panel', { anchor: 'middle', weight: 700, size: 14 });
  const angs = [-62, -38, -14, 12, 33];
  angs.forEach((a, i) => { const L = 170 + (i % 2) * 20; b += line(hx, hy, hx + L * Math.sin(rad(a)), hy - L * Math.cos(rad(a)), { stroke: C.V, w: 1.6, dash: '6 5' }); });
  b += arrowV(hx, hy, 565, 121);
  b += arrowL(hx, hy, 640, 121);
  b += circle(hx, hy, 6, { fill: C.L, stroke: '#fff', w: 2 });
  b += lbl(470, 250, 'ask the light', { weight: 700, fill: C.L, size: 15 }) + lbl(470, 268, 'pick a point on the panel', { size: 12, fill: C.muted });
  b += lbl(70, 138, 'the bounce', { weight: 700, fill: C.V, size: 15 }) + lbl(70, 156, 'dice pick a direction;', { size: 12, fill: C.muted }) + lbl(70, 172, 'one happens to hit the panel', { size: 12, fill: C.muted });
  b += lbl(400, 414, 'Both measure the same light. Counting both in full would double it: each counts its share.', { anchor: 'middle', size: 13, fill: C.muted });
  write('S24_two_techniques.svg', svg(W, H, b, 'S24 Two ways to reach a light', 'From a hit point, an amber arrow goes straight to a point on a glowing panel (asking the light), and a fan of blue dashed rays shows the bounce, one of which happens to hit the panel.'));
}

// ------------------------------------------------------------------------------------------ S35
{
  const W = 780, H = 440;
  let b = title(W, 'A coated surface: two normals, two highlights');
  const y0 = 260;
  b += rect(60, y0, 560, 90, { fill: '#fee2e2', stroke: C.ink, w: 1.5 }) + lbl(340, y0 + 56, 'base (paint): a bumpy surface', { anchor: 'middle', size: 13, fill: C.muted });
  b += rect(60, y0 - 34, 560, 34, { fill: '#ede9fe', stroke: K.coat, w: 1.5 }) + lbl(76, y0 - 12, 'clearcoat: smooth, colorless, its own roughness', { size: 12, fill: K.coat, weight: 600 });
  const hx = 340, cy = y0 - 34;
  const Vd = [-0.6, -0.8];
  b += arrowV(hx, cy, hx + Vd[0] * 190, cy + Vd[1] * 190) + lbl(hx + Vd[0] * 190 - 8, cy + Vd[1] * 190, 'V', { fill: C.V, weight: 700, size: 17, anchor: 'end' });
  b += arrowN(hx, cy, hx, cy - 130) + lbl(hx + 8, cy - 122, 'coat normal', { weight: 700, fill: K.coat });
  b += line(hx, cy, hx - Vd[0] * 190, cy + Vd[1] * 190, { stroke: K.coat, w: 3, marker: 'aL' }) + lbl(hx - Vd[0] * 190 + 6, cy + Vd[1] * 190, 'coat highlight', { weight: 700, fill: K.coat });
  b += circle(hx, cy, 6, { fill: C.L, stroke: '#fff', w: 2 });
  const tn = rad(18), bn = [Math.sin(tn), -Math.cos(tn)];
  const bx = hx + 70, by = y0;
  b += line(hx, cy, bx, by, { stroke: C.ink, w: 2.2, dash: '8 5' });
  b += circle(bx, by, 5, { fill: C.L, stroke: '#fff', w: 2 });
  b += arrowN(bx, by, bx + bn[0] * 90, by + bn[1] * 90) + lbl(bx + bn[0] * 90 + 10, by + bn[1] * 90 + 6, 'base normal', { weight: 700 });
  const nv = bn[0] * Vd[0] + bn[1] * Vd[1];
  const rf = [2 * nv * bn[0] - Vd[0], 2 * nv * bn[1] - Vd[1]];
  b += line(bx, by, bx + rf[0] * 170, by + rf[1] * 170, { stroke: K.ggx, w: 3 });
  b += lbl(bx + rf[0] * 170 + 8, by + rf[1] * 170 + 5, 'base highlight', { weight: 700, fill: K.ggx });
  b += lbl(390, 416, 'At a coated hit the ray can reflect off the coat, or pass through it to the base.', { anchor: 'middle', size: 13, fill: C.muted });
  write('S35_coated_surface.svg', svg(W, H, b, 'S35 A clearcoat over a base', 'A paint base with a bumpy normal under a smooth clearcoat with its own normal. A view ray hits the coat; one reflection goes off the coat normal, another off the base normal, so the two highlights sit in different places.'));
}

// ------------------------------------------------------------------------------------------ S49
{
  const W = 800, H = 420;
  let b = title(W, 'In a medium, something can happen before the far wall');
  [[0, 'a volume event (t < s)'], [1, 'the surface is reached (t > s)']].forEach(([i, nm]) => {
    const x0 = 40 + i * 390;
    b += rect(x0 + 60, 120, 250, 190, { fill: K.fogBg, op: 0.9, stroke: C.muted, w: 2, dash: '5 4', r: 24 });
    b += arrowS(x0, 215, x0 + 60, 215, '');
    if (i === 0) {
      b += line(x0 + 60, 215, x0 + 170, 215, { stroke: C.ink, w: 2.4, dash: '9 6' });
      b += circle(x0 + 170, 215, 7, { fill: C.L, stroke: C.ink, w: 2 });
      b += line(x0 + 170, 215, x0 + 230, 170, { stroke: C.ink, w: 2.4, dash: '9 6' }) + line(x0 + 230, 170, x0 + 285, 118, { stroke: C.ink, w: 2.4, dash: '9 6', marker: 'aS' });
      b += lbl(x0 + 170, 244, 'event: ask a light,', { anchor: 'middle', size: 13, weight: 700 }) + lbl(x0 + 170, 262, 'pick a new direction', { anchor: 'middle', size: 13 });
      b += line(x0 + 60, 330, x0 + 170, 330, { stroke: C.L, w: 3 }) + lbl(x0 + 115, 350, 't', { anchor: 'middle', weight: 700, fill: C.L });
    } else {
      b += line(x0 + 60, 215, x0 + 310, 215, { stroke: C.ink, w: 2.4, dash: '9 6' }) + arrowS(x0 + 310, 215, x0 + 360, 215, '');
      b += lbl(x0 + 185, 244, 'no event: reaches the wall', { anchor: 'middle', size: 13, weight: 700 });
      b += line(x0 + 60, 330, x0 + 355, 330, { stroke: C.L, w: 3 }) + lbl(x0 + 207, 350, 't', { anchor: 'middle', weight: 700, fill: C.L });
    }
    b += line(x0 + 60, 322, x0 + 310, 322, { stroke: C.muted, w: 1.5 }) + lbl(x0 + 322, 318, 's', { weight: 700 });
    b += lbl(x0 + 185, 96, nm, { anchor: 'middle', weight: 700 });
  });
  b += lbl(400, 400, 't: a distance drawn by the dice; s: the distance to the far wall', { anchor: 'middle', size: 13, fill: C.muted });
  write('S49_volume_event.svg', svg(W, H, b, 'S49 A volume event', 'Two panels of a ray entering a block of fog. Left: the drawn distance t is shorter than the distance s to the far wall, so the ray scatters in the middle and leaves in a new direction. Right: t is longer, so the ray reaches the wall.'));
}
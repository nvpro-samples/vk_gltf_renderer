// The worked example of chapters 12 and 13 of docs/pathtracer_walkthrough.md: the core material (metallic-roughness) at one
// view and one light direction. A JavaScript copy of coreLobes / coreSpecularShare / evaluateMisCore in
// shaders/bsdf/bsdf_core.h.slang, for the figures and to check the numbers printed in the text.
export const KCOREF0 = 0.04;
export const example = {
  baseColor: [0.8, 0.2, 0.2], metallic: 0, roughness: 0.5,
  cosV: 0.6, cosL: 0.6,   // V and L on opposite sides of the normal, 53 degrees each: the half vector is the normal
  lightPdf: 1.0,          // the density of the light sample, per steradian (a number picked for the example)
};
const schlick = (f0, c) => f0 + (1 - f0) * Math.pow(1 - c, 5);

export function evaluate(e = example) {
  const alpha = e.roughness * e.roughness;
  const sinV = Math.sqrt(1 - e.cosV ** 2), sinL = Math.sqrt(1 - e.cosL ** 2);
  // mirror configuration in the plane: H = N, so N.H = 1 and V.H = cosV
  const D = 1 / (Math.PI * alpha * alpha);
  const T = (c, s) => Math.sqrt(1 + (alpha * s) ** 2 / (c * c));
  const tv = T(e.cosV, sinV), tl = T(e.cosL, sinL);
  const ggx = D / ((tv + tl) * 2 * e.cosV);
  const pdfSpec = D / ((tv + 1) * 2 * e.cosV);
  const F = schlick(KCOREF0, e.cosV);
  const specularRGB = e.baseColor.map((c) => ((1 - e.metallic) * F + e.metallic * schlick(c, e.cosV)) * ggx);
  const specular = specularRGB[0]; // the lobe plots show the red channel
  const diffuse = e.baseColor.map((c) => (1 - e.metallic) * (1 - F) * c * (e.cosL / Math.PI));
  const pdfDiff = e.cosL / Math.PI;
  const pSpec = e.metallic + (1 - e.metallic) * Math.min(0.99, Math.max(0.01, schlick(KCOREF0, e.cosV)));
  const w = (p) => e.lightPdf / (e.lightPdf + p);
  const wSpec = w(pdfSpec), wDiff = w(pdfDiff);
  const value = diffuse.map((d, i) => specularRGB[i] * wSpec + d * wDiff);
  const bare = diffuse.map((d, i) => d + specularRGB[i]);
  const mixturePdf = pSpec * pdfSpec + (1 - pSpec) * pdfDiff;
  const G2overG1 = (2 / (tv + tl)) / (2 / (tv + 1));
  return { alpha, D, G2: 2 / (tv + tl), tv, tl, ggx, pdfSpec, F, specular, specularRGB, diffuse, pdfDiff, pSpec, wSpec, wDiff, value, bare, mixturePdf, G2overG1,
    weightDiffuse: diffuse.map((d) => d / ((1 - pSpec) * pdfDiff)),
    weightSpecular: specular / (pSpec * pdfSpec) };
}
// The two lobes for the example view and a light at angle t from the normal (radians, positive on the side opposite to V), in
// the plane of V and N: the same terms as evaluate().
export function lobes2d(t, e = example) {
  const alpha = e.roughness * e.roughness, aV = Math.acos(e.cosV);
  const V = [-Math.sin(aV), Math.cos(aV)], L = [Math.sin(t), Math.cos(t)];
  const h = [V[0] + L[0], V[1] + L[1]], hl = Math.hypot(h[0], h[1]);
  const H = [h[0] / hl, h[1] / hl];
  const nh = H[1], vh = V[0] * H[0] + V[1] * H[1];
  const sin2 = 1 - nh * nh, d = sin2 + nh * nh * alpha * alpha;
  const D = (alpha * alpha) / (Math.PI * d * d);
  const T = (z) => Math.sqrt(1 + (alpha * alpha * (1 - z * z)) / (z * z));
  const F = schlick(KCOREF0, vh);
  const Fm = schlick(e.baseColor[0], vh);
  const specular = ((1 - e.metallic) * F + e.metallic * Fm) * D / ((T(e.cosV) + T(L[1])) * 2 * e.cosV);
  const diffuse = e.baseColor.map((c) => (1 - e.metallic) * (1 - F) * c * (L[1] / Math.PI));
  return { specular, diffuse };
}
if (process.argv[1]?.endsWith('core_numbers.mjs')) console.log(JSON.stringify(evaluate(), null, 1));

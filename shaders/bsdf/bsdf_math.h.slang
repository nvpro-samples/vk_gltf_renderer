/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */


#pragma once

// bsdf_math: the closed-form building blocks of the glTF PBR BSDF.
//
// Pure functions of directions, angles and scalar parameters. No material struct, no random state, no
// resources: this is the one place a formula of the glTF specification (Appendix B and the KHR_materials_*
// extensions) is written down, and the path tracer and the rasterizer both build on it.
//
// Conventions:
//   - Directions are unit vectors pointing away from the surface point.
//   - "Local" vectors are expressed in the shading frame: x = tangent, y = bitangent, z = normal, so a dot
//     product with the normal is the z component.
//   - Alpha is the microfacet roughness alpha = roughness^2, as a pair (alpha_t, alpha_b) along the tangent
//     and the bitangent. An isotropic surface has alpha_t == alpha_b.
//   - Functions return the bare quantity. Validity (hemisphere, Heaviside factors) is the lobe's business.
//
// Everything lives in namespace `bsdf`.

// Compile-time switches, to measure what a piece of the BSDF costs and how much light it adds: change the 1 (the path tracer recompiles its shader from
// disk; the rasterizer's is embedded, so it needs a rebuild), or pass -D to the compiler. Both on is the BSDF that tests/bsdf checks.
//   BSDF_MULTIPLE_SCATTERING 0: the specular lobes (ggx, coat) and the rasterizer's ambient light keep no energy for the light that scatters
//       more than once (multiScatter is 1), and the diffuse's coupling counts none in the albedo of the specular
//   BSDF_DIFFUSE_COUPLING 0: the diffuse keeps the specification's fresnel_mix, 1 - F(V.H), and reads no table at the light
#ifndef BSDF_MULTIPLE_SCATTERING
#define BSDF_MULTIPLE_SCATTERING 1
#endif
#ifndef BSDF_DIFFUSE_COUPLING
#define BSDF_DIFFUSE_COUPLING 1
#endif

namespace bsdf {

static const float kPi    = 3.14159265358979323846;
static const float kInvPi = 0.31830988618379067154;

// The density of an event no other technique can reach (a delta light, a degenerate phase function): its balance weight is 1
static const float kDirac = -1.0;

T sq<T : IArithmetic>(T x)
{
  return x * x;
}
float max3(float3 v)
{
  return max(v.x, max(v.y, v.z));
}

// ------------------------------------------------------------------------------------------------
// Shading frame
// ------------------------------------------------------------------------------------------------

// Core: the shading frame; its tangent is the direction of KHR_materials_anisotropy.
struct Frame
{
  float3 T = float3(1, 0, 0);
  float3 B = float3(0, 1, 0);
  float3 N = float3(0, 0, 1);

  float3 toLocal(float3 v) { return float3(dot(T, v), dot(B, v), dot(N, v)); }
  float3 toWorld(float3 v) { return T * v.x + B * v.y + N * v.z; }
};

// Core: the shading frame.
// Any right-handed orthonormal frame around N (Duff et al., "Building an Orthonormal Basis, Revisited", 2017).
Frame makeFrame(float3 N)
{
  const float s = N.z >= 0.0 ? 1.0 : -1.0;
  const float a = -1.0 / (s + N.z);
  const float b = N.x * N.y * a;
  Frame       f;
  f.N = N;
  f.T = float3(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
  f.B = float3(b, s + N.y * N.y * a, -N.y);
  return f;
}

// Core: the shading frame (the tangent is KHR_materials_anisotropy's direction).
// The frame around N whose tangent is T projected onto the tangent plane (Gram-Schmidt); B = N x T keeps
// (T, B, N) right-handed. Falls back to any frame when T is parallel to N, where the lobe is isotropic anyway.
Frame makeFrame(float3 N, float3 T)
{
  const float3 t  = T - N * dot(T, N);
  const float  l2 = dot(t, t);
  if(l2 < 1e-12)
    return makeFrame(N);
  Frame f;
  f.N = N;
  f.T = t * rsqrt(l2);
  f.B = cross(N, f.T);
  return f;
}

// ------------------------------------------------------------------------------------------------
// Fresnel
// ------------------------------------------------------------------------------------------------

// Core: Schlick's approximation of Appendix B.
// (1 - cos)^5, the weight of Schlick's approximation.
float schlickWeight(float cosTheta)
{
  const float m  = clamp(1.0 - cosTheta, 0.0, 1.0);
  const float m2 = m * m;
  return m2 * m2 * m;
}

// Core: the Fresnel of Appendix B (conductor_fresnel, dielectric_fresnel).
// Schlick (1994): f0 + (f90 - f0) (1 - cos)^5. Appendix B uses cos = |V.H|.
float schlick(float f0, float f90, float cosTheta)
{
  return f0 + (f90 - f0) * schlickWeight(cosTheta);
}
// Core: Schlick's approximation (the float3 overload).
float3 schlick(float3 f0, float3 f90, float cosTheta)
{
  return f0 + (f90 - f0) * schlickWeight(cosTheta);
}

// Extension: KHR_materials_ior (and Core: 0.04 at the default index 1.5).
// Reflectance at normal incidence of an interface, for etaRatio = eta_transmitted / eta_incident:
// ((eta - 1) / (eta + 1))^2, 0.04 for 1.5. A ratio of 0 gives 1: the KHR_materials_ior "specular-glossiness
// mode", where the Fresnel term is 1 for every direction.
float dielectricF0(float etaRatio)
{
  const float r = (etaRatio - 1.0) / (etaRatio + 1.0);
  return r * r;
}

// Core, reference only: the exact Fresnel that Appendix B's Schlick form approximates. The BSDF does not call it, the tests do.
// Exact unpolarized Fresnel reflectance of a dielectric interface (Born & Wolf, Principles of Optics, 13.4.1).
// cosTheta is the cosine of the angle of the ray to the normal on the side it comes from, etaRatio is
// eta_transmitted / eta_incident, > 0: KHR_materials_ior's ior 0 (ratio 0, Fresnel 1) is dielectricF0's, and the material builds
// that ratio guarded. Returns 1 at total internal reflection.
float fresnelDielectric(float cosTheta, float etaRatio)
{
  const float c   = clamp(abs(cosTheta), 0.0, 1.0);
  const float ct2 = 1.0 - (1.0 - c * c) / (etaRatio * etaRatio);
  if(ct2 <= 0.0)
    return 1.0;
  const float ct = sqrt(ct2);
  const float rp = (etaRatio * c - ct) / (etaRatio * c + ct);
  const float rs = (c - etaRatio * ct) / (c + etaRatio * ct);
  return 0.5 * (rp * rp + rs * rs);
}

// ------------------------------------------------------------------------------------------------
// GGX (Trowbridge-Reitz) microfacet distribution, anisotropic, with the height-correlated Smith
// masking-shadowing. All vectors local to the shading frame. Isotropic: alpha.x == alpha.y.
// ------------------------------------------------------------------------------------------------

// Core: Appendix B's D_GGX. alpha_t != alpha_b is KHR_materials_anisotropy.
// Distribution of microfacet normals D(h), normalized so that the integral of D(h) h.z over the hemisphere is 1.
// Includes the specification's chi+(N.H) factor.
float ggxD(float2 alpha, float3 h)
{
  if(h.z <= 0.0)
    return 0.0;
  const float d = sq(h.x / alpha.x) + sq(h.y / alpha.y) + h.z * h.z;
  return 1.0 / (kPi * alpha.x * alpha.y * d * d);
}

// Core: Appendix B's D_GGX, isotropic, for the half vector h around the surface normal n (both unit).
// Appendix B prints it on the cosine, alpha^2 / (pi ((N.H)^2 (alpha^2 - 1) + 1)^2), and that form cancels near the peak: for a
// smooth surface (a coat of roughness 0.001 has alpha^2 = 1e-12) alpha^2 - 1 rounds to -1 in float, the denominator becomes
// 1 - (N.H)^2, which is exactly 0 for every h within about 3e-4 rad of n, and D is infinite (its weights NaN). The same value
// is (sin^2 + cos^2 alpha^2) in the denominator, with sin^2 = |h x n|^2: a sum of positive terms, finite down to the mirror
// direction, where it is 1 / (pi alpha^2).
float ggxD(float alpha, float3 h, float3 n)
{
  const float c = dot(n, h);
  if(c <= 0.0)
    return 0.0;
  const float3 s  = cross(h, n);
  const float  a2 = alpha * alpha;
  const float  d  = dot(s, s) + c * c * a2;
  return a2 / (kPi * d * d);
}

// Core: the Smith masking of Appendix B's V_GGX (anisotropic alpha: KHR_materials_anisotropy).
// Smith's Lambda(k) measures masking; it is not a fraction. G1(k) = 1 / (1 + Lambda(k)) is the visible fraction. Everything here is written on
// T(k) = 1 + 2 Lambda(k) = sqrt(1 + (alpha.x^2 k.x^2 + alpha.y^2 k.y^2) / k.z^2), which saves the conversion to Lambda:
//   G1(k)    = 1 / (1 + Lambda(k))               = 2 / (T(k) + 1)
//   G2(v, l) = 1 / (1 + Lambda(v) + Lambda(l))   = 2 / (T(v) + T(l))
float ggxSmithT(float2 alpha, float3 k)
{
  const float kz2 = k.z * k.z;
  if(kz2 <= 0.0)
    return 3.0e38;  // grazing: nothing is visible
  return sqrt(1.0 + (sq(alpha.x * k.x) + sq(alpha.y * k.y)) / kz2);
}

// Core: Smith's G1 (anisotropic alpha: KHR_materials_anisotropy).
// Masking of one direction.
float ggxG1(float2 alpha, float3 k)
{
  return 2.0 / (ggxSmithT(alpha, k) + 1.0);
}

// Extension: KHR_materials_clearcoat (the density of the coat's sampler); the form KHR_materials_transmission prints.
// The isotropic form on the cosine to the normal: 2 c / (c + sqrt(alpha^2 + (1 - alpha^2) c^2)), the factor the
// transmission extensions print for each direction.
float ggxG1(float alpha, float cosTheta)
{
  const float a2 = alpha * alpha;
  const float c  = abs(cosTheta);
  return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c));
}

// Core: Appendix B's height-correlated Smith G2.
// Height-correlated joint masking-shadowing: G2(v, l) = 1 / (1 + Lambda(v) + Lambda(l)).
// Does not include the specification's Heaviside factors chi+(H.V) chi+(H.L): the lobe applies them.
float ggxG2(float2 alpha, float3 v, float3 l)
{
  return 2.0 / (ggxSmithT(alpha, v) + ggxSmithT(alpha, l));
}

// Core: Appendix B's V_GGX; KHR_materials_clearcoat's coat is a second specular_brdf and uses it.
// Visibility V = G2 / (4 |N.L| |N.V|) in the closed form Appendix B prints, isotropic alpha.
// Equal to ggxG2() / (4 |N.L| |N.V|); the closed form is cheaper where only the cosines are known.
float ggxVisibility(float alpha, float NdotV, float NdotL)
{
  const float a2 = alpha * alpha;
  const float v  = abs(NdotV);
  const float l  = abs(NdotL);
  return 0.5 / (v * sqrt(a2 + (1.0 - a2) * l * l) + l * sqrt(a2 + (1.0 - a2) * v * v));
}

// Core: the density of the visible-normal sampler (the tests call it).
// Density, per solid angle of h, of the normals visible from v: D_V(h) = G1(v) max(0, v.h) D(h) / v.z (v.z > 0).
float ggxVndfPdf(float2 alpha, float3 v, float3 h)
{
  return ggxG1(alpha, v) * max(0.0, dot(v, h)) * ggxD(alpha, h) / v.z;
}

// Core: the specular sampler (the base, KHR_materials_clearcoat and KHR_materials_transmission draw with it).
// Samples a visible normal (Heitz, "A Simpler and Exact Sampling Routine for the GGX Distribution of Visible
// Normals", 2017). v local with v.z > 0, xi uniform in [0,1)^2. The density is ggxVndfPdf().
float3 ggxSampleVndf(float2 alpha, float3 v, float2 xi)
{
  // Stretch the view direction to the hemisphere configuration
  const float3 vh = normalize(float3(alpha.x * v.x, alpha.y * v.y, v.z));
  // Orthonormal basis around it
  const float  lensq = vh.x * vh.x + vh.y * vh.y;
  const float3 t1    = lensq > 0.0 ? float3(-vh.y, vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
  const float3 t2    = cross(vh, t1);
  // Uniform sample of the projected hemisphere disk, warped to the visible half
  const float r   = sqrt(xi.x);
  const float phi = 2.0 * kPi * xi.y;
  const float p1  = r * cos(phi);
  float       p2  = r * sin(phi);
  const float s   = 0.5 * (1.0 + vh.z);
  p2              = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
  // Reproject onto the hemisphere and unstretch
  const float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
  return normalize(float3(alpha.x * nh.x, alpha.y * nh.y, max(0.0, nh.z)));
}

// Extension: KHR_materials_anisotropy: the roughness along the tangent is raised towards 1 by the strength, the one
// along the bitangent stays the material's. Returns (alpha_t, alpha_b).
float2 anisotropicAlpha(float alpha, float strength)
{
  return float2(lerp(alpha, 1.0, strength * strength), alpha);
}

// ------------------------------------------------------------------------------------------------
// Cosine-weighted hemisphere (Lambert)
// ------------------------------------------------------------------------------------------------

// Core: the Lambert diffuse_brdf's sampler (KHR_materials_diffuse_transmission mirrors it to the far side).
// Local direction with density cos(theta) / pi around +z.
float3 sampleCosineHemisphere(float2 xi)
{
  const float r   = sqrt(xi.x);
  const float phi = 2.0 * kPi * xi.y;
  return float3(r * cos(phi), r * sin(phi), sqrt(1.0 - xi.x));
}

// ------------------------------------------------------------------------------------------------
// Charlie sheen (KHR_materials_sheen), alphaG = sheenRoughness^2
// ------------------------------------------------------------------------------------------------

// Extension: KHR_materials_sheen.
// Distribution (Estevez & Kulla 2017): (2 + 1/alphaG) sin^(1/alphaG)(theta_h) / (2 pi). The integral of
// D(h) h.z over the hemisphere is 1.
float charlieD(float alphaG, float NdotH)
{
  const float invR  = 1.0 / alphaG;
  const float sin2h = max(1.0 - NdotH * NdotH, 0.0);
  return (2.0 + invR) * pow(sin2h, 0.5 * invR) / (2.0 * kPi);
}

// Extension: KHR_materials_sheen.
// The fitted l(x) of the extension, interpolated between the two coefficient sets of alphaG = 0 and 1.
float charlieL(float x, float alphaG)
{
  const float t = sq(1.0 - alphaG);
  const float a = lerp(21.5473, 25.3245, t);
  const float b = lerp(3.82987, 3.32435, t);
  const float c = lerp(0.19823, 0.16801, t);
  const float d = lerp(-1.97760, -1.27393, t);
  const float e = lerp(-4.32054, -4.85967, t);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}

// Extension: KHR_materials_sheen.
float charlieLambda(float cosTheta, float alphaG)
{
  const float c = abs(cosTheta);
  return c < 0.5 ? exp(charlieL(c, alphaG)) : exp(2.0 * charlieL(0.5, alphaG) - charlieL(1.0 - c, alphaG));
}

// Extension: KHR_materials_sheen.
// Visibility V = G / (4 N.V N.L) (N.V, N.L > 0).
float charlieVisibility(float alphaG, float NdotV, float NdotL)
{
  return 1.0 / ((1.0 + charlieLambda(NdotV, alphaG) + charlieLambda(NdotL, alphaG)) * (4.0 * NdotV * NdotL));
}

// Extension: KHR_materials_sheen.
// Local half vector with density D(h) h.z, by inversion: sin(theta) = u^(1 / (1/alphaG + 2)).
float3 charlieSampleH(float alphaG, float2 xi)
{
  const float phi  = 2.0 * kPi * xi.x;
  const float sinT = pow(1.0 - xi.y, 1.0 / (1.0 / alphaG + 2.0));
  const float cosT = sqrt(max(0.0, 1.0 - sinT * sinT));
  return float3(sinT * cos(phi), sinT * sin(phi), cosT);
}

// ------------------------------------------------------------------------------------------------
// Half vectors and refraction
// ------------------------------------------------------------------------------------------------

// Extension: KHR_materials_volume (refraction between two media), KHR_materials_transmission.
// Half vector of a refraction between V and L on opposite sides (Walter et al. 2007), flipped to N.H > 0.
// etaV and etaL are the indices of refraction on the side of V and of L.
float3 refractionHalfVector(float3 V, float3 L, float etaV, float etaL, float3 N)
{
  const float3 h = normalize(etaV * V + etaL * L);
  return dot(h, N) < 0.0 ? -h : h;
}

// Extension: KHR_materials_transmission.
// Half vector of a thin-walled surface (KHR_materials_transmission): V and the mirror image of L in the
// tangent plane, H_T = normalize(V - 2 (N.L) N + L).
float3 thinWalledHalfVector(float3 V, float3 L, float3 N)
{
  return normalize(V + L - 2.0 * dot(N, L) * N);
}

// Extension: KHR_materials_volume.
struct Refraction
{
  float3 L   = float3(0.0);  // refracted direction, or the mirror direction 2 (V.H) H - V when tir
  bool   tir = false;        // total internal reflection
};

// Extension: KHR_materials_volume (KHR_materials_dispersion changes the indices).
// Refracts V through the microfacet normal H, from the medium of index etaV into etaL (V.H > 0).
Refraction refractThrough(float3 V, float3 H, float etaV, float etaL)
{
  const float b = etaV / etaL;
  const float c = dot(V, H);
  const float k = 1.0 - b * b * (1.0 - c * c);
  Refraction  r;
  if(k <= 0.0)
  {
    r.L   = 2.0 * c * H - V;
    r.tir = true;
  }
  else
  {
    r.L   = -b * V + (b * c - sqrt(k)) * H;
    r.tir = false;
  }
  return r;
}

// Extension: KHR_materials_retroreflection (MRM): the reflected view direction replaces V in the retroreflective variant.
// V points away from the surface, reflect() takes the incident direction, hence -V.
float3 retroreflectedView(float3 V, float3 N)
{
  return reflect(-V, N);
}

// ------------------------------------------------------------------------------------------------
// Energy compensation, volume, dispersion
// ------------------------------------------------------------------------------------------------

// Core: the coupling of the diffuse to the specular (Kulla and Conty 2017, "Revisiting Physically Based Shading at Imageworks").
// The averages over the view, 2 * integral of mu * E(mu) dmu, of the two pieces of the GGX lobe's directional albedo with a
// Schlick Fresnel: S, the albedo with F = 1 (the table's A + B), and W, the part that the (1 - V.H)^5 term carries (its B). They
// depend on the perceptual roughness only, so a polynomial of it replaces the table: a degree 6 fit of the exact integral of the
// height-correlated Smith GGX, within 2.1e-4 (tests/bsdf: the `table` suite checks it). S(0) = 1, W(0) = 2/42, the mirror.
float ggxAverageS(float r)
{
  return 1.0 + r * (-0.00089 + r * (0.01938 + r * (-0.39023 + r * (-2.90581 + r * (4.24539 + r * -1.55876)))));
}
float ggxAverageW(float r)
{
  return 0.04745 + r * (0.01333 + r * (-0.10274 + r * (-0.74968 + r * (2.25638 + r * (-2.1912 + r * 0.72941)))));
}

// Core: the GGX table, as the diffuse lobe reads it. The diffuse is coupled to the specular (diffuseCoupling) and so needs the
// specular's albedo at the light direction as well as at the view, a lookup per evaluation that `Albedos` (the view's) cannot hold.
// An interface keeps this header free of textures: the renderer implements it with the baked table (LutAlbedoTable,
// bsdf_tables.h.slang), the CPU tests with a function, and a caller with no table (`NoAlbedoTable`) gets the specification's
// plain fresnel_mix.
interface IAlbedoTable
{
  // (S, W) of the GGX lobe at `cosine` and `perceptualRoughness`: S the albedo with a Fresnel of 1 (the table's A + B), W its part
  // that Schlick's (1 - V.H)^5 carries (B). A negative S: no table.
  float2 ggx(float cosine, float perceptualRoughness);
}

// No table: the diffuse keeps the specification's fresnel_mix, 1 - F(V.H).
struct NoAlbedoTable : IAlbedoTable
{
  float2 ggx(float cosine, float perceptualRoughness) { return float2(-1.0); }
}

// Core: Kulla and Conty's coupling of the diffuse to a dielectric specular lobe of Fresnel f0 .. f90 at the perceptual roughness `rough`:
// what the specular leaves for the view V and the light L, (1 - E(V)) (1 - E(L)) / (1 - Eavg). E is the albedo of the specular lobe as the
// BSDF evaluates it, with its Fresnel, f0 (S - W) + f90 W (S and W the table's: the albedo with F = 1 and its part that Schlick's
// (1 - V.H)^5 carries), and its multiple scattering, Turquin's factor 1 + f0 (1 / S - 1); so a specular that reflects everything
// (f0 = 1) leaves nothing. Eavg is the average of E over the view: the fits of S and W (ggxAverageS, ggxAverageW), the factor taken at the
// average S (the one approximation: tests/bsdf, the `couple` suite). The coupling is symmetric in V and L, so the diffuse lobe is reciprocal, and its
// albedo over L approximates 1 - E(V), with error from the fitted averages and the nonlinear factor at average S. In two halves, because the view's is
// the same for every light of a hit: diffuseLeftView once per hit, then diffuseLeft per light.
float specularAlbedo(float f0, float f90, float2 sw)
{
#if BSDF_MULTIPLE_SCATTERING
  return (f0 * (sw.x - sw.y) + f90 * sw.y) * (1.0 + f0 * (1.0 / max(sw.x, 1e-3) - 1.0));
#else
  return f0 * (sw.x - sw.y) + f90 * sw.y;
#endif
}

// The view's half, (1 - E(V)) / (1 - Eavg), for the table's (S, W) at the view
float diffuseLeftView(float f0, float f90, float rough, float2 sv)
{
  const float Eavg = specularAlbedo(f0, f90, float2(ggxAverageS(rough), ggxAverageW(rough)));
  return (1.0 - specularAlbedo(f0, f90, sv)) / max(1.0 - Eavg, 1e-4);
}

// What the specular leaves, for the view's half `viewHalf` (diffuseLeftView; negative: the view has no table) and a light at the cosine Lz.
// `fresnelMix` is the specification's 1 - F(V.H), what is returned when there is no table: its average over L is more than 1 - F(N.V)
// at grazing views, so with a mirror-like specular the two together can reflect more than arrives.
float diffuseLeft<T : IAlbedoTable>(float f0, float f90, float rough, float viewHalf, float Lz, float fresnelMix, T tab)
{
  if(viewHalf < 0.0)
    return fresnelMix;
  const float2 sl = tab.ggx(Lz, rough);
  if(sl.x < 0.0)
    return fresnelMix;
  return viewHalf * (1.0 - specularAlbedo(f0, f90, sl));
}

// Core: Appendix B's multiple-scattering suggestion (Turquin 2019).
// Turquin's multiple-scattering factor, 1 + f0 (1/E - 1), E the single-scattering albedo of the lobe
// at the view direction (clamped from below by eMin). The compensated albedo of f0 = 1 is exactly 1.
float3 multiScatterFactor(float E, float3 f0, float eMin)
{
  return 1.0 + f0 * (1.0 / max(E, eMin) - 1.0);
}

// Extension: KHR_materials_volume: sigma_t = -log(c) / d, from the attenuation color c and the attenuation distance d.
float3 volumeAttenuationCoefficient(float3 attenuationColor, float attenuationDistance)
{
  return -log(max(attenuationColor, float3(1.17549435e-38))) / attenuationDistance;
}

// Extension: KHR_materials_volume.
// Beer's law, T(x) = exp(-sigma_t x) = c^(x / d).
float3 volumeTransmittance(float3 sigmaT, float distance)
{
  return exp(-sigmaT * distance);
}

// Extension: KHR_materials_dispersion: half the spread of the index of refraction between the red and blue channels,
// (ior - 1) * 0.025 * dispersion; the channels are (ior - h, ior, ior + h). KHR_materials_ior makes ior = 0 an
// infinite index, for which dispersion "have no effect": 0.
float dispersionHalfSpread(float ior, float dispersion)
{
  return ior >= 1.0 ? (ior - 1.0) * 0.025 * dispersion : 0.0;
}

}  // namespace bsdf

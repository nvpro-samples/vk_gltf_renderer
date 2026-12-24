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

#include "bsdf_core.h.slang"
#include "bsdf_thin_film.h.slang"
#include "bsdf_volume.h.slang"
#include "bsdf_dispersion.h.slang"

// bsdf: the glTF 2.0 metallic-roughness material with its KHR_materials_* extensions, as one function.
//
//   float3 f = bsdf::evaluate(material, view, L);     // f(V, L) |N.L|, the cosine included
//
// The structure is the specification's (Appendix B and the extensions; tests/bsdf/CONFORMANCE.md traces every clause):
//
//   material = mix(dielectric_brdf, metal_brdf, metallic)           with the dielectric's base layer
//              base = mix(mix(diffuse BRDF, diffuse BTDF, diffuseTransmission), specular BTDF, transmission)
//   sheen    : sheenColor * sheen_brdf + material * (1 - max3(sheenColor) E(V.N))
//   coat     : mix(sheen_material, clearcoat_brdf, clearcoat * F(V.Nc))
//
// Expanded, the value is the sum of six terms, the *lobes*. A lobe here is the part of the layered formula that has one
// sampling density (the ggx lobe is two BRDFs, the dielectric's and the metal's, because they share the GGX density), so
// the sampler (bsdf_sample.h.slang) can draw a direction from it and the renderer can weight it against a light sample:
//
//   coat      kc * coat BRDF                                        GGX on the coat normal
//   sheen     (1 - kc) * sheen BRDF                                 Charlie, v-cavity sampled
//   ggx       base * [(1 - m) Fd + m Fm] * specular BRDF            GGX visible normals, both BRDFs share it
//   diffuse   base * (1 - m) K (1 - t)(1 - dt) c / pi                cosine; K what the specular leaves (diffuseCoupling)
//   btdf      base * (1 - m) wT t c * specular BTDF                 GGX visible normals, refracted in a volume
//   dt        base * (1 - m) wT (1 - t) dt c_dt / pi                cosine on the far side
//
// with kc the coat's share, base = (1 - kc)(1 - max3(sheenColor) E) what is left for the layers below, wT what the
// dielectric's Fresnel lets through at the view angle.
//
// The material is prepared once per hit (the `Material` struct, filled from the glTF parameters and textures) and the
// view-dependent terms once per hit (`View`), so the work per direction is the lobes themselves. Nothing here touches
// a texture, a sampler or a random number: the directional albedos come in as numbers (`Albedos`), looked up by the
// caller, so the same code runs on the GPU, in the rasterizer and in the CPU tests. The rasterizer lights the punctual lights with
// these lobes (evaluateReflection, lobeValue) and the environment with bsdf_ambient.h.slang, their split sum.
//
// Which part of the glTF material each piece serves. Every function, and every lobe of Material fields, carries one tag:
//
//   // Core: ...        the glTF 2.0 metallic-roughness material: pbrMetallicRoughness and Appendix B
//   // Extension: ...   one KHR_materials_* extension (a function that serves two names both)
//
// so `grep -rn "Extension: KHR_materials_clearcoat" shaders/bsdf` lists the code of one extension and `grep -rn "Core:" shaders/bsdf`
// the metallic-roughness model. A function without a tag is infrastructure (a vector helper, the sampler's bookkeeping).
//
//   Core                                 base color, metallic, roughness; Appendix B: the Lambert diffuse, the GGX specular (D, height-
//                                        correlated Smith V), Schlick's conductor_fresnel and dielectric_fresnel, fresnel_mix (the diffuse
//                                        is coupled to the specular instead where the tables are read, see diffuseCoupling), and its
//                                        multiple-scattering suggestion; the shading frame
//   KHR_materials_anisotropy             alpha as a pair along the tangent and the bitangent: the float2-alpha overloads of GGX
//   KHR_materials_clearcoat              the coat lobe: Material.clearcoat, alphaCoat, Nc, coatTerms, kLobeCoat
//   KHR_materials_diffuse_transmission   the dt lobe: dtValue, kLobeDt
//   KHR_materials_dispersion             bsdf_dispersion.h.slang, transmissionEta
//   KHR_materials_emissive_strength      not in the BSDF: the host folds the strength into emissiveFactor (Material.emissive)
//   KHR_materials_ior                    Material.f0 and eta, dielectricF0
//   KHR_materials_iridescence            bsdf_thin_film.h.slang, used by dielectricFresnel and metalFresnel
//   KHR_materials_pbrSpecularGlossiness  not in the BSDF: evaluateMaterial converts it to metallic-roughness
//   KHR_materials_retroreflection        retroreflectedView, the two branches of the ggx and diffuse lobes
//   KHR_materials_scatter                (draft) Medium.scatterCoefficient, the Henyey-Greenstein phase (bsdf_volume.h.slang)
//   KHR_materials_sheen                  the sheen lobe: sheenValue, sheenPdf, the Charlie functions, kLobeSheen
//   KHR_materials_specular               Material.f0 and f90 (specular, specularColor); specularColor itself is kept for the debug view
//   KHR_materials_transmission           the btdf lobe: btdfTerms, btdfValue, kLobeBtdf, the thin-walled half vector
//   KHR_materials_unlit                  not in the BSDF: the path tracer returns the base color (gltf_pathtrace.slang)
//   KHR_materials_variants               not in the BSDF: the host picks the material of a variant (src/gltf_scene.cpp)
//   KHR_materials_volume                 Medium, isVolume, the refraction of the btdf lobe, dielectricFresnel's denser side
//
// Specifications: https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/<extension>, except
// KHR_materials_pbrSpecularGlossiness (extensions/2.0/Archived/) and the one draft, KHR_materials_scatter, which is pull
// request 2579 of that repository (KHR_materials_retroreflection is ratified, pull request 2610). The core: Appendix B of
// https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation

namespace bsdf {

// Everything about the surface at the hit. Local vectors are in `frame`.
//
// `Material m = {};` is the material with every extension off, which is what a feature gated out of the renderer's material
// preparation leaves: a white, rough metal under the specification's defaults (index 1.5, no transmission, no coat, no
// sheen). The defaults are the members' own, so there is no second list to keep in sync.
struct Material
{
  MaterialCore core;  // Core: the frame, base color, metallic, alpha, emission, opacity and occlusion (bsdf_core.h.slang)

  // Extension: KHR_materials_ior, KHR_materials_specular. The dielectric Fresnel: f0 = min(F0(ior) specularColor, 1) specular, f90 = specular
  float3 f0  = float3(0.04);
  float  f90 = 1.0;

  // Extension: KHR_materials_specular. The color as authored (its texture included): f0 folds it with F0(ior) and f90, so it cannot be
  // read back from them where either is 0 (specular 0, ior 1). No lobe reads it; the specular color debug view does
  float3 specularColor = float3(1.0);

  // Extension: KHR_materials_transmission, KHR_materials_volume. A volume boundary (thickness > 0) refracts between the media of index eta.x (on
  // the side of V) and eta.y; a thin-walled surface (thickness 0) does not. The rasterizer, which cannot measure the
  // path through the medium, reads the thickness itself.
  float  thickness    = 0.0;
  float2 eta          = float2(1.0, 1.5);
  float  transmission = 0.0;
  float3 transmissionColor = float3(1.0);  // tints the transmitted light: the base color (the scatter extension's thin-walled mode adds a tint)
  // Core, KHR_materials_scatter. The color of the diffuse reflection: the base color, except where the thin-walled scatter blends it with
  // the multiscatter color. The metal keeps core.baseColor (it is not a dielectric base), as do the guides and the unlit color.
  float3 diffuseColor = float3(1.0);

  // Extension: KHR_materials_diffuse_transmission
  float  diffuseTransmission      = 0.0;
  float3 diffuseTransmissionColor = float3(1.0);

  // Extension: KHR_materials_clearcoat: weight, alpha, and the coat normal in the local frame
  float  clearcoat = 0.0;
  float  alphaCoat = 1e-4;
  float3 Nc        = float3(0, 0, 1);

  // Extension: KHR_materials_sheen: color, alpha_g = sheenRoughness^2
  float3 sheenColor = float3(0.0);
  float  alphaSheen = 0.0;

  // Extension: KHR_materials_iridescence: strength, index and thickness (nm) of the film; the thickness defaults to the extension's
  // iridescenceThicknessMaximum and means nothing while the strength is 0
  float iridescence          = 0.0;
  float iridescenceIor       = 1.5;
  float iridescenceThickness = 400.0;

  // Extension: KHR_materials_retroreflection: the blend towards the BRDFs evaluated at the reflected view
  float retroreflection = 0.0;

  // Extension: KHR_materials_dispersion (20 / V_d), and the wavelength in nm the path carries: 0 for none yet, then the transmission
  // lobe uses the index at the wavelength (bsdf_dispersion.h.slang)
  float dispersion = 0.0;
  float wavelength = 0.0;

  Medium medium;  // Extension: KHR_materials_volume, KHR_materials_scatter: inside a volume boundary
};

// Core: the smallest roughness a material is given (alpha 2e-6). The GGX distribution has no value at alpha 0 (CORE-9): the lobe would
// be NaN and its samples absorbed, a perfect mirror rendered black. Every place that turns a roughness into an alpha applies it.
static const float kMinRoughness = 0.0014142;

// Core: pbrMetallicRoughness.
// A metallic-roughness material from its four basic parameters, around the normal N (the shadow catcher's ground, a
// photon's receiver): alpha = roughness^2
Material makeMaterial(float3 baseColor, float metallic, float roughness, float3 N)
{
  Material m       = {};
  m.core.frame     = makeFrame(N);
  m.core.baseColor = baseColor;
  m.diffuseColor   = baseColor;
  m.core.metallic  = metallic;
  const float r    = max(roughness, kMinRoughness);
  m.core.alpha     = float2(r * r);
  return m;
}

// Core: the shading frame. Its tangent is the direction of KHR_materials_anisotropy, Nc the normal of KHR_materials_clearcoat.
// The only way to give a material its frame: (T, B, N) orthonormal and right-handed around the shading normal N (unit),
// with the mesh's tangent T projected into the tangent plane, and the coat normal Nc (world, unit) in that frame.
// Every lobe works on local vectors, so a frame whose tangent is not perpendicular to N (an interpolated tangent, a
// non-uniformly scaled instance: T.N reaches 0.7 in real scenes) would give wrong half-vector cosines everywhere, and
// the coat normal would come out longer than 1, which puts N.H beyond 1, past the pole of the GGX distribution.
void setFrame(inout Material m, float3 N, float3 T, float3 Nc)
{
  m.core.frame = makeFrame(N, T);
  m.Nc         = m.core.frame.toLocal(Nc);
}

// Core: Appendix B's single scattering, without the multiple-scattering compensation.
// No tables: every albedo is "not provided" (see Albedos): the GGX and the coat are single-scattering, and the sheen takes the
// largest scaling of the base it can have (E = 1). For a caller with no texture to read: the caustic photons and their receivers.
Albedos noAlbedos()
{
  Albedos a = {};  // the members' defaults are "not provided"
  return a;
}

// Extension: KHR_materials_volume: a boundary with a thickness; thickness 0 is thin-walled (KHR_materials_transmission).
bool isVolume(Material m)
{
  return m.thickness > 0.0;
}

// Extension: KHR_materials_dispersion: the index at the path's wavelength, on the indices of KHR_materials_ior.
// The two indices the transmission lobe refracts with: the material's, or the ones at the wavelength the path carries.
// The transmissive material has one index at every wavelength on both of its boundaries; air stays 1.
float2 transmissionEta(Material m)
{
  if(m.dispersion > 0.0 && m.wavelength > 0.0)
    return float2(dispersedIor(m.eta.x, m.dispersion, m.wavelength), dispersedIor(m.eta.y, m.dispersion, m.wavelength));
  return m.eta;
}

// Extension: KHR_materials_volume, KHR_materials_ior.
// Are the two media of this boundary the same? (ior 1.0 in air, or the index of the medium around the object.) Then the refraction
// does not bend the ray whatever the microfacet normal: the transmission is a delta straight through, -V. The half vector
// eta_V V + eta_L L of the refraction is zero for it, so the transmitting lobe has no density to evaluate (it is 0) and its sampler
// returns the straight ray with the density kDirac, the way a delta light is marked. The test is tolerant, because that half vector
// loses its digits well before the indices are equal.
bool isIndexMatched(float2 eta)
{
  return abs(eta.x - eta.y) <= 1e-4 * eta.x;
}

// Core: the shape of the lobes. Extension: KHR_materials_clearcoat, KHR_materials_sheen, KHR_materials_diffuse_transmission.
// The alpha below which a lobe is a mirror for light sampling: about a thousandth of a radian wide, narrower than any emitter a scene
// has but a point (a sun disk is 4.7 mrad in radius).

// Is every lobe of the material a near mirror (alpha below kMirrorAlpha)? Then no light sample lies in a lobe: the value of the
// BSDF toward a light chosen at random is about 1e-12 of its albedo, and tracing the shadow ray for it is wasted work. The BSDF
// sample finds an area light or the environment by itself, so a renderer drops the next-event estimation there and gives the BSDF
// sample the whole weight (the density kDirac), which is exactly unbiased: one technique, with weight 1. A point light has no area
// to find, so its highlight still needs the light sample.
// The material is not a mirror as soon as one lobe is not: the Lambert diffuse and the diffuse transmission share what the
// dielectric leaves, (1 - metallic)(1 - transmission); the sheen is as wide as its roughness; the GGX lobes have alpha_t, alpha_b
// (the BTDF's is alpha_b); the coat has alphaCoat.
bool isMirror(Material m)
{
  if(m.core.metallic < 1.0 && m.transmission < 1.0)
    return false;
  if(max3(m.sheenColor) > 0.0)
    return false;
  if(max(m.core.alpha.x, m.core.alpha.y) >= kMirrorAlpha)
    return false;
  if(m.clearcoat > 0.0 && m.alphaCoat >= kMirrorAlpha)
    return false;
  return true;
}

// Extension: KHR_materials_dispersion.
// Does a path (or a photon) that carries `pathWavelength` (0: none yet) take a wavelength at this hit? Dispersive volume glass is
// where one is needed; thin-walled glass does not bend the ray, so a wavelength would mean nothing there.
bool needsWavelength(Material m, float pathWavelength)
{
  return m.dispersion > 0.0 && pathWavelength <= 0.0 && isVolume(m);
}

// Extension: KHR_materials_dispersion.
// Takes the wavelength of this hit from xi in [0, 1): it becomes the material's, and its weight (its RGB over the sampling
// density) tints the transmission lobe, so the next-event evaluation and the sample of the hit share the wavelength and the sampled
// weight carries the tint once. The caller keeps the wavelength for the rest of the path only if the sample is a glossy transmission:
// a reflection off the glass stays white. Every caller of `sample` that follows a path through glass does this, because the BSDF
// does not choose a wavelength of its own: without one it refracts at the index of the material.
void takeWavelength(inout Material m, float xi)
{
  m.wavelength = sampleWavelength(xi);
  m.transmissionColor *= wavelengthWeight(m.wavelength);
}

// Core: Appendix B's multiple-scattering suggestion (ggx). Extension: KHR_materials_clearcoat (coat), KHR_materials_sheen (sheen).
// Directional albedos of the GGX and Charlie lobes at the view, read from the baked tables by the caller. A negative albedo means
// "not provided" (noAlbedos), which each use handles on its own: the GGX and the coat go without multiple scattering (a factor of 1,
// multiScatter), the sheen scales the base as if its albedo were 1 (makeView), and the rasterizer's ambient light skips the lobe.
struct Albedos
{
  float ggx = -1.0;  // E(V.N, alpha) of the base specular with F = 1
  float ggxW = -1.0;  // its part that Schlick's (1 - V.H)^5 carries (the table's B): the diffuse's coupling to the specular reads it
  float coat  = -1.0;  // E(V.Nc, alpha_coat)
  float sheen = -1.0;  // E(V.N, sheenRoughness) of the Charlie sheen
};

// The six lobes of the table at the top of this file: ggx and diffuse are Core, coat is KHR_materials_clearcoat, sheen
// KHR_materials_sheen, btdf KHR_materials_transmission (refracted: KHR_materials_volume), dt KHR_materials_diffuse_transmission.
static const int kLobeCoat  = 0;  // the clearcoat's GGX reflection (coatTerms)
static const int kLobeSheen = 1;  // the Charlie sheen (sheenValue)
static const int kLobeGgx   = 2;  // the base's specular reflection, dielectric and metal, Fresnel included (ggxValue)
static const int kLobeBtdf = 3;  // the specular transmission, refracted in a volume, unbent when thin-walled (btdfValue)
static const int kLobeDt      = 4;  // the diffuse transmission (dtValue)
static const int kLobeDiffuse = 5;  // the Lambert diffuse reflection (diffuseValue)
static const int kLobeCount   = 6;

// Core: what depends on the view alone, computed once per hit, with the shares of the layers above the base (KHR_materials_clearcoat,
// KHR_materials_sheen) and of the transmitting lobes (KHR_materials_transmission).
struct View
{
  float3  V = float3(0, 0, 1);  // local
  Albedos albedo;

  float kc         = 0.0;  // clearcoat * F(V.Nc), the share of the coat
  float sheenScale = 1.0;  // 1 - max3(sheenColor) E(V.N), what is left of the layers below the sheen
  float base       = 1.0;  // (1 - kc) * sheenScale: what is left for the base layers
  float wT         = 1.0;  // 1 - max3(dielectric Fresnel at N.V): what the transmitting lobes keep
  float diffuseV = -1.0;  // the view's half of the diffuse's coupling to the specular (diffuseLeftView); negative: fresnel_mix

  // Extension: KHR_materials_iridescence: the thin film's reflectance over the dielectric and over the metal at the view angle N.V
  // (zero without iridescence)
  float3 filmD = float3(0.0);
  float3 filmM = float3(0.0);

  // Probability that the sampler draws each lobe; the diffuse reflection takes what remains. Any positive function of
  // V that sums to 1 is correct (the estimator divides by it); these make each lobe's weight small and bounded.
  float selCoat  = 0.0;
  float selSheen = 0.0;
  float selGgx   = 0.0;
  float selBtdf  = 0.0;
  float selDt    = 0.0;
};

// The probability that the sampler draws `lobe` at this view: the five shares makeView computed, and for the diffuse
// reflection what remains, so the six add up to 1 (a lobe the material does not have gets 0).
//
// What it is for. The sampler draws ONE lobe with these probabilities, then a direction from that lobe, and divides the
// lobe's value by `selection * pdf` (sampleLobe in bsdf_sample.h.slang): the choice is part of the estimator, not of the
// BSDF. Any positive probabilities that add up to 1 give the same expected value; they only decide the variance, which is why
// makeView sets them from what each lobe carries (so a lobe's weight stays small and bounded). The same number is what
// evaluateMis reports in the mixture density; the sampler test reads it to skip a lobe the material does not have and to
// print it beside each lobe's sampled albedo. The switch exists so that only this function knows the diffuse reflection is
// the remainder, not a stored share.
float lobeSelection(View v, int lobe)
{
  switch(lobe)
  {
    case kLobeCoat:
      return v.selCoat;
    case kLobeSheen:
      return v.selSheen;
    case kLobeGgx:
      return v.selGgx;
    case kLobeBtdf:
      return v.selBtdf;
    case kLobeDt:
      return v.selDt;
  }
  return 1.0 - (v.selCoat + v.selSheen + v.selGgx + v.selBtdf + v.selDt);
}

// ------------------------------------------------------------------------------------------------
// Fresnel of the two reflective BRDFs
// ------------------------------------------------------------------------------------------------

// Extension: KHR_materials_iridescence.
// The thin film's reflectance over the dielectric (its base F0 is f0, which carries `specular`) and over the metal (F0 = baseColor)
// at the view angle N.V, clamped to 1 so the base keeps a weight >= 0. The extension asks for the film "for the viewing angle" and does
// not name the half vector; the Khronos Sample Renderer (pbr.frag) evaluates it at N.V once per fragment and uses it for every light and
// for the image-based lighting, so this does too, once per hit (makeView).
float3 filmOverDielectric(Material m, float cosNV)
{
  return min(iridescentFresnel(1.0, m.iridescenceIor, m.f0, m.iridescenceThickness, abs(cosNV)), float3(1.0));
}
float3 filmOverMetal(Material m, float cosNV)
{
  return min(iridescentFresnel(1.0, m.iridescenceIor, m.core.baseColor, m.iridescenceThickness, abs(cosNV)), float3(1.0));
}

// Core: dielectric_fresnel of Appendix B, on KHR_materials_ior and KHR_materials_specular (f0, f90).
// Extension: KHR_materials_volume (the denser side), KHR_materials_iridescence (the thin film).
// dielectric_fresnel at |V.H| = cosTheta. A volume boundary seen from its denser side follows KHR_materials_volume:
// the Schlick term at the angle on the less dense side, and 1 (not scaled by `specular`) at total internal
// reflection. Iridescence mixes in the thin film `film` (View.filmD, at the view angle).
float3 dielectricFresnel(Material m, float cosTheta, float3 film)
{
  const float c  = abs(cosTheta);
  float       cs = c;
  // The total internal reflection test uses the indices the transmission lobe refracts with (dispersed at the path's
  // wavelength), so it agrees with the refraction btdfValue accepts; without dispersion these are m.eta.
  const float2 eta = transmissionEta(m);
  if(isVolume(m) && eta.x > eta.y)
  {
    const float sin2o = sq(eta.x / eta.y) * (1.0 - c * c);
    if(sin2o >= 1.0)
      return float3(1.0);
    cs = sqrt(1.0 - sin2o);
  }
  float3 F = schlick(m.f0, float3(m.f90), cs);
  if(m.iridescence > 0.0)
    F = lerp(F, film, m.iridescence);
  return F;
}

// Core: conductor_fresnel of Appendix B (Schlick, f0 = baseColor). Extension: KHR_materials_iridescence mixes in the film `film` (View.filmM).
float3 metalFresnel(Material m, float cosTheta, float3 film)
{
  const float c = abs(cosTheta);
  float3      F = schlick(m.core.baseColor, float3(1.0), c);
  if(m.iridescence > 0.0)
    F = lerp(F, film, m.iridescence);
  return F;
}

// Core: Appendix B's multiple-scattering suggestion (Turquin 2019).
// The multiple-scattering factor when the albedo is provided, else 1
float3 multiScatter(float E, float3 f0)
{
#if BSDF_MULTIPLE_SCATTERING
  return E > 0.0 ? multiScatterFactor(E, f0, 1e-3) : float3(1.0);
#else
  return float3(1.0);
#endif
}

// Extension: KHR_materials_clearcoat: the coat is a dielectric of index 1.5 whatever the base's index (CC-3), so its F0 is 0.04.
static const float kCoatF0 = 0.04;

// The same Fresnel term layers both the BSDF and emission. Nc and V must be in the same frame.
float coatShare(float clearcoat, float3 Nc, float3 V)
{
  return clearcoat > 0.0 ? clearcoat * schlick(kCoatF0, 1.0, abs(dot(Nc, V))) : 0.0;
}

float coatShare(Material m, float3 V)
{
  return coatShare(m.clearcoat, m.Nc, V);
}

// Core: the view-dependent terms of the base, with the layers above it: KHR_materials_clearcoat (kc), KHR_materials_sheen (the albedo
// scaling), KHR_materials_transmission (wT), and the shares the sampler draws the lobes with.
View makeView(Material m, float3 Vworld, Albedos albedo)
{
  View v;

  // 1. the view, local
  // A normal map can tilt the shading normal away from the camera (the silhouette of a bumpy surface): the view is then below the
  // shading horizon, where every lobe would be 0 and the texel would go black. Bend it up to just above, as the glTF viewers do
  // (NdotV clamped to a small epsilon), so that texel keeps shading at grazing.
  float3 Vl = m.core.frame.toLocal(Vworld);
  if(Vl.z < kMinViewCos)
    Vl = normalize(float3(Vl.xy, kMinViewCos));
  v.V      = Vl;
  v.albedo = albedo;

  // 2. What is left for the layers below the coat and the sheen
  v.kc = coatShare(m, v.V);

  // A negative sheen albedo is "not provided" (noAlbedos): take the largest the albedo can be, so that the base is darkened by the
  // most the sheen can take and never brightened (1 - ks above 1).
  const float ks = max3(m.sheenColor) * (albedo.sheen >= 0.0 ? albedo.sheen : 1.0);
  v.sheenScale   = 1.0 - ks;
  v.base         = (1.0 - v.kc) * v.sheenScale;

  // 3. The thin film, and what the dielectric's Fresnel lets through to the transmitting lobes
  v.filmD = m.iridescence > 0.0 ? filmOverDielectric(m, v.V.z) : float3(0.0);
  v.filmM = m.iridescence > 0.0 ? filmOverMetal(m, v.V.z) : float3(0.0);

  // The view's half of the diffuse's coupling to the specular, when the tables gave the albedo of the base specular at the view
  v.diffuseV = -1.0;
#if BSDF_DIFFUSE_COUPLING
  // (not under a thin film, nor on the denser side of a volume: their Fresnel is not the table's Schlick, see dielectricFresnel)
  const float2 etaBoundary = transmissionEta(m);
  if(albedo.ggx >= 0.0 && albedo.ggxW >= 0.0 && m.iridescence <= 0.0 && m.core.metallic < 1.0
     && !(isVolume(m) && etaBoundary.x > etaBoundary.y))
    v.diffuseV =
        diffuseLeftView(max3(m.f0), m.f90, sqrt(0.5 * (m.core.alpha.x + m.core.alpha.y)), float2(albedo.ggx, albedo.ggxW));
#endif

  const float3 F = dielectricFresnel(m, v.V.z, v.filmD);
  v.wT           = 1.0 - max3(F);
  // The dielectric specular's share, with H = N. F at H = N can be 0 (f0 = 0) while the Schlick term is positive at other half
  // vectors (f90 > 0), so a dielectric that can reflect at all keeps a small share and the sampler can still draw that
  // reflection. The same holds for the total internal reflection of a volume boundary seen from its denser side (the test of
  // dielectricFresnel): F is 0 at H = N below the critical angle, yet the tilted microfacets beyond it reflect everything, even with
  // specular 0. Only a specular that is off (f0 = f90 = 0) on a boundary that cannot reflect totally gets no share.
  const float2 eta        = transmissionEta(m);
  const bool   canReflect = m.f90 > 0.0 || max3(m.f0) > 0.0 || (isVolume(m) && eta.x > eta.y);
  const float  pFloor     = canReflect ? kMinSpecularShare : 0.0;
  const float  pSpecular  = clamp((F.x + F.y + F.z) * (1.0 / 3.0), pFloor, 0.99);

  // 4. The shares, as a chain of choices from the top layer down: each picks its lobe with about the share of light the lobe
  // reflects, and hands what is left to the next. The clamps to 0.99 keep a share for the lobes below.
  const float pSheen      = clamp(ks, 0.0, 0.99);           // the sheen, once the coat is not picked
  const float pBase       = (1.0 - v.kc) * (1.0 - pSheen);  // neither the coat nor the sheen
  const float pDielectric = pBase * (1.0 - m.core.metallic);
  const float pRefracted  = pDielectric * (1.0 - pSpecular);  // the dielectric, past its specular reflection
  v.selCoat               = v.kc;
  v.selSheen              = (1.0 - v.kc) * pSheen;
  v.selGgx                = pBase * m.core.metallic + pDielectric * pSpecular;
  v.selBtdf               = pRefracted * m.transmission;
  v.selDt                 = pRefracted * (1.0 - m.transmission) * m.diffuseTransmission;
  // the diffuse reflection takes what remains: pRefracted * (1 - transmission) * (1 - diffuseTransmission)
  return v;
}

// ------------------------------------------------------------------------------------------------
// The lobes. V and L are local. Each has a value (its contribution to f(V, L) |N.L|, the layers above included) and a
// density (what the sampler of the lobe draws L from); the density is positive wherever the value is not.
// ------------------------------------------------------------------------------------------------

// Core: Appendix B.
// What the specular and diffuse reflections share for a view Vx and a light L above the surface
struct Reflective
{
  float3 H     = float3(0, 0, 1);
  float  VdotH = 0.0;
  float  ggx   = 0.0;          // D G2 / (4 Vx.z): specular_brdf times the cosine
  float  pdf   = 0.0;          // D G1(Vx) / (4 Vx.z): the density of the visible-normal reflection sampler
  float3 Fd    = float3(0.0);  // dielectric Fresnel at VdotH
};

// Core: specular_brdf of Appendix B (GGX D, height-correlated Smith G2), its visible-normal density, the dielectric Fresnel.
// All directions local, L above the surface (the caller tests L.z > 0).
//   m   the material: alpha for D and G, metallic, and what dielectricFresnel reads (f0, f90, eta, iridescence)
//   v   the view of the hit: only its thin film filmD is read, the view direction is Vx
//   Vx  the view the reflection is evaluated for: v.V, or retroreflectedView(v.V) for the retroreflective branch of
//       KHR_materials_retroreflection, which evaluates the ggx and diffuse lobes with both and mixes them
//   L   the light
Reflective reflectiveTerms(Material m, View v, float3 Vx, float3 L)
{
  Reflective r;
  r.H            = normalize(Vx + L);
  r.VdotH        = dot(Vx, r.H);
  const float D  = ggxD(m.core.alpha, r.H);
  const float tv = ggxSmithT(m.core.alpha, Vx);  // 1 + 2 Lambda, see bsdf_math
  const float tl = ggxSmithT(m.core.alpha, L);
  r.ggx          = D / ((tv + tl) * 2.0 * Vx.z);   // D G2 / (4 V.z)
  r.pdf          = D / ((tv + 1.0) * 2.0 * Vx.z);  // D G1(V) / (4 V.z)
  r.Fd           = m.core.metallic < 1.0 ? dielectricFresnel(m, r.VdotH, v.filmD) : float3(0.0);
  return r;
}

// Core: the specular part of mix(dielectric_brdf, metal_brdf, metallic).
// base * [(1 - metallic) Fd + metallic Fm] * specular_brdf
float3 ggxValue(Material m, View v, Reflective r)
{
  float3 c = float3(0.0);
  if(m.core.metallic < 1.0)
    c += (1.0 - m.core.metallic) * r.Fd * multiScatter(v.albedo.ggx, m.f0);
  if(m.core.metallic > 0.0)
    c += m.core.metallic * metalFresnel(m, r.VdotH, v.filmM) * multiScatter(v.albedo.ggx, m.core.baseColor);
  return v.base * c * r.ggx;
}

// Core: what the dielectric's specular leaves for the diffuse at the light cosine Lz: diffuseLeft with the material's f0 (its largest
// channel, KHR_materials_specular's max_value, as for fresnel_mix), f90 and roughness, and the view's half computed by makeView.
// The retroreflected view has the same cosine with N as V, so the same half. A thin film has a Fresnel the table does not know: there
// makeView leaves the view's half negative, and this is the specification's fresnel_mix.
float diffuseCoupling<T : IAlbedoTable>(Material m, View v, Reflective r, float Lz, T tab)
{
  return diffuseLeft(max3(m.f0), m.f90, sqrt(0.5 * (m.core.alpha.x + m.core.alpha.y)), v.diffuseV, Lz, 1.0 - max3(r.Fd), tab);
}

// Core: the Lambert diffuse_brdf under the dielectric's coupling to the specular (diffuseCoupling); the factors of
// KHR_materials_transmission and KHR_materials_diffuse_transmission take their share of the base.
// base * (1 - metallic) * (what the specular leaves) * the diffuse BRDF, times the cosine.
float3 diffuseValue<T : IAlbedoTable>(Material m, View v, Reflective r, float Lz, T tab)
{
  if(m.core.metallic >= 1.0)
    return float3(0.0);
  return v.base * (1.0 - m.core.metallic) * diffuseCoupling(m, v, r, Lz, tab) * (1.0 - m.transmission)
         * (1.0 - m.diffuseTransmission) * m.diffuseColor * (kInvPi * Lz);
}

// Extension: KHR_materials_sheen.
// The sheen (L above the surface), and the density of its v-cavity sampler
float3 sheenValue(Material m, View v, float3 V, float3 L)
{
  const float3 H = normalize(V + L);
  return (1.0 - v.kc) * m.sheenColor * (charlieD(m.alphaSheen, H.z) * charlieVisibility(m.alphaSheen, V.z, L.z) * L.z);
}

// Extension: KHR_materials_sheen.
float sheenPdf(Material m, float3 V, float3 L)
{
  const float3 H = normalize(V + L);
  return charlieD(m.alphaSheen, H.z) * H.z / (2.0 * max(dot(V, H), 2.0 * H.z * V.z));
}

// Extension: KHR_materials_clearcoat.
// The coat: its BRDF times its cosine, which is taken with the coat normal, and the density of its sampler. A view
// beyond the coat plane (a tilted coat normal) is sampled as its mirror image, which keeps the support of the density
// equal to that of the value.
void coatTerms(Material m, View v, float3 V, float3 L, out float3 value, out float pdf)
{
  value = float3(0.0);
  pdf   = 0.0;

  const float NcL = dot(m.Nc, L);
  float       NcV = dot(m.Nc, V);
  if(NcL <= 0.0 || NcV == 0.0)
    return;

  // the value: the spec's coat BRDF, H the half vector of the view itself
  const float3 H = normalize(V + L);
  value          = float3(v.kc * ggxD(m.alphaCoat, H, m.Nc) * ggxVisibility(m.alphaCoat, NcV, NcL) * NcL)
          * multiScatter(v.albedo.coat, float3(kCoatF0));

  // the density: of the visible-normal sampler on the (possibly mirrored) view
  const float3 Vm = NcV > 0.0 ? V : V - 2.0 * NcV * m.Nc;
  const float3 Hm = normalize(Vm + L);
  pdf             = ggxD(m.alphaCoat, Hm, m.Nc) * ggxG1(m.alphaCoat, NcV) / (4.0 * abs(NcV));
}

// Extension: KHR_materials_transmission (thin-walled), KHR_materials_volume (refraction between the media),
// KHR_materials_dispersion (the index at the wavelength).
// The specular BTDF: value times |N.L| (without the layers above and the tint) and the density of the sampler, for a
// light below the surface. The masking is the separable Smith form the extensions print.
void btdfTerms(Material m, float3 V, float3 L, out float value, out float pdf)
{
  value          = 0.0;
  pdf            = 0.0;
  const float2 a = float2(m.core.alpha.y);
  if(!isVolume(m))
  {
    // thin-walled: H_T = normalize(V - 2 (N.L) N + L); the sampler reflects V about it and mirrors the result
    const float3 HT = normalize(float3(V.x + L.x, V.y + L.y, V.z - L.z));
    if(dot(HT, V) <= 0.0 || dot(HT, L) >= 0.0)
      return;
    const float D = ggxD(a, HT);
    const float g = ggxG1(a, V);
    pdf           = D * g / (4.0 * V.z);
    value         = pdf * ggxG1(a, L);
    return;
  }

  // H_TR = normalize(eta_V V + eta_L L), flipped to N.H > 0; undefined when the two terms cancel
  const float2 eta = transmissionEta(m);
  if(isIndexMatched(eta))
    return;  // a delta: no density (isIndexMatched)

  float3 H = eta.x * V + eta.y * L;
  if(dot(H, H) < 1e-20)
    return;

  H = normalize(H);
  if(H.z < 0.0)
    H = -H;

  const float HV = dot(H, V), HL = dot(H, L);
  const float den = sq(eta.x * HV + eta.y * HL);
  if(HV <= 0.0 || HL >= 0.0 || den <= 0.0)
    return;

  pdf   = sq(eta.y) * ggxD(a, H) * ggxG1(a, V) * HV * abs(HL) / (V.z * den);
  value = pdf * ggxG1(a, L);
}

// Extension: KHR_materials_transmission: the specular BTDF with the base layer's weight and the tint.
float3 btdfValue(Material m, View v, float3 V, float3 L, out float pdf)
{
  float raw;
  btdfTerms(m, V, L, raw, pdf);
  return v.base * (1.0 - m.core.metallic) * v.wT * m.transmission * m.transmissionColor * raw;
}

// Extension: KHR_materials_transmission, KHR_materials_volume: what the straight transmission of an index-matched boundary carries,
// the weight of its delta sample: the base layer's weight and the tint of btdfValue, the masking being 1 without a bend.
float3 btdfStraightWeight(Material m, View v)
{
  return v.base * (1.0 - m.core.metallic) * v.wT * m.transmission * m.transmissionColor;
}

// Extension: KHR_materials_diffuse_transmission: the diffuse BTDF on the far side.
float3 dtValue(Material m, View v, float Lz)
{
  return v.base * (1.0 - m.core.metallic) * v.wT * (1.0 - m.transmission) * m.diffuseTransmission
         * m.diffuseTransmissionColor * (kInvPi * -Lz);
}

// One lobe's value and density for the view Vx, and L local. For the reflective lobes Vx is V or the reflected view
// of retroreflection; the other lobes use V. A lobe the material does not have, or that L is on the wrong side of, is 0 with
// density 0: the tests are the cheap ones, so a lobe that is off costs nothing.
//   m     the material
//   v     the view of the hit: the layer weights (base, kc, wT, ...), the albedos, the film, and V for the lobes that ignore Vx
//   lobe  which lobe, one of kLobe*
//   Vx    the view of the ggx and diffuse lobes (see reflectiveTerms): v.V, or its retroreflected view
//   L     the light, below the surface (L.z < 0) for the transmitting lobes
//   pdf   out: the solid-angle density of the lobe's own sampler at L, not multiplied by the lobe's selection (lobeSelection)
// Returns the lobe's f(V, L) |N.L| with the weights of the layers above it.
float3 lobeValue<T : IAlbedoTable>(Material m, View v, int lobe, float3 Vx, float3 L, T tab, out float pdf)
{
  pdf      = 0.0;
  float3 c = float3(0.0);
  switch(lobe)
  {
    case kLobeCoat:
      if(m.clearcoat > 0.0)
        coatTerms(m, v, v.V, L, c, pdf);
      break;
    case kLobeSheen:
      if(L.z > 0.0 && max3(m.sheenColor) > 0.0)
      {
        c   = sheenValue(m, v, v.V, L);
        pdf = sheenPdf(m, v.V, L);
      }
      break;
    case kLobeGgx:
      if(L.z > 0.0)
      {
        const Reflective r = reflectiveTerms(m, v, Vx, L);
        c                  = ggxValue(m, v, r);
        pdf                = r.pdf;
      }
      break;
    case kLobeDiffuse:
      if(L.z > 0.0)
      {
        const Reflective r = reflectiveTerms(m, v, Vx, L);
        c                  = diffuseValue(m, v, r, L.z, tab);
        pdf                = L.z * kInvPi;
      }
      break;
    case kLobeBtdf:
      if(L.z < 0.0 && m.transmission > 0.0 && m.core.metallic < 1.0)
        c = btdfValue(m, v, v.V, L, pdf);
      break;
    case kLobeDt:
      if(L.z < 0.0 && m.core.metallic < 1.0)
      {
        c   = dtValue(m, v, L.z);
        pdf = -L.z * kInvPi;
      }
      break;
  }
  return c;
}

// ------------------------------------------------------------------------------------------------
// The material
// ------------------------------------------------------------------------------------------------

// Core, with the layers of every extension above: the light that bounces off the surface.
// f(V, L) |N.L| of the four reflecting lobes (coat, sheen, ggx, diffuse) for the light direction L in world space, each one given
// by lobeValue, the function the sampler draws from. V comes with the view.
float3 evaluateReflection<T : IAlbedoTable>(Material m, View v, float3 Lworld, T tab)
{
  const float3 V = v.V;
  if(V.z <= 0.0)
    return float3(0.0);
  const float3 L = m.core.frame.toLocal(Lworld);

  float pdf;  // the densities belong to the sampler: evaluate wants the values

  // The layer above the base. A lobe the material does not have, or that L is on the wrong side of (the coat's side is its own
  // normal's), is 0.
  const float3 coat  = lobeValue(m, v, kLobeCoat, V, L, tab, pdf);   // Extension: KHR_materials_clearcoat
  const float3 sheen = lobeValue(m, v, kLobeSheen, V, L, tab, pdf);  // Extension: KHR_materials_sheen

  // The two base reflections. Extension: KHR_materials_retroreflection blends each of them with itself evaluated at the
  // reflected view, mix(brdf, brdf at reflect(-V, N), w); the coat, the sheen and the BTDFs are not retroreflective.
  float3 ggx     = lobeValue(m, v, kLobeGgx, V, L, tab, pdf);      // Core: specular_brdf
  float3 diffuse = lobeValue(m, v, kLobeDiffuse, V, L, tab, pdf);  // Core: diffuse_brdf
  if(m.retroreflection > 0.0)
  {
    const float3 Vr = retroreflectedView(V, float3(0, 0, 1));
    ggx             = lerp(ggx, lobeValue(m, v, kLobeGgx, Vr, L, tab, pdf), m.retroreflection);
    diffuse         = lerp(diffuse, lobeValue(m, v, kLobeDiffuse, Vr, L, tab, pdf), m.retroreflection);
  }

  return coat + sheen + ggx + diffuse;
}

// Core, with the layers of every extension above: the whole material.
// f(V, L) |N.L| for the light direction L in world space: the sum of the six lobes of the table at the top of the file, the four
// that reflect (evaluateReflection) and the two that transmit, KHR_materials_transmission and KHR_materials_diffuse_transmission,
// for a light below the surface. A lobe that does not apply to this L or this material is 0. V comes with the view.
float3 evaluate<T : IAlbedoTable>(Material m, View v, float3 Lworld, T tab)
{
  const float3 L = m.core.frame.toLocal(Lworld);
  if(v.V.z <= 0.0)
    return float3(0.0);

  float pdf;  // the densities belong to the sampler: evaluate wants the values
  return evaluateReflection(m, v, Lworld, tab) + lobeValue(m, v, kLobeBtdf, v.V, L, tab, pdf)
         + lobeValue(m, v, kLobeDt, v.V, L, tab, pdf);
}

}  // namespace bsdf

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
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "bsdf_math.h.slang"

// bsdf_core: the Khronos core PBR material alone (metallic-roughness, Appendix B of the glTF specification), without any
// extension. A small, cheap BSDF on its own: Lambert diffuse and GGX specular under the dielectric Fresnel (index 1.5), and the
// metal. It is also the base the full BSDF of bsdf.h.slang builds on: `Material` holds a `MaterialCore` as its `core`, and with every
// extension off the two give the same value and density (tests/bsdf, suite compose), apart from the multiple scattering,
// which needs the albedo tables the core does not read.

namespace bsdf {

// Core: pbrMetallicRoughness.
struct MaterialCore
{
  Frame frame;  // x: tangent (the direction of the anisotropy), y: bitangent, z: shading normal; the identity by default

  // Core: pbrMetallicRoughness (base color, metallic, alpha = roughness^2); alpha_t != alpha_b is KHR_materials_anisotropy
  float3 baseColor = float3(1.0);
  float  metallic  = 1.0;
  float2 alpha     = float2(1.0);  // (alpha_t, alpha_b) of the base specular; alpha_b is also the roughness of the BTDF

  // Core: what goes with the material at the hit without being part of the BSDF (the host folds KHR_materials_emissive_strength into emissive)
  float3 emissive = float3(0.0);  // >= 0
  float  opacity  = 1.0;          // alpha coverage
  float occlusion = 1.0;  // 1 + strength (texel - 1); the path tracer ignores it, the rasterizer applies it to its ambient light
};

static const float kMinViewCos = 1e-3;  // the lowest N.V a view is bent to (see makeView)

// The least share of the dielectric specular lobe the sampler keeps when the dielectric can reflect at all (see makeView)
static const float kMinSpecularShare = 0.01;

// The dielectric of the core material has the index 1.5: F0 = 0.04, F90 = 1.
static const float kCoreF0 = 0.04;

// A lobe whose alpha is below this is a near mirror (see isMirror, isMirrorCore)
static const float kMirrorAlpha = 1e-3;

// The kind of event a sample is, for the caller (a medium boundary to cross, a denoiser guide to write)
// (the bit layout of the nvpro_core2 BSDF_EVENT_* flags, so a caller that tests them keeps working)
static const int kEventNone                = 0;  // absorbed: the sample carries nothing
static const int kEventDiffuse             = 1;
static const int kEventGlossy              = 2;
static const int kEventImpulse             = 4;   // not reported: a delta sample has the density kDirac
static const int kEventReflection          = 8;   // both directions on the same side of the surface
static const int kEventTransmission        = 16;  // on opposite sides
static const int kEventDiffuseReflection   = kEventDiffuse | kEventReflection;
static const int kEventGlossyReflection    = kEventGlossy | kEventReflection;
static const int kEventDiffuseTransmission = kEventDiffuse | kEventTransmission;
static const int kEventGlossyTransmission  = kEventGlossy | kEventTransmission;

struct SampleResult
{
  float3 L      = float3(0.0);  // world
  float3 weight = float3(0.0);  // f(V, L) |N.L| / pdf, for the lobe and branch the sample came from
  float  pdf = 0.0;  // density of that lobe and branch (branchProb included); the BSDF-side technique of the MIS weight
  int    event = kEventNone;  // kEvent*; the default sample is absorbed
};

SampleResult absorbed()
{
  SampleResult result = {};
  return result;
}

// The view in the shading frame. A normal map can tilt the shading normal away from the camera (the silhouette of a bumpy
// surface): the view is then below the shading horizon, where every lobe would be 0 and the texel would go black. It is bent up to
// just above, as the glTF viewers do (N.V clamped to a small epsilon).
float3 coreView(MaterialCore m, float3 Vworld)
{
  float3 Vl = m.frame.toLocal(Vworld);
  if(Vl.z < kMinViewCos)
    Vl = normalize(float3(Vl.xy, kMinViewCos));
  return Vl;
}

// The probability that the sampler draws the specular lobe at the local view V; the diffuse reflection takes what remains. The
// metal is all specular; the dielectric reflects with its Fresnel at N.V, floored so the sampler can still draw the reflection
// where that is 0 (see makeView).
float coreSpecularShare(MaterialCore m, float3 V)
{
  const float pSpecular = clamp(schlick(kCoreF0, 1.0, V.z), kMinSpecularShare, 0.99);
  return m.metallic + (1.0 - m.metallic) * pSpecular;
}

// Core: the two lobes of the core material, for a local view V and light L above the surface: specular_brdf and diffuse_brdf under
// fresnel_mix, and the conductor. Each is f(V, L) |N.L| of the lobe alone, so that the sampler, which draws one lobe, divides by that
// lobe's own density and selection. `pdfSpecular` is the density of the visible-normal sampler at L (the specular lobe's, without its
// selection); the diffuse lobe's is L.z / pi.
void coreLobes(MaterialCore m, float3 V, float3 L, out float3 specular, out float3 diffuse, out float pdfSpecular)
{
  specular    = float3(0.0);
  diffuse     = float3(0.0);
  pdfSpecular = 0.0;
  if(V.z <= 0.0 || L.z <= 0.0)
    return;

  const float3 H   = normalize(V + L);
  const float  VH  = dot(V, H);
  const float  D   = ggxD(m.alpha, H);
  const float  tv  = ggxSmithT(m.alpha, V);  // 1 + 2 Lambda, see bsdf_math
  const float  tl  = ggxSmithT(m.alpha, L);
  const float  ggx = D / ((tv + tl) * 2.0 * V.z);  // specular_brdf times the cosine: D G2 / (4 V.z)
  pdfSpecular      = D / ((tv + 1.0) * 2.0 * V.z);  // D G1(V) / (4 V.z)

  const float  Fd = schlick(kCoreF0, 1.0, VH);              // dielectric_fresnel
  const float3 Fm = schlick(m.baseColor, float3(1.0), VH);  // conductor_fresnel
  specular        = ((1.0 - m.metallic) * Fd + m.metallic * Fm) * ggx;
  diffuse         = (1.0 - m.metallic) * (1.0 - Fd) * m.baseColor * (kInvPi * L.z);
}

// Core: the whole core material. f(V, L) |N.L| for the view and light in world space.
float3 evaluateCore(MaterialCore m, float3 Vworld, float3 Lworld)
{
  float3 specular, diffuse;
  float  pdf;
  coreLobes(m, coreView(m, Vworld), m.frame.toLocal(Lworld), specular, diffuse, pdf);
  return specular + diffuse;
}

// Core: draws a direction from the core material: xi.xy shape it, xi.z picks the specular lobe or the diffuse reflection with
// the probabilities of coreSpecularShare. The weight is the drawn lobe's f |N.L| / (selection pdf): the selection divides out of the
// sum of the lobes, so any positive shares give the same expected value (bsdf_sample.h.slang). A sample the material cannot carry
// (a direction below the surface, a non-finite weight) is `absorbed()`.
SampleResult sampleCore(MaterialCore m, float3 Vworld, float3 xi)
{
  const float3 V = coreView(m, Vworld);

  const float pSpecular = coreSpecularShare(m, V);
  const bool  specular  = xi.z < pSpecular;
  const float selection = specular ? pSpecular : 1.0 - pSpecular;

  float3 L;
  if(specular)
    L = reflect(-V, ggxSampleVndf(m.alpha, V, xi.xy));
  else
    L = sampleCosineHemisphere(xi.xy);
  if(!(L.z > 0.0))
    return absorbed();

  float3 valueSpecular, valueDiffuse;
  float  pdfSpecular;
  coreLobes(m, V, L, valueSpecular, valueDiffuse, pdfSpecular);
  const float3 value  = specular ? valueSpecular : valueDiffuse;
  const float  pdf    = specular ? pdfSpecular : L.z * kInvPi;
  const float3 weight = value / (selection * pdf);
  if(!(pdf > 0.0) || any(isnan(weight)) || any(isinf(weight)))
    return absorbed();

  SampleResult result;
  result.L      = m.frame.toWorld(L);
  result.weight = weight;
  result.pdf    = pdf;
  result.event  = specular ? kEventGlossyReflection : kEventDiffuseReflection;
  return result;
}

// Balance heuristic of the light technique against a BSDF technique of density `pdf`. A delta light (lightPdf = kDirac, which is
// negative) cannot be reached by the BSDF technique: the light technique has the whole weight.
float misWeight(float lightPdf, float pdf)
{
  return lightPdf < 0.0 ? 1.0 : lightPdf / (lightPdf + pdf);
}

struct MisResult
{
  float3 value = float3(0.0);  // sum over lobes and branches of value * (weight of the light technique)
  float pdf = 0.0;  // the mixture density of the sampler, sum of selection * branchProb * pdf, for a caller that wants the marginal
};

// One lobe's share of the light side of the MIS: its value times the balance weight of the light technique against the
// lobe's own density `pdf` (times branchProb, the probability of the branch the lobe was taken in: 1 unless retroreflection
// gives it two), and its part of the mixture density. A lobe with no density at this direction (the light is on the other
// side, the extension is off) adds nothing.
void addLobe(inout MisResult mis, float3 value, float pdf, float selection, float branchProb, float lightPdf)
{
  if(!(pdf > 0.0))
    return;
  mis.value += branchProb * value * misWeight(lightPdf, branchProb * pdf);
  mis.pdf += branchProb * selection * pdf;
}

// Is the core material a near mirror (see isMirror)? Only a metal can be one: the dielectric has a diffuse reflection.
bool isMirrorCore(MaterialCore m)
{
  return m.metallic >= 1.0 && max(m.alpha.x, m.alpha.y) < kMirrorAlpha;
}

// f(V, L) |N.L| with the multiple-importance weights of the light technique applied, for the core material: the light side of the
// MIS, lobe by lobe (the specular, then the diffuse reflection), as evaluateMis does for the full BSDF. lightPdf is the density, per
// solid angle, of the light sample that produced L, or kDirac.
MisResult evaluateMisCore(MaterialCore m, float3 Vworld, float3 Lworld, float lightPdf)
{
  MisResult mis;
  mis.value      = float3(0.0);
  mis.pdf        = 0.0;
  const float3 V = coreView(m, Vworld);
  const float3 L = m.frame.toLocal(Lworld);

  float3 specular, diffuse;
  float  pdfSpecular;
  coreLobes(m, V, L, specular, diffuse, pdfSpecular);
  const float pSpecular = coreSpecularShare(m, V);
  addLobe(mis, specular, pdfSpecular, pSpecular, 1.0, lightPdf);
  addLobe(mis, diffuse, L.z * kInvPi, 1.0 - pSpecular, 1.0, lightPdf);
  return mis;
}

}  // namespace bsdf

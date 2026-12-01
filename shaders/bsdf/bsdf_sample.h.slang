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

#include "bsdf.h.slang"

// bsdf_sample: drawing a direction from the BSDF, and weighting a light sample against it.
//
// The value of bsdf.h.slang is a sum of six lobes (coat, sheen, ggx, btdf, dt, diffuse), each with its own sampling
// density. The sampler picks a lobe with the probabilities of the View, draws a direction from that lobe, and returns
//
//   weight = value_lobe(L) / (selection_lobe * pdf_lobe(L))        pdf = pdf_lobe(L)
//
// computed with the same functions `evaluate` sums. The lobe's selection probability divides out of the sum of the
// lobes, so any positive probabilities that add to 1 give an unbiased estimator; they only decide the variance.
//
// Light sampling and BSDF sampling are two techniques per lobe. The balance heuristic pairs them lobe by lobe
// (`evaluateMis` for the light side, the `pdf` of the sample for the BSDF side): both use the density of the lobe,
// not the mixture, and for the two retroreflective lobes the density of the branch (branchProb of the branch
// times the density of the lobe at that branch's view). Mixing the two would break the partition of unity.
//
// The lobes are the ones of bsdf.h.slang; the tags below say which part of the glTF material a block serves.

namespace bsdf {

// The same for a lobe given by its index: lobeValue and lobeSelection say what it is
void addLobe<T : IAlbedoTable>(inout MisResult mis, Material mat, View view, int lobe, float3 Vbranch, float3 L, float branchProb, float lightPdf, T tab)
{
  float        pdf;
  const float3 value = lobeValue(mat, view, lobe, Vbranch, L, tab, pdf);
  addLobe(mis, value, pdf, lobeSelection(view, lobe), branchProb, lightPdf);
}

// f(V, L) |N.L| with the multiple-importance weights of the light technique applied: what next-event estimation adds,
// times L_e / lightPdf. lightPdf is the density, per solid angle, of the light sample that produced L, or kDirac.
// Core, with the layers of every extension: the light side of the MIS, lobe by lobe, in the order of the table at the top of
// bsdf.h.slang.
MisResult evaluateMis<T : IAlbedoTable>(Material mat, View view, float3 Lworld, float lightPdf, T tab)
{
  MisResult mis;
  mis.value      = float3(0.0);
  mis.pdf        = 0.0;
  const float3 V = view.V;
  if(V.z <= 0.0)
    return mis;
  const float3 L = mat.core.frame.toLocal(Lworld);

  // The layer above the base, and the lobes that transmit: one view and one technique each. A lobe that does not apply
  // (the light is on the other side, the extension is off) adds nothing.
  addLobe(mis, mat, view, kLobeCoat, V, L, 1.0, lightPdf, tab);   // Extension: KHR_materials_clearcoat
  addLobe(mis, mat, view, kLobeSheen, V, L, 1.0, lightPdf, tab);  // Extension: KHR_materials_sheen
  addLobe(mis, mat, view, kLobeBtdf, V, L, 1.0, lightPdf, tab);  // Extension: KHR_materials_transmission, L below the surface
  addLobe(mis, mat, view, kLobeDt, V, L, 1.0, lightPdf, tab);  // Extension: KHR_materials_diffuse_transmission, L below the surface

  // The two base reflections, L above the surface. Extension: KHR_materials_retroreflection gives each of them two techniques,
  // one per branch the sampler can take: the view V with probability 1 - retroWeight, the reflected view with probability
  // retroWeight. Both lobes share the terms of one view, computed once.
  if(L.z > 0.0)
  {
    const float selGgx     = lobeSelection(view, kLobeGgx);
    const float selDiffuse = lobeSelection(view, kLobeDiffuse);
    for(int branch = 0; branch < 2; ++branch)
    {
      const float branchProb = (branch == 0) ? (1.0 - mat.retroreflection) : mat.retroreflection;
      if(branchProb <= 0.0)
        continue;
      const Reflective reflective = reflectiveTerms(mat, view, (branch == 0) ? V : retroreflectedView(V, float3(0, 0, 1)), L);
      addLobe(mis, ggxValue(mat, view, reflective), reflective.pdf, selGgx, branchProb, lightPdf);  // Core: specular_brdf
      addLobe(mis, diffuseValue(mat, view, reflective, L.z, tab), L.z * kInvPi, selDiffuse, branchProb, lightPdf);  // Core: diffuse_brdf
    }
  }
  return mis;
}

// Picks the lobe `uLobe` falls in and remaps it to [0, 1) within that interval.
// The lobes lie end to end on [0, 1), each on an interval as wide as its selection; one call tests one lobe, the next interval:
//
//   0         0.3                 0.8      1     selGgx = 0.3, selBtdf = 0.5, the others 0: the diffuse takes what remains
//   |  ggx   |       btdf        | diffuse|     uLobe = 0.6 is in [0.3, 0.8): the btdf, with uLobe = (0.6 - 0.3) / 0.5 = 0.6
//
//   uLobe          in: uniform in [0, 1). out, if picked: where it fell within the interval, uniform in [0, 1) again, so the
//                  caller draws the next choice with it (the retroreflection branch, the sheen's flip) instead of another random
//                  number
//   intervalStart  in: where this lobe's interval starts (0 for the first call). out, if not picked: where the next one starts
//   selection      the lobe's selection, the width of its interval; a lobe of width 0 is never picked, even with uLobe on its edge
// pickLobe draws a lobe; lobeSelection (bsdf.h.slang) says how likely a given lobe is. Both read the shares of the View.
bool pickLobe(inout float uLobe, inout float intervalStart, float selection)
{
  if(selection > 0.0 && uLobe < intervalStart + selection)
  {
    uLobe = (uLobe - intervalStart) / selection;
    return true;
  }
  intervalStart += selection;
  return false;
}

// xi.xy shape the direction, xi.z picks the lobe and, remapped, the retroreflection branch and the sheen's flip.
// forcedLobe >= 0 skips the pick (for tests, and for a caller that wants one lobe).
// Core, with the layers of every extension: draws a lobe, then a direction from it (the tags inside say which part each case serves).
SampleResult sampleLobe<T : IAlbedoTable>(Material mat, View view, float3 xi, int forcedLobe, T tab)
{
  const float3 V = view.V;
  if(V.z <= 0.0)
    return absorbed();

  // 1. The lobe: the pickLobe calls walk the intervals in order, `intervalStart` advancing past each lobe not picked;
  // the diffuse reflection is the last interval, [intervalStart, 1)
  float uLobe = xi.z;
  int   lobe  = forcedLobe;
  if(lobe < 0)
  {
    float intervalStart = 0.0;
    if(pickLobe(uLobe, intervalStart, view.selCoat))
      lobe = kLobeCoat;
    else if(pickLobe(uLobe, intervalStart, view.selSheen))
      lobe = kLobeSheen;
    else if(pickLobe(uLobe, intervalStart, view.selGgx))
      lobe = kLobeGgx;
    else if(pickLobe(uLobe, intervalStart, view.selBtdf))
      lobe = kLobeBtdf;
    else if(pickLobe(uLobe, intervalStart, view.selDt))
      lobe = kLobeDt;
    else
    {
      lobe  = kLobeDiffuse;  // takes what remains
      uLobe = clamp((uLobe - intervalStart) / max(1.0 - intervalStart, 1e-12), 0.0, 0.99999994);
    }
  }

  // The probability the lobe was drawn with, which the weight divides by (step 4). pickLobe chooses with these same shares but
  // does not return them: a forced lobe skips the pick, and lobeSelection alone knows the diffuse's is the remainder. A forced
  // lobe the material does not have has 0, and is absorbed.
  const float selection = lobeSelection(view, lobe);
  if(!(selection > 0.0))
    return absorbed();

  // Extension: KHR_materials_retroreflection.
  // 2. The branch of the retroreflective lobes: V, or its reflection, with probabilities 1 - retroWeight and retroWeight
  float  branchProb = 1.0;
  float3 Vbranch    = V;
  if((lobe == kLobeGgx || lobe == kLobeDiffuse) && mat.retroreflection > 0.0)
  {
    const float retroWeight = mat.retroreflection;
    if(uLobe < retroWeight)
    {
      branchProb = retroWeight;
      Vbranch    = retroreflectedView(V, float3(0, 0, 1));
      uLobe      = uLobe / retroWeight;
    }
    else
    {
      branchProb = 1.0 - retroWeight;
      uLobe      = (uLobe - retroWeight) / (1.0 - retroWeight);
    }
  }

  // 3. The direction, local to the frame
  float3 L     = float3(0.0);
  bool   ok    = false;
  bool   delta = false;  // the straight transmission of an index-matched boundary: a delta, no density
  switch(lobe)
  {
    // Extension: KHR_materials_clearcoat
    case kLobeCoat: {
      // the visible normals of the coat, in a frame around its normal; a view beyond the coat plane is mirrored
      const Frame coatFrame = makeFrame(mat.Nc);
      float3      Vcoat     = coatFrame.toLocal(V);
      Vcoat.z               = abs(Vcoat.z);
      if(Vcoat.z > 0.0)
      {
        const float3 H     = ggxSampleVndf(float2(mat.alphaCoat), Vcoat, xi.xy);
        const float3 Lcoat = reflect(-Vcoat, H);
        ok                 = Lcoat.z > 0.0;
        L                  = coatFrame.toWorld(Lcoat);
      }
      break;
    }
    // Extension: KHR_materials_sheen
    case kLobeSheen: {
      // a half vector with the density of the Charlie distribution, mirrored about the normal with the probability
      // that the mirror image is the visible one (the v-cavity of the density, see sheenPdf)
      const float3 Hsheen    = charlieSampleH(mat.alphaSheen, xi.xy);
      const float  cosVH     = max(dot(V, Hsheen), 0.0);
      const float  cosVHflip = max(2.0 * Hsheen.z * V.z - dot(V, Hsheen), 0.0);
      const float  cosSum    = cosVH + cosVHflip;
      if(cosSum > 0.0)
      {
        const bool   flip = uLobe * cosSum < cosVHflip;
        const float3 H    = flip ? float3(-Hsheen.x, -Hsheen.y, Hsheen.z) : Hsheen;
        L                 = reflect(-V, H);
        ok                = L.z > 0.0 && dot(V, H) > 0.0;
      }
      break;
    }
    // Core: specular_brdf
    case kLobeGgx: {
      const float3 H = ggxSampleVndf(mat.core.alpha, Vbranch, xi.xy);
      L              = reflect(-Vbranch, H);
      ok             = L.z > 0.0;
      break;
    }
    // Core: diffuse_brdf
    case kLobeDiffuse:
      L  = sampleCosineHemisphere(xi.xy);
      ok = L.z > 0.0;
      break;
    // Extension: KHR_materials_transmission, KHR_materials_volume
    case kLobeBtdf: {
      const float3 H = ggxSampleVndf(float2(mat.core.alpha.y), V, xi.xy);
      if(!isVolume(mat))
      {
        // thin-walled: the reflection mirrored to the other side
        const float3 Lreflected = reflect(-V, H);
        L                       = float3(Lreflected.x, Lreflected.y, -Lreflected.z);
        ok                      = Lreflected.z > 0.0;
      }
      else
      {
        // refracted through the microfacet; total internal reflection is the specular lobe's, not this one's
        const float2 eta = transmissionEta(mat);
        if(isIndexMatched(eta))
        {
          // the same index on both sides: the ray goes straight through (isIndexMatched)
          L     = -V;
          ok    = true;
          delta = true;
        }
        else
        {
          const Refraction refr = refractThrough(V, H, eta.x, eta.y);
          L                     = refr.L;
          ok                    = !refr.tir && refr.L.z < 0.0;
        }
      }
      break;
    }
    // Extension: KHR_materials_diffuse_transmission
    case kLobeDt: {
      const float3 Ldt = sampleCosineHemisphere(xi.xy);
      L                = float3(Ldt.x, Ldt.y, -Ldt.z);
      ok               = true;
      break;
    }
  }
  if(!ok)
    return absorbed();

  // Extension: KHR_materials_volume. The delta transmission: the lobe's weight over its selection, and the density of a delta
  if(delta)
  {
    SampleResult result;
    result.L      = mat.core.frame.toWorld(L);
    result.weight = btdfStraightWeight(mat, view) / selection;
    result.pdf    = kDirac;
    result.event  = kEventGlossyTransmission;
    return result;
  }

  // 4. Value and density of the lobe at that direction, the same functions `evaluate` sums. For a retroreflective lobe
  // `valueLobe` is the value of the branch that was drawn, without its probability branchProb: the mixture is the sum of
  // branchProb * branch, and drawing the branch with probability branchProb cancels the factor, so the weight is
  // valueLobe / (selection * pdfLobe) while the density reported to the MIS is branchProb * pdfLobe.
  float        pdfLobe;
  const float3 valueLobe  = lobeValue(mat, view, lobe, Vbranch, L, tab, pdfLobe);
  const float3 weightLobe = valueLobe / (selection * pdfLobe);
  if(!(pdfLobe > 0.0) || any(isnan(weightLobe)) || any(isinf(weightLobe)))
    return absorbed();

  SampleResult result;
  result.L      = mat.core.frame.toWorld(L);
  result.weight = weightLobe;
  result.pdf    = branchProb * pdfLobe;
  result.event  = (lobe == kLobeDiffuse) ? kEventDiffuseReflection :
                  (lobe == kLobeDt)      ? kEventDiffuseTransmission :
                  (lobe == kLobeBtdf)    ? kEventGlossyTransmission :
                                           kEventGlossyReflection;
  return result;
}

// Draws a direction from the whole BSDF: xi.xy shape it, xi.z picks the lobe. A sample the BSDF cannot carry (a lobe the
// material does not have, a direction on the wrong side, a non-finite weight) is `absorbed()`: no event, weight 0.
SampleResult sample<T : IAlbedoTable>(Material mat, View view, float3 xi, T tab)
{
  return sampleLobe(mat, view, xi, -1, tab);
}

}  // namespace bsdf

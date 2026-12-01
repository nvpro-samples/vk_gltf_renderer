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

#include "bsdf_math.h.slang"

// bsdf_thin_film: the iridescence Fresnel of KHR_materials_iridescence.
//
// The glTF extension gives an informative GLSL implementation of iridescent_fresnel(): the thin-film model of
// Belcour & Barla (SIGGRAPH 2017) with Schlick's approximation at both interfaces and the analytic spectral
// integration. This file is that implementation; the conformance test compares it with a separate
// transcription of the extension text.

namespace bsdf {

// Extension: KHR_materials_iridescence. Scalar or per channel: a float incidentIor is widened to a float3 transmittedIor.
T iorToFresnel0<T : IFloat>(T transmittedIor, T incidentIor)
{
  return sq((transmittedIor - incidentIor) / (transmittedIor + incidentIor));
}

// Extension: KHR_materials_iridescence.
// Inverse of the normal-incidence Fresnel, assuming an air interface.
float3 fresnel0ToIor(float3 f0)
{
  const float3 s = sqrt(f0);
  return (1.0 + s) / (1.0 - s);
}

// Extension: KHR_materials_iridescence.
// Sensitivity of the eye to the interference term of order m, as Rec. 709 RGB (a fit of the CIE curves).
float3 thinFilmSensitivity(float opd, float3 shift)
{
  const float  phase  = 2.0 * kPi * opd * 1.0e-9;
  const float3 val    = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
  const float3 pos    = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
  const float3 spread = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);

  float3 xyz = val * sqrt(2.0 * kPi * spread) * cos(pos * phase + shift) * exp(-sq(phase) * spread);
  xyz.x += 9.7470e-14 * sqrt(2.0 * kPi * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * sq(phase));
  xyz /= 1.0685e-7;

  // XYZ to Rec. 709
  return float3(dot(float3(3.2404542, -1.5371385, -0.4985314), xyz), dot(float3(-0.9692660, 1.8760108, 0.0415560), xyz),
                dot(float3(0.0556434, -0.2040259, 1.0572252), xyz));
}

// Extension: KHR_materials_iridescence.
// Reflectance of a thin film of index filmIor and thickness (nm) over a base of normal-incidence reflectance
// baseF0, seen from a medium of index outsideIor at cosTheta1 to the normal. Returns 1 at total internal
// reflection in the film.
float3 iridescentFresnel(float outsideIor, float filmIor, float3 baseF0, float thicknessNm, float cosTheta1)
{
  // First interface (outside to film)
  const float R0   = iorToFresnel0(filmIor, outsideIor);
  const float R12  = schlick(R0, 1.0, cosTheta1);
  const float T121 = 1.0 - R12;

  // Refraction into the film
  const float sinTheta2Sq = sq(outsideIor / filmIor) * (1.0 - cosTheta1 * cosTheta1);
  const float cosTheta2Sq = 1.0 - sinTheta2Sq;
  if(cosTheta2Sq < 0.0)
    return float3(1.0);
  const float cosTheta2 = sqrt(cosTheta2Sq);

  // Second interface (film to base)
  // The extension's guard against a base F0 of 1 is baseF0 + 0.0001. It rounds to exactly 1.0 for baseF0 within 1e-7 of 0.9999,
  // where the index is infinite and the next interface evaluates inf / inf. Use what the guard gives for baseF0 = 1 there, not a
  // clamp below 1: that would also turn every larger baseF0 (white metals) to an index above the film's, flipping the phase
  // shift the extension's own code gives them.
  const float3 guardedF0 = baseF0 + 0.0001;
  const float3 baseIor   = fresnel0ToIor(select(guardedF0 == float3(1.0), float3(1.0001), guardedF0));
  const float3 R1        = iorToFresnel0(baseIor, filmIor);
  const float3 R23       = schlick(R1, float3(1.0), cosTheta2);

  // Phase shift
  const float opd   = 2.0 * filmIor * thicknessNm * cosTheta2;
  const float phi12 = filmIor < outsideIor ? kPi : 0.0;
  const float phi21 = kPi - phi12;
  const float3 phi23 = float3(baseIor.x < filmIor ? kPi : 0.0, baseIor.y < filmIor ? kPi : 0.0, baseIor.z < filmIor ? kPi : 0.0);
  const float3 phi = float3(phi21) + phi23;

  // Analytic spectral integration
  const float3 R123 = clamp(R12 * R23, float3(1e-5), float3(0.9999));
  const float3 r123 = sqrt(R123);
  const float3 Rs   = sq(T121) * R23 / (1.0 - R123);

  float3 I  = R12 + Rs;  // m = 0, the DC term
  float3 Cm = Rs - T121;
  for(int m = 1; m <= 2; ++m)
  {
    Cm *= r123;
    I += Cm * 2.0 * thinFilmSensitivity(float(m) * opd, float(m) * phi);
  }
  return max(I, float3(0.0));
}

}  // namespace bsdf

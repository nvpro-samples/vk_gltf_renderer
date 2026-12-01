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

// bsdf_volume: the medium inside a KHR_materials_volume boundary and the phase function of its scattering
// (KHR_materials_scatter). Not part of the surface BSDF, but it travels with the material: the path tracer reads
// the medium when a path enters the volume.

namespace bsdf {

// Extension: KHR_materials_volume (attenuation) and KHR_materials_scatter (sigma_s, g).
struct Medium
{
  float3 attenuationColor    = float3(1.0);  // KHR_materials_volume: what white light turns into at attenuationDistance
  float  attenuationDistance = 1.0;          // scene units
  float3 scatterCoefficient  = float3(0.0);  // KHR_materials_scatter: sigma_s; zero without the extension
  float  scatterAnisotropy   = 0.0;          // g of the Henyey-Greenstein phase function
};

// Extension: KHR_materials_volume.
// sigma_t = -log(c) / d, the extinction coefficient (the one definition: Beer's law, free-flight sampling and the
// scatter split all call it, so they see the same medium). It is volumeAttenuationCoefficient, which only floors a black
// channel to keep the logarithm finite, so every positive color and distance is honored, however dense the medium it describes.
// The distance is floored at the smallest normal float only so that a distance of 0 (invalid; the host replaces it) cannot divide by zero.
float3 extinctionCoefficient(float3 attenuationColor, float attenuationDistance)
{
  return volumeAttenuationCoefficient(attenuationColor, max(attenuationDistance, 1.17549435e-38));
}
// Extension: KHR_materials_volume (the medium's own).
float3 extinctionCoefficient(Medium m)
{
  return extinctionCoefficient(m.attenuationColor, m.attenuationDistance);
}

// Extension: KHR_materials_scatter.
// Henyey-Greenstein phase function: the density of scattering by an angle with cosine cosTheta between the incident and
// scattered directions; g > 0 scatters forward, g < 0 back, 0 uniformly.
float henyeyGreenstein(float cosTheta, float g)
{
  const float g2    = g * g;
  const float denom = 1.0 + g2 - 2.0 * g * cosTheta;
  return kInvPi * 0.25 * (1.0 - g2) / (denom * sqrt(denom));
}

// Extension: KHR_materials_scatter.
// A direction drawn from it, around wi, the direction the ray travels (exact inversion, density henyeyGreensteinPdf)
float3 sampleHenyeyGreenstein(float2 xi, float g, float3 wi)
{
  float cosTheta;
  if(abs(g) < 0.001)
  {
    cosTheta = 1.0 - 2.0 * xi.x;
  }
  else
  {
    const float t = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi.x);
    cosTheta      = (1.0 + g * g - t * t) / (2.0 * g);
  }
  const float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  const float phi      = 2.0 * kPi * xi.y;
  const Frame f        = makeFrame(wi);
  return sinTheta * cos(phi) * f.T + sinTheta * sin(phi) * f.B + cosTheta * wi;
}

// Extension: KHR_materials_scatter.
// Its density. Near |g| = 1 the function approaches a delta: a degenerate value (0, NaN, infinity) is reported as kDirac.
float henyeyGreensteinPdf(float cosTheta, float g)
{
  const float pdf = henyeyGreenstein(cosTheta, g);
  if(pdf == 0.0 || isnan(pdf) || isinf(pdf))
    return kDirac;
  return pdf;
}

}  // namespace bsdf

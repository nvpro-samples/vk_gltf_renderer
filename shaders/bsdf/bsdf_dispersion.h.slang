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

// bsdf_dispersion: KHR_materials_dispersion by wavelength.
//
// The extension gives the spread of the index of refraction between the red and the blue end as n_F - n_C =
// (n_d - 1) / V_d with dispersion = 20 / V_d, and a three-channel recipe for a rasterizer. A path tracer can do what
// the recipe approximates: follow one wavelength per path. The index at a wavelength is the Abbe relation
// n(lambda) = n_d + (n_d - 1) (523655 / lambda^2 - 1.5168) / V_d, which reproduces the extension's n_F - n_C and its
// n_d (tests/bsdf CONFORMANCE.md, DSP-3). A path takes a wavelength when it first refracts into the dispersive
// material. The weight that turns the wavelength into RGB is applied once, as a tint of the transmission lobe at the hit
// that picked the wavelength (the path tracer multiplies Material::transmissionColor by it), so the next-event
// evaluation and the BSDF sample of that hit share the wavelength and both carry the weight.

namespace bsdf {

static const float kWavelengthMin = 399.43862850585765;
static const float kWavelengthMax = 668.6617899434457;

// Extension: KHR_materials_dispersion.
// The index at a wavelength (nm), for the index at the d line and the extension's dispersion; at least 1
float dispersedIor(float ior, float dispersion, float wavelengthNm)
{
  if(ior < 1.0)  // KHR_materials_ior: 0 is an infinite index, which dispersion does not touch
    return ior;
  // The Abbe relation: 523655 / lambda^2 is 1.5168 at the d line (587.56 nm), so the index is `ior` there
  const float abbeNumber = 20.0 / dispersion;
  return max(ior + (ior - 1.0) * (523655.0 / (wavelengthNm * wavelengthNm) - 1.5168) / abbeNumber, 1.0);
}

// Extension: KHR_materials_dispersion.
// Linear RGB of a D65 illuminant sampled at one wavelength, a piecewise-linear fit of the CIE 2015 2-degree standard
// observer, normalized so that its sum over [kWavelengthMin, kWavelengthMax] is (1, 1, 1): the values are low, multiply by
// the range when sampling a wavelength uniformly (wavelengthWeight).
float3 wavelengthToRgb(float x)
{
  float3 rgb = float3(0.0);
  if(kWavelengthMin < x)
  {
    if(x < 435.3450352446586)
      rgb.r = 2.6268757476158464e-05 * x + -0.010492756458829732;
    else if(x < 452.7741480943567)
      rgb.r = -5.383671438883332e-05 * x + 0.024380763013525125;
    else if(x < 550.5919453498173)
      rgb.r = 1.2536207000814165e-07 * x + -5.187018452935683e-05;
    else if(x < 600.8694441891222)
      rgb.r = 0.00032842519537482 * x + -0.18081111406184644;
    else if(x < kWavelengthMax)
      rgb.r = -0.0002438262071743009 * x + 0.16303726812428945;
  }
  if(467.41924217251835 < x)
  {
    if(x < 532.3927928594046)
      rgb.g = 0.00020126149345609334 * x + -0.0940734947497564;
    else if(x < 552.5312202450474)
      rgb.g = -4.3718474429905034e-05 * x + 0.03635207454767751;
    else if(x < 605.5304635656746)
      rgb.g = -0.00023012125757884968 * x + 0.13934543177803685;
  }
  if(400.68666327204835 < x)
  {
    if(x < 447.59688835108466)
      rgb.b = 0.00042519082480799777 * x + -0.1703682928462067;
    else if(x < 501.2110070697423)
      rgb.b = -0.00037202508909921054 * x + 0.18646306956262593;
  }
  return rgb;
}

// Extension: KHR_materials_dispersion.
// A wavelength uniform in [kWavelengthMin, kWavelengthMax]; its Monte Carlo weight is wavelengthWeight
float sampleWavelength(float xi)
{
  return lerp(kWavelengthMin, kWavelengthMax, xi);
}
// Extension: KHR_materials_dispersion.
// The weight of a wavelength drawn uniformly: its RGB over the density 1 / (kWavelengthMax - kWavelengthMin)
float3 wavelengthWeight(float wavelength)
{
  return (kWavelengthMax - kWavelengthMin) * wavelengthToRgb(wavelength);
}

}  // namespace bsdf

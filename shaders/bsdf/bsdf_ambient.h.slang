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

// bsdf_ambient: the light of an environment on a surface, the six lobes in closed form.
//
// bsdf::evaluate answers for one light direction. A renderer that does not sum over the directions of the environment (the
// rasterizer) needs the whole integral at once, the integral over L of f(V, L) |N.L| Li(L). Each lobe is smooth enough in L to be
// taken out of it: the lobe's directional albedo (the `Albedos` of the view) times the environment blurred to the lobe's width
// (the prefiltered environment). That is the split sum of Karis (2013), "Real Shading in Unreal Engine 4", and it is exact for a
// uniform environment, where the blurred radiance is the radiance.
//
//   lobe      weight                                                  environment
//   coat      kc E_c MS(E_c, 0.04)                                    glossy: V mirrored about the coat normal, the coat's roughness
//   sheen     (1 - kc) sheenColor E_s                                 diffuse: V mirrored about N (the cosine-blurred environment)
//   ggx       base [(1 - m) Rd + m Rm]                                glossy: V mirrored about N, the roughness (anisotropy bends N)
//   diffuse   base (1 - m)(1 - t)(1 - dt)(1 - max3 Rd) c              diffuse: N
//   btdf      base (1 - m) wT E t c_t                                 what the caller sees through the surface
//   dt        base (1 - m) wT (1 - t) dt c_dt                         diffuse: -N, times the caller's attenuation
//
// with E = Albedos.ggx and B the table's second channel (`ggxB` of lookupAlbedos), and Rd = [F0 (E - B) + F90 B] MS(E, F0) and Rm = [baseColor (E - B) + B] MS(E, baseColor)
// the albedos of the dielectric's and the metal's specular with Schlick's Fresnel in them (the Fresnel is linear in (1 - V.H)^5, which
// is what B carries), MS the multiple-scattering factor of the lobe. The thin film of KHR_materials_iridescence replaces the
// Fresnel by the film's reflectance at the view, so [..] becomes mix([..], film E, iridescence). wT is the view's: the share the
// transmitting lobes keep. The diffuse reflection takes what the specular leaves, 1 - max3 Rd: the integral of the diffuse lobe, which is coupled to
// the specular (diffuseCoupling), over the environment.
//
// Which of these are exact. Where a lobe is the albedo times the environment, the closed form is the integral of the lobe: the coat, the
// sheen, both specular BRDFs (with the film, the multiple scattering and the retroreflection), the diffuse reflection (coupled to the
// specular) and the diffuse transmission, whose cosine lobe has the albedo 1 under the view-only weight wT. One is an approximation, and
// tests/bsdf/CONFORMANCE.md (AMB-*) says by how much: the specular transmission takes the albedo E of the GGX lobe for its own, where the
// thin-walled BTDF's differs by its separable masking. Under a thin film the diffuse keeps fresnel_mix, and the ambient takes 1 - max3 Rd.
//
// Like the rest of shaders/bsdf this touches no texture: the environment comes in through the `IEnvironment` of the caller, and
// the albedos in the View are numbers the caller looked up, so the same code runs on the GPU and in the CPU tests.

namespace bsdf {

// What surrounds the surface. Both look-ups are in world space.
// Why an interface, and not the cubemaps: the renderer has one environment (RasterEnvironment in gltf_raster.slang, the
// prefiltered cubemaps), but the CPU tests have no textures and need environments of their own: a white furnace, where ambient
// must equal the integral of the lobes, and one that returns the direction it is asked about, to check where each lobe looks
// (tests/bsdf/bsdf_sample_test.slang). The functions take it as a generic `E : IEnvironment`, which Slang specializes at
// compile time: no dynamic dispatch, the shader is what it would be with the cubemaps written in.
interface IEnvironment
{
  // The radiance averaged over the cosine lobe around n: the irradiance over pi
  float3 diffuse(float3 n);
  // The radiance along dir, blurred to the GGX lobe of the perceptual roughness (the square root of alpha)
  float3 glossy(float3 dir, float perceptualRoughness);
}

// Core. The mirror direction of V about n, for V above the plane of n: reflect(-V, n).
float3 mirrorAbout(float3 V, float3 n)
{
  return reflect(-V, n);
}

// Core: the specular lobe's environment. Extension: KHR_materials_anisotropy.
// The radiance along the mirror direction of V, blurred to the roughness. An anisotropic lobe stretches the highlight along
// its tangent; the closest an isotropic prefiltered environment gets is the Khronos Sample Renderer's (ibl.glsl): bend the normal
// towards the stretched direction, by an amount that grows with the anisotropy and shrinks with the roughness.
float3 specularRadiance<E : IEnvironment>(Material m, float3 Vw, E env)
{
  const float rough = sqrt(m.core.alpha.y);
  float3      n     = m.core.frame.N;
  if(abs(m.core.alpha.x - m.core.alpha.y) > 1e-6)
  {
    const float  strength = sqrt(saturate((m.core.alpha.x - m.core.alpha.y) / max(1.0 - m.core.alpha.y, 1e-5)));
    const float3 stretch  = cross(cross(m.core.frame.B, Vw), m.core.frame.B);
    const float  bend     = 1.0 - strength * (1.0 - rough);
    n                     = normalize(lerp(stretch, n, sq(sq(bend))));
  }
  return env.glossy(mirrorAbout(Vw, n), rough);
}

// Core: the light of the environment on the surface at the view `v`: the six lobes of the table above.
//   behind            the radiance that arrives through a transmitting surface along the view (KHR_materials_transmission): the
//                     rasterizer's screen behind the surface, already attenuated by the medium it crossed
//   backAttenuation   what the medium does to the diffuse light that crosses the surface (KHR_materials_diffuse_transmission, with
//                     KHR_materials_volume): 1 without a medium
// The view must carry the albedos of the tables (lookupAlbedos): the weights above are those albedos.
float3 ambient<E : IEnvironment>(Material m, View v, float ggxB, E env, float3 behind, float3 backAttenuation)
{
  const float3 Vw  = m.core.frame.toWorld(v.V);
  const float3 N   = m.core.frame.N;
  float3       sum = float3(0.0);

  // Extension: KHR_materials_clearcoat. A view behind the plane of the coat normal does not see the coat: the lobe has no value there
  // (coatTerms), though the table, which holds E at |V.Nc|, would give it an albedo.
  if(m.clearcoat > 0.0 && v.albedo.coat > 0.0 && dot(m.Nc, v.V) > 0.0)
  {
    const float3 Nc = m.core.frame.toWorld(m.Nc);
    sum += v.kc * v.albedo.coat * multiScatter(v.albedo.coat, float3(kCoatF0)) * env.glossy(mirrorAbout(Vw, Nc), sqrt(m.alphaCoat));
  }

  // Extension: KHR_materials_sheen
  if(v.albedo.sheen > 0.0 && max3(m.sheenColor) > 0.0)
    sum += (1.0 - v.kc) * m.sheenColor * v.albedo.sheen * env.diffuse(mirrorAbout(Vw, N));

  // Core: the specular BRDF of the dielectric and of the metal, the albedos Rd and Rm of the table above
  float3      Rd = float3(0.0);
  const float E  = v.albedo.ggx;
  if(E > 0.0)
  {
    const float B  = ggxB;
    float3      Rm = float3(0.0);
    if(m.core.metallic < 1.0)
    {
      float3 F = m.f0 * (E - B) + m.f90 * B;
      if(m.iridescence > 0.0)  // Extension: KHR_materials_iridescence
        F = lerp(F, v.filmD * E, m.iridescence);
      Rd = F * multiScatter(E, m.f0);
    }
    if(m.core.metallic > 0.0)
    {
      float3 F = m.core.baseColor * (E - B) + B;
      if(m.iridescence > 0.0)
        F = lerp(F, v.filmM * E, m.iridescence);
      Rm = F * multiScatter(E, m.core.baseColor);
    }
    // Extension: KHR_materials_retroreflection looks the environment up along the view itself as well, and blends the two
    float3 S = specularRadiance(m, Vw, env);
    if(m.retroreflection > 0.0)
      S = lerp(S, specularRadiance(m, retroreflectedView(Vw, N), env), m.retroreflection);
    sum += v.base * ((1.0 - m.core.metallic) * Rd + m.core.metallic * Rm) * S;
  }

  // Core: the diffuse reflection, with the lobes that transmit (Extension: KHR_materials_transmission,
  // KHR_materials_diffuse_transmission): they share what the dielectric's specular leaves
  if(m.core.metallic < 1.0)
  {
    const float k = v.base * (1.0 - m.core.metallic);
    sum += k * (1.0 - max3(Rd)) * (1.0 - m.transmission) * (1.0 - m.diffuseTransmission) * m.diffuseColor * env.diffuse(N);
    sum += k * v.wT * (E > 0.0 ? E : 1.0) * m.transmission * m.transmissionColor * behind;  // E: the albedo of the GGX lobe, where it is provided
    if(m.diffuseTransmission > 0.0 && m.transmission < 1.0)
      sum += k * v.wT * (1.0 - m.transmission) * m.diffuseTransmission * m.diffuseTransmissionColor * backAttenuation
             * env.diffuse(-N);
  }
  return sum;
}

}  // namespace bsdf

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

// bsdf_tables: the directional albedos of the GGX and Charlie lobes, read from the two baked tables.
//
// The renderer bakes them once (the GGX one by a split-sum integration, the Charlie one by a cosine-sampled integration)
// and binds them as textures. This is the only header of the BSDF that touches a resource, so the rest runs unchanged on
// the CPU. Both tables are sampled clamp-to-edge: a repeat sampler wraps the N.V = 1 and roughness = 1 edges to the
// opposite side.

namespace bsdf {

// Core: Appendix B's multiple-scattering albedo (ggx). Extension: KHR_materials_clearcoat (coat), KHR_materials_sheen (sheen).
// The albedos the BSDF takes at this view, for the lobes the material has; not positive (not provided) for the others.
//   ggx:   E(N.V, roughness) of the GGX BRDF with F = 1, the table's A + B, at (N.V, 1 - perceptual roughness)
//   coat:  the same at the coat normal and the coat's roughness
//   sheen: the Charlie table's albedo at (N.V, sheen roughness)
//   ggxB:  the table's B beside E, the part of E that Schlick's (1 - V.H)^5 term carries, so that F0 (E - B) + F90 B is the albedo of the lobe
//          with its Fresnel in it (bsdf_ambient.h.slang). Not part of Albedos: the path tracer's View would carry a float it never reads
Albedos lookupAlbedos(Material m, float3 Vworld, Sampler2D ggxLut, Sampler2D sheenLut, out float ggxB)
{
  ggxB = -1.0;
  Albedos a;
  a.ggx   = -1.0;
  a.ggxW  = -1.0;
  a.coat  = -1.0;
  a.sheen = -1.0;

  // The tables are looked up at the view as it is, not bent as makeView bends it (the clamp keeps the lookup on the table)
  const float VdotN = clamp(abs(dot(Vworld, m.core.frame.N)), 0.0, 1.0);
  if(m.core.metallic > 0.0 || m.f90 > 0.0)
  {
    const float  perceptualRoughness = sqrt(0.5 * (m.core.alpha.x + m.core.alpha.y));
    const float2 uv                  = clamp(float2(VdotN, 1.0 - perceptualRoughness), float2(0.0), float2(1.0));
    const float2 ab                  = ggxLut.SampleLevel(uv, 0.0).rg;
    a.ggx                            = ab.x + ab.y;
    a.ggxW                           = ab.y;
    ggxB                             = ab.y;
  }
  if(m.clearcoat > 0.0)
  {
    const float  NcdotV = abs(dot(Vworld, m.core.frame.toWorld(m.Nc)));
    const float2 uv     = clamp(float2(NcdotV, 1.0 - sqrt(m.alphaCoat)), float2(0.0), float2(1.0));
    const float2 ab     = ggxLut.SampleLevel(uv, 0.0).rg;
    a.coat              = ab.x + ab.y;
  }
  if(any(m.sheenColor > float3(0.0)))
  {
    // the Charlie table runs along its roughness axis the other way round from the GGX table, which has 1 - roughness
    const float2 uv = clamp(float2(VdotN, sqrt(m.alphaSheen)), float2(0.0), float2(1.0));
    a.sheen         = sheenLut.SampleLevel(uv, 0.0).r;
  }
  return a;
}

// The same without B, for a caller that has no use for it (the path tracer).
Albedos lookupAlbedos(Material m, float3 Vworld, Sampler2D ggxLut, Sampler2D sheenLut)
{
  float ggxB;
  return lookupAlbedos(m, Vworld, ggxLut, sheenLut, ggxB);
}

// The GGX table as the diffuse lobe reads it (IAlbedoTable): (S, W) = (A + B, B) at (cosine, 1 - perceptual roughness), the
// lookup of lookupAlbedos for the light direction. Clamp-to-edge, as there.
struct LutAlbedoTable : IAlbedoTable
{
  Sampler2D ggxLut;
  float2 ggx(float cosine, float perceptualRoughness)
  {
    const float2 uv = clamp(float2(cosine, 1.0 - perceptualRoughness), float2(0.0), float2(1.0));
    const float2 ab = ggxLut.SampleLevel(uv, 0.0).rg;
    return float2(ab.x + ab.y, ab.y);
  }
}

}  // namespace bsdf

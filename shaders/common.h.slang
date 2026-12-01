/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shaderio.h"
#include "gltf_scene_io.h.slang"

#include "nvshaders/tonemap_functions.h.slang"
#include "bsdf/bsdf.h.slang"

enum VisualizationResult
{
  eRenderedOutput,    // No override: continue full-quality shading
  eColorOverride,     // Flat color returned in overrideColor; caller should use it directly
  eMaterialOverride,  // the material was mutated in-place; caller should continue shading with it
}

float3
hashToColor(uint id)
{
  uint h = id;
  h      = h * 747796405u + 2891336453u;
  h      = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h      = (h >> 22u) ^ h;
  return float3(float((h >> 0) & 0xFF), float((h >> 8) & 0xFF), float((h >> 16) & 0xFF)) / 255.0;
}

// Opacity-micromap debug view (Visualization::eOpacityMicromap).
// state: -1 = not available (rasterizer), 0 = opaque (resolved by the micromap), 1 = unknown (any-hit ran).
// level: subdivision level (0..12) of the micromap triangle that was hit, -1 = no micromap data.
// edge:  0 on a microtriangle edge .. 1/3 at its center (barycentric distance to the nearest edge).
struct OmmDebugInfo
{
  int   state = -1;
  int   level = -1;
  float edge  = 1.0;
};

static const int OMM_MAX_LEVEL = 12;

OmmDebugInfo ommNone()
{
  OmmDebugInfo o;
  o.state = -1;
  o.level = -1;
  o.edge  = 1.0;
  return o;
}

// One color per subdivision level, blue (level 0) to red (OMM_MAX_LEVEL). Mirrored in the UI legend
// (ommLevelColor in src/ui_renderer.cpp): keep both in sync.
float3 ommLevelColor(int level)
{
  float  h = 0.7 * (1.0 - saturate(float(level) / float(OMM_MAX_LEVEL)));
  float3 k = saturate(abs(frac(h + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
  return 0.15 + 0.7 * k;
}

// Finds the micromap triangle behind a hit: its subdivision level, and how close the hit is to the
// edge of its microtriangle. The microtriangle is found by descending the extension's recursive
// order: sub-triangle k of (a0,a1,a2) is k0=(a0,m01,m02), k1=(m02,m12,m01), k2=(m01,a1,m12), k3=(m12,m02,a2).
// `unknown` is true when the any-hit shader ran for this hit.
OmmDebugInfo ommDebugInfo(OmmPrimitive* ommPrims, int rprimID, int triangleID, float3 bary, bool unknown)
{
  OmmDebugInfo o = ommNone();
  o.state        = unknown ? 1 : 0;
  if(ommPrims == nullptr || rprimID < 0)
    return o;
  OmmPrimitive prim = ommPrims[rprimID];
  if(prim.triangles == nullptr)
    return o;

  // Micromap triangle index: through the index buffer when there is one (tightly packed 1/2/4 byte entries)
  uint idx = uint(triangleID);
  if(prim.indices != nullptr)
  {
    uint byteOff = uint(triangleID) * prim.indexStride;
    uint bits    = prim.indexStride * 8;
    uint mask    = bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
    idx          = (prim.indices[byteOff >> 2] >> ((byteOff & 3u) * 8u)) & mask;
    if(idx >= mask - 3u)  // special indices -1..-4: the whole triangle is transparent / unknown / opaque
      return o;
  }
  idx += prim.baseTriangle;

  uint level = (prim.triangles[(idx * prim.triangleStride + 4u) >> 2]) & 0xFFFFu;  // the record's uint16 level
  o.level    = int(level);

  // Descend: (u,v,w) are the barycentrics inside the current (sub-)triangle
  float3 b = bary;
  for(uint i = 0; i < level; i++)
  {
    if(b.x > 0.5)
      b = float3(2.0 * b.x - 1.0, 2.0 * b.y, 2.0 * b.z);  // k0
    else if(b.y > 0.5)
      b = float3(2.0 * b.x, 2.0 * b.y - 1.0, 2.0 * b.z);  // k2
    else if(b.z > 0.5)
      b = float3(2.0 * b.x, 2.0 * b.y, 2.0 * b.z - 1.0);  // k3
    else
      b = float3(1.0 - 2.0 * b.y, 1.0 - 2.0 * b.z, 1.0 - 2.0 * b.x);  // k1, the flipped center: (m02, m12, m01)
  }
  o.edge = min(b.x, min(b.y, b.z));
  return o;
}

// Debug visualization override: displays a flat color for the given visualization mode.
VisualizationResult applyVisualization(inout bsdf::Material mat,
                                       HitState             hit,
                                       Visualization        vizMethod,
                                       int                  rprimID,
                                       int                  primitiveID,
                                       OmmDebugInfo         omm,
                                       out float3           overrideColor)
{
  overrideColor = float3(0);

  switch(vizMethod)
  {
    case Visualization::eBaseColor:
      overrideColor = float3(mat.core.baseColor);
      overrideColor = toSrgb(overrideColor);
      return VisualizationResult::eColorOverride;
    case Visualization::eMetallic:
      overrideColor = float3(mat.core.metallic);
      overrideColor = toSrgb(overrideColor);
      return VisualizationResult::eColorOverride;
    case Visualization::eRoughness:
      overrideColor = float3(mat.core.alpha.xyx);
      overrideColor = toSrgb(overrideColor);
      return VisualizationResult::eColorOverride;
    case Visualization::eNormalShading:
      overrideColor = float3(mat.core.frame.N * .5 + .5);
      overrideColor = toSrgb(overrideColor);
      return VisualizationResult::eColorOverride;
    case Visualization::eNormalGeometric:
      overrideColor = float3(hit.geonrm * .5 + .5);
      return VisualizationResult::eColorOverride;
    case Visualization::eTangent:
      overrideColor = mat.core.frame.T * .5 + .5;
      return VisualizationResult::eColorOverride;
    case Visualization::eBitangent:
      overrideColor = mat.core.frame.B * .5 + .5;
      return VisualizationResult::eColorOverride;
    case Visualization::eEmissive:
      overrideColor = float3(mat.core.emissive);
      return VisualizationResult::eColorOverride;
    case Visualization::eOpacity:
      overrideColor = float3(mat.core.opacity * (1.0 - mat.transmission));
      return VisualizationResult::eColorOverride;
    case Visualization::eTexCoord0:
      overrideColor = float3(fract(hit.uv[0]), 0);
      return VisualizationResult::eColorOverride;
    case Visualization::eTexCoord1:
      overrideColor = float3(fract(hit.uv[1]), 0);
      return VisualizationResult::eColorOverride;
    case Visualization::eClay:
      mat.core.baseColor = float3(0.8, 0.75, 0.7);
      mat.diffuseColor   = mat.core.baseColor;  // the diffuse lobe reads this one, not the base color
      mat.core.metallic  = 0.0;
      mat.core.alpha     = float2(0.5 * 0.5);
      mat.core.emissive  = float3(0);
      return VisualizationResult::eMaterialOverride;
    case Visualization::eTriangleID:
      overrideColor = hashToColor(uint(rprimID) * 65537u + uint(primitiveID));
      return VisualizationResult::eColorOverride;
    case Visualization::eFaceOrientation:
      overrideColor = hit.frontFace ? float3(0, 1, 0) : float3(1, 0, 0);
      return VisualizationResult::eColorOverride;
    // Khronos parity debug views. Each maps to a bsdf::Material field already filled in by
    // evaluateMaterial. Outputs match the conventions used in pbr.frag's debug branches.
    case Visualization::eOcclusion:
      overrideColor = float3(mat.core.occlusion);
      return VisualizationResult::eColorOverride;
    case Visualization::eClearcoatFactor:
      overrideColor = float3(mat.clearcoat);
      return VisualizationResult::eColorOverride;
    case Visualization::eClearcoatRoughness:
      overrideColor = float3(sqrt(mat.alphaCoat));
      return VisualizationResult::eColorOverride;
    case Visualization::eClearcoatNormal:
      overrideColor = mat.core.frame.toWorld(mat.Nc) * 0.5 + 0.5;
      return VisualizationResult::eColorOverride;
    case Visualization::eSheenColor:
      overrideColor = mat.sheenColor;
      return VisualizationResult::eColorOverride;
    case Visualization::eSheenRoughness:
      overrideColor = float3(sqrt(mat.alphaSheen));
      return VisualizationResult::eColorOverride;
    case Visualization::eSpecularFactor:
      overrideColor = float3(mat.f90);
      return VisualizationResult::eColorOverride;
    case Visualization::eSpecularColor:
      overrideColor = mat.specularColor;
      return VisualizationResult::eColorOverride;
    case Visualization::eTransmissionFactor:
      overrideColor = float3(mat.transmission);
      return VisualizationResult::eColorOverride;
    case Visualization::eIridescenceFactor:
      overrideColor = float3(mat.iridescence);
      return VisualizationResult::eColorOverride;
    case Visualization::eIridescenceThickness:
      // Khronos pbr.frag normalizes by a fixed 1200; we do the same so screenshots compare.
      overrideColor = float3(mat.iridescenceThickness / 1200.0);
      return VisualizationResult::eColorOverride;
    case Visualization::eAnisotropyStrength:
      // bsdf::Material doesn't store the strength scalar (folded into alpha.xy); recover it
      // from the inflation: strength² = (rx - ry) / (1 - ry).
      {
        float den     = max(1.0 - mat.core.alpha.y, 1e-5);
        overrideColor = float3(sqrt(saturate((mat.core.alpha.x - mat.core.alpha.y) / den)));
      }
      return VisualizationResult::eColorOverride;
    case Visualization::eDiffuseTransmissionFactor:
      overrideColor = float3(mat.diffuseTransmission);
      return VisualizationResult::eColorOverride;
    case Visualization::eDiffuseTransmissionColor:
      overrideColor = mat.diffuseTransmissionColor;
      return VisualizationResult::eColorOverride;
    case Visualization::eOpacityMicromap: {
      if(omm.state < 0)
        return VisualizationResult::eRenderedOutput;
      const float3 unknownColor = float3(0.90, 0.80, 0.10);  // alpha evaluated at runtime by the any-hit
      const float3 opaqueColor  = float3(0.15, 0.75, 0.15);  // resolved by the opacity micromap (any-hit skipped)
      if(omm.level < 0)                                      // no micromap data for this surface: flat state color
      {
        overrideColor = (omm.state > 0) ? unknownColor : opaqueColor;
        return VisualizationResult::eColorOverride;
      }
      // Fill = subdivision level. Opaque: bright fill, black outline. Unknown: dimmed fill, yellow outline.
      const bool   isEdge = omm.edge < 0.05;
      const float3 fill   = ommLevelColor(omm.level);
      if(omm.state > 0)
        overrideColor = isEdge ? unknownColor : fill * 0.45;
      else
        overrideColor = isEdge ? float3(0.02) : fill;
      return VisualizationResult::eColorOverride;
    }

    default:
      return VisualizationResult::eRenderedOutput;
  }
}

// Visualization::eTextureIsolate: the raw, unlit texel of one material texture slot, so a texture can be
// checked without lighting or the other inputs of the material. Surfaces of any other material are
// drawn grey. Returns eRenderedOutput until the host has picked a slot (isolate.texInfo > 0).
// Needs getTexture(): include gltf_material_eval.h.slang first (after RASTER_PIPELINE, in the raster shader).
struct TextureIsolateHit
{
  int    materialIndex;  // material of the surface hit, -1 for none (the infinite plane)
  float2 tc[2];          // the hit's texture coordinates
  float  texGrad;        // texture footprint, as for getTexture()
};

VisualizationResult applyTextureIsolate(Texture2D            images[],
                                        SamplerState         samplers[],
                                        GltfTextureInfo*     texInfos,
                                        in TextureIsolateHit hit,
                                        in TextureIsolate    isolate,
                                        out float3           overrideColor)
{
  overrideColor = float3(0.5);
  if(isolate.texInfo <= 0)
    return VisualizationResult::eRenderedOutput;
  if(hit.materialIndex != isolate.material)
    return VisualizationResult::eColorOverride;

  const float4 texel = getTexture(images, samplers, texInfos[isolate.texInfo], hit.tc, hit.texGrad);
  switch(isolate.channel)
  {
    case 1:
      overrideColor = texel.rrr;
      break;
    case 2:
      overrideColor = texel.ggg;
      break;
    case 3:
      overrideColor = texel.bbb;
      break;
    case 4:  // alpha is never color-encoded
      overrideColor = texel.aaa;
      return VisualizationResult::eColorOverride;
    default:
      overrideColor = texel.rgb;
      break;
  }
  if(isolate.srgb != 0)
    overrideColor = toSrgb(overrideColor);
  return VisualizationResult::eColorOverride;
}

//-----------------------------------------------------------------------
// Check if a flag is set
//-----------------------------------------------------------------------
bool hasFlag(int flags, int bit)
{
  return (flags & bit) != 0;
}

//-----------------------------------------------------------------------
// The normal to hand singleLightContribution(), which drops a directional light below the hemisphere of the normal it is given.
// A point that is lit from both sides (a volume scattering event, or a surface with a transmitting lobe: the diffuse transmission,
// the thin-walled mode of KHR_materials_scatter, the specular BTDF) gets one that faces the light, so nothing is dropped and the
// BSDF (or phase function) decides what the light does. Shared by the path tracer's sampleLights() and the rasterizer's lights.
//-----------------------------------------------------------------------
[ForceInline] float3 lightCullNormal(in GltfLight light, float3 pos, float3 normal, bool lightsFromBothSides) {
  float3 cullNormal = normal;
  if(lightsFromBothSides)
  {
    cullNormal = (light.type == LightType::eLightTypeDirectional) ? -light.direction : normalize(light.position - pos);
  }
  return cullNormal;
}

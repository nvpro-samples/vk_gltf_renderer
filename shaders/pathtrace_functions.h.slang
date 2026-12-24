/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PATHTRACE_FUNCTIONS_H
#define PATHTRACE_FUNCTIONS_H 1

#include "gltf_eval_config.h"
#ifndef USE_VISUALIZE
#define USE_VISUALIZE                                                                                                  \
  0  // Debug visualization compiled out unless the host sets it, as raytracer_interface.h.slang does
#endif
#ifndef USE_CAUSTICS
#define USE_CAUSTICS 0  // Beta caustics: see caustics.h.slang
#endif
#include "gltf_light_ies.h.slang"
#include "camera_ray.h.slang"
#include "sky_background.h.slang"

//-----------------------------------------------------------------------
// Types and tuning constants
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// A mesh light can defer shading until the shadow ray reaches it.
//-----------------------------------------------------------------------
struct EmitterPoint
{
  int    index = -1;
  float2 bary;
};

struct DirectLight
{
  EmitterPoint emitter;
  float3       direction;        // Direction to the light
  float3       radianceOverPdf;  // Unit weight for a deferred mesh light.
  float        distance;         // Distance to the light
  float        pdf;              // Probability of sampling this light
};

//-----------------------------------------------------------------------
// Lighting technique selection probabilities for MIS
//-----------------------------------------------------------------------
struct LightingTechniqueProbabilities
{
  float lightWeight;     // Normalized probability of the light technique (vs environment)
  float envWeight;       // Normalized probability of the environment technique
  float punctualWeight;  // Within the light technique: probability of a punctual light (punctual + emissive = 1)
  float emissiveWeight;  // Within the light technique: probability of an emissive triangle
};

static const float MIN_TRANSMISSION = 0.01f;  // Minimum shadow transmission factor for transparent materials
static const float ANTIALIASING_STANDARD_DEVIATION = 0.4246609f;  // Standard deviation for antialiasing
static const int   RR_MIN_DEPTH                    = 3;           // Minimum depth for Russian Roulette
static const float VOLUME_MIN_SCATTER              = 0.001f;      // Minimum scatter for volume rendering
static const float VOLUME_RAND_FLOOR               = 1.0e-10f;    // Minimum random floor for volume rendering
static const float VOLUME_RAND_CEIL = 1.0f - 1.0e-7f;  // rand() can return exactly 1.0; keep u in the half-open [0,1) the bucket remap assumes
static const float RR_PCONT_FLOOR = 0.001f;  // Minimum probability for Russian Roulette
static const float RR_PCONT_CAP   = 0.95f;   // Maximum probability for Russian Roulette
// In-volume Russian Roulette. Scattering is bounded by an event budget rather than by the surface
// cap: a dense, high-albedo medium keeps the throughput near 1, so a 0.95 cap culls 5% of the
// *fully energetic* paths at every scatter event and the medium renders far too dark (56% of the
// energy lost at g = 0.95 in a medium that cannot absorb at all). Following the throughput instead
// leaves those paths alone, and the hard stop keeps the cost of a dense medium bounded -- this is
// an interactive path tracer, and an unbounded walk in a non-absorbing medium does not terminate
// at all (measured: device loss, not merely a slow frame).
static const int   VOLUME_FREE_BUDGET  = 64;      // Scatter events before Russian Roulette starts culling a volume path
static const float RR_PCONT_CAP_VOLUME = 0.999f;  // Maximum Russian Roulette probability inside a volume

//-----------------------------------------------------------------------
// Denoiser guide buffers (shared by DLSS, OptiX and OIDN)
//
// Guide-buffer scratch (GuideOutput / GuideScratch + the helpers further down + the
// per-bounce captures in pathTraceOneBounce) only exists when USE_GUIDE_SHADER is
// defined (set by CMake when USE_DLSS, USE_OPTIX_DENOISER or USE_OIDN_DENOISER is ON, or by the runtime
// scene-aware variant rebuild). When it's off we drop those scratch fields from
// PathTracerState and SampleResult to shrink per-thread live state.
//
// Two-tier split inside the guide block:
//   USE_GUIDE_SHADER : albedo + normalRoughness (+ motion/depth). Consumed by DLSS, OptiX
//                      and OIDN, so present whenever any denoiser guide is required.
//   USE_DLSS_SHADER  : specularAlbedo + specularHitDist (+ their per-bounce capture).
//                      DLSS-only; OptiX needs neither, so they are compiled out of the
//                      OptiX/no-denoiser variant to shrink live state further.
//
// Exception: hitPosition is promoted OUT of the guide-gated block because it is
// also consumed by the always-on NDC depth output (used for selection/picking on
// the first frame). Keeping it gated would break picking when DLSS/OptiX are off.
//-----------------------------------------------------------------------
#if USE_GUIDE_SHADER
struct GuideOutput
{
  float16_t4 albedo          = float16_t4(0);
  float16_t4 normalRoughness = float16_t4(0);
#if USE_DLSS_SHADER
  float16_t3 specularAlbedo  = float16_t3(0);
  float      specularHitDist = 0.0f;  // Distance to reflected surface (0=no reflection, 65504=sky reflection)
  float16_t4 nrMask          = float16_t4(1, 1, 1, 1);
  bool       psrValid        = false;      // The primary hit is clear glass with a surface behind it
  float3     psrPos          = float3(0);  // Virtual position of that surface (DLSS depth + motion)
#endif                                     // USE_DLSS_SHADER
};

//-----------------------------------------------------------------------
// DLSS guide temps accumulated during pathTrace (written to SampleResult at end).
//-----------------------------------------------------------------------
struct GuideScratch
{
  float16_t3 albedo          = float16_t3(0);
  float16_t4 normalRoughness = float16_t4(0);
#if USE_DLSS_SHADER
  float16_t3 specularAlbedo     = float16_t3(0);
  float16_t  specularHitDist    = float16_t(0);
  bool       captureSpecularHit = false;
  float16_t4 nrMask             = float16_t4(1, 1, 1, 1);
  bool       psrValid           = false;      // See GuideOutput
  float3     psrPos             = float3(0);  // See GuideOutput
#endif                                        // USE_DLSS_SHADER
};
#endif  // USE_GUIDE_SHADER

// Whether the guide captures run in this dispatch. A specialized build compiled them in because they are
// needed, so the answer is a constant true and the test folds away. The universal build has them in
// always and asks the flags the host sets for the denoisers actually on this frame.
bool ptGuideActive()
{
#if USE_UNIVERSAL
  return hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss) || hasFlag(pushConst.flags, PathtracerFlags::ePtDenoiserGuides);
#else
  return true;
#endif
}

// Same for DLSS's own captures (specular albedo, hit distance, primary surface replacement).
bool ptDlssActive()
{
#if USE_UNIVERSAL
  return hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss);
#else
  return true;
#endif
}

//-----------------------------------------------------------------------
// This is the result of sampling a pixel
//-----------------------------------------------------------------------
struct SampleResult
{
  float4 radiance   = float4(0, 0, 0, 0);
  bool   catcherHit = false;  // the sample landed on the shadow catcher (its alpha is the matte, not a surface's)
#if USE_CAUSTICS
  float3 caustic = float3(0, 0, 0);  // What the photon map gave the path: not a path's radiance, so no firefly clamp
#endif
  float3 hitPosition = 1e34f;  // World-space first-hit position; always present (drives NDC depth + DLSS motion).
#if USE_GUIDE_SHADER
  float3      hitPositionPrev = 1e34f;  // Previous-frame world-space position of the first-hit point (instance motion).
  GuideOutput guideOutput     = {};
#endif
};

//-----------------------------------------------------------------------
// Ray-cone footprint (Akenine-Moller et al. 2019).
//-----------------------------------------------------------------------
struct RayCone
{
  float width       = 0.0f;
  float spreadAngle = 0.0f;
};

// VolumeMedium and its helpers only exist when KHR_materials_volume is in use.
// When GLTF_USE_VOLUME=0 (the scene has no volume materials in optimal mode) the medium
// struct, the bounce-loop in-volume tracking, and the corresponding fields on
// PathTracerState are dropped entirely (reduces per-thread live registers).
#if GLTF_USE_VOLUME
// Stored as absorption + scattering rather than extinction + scattering. The two forms are
// equivalent in exact arithmetic, but a dense, high-albedo medium has sigma_a as a tiny
// difference of two large numbers (sigma_t = 2712, sigma_s = 2711.6), and recovering it by
// subtracting stored values destroys it under limited precision. Keeping sigma_a as its own
// field gives every derived quantity -- sigma_t and, more importantly, the single-scatter
// albedo -- full precision, with no cancellation. That matters here: a medium authored with
// multiscatterColor near white has an albedo like 0.9999, and recovering it as sigma_s / sigma_t
// from two lower-precision values can quantize it straight to 1.0 (originally observed with
// float16 storage; kept as float32 headroom against the same failure mode at higher albedos).
struct VolumeMedium
{
  float32_t3 absorption;          // sigma_a
  float32_t3 scatterCoefficient;  // sigma_s
  float32_t  scatterAnisotropy;   // g
};

VolumeMedium makeVolumeMedium(bsdf::Material mat)
{
  // sigma_t is the total extinction (KHR_materials_volume) and sigma_s the scattering part of it
  // (KHR_materials_scatter), so the difference is the absorption. Done in full precision here.
  float3       sigmaT = bsdf::extinctionCoefficient(mat.medium);
  float3       sigmaS = min(mat.medium.scatterCoefficient, sigmaT);
  VolumeMedium medium;
  medium.absorption         = float32_t3(sigmaT - sigmaS);
  medium.scatterCoefficient = float32_t3(sigmaS);
  medium.scatterAnisotropy  = float32_t(mat.medium.scatterAnisotropy);
  return medium;
}

float3 volumeExtinction(VolumeMedium medium)
{
  return float3(medium.absorption) + float3(medium.scatterCoefficient);
}

bool hasVolumeMedium(VolumeMedium medium)
{
  float3 extinction = volumeExtinction(medium);
  return max(max(extinction.x, extinction.y), extinction.z) > 0.0F;
}
#endif  // GLTF_USE_VOLUME


//-----------------------------------------------------------------------
// Ray utilities
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// The next float above / below `v` (PBRT's NextFloatUp / NextFloatDown).
//-----------------------------------------------------------------------
float nextFloatUp(float v)
{
  if(isinf(v) && v > 0.0F)
    return v;
  v = (v == 0.0F) ? 0.0F : v;  // -0 steps up like +0
  return asfloat(v >= 0.0F ? asuint(v) + 1u : asuint(v) - 1u);
}

float nextFloatDown(float v)
{
  if(isinf(v) && v < 0.0F)
    return v;
  v = (v == 0.0F) ? -0.0F : v;  // +0 steps down like -0
  return asfloat(v > 0.0F ? asuint(v) - 1u : asuint(v) + 1u);
}

//-----------------------------------------------------------------------
// Self-intersection offset (PBRT 6.8.6, OffsetRayOrigin). `offsetDistance` covers the rounding errors
// between the computed hit point and the surface, and the hardware's test of the next ray against it
// (HitState::offsetDistance); `offsetDirection` is the geometric normal, turned to the side the ray
// leaves on. Stepping that far puts the surface behind the ray, and rounding the result one float
// further away keeps the step from being lost to the addition's own rounding.
//-----------------------------------------------------------------------
float3 safeOffsetRay(float3 worldPosition, float3 offsetDirection, float offsetDistance)
{
  const float3 offset = offsetDistance * offsetDirection;
  float3       origin = worldPosition + offset;
  [unroll] for(int i = 0; i < 3; i++)
  {
    if(offset[i] > 0.0F)
      origin[i] = nextFloatUp(origin[i]);
    else if(offset[i] < 0.0F)
      origin[i] = nextFloatDown(origin[i]);
  }
  return origin;
}


//-----------------------------------------------------------------------
// Ray-cone footprint
//-----------------------------------------------------------------------

float rayConeWorldFootprint(RayCone cone, float hitT, float3 N, float3 V)
{
  float w = cone.width + cone.spreadAngle * hitT;
  return w / max(abs(dot(N, V)), 1e-3);
}


//-----------------------------------------------------------------------
// Alpha testing
//-----------------------------------------------------------------------

//----------------------------------------------------------
// Testing if the hit is opaque or alpha-transparent
// Return 1.0 if it is opaque
//----------------------------------------------------------
float getOpacity(GltfRenderNode renderNode, GltfRenderPrimitive renderPrim, int triangleID, float3 barycentrics)
{
  uint               matIndex  = max(0, renderNode.materialID);
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  GltfShadeMaterial  mat       = materials[matIndex];
  GltfTextureInfo*   texInfos  = pushConst.gltfScene->textureInfos;

#if USE_VISUALIZE
  // The texture isolate view shows the whole surface: holes cut by the alpha of the base color would hide
  // the texture being looked at. (A baked opacity micromap still culls its transparent micro-triangles in
  // hardware, before any shader runs, so those holes remain.)
  if(pushConst.frameInfo->visualization == Visualization::eTextureIsolate)
    return 1.0;
#endif

  if(mat.alphaMode == AlphaMode::eAlphaModeOpaque)
    return 1.0;

  uint3 triangleIndex = getTriangleIndices(renderPrim, triangleID);

  float baseColorAlpha = 1;
#if GLTF_USE_SPECULAR_GLOSSINESS
  if(mat.pbrModel == PbrModel::ePbrModelSpecularGlossiness)
  {
    baseColorAlpha = mat.pbrDiffuseFactor.a;
    if(isTexturePresent(mat.pbrDiffuseTexture))
    {
      GltfTextureInfo texInfo = texInfos[mat.pbrDiffuseTexture];
      float2          uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, triangleIndex, barycentrics);
      uv                 = applyTextureTransform(texInfo, uv);
      baseColorAlpha *= allImages[NonUniformResourceIndex(texInfo.index)]
                            .SampleLevel(allSamplers[NonUniformResourceIndex(texInfo.samplerIndex)], uv, 0.0f)
                            .a;
    }
  }
  else
#endif
  {
    baseColorAlpha = mat.pbrBaseColorFactor.a;
    if(isTexturePresent(mat.pbrBaseColorTexture))
    {
      GltfTextureInfo texInfo = texInfos[mat.pbrBaseColorTexture];
      float2          uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, triangleIndex, barycentrics);
      uv                 = applyTextureTransform(texInfo, uv);

      baseColorAlpha *= allImages[NonUniformResourceIndex(texInfo.index)]
                            .SampleLevel(allSamplers[NonUniformResourceIndex(texInfo.samplerIndex)], uv, 0.0f)
                            .a;
    }
  }

  baseColorAlpha *= getInterpolatedVertexColor(renderPrim, triangleIndex, barycentrics).a;

  if(mat.alphaMode == AlphaMode::eAlphaModeMask)
  {
    return baseColorAlpha >= mat.alphaCutoff ? 1.0 : 0.0;
  }

  return baseColorAlpha;
}


//-----------------------------------------------------------------------
// Shadow transmission
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// Sample a material texture at a shadow-ray hit (LOD 0: a shadow ray carries no footprint)
//-----------------------------------------------------------------------
float4 sampleShadowTexture(GltfRenderPrimitive renderPrim, GltfTextureInfo texInfo, uint3 indices, float3 barycentrics)
{
  float2 uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, indices, barycentrics);
  uv        = applyTextureTransform(texInfo, uv);
  return allImages[NonUniformResourceIndex(texInfo.index)].SampleLevel(allSamplers[NonUniformResourceIndex(texInfo.samplerIndex)],
                                                                       uv, 0.0f);
}

// The length a ray inside a medium travels to its boundary, corrected to the smooth surface the triangle
// stands for. The ray meets the flat triangle, but a point at depth d under the shading surface is d / cosShading
// from it along the ray, and d / cosGeometric from the flat triangle: so the length scales by cosGeometric / cosShading.
// Without it a dense medium (a mean free path far below the triangle size) shows each facet, since its light
// goes in and out within the first few free paths, and those depend on this length. Clamped: the smooth
// surface is only an approximation at a grazing angle.
float boundaryLengthScale(float3 geometricNormal, float3 shadingNormal, float3 rayDirection)
{
  const float cosGeometric = abs(dot(rayDirection, geometricNormal));
  // The floor is relative to cosGeometric, so two normals that agree give a scale of exactly 1, grazing or not
  const float cosShading = max(abs(dot(rayDirection, shadingNormal)), min(cosGeometric, 0.05F));
  return clamp(cosGeometric / cosShading, 0.5F, 2.0F);
}

//-----------------------------------------------------------------------
// Calculate the transmission of a ray through a surface. The medium behind the surface is the
// caller's to apply (shadowMediumTransmittance); crossing a volume boundary flips `isInside`, and
// entering one sets `extinction` to the medium the ray travels through next.
// `lengthScale` is boundaryLengthScale() for the segment the ray travelled inside a medium to reach
// this surface (1 when it was not inside one, or the mesh has no normals): the caller scales that
// segment by it. Both normals are read here once, for it and for the Fresnel term below.
//-----------------------------------------------------------------------
float3 getShadowTransmission(GltfRenderNode      renderNode,
                             GltfRenderPrimitive renderPrim,
                             int                 triangleID,
                             float3              barycentrics,
                             float4x3            worldToObject,
                             float3              rayDirection,
                             inout bool          isInside,
                             inout float3        extinction,
                             out float           lengthScale,
                             bool                blockCasters = false)
{
  lengthScale = 1.0F;
#if !GLTF_USE_TRANSMISSION
  return float3(0.0);
#else
  // Straight-through shadow transmission ignores refraction, so it is biased (and double-counts
  // with BSDF-sampled paths that reach an env/area light through the surface). When disabled the
  // surface is opaque to shadow rays; stochastic alpha in the callers is unaffected.
  if(!hasFlag(pushConst.flags, PathtracerFlags::ePtShadowTransmission))
    return float3(0.0);

  uint               matIndex  = max(0, renderNode.materialID);
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  GltfShadeMaterial  mat       = materials[matIndex];
  GltfTextureInfo*   texInfos  = pushConst.gltfScene->textureInfos;

  // Textures only scale the factors down, so a low factor is final without sampling.
  float tFactor = mat.transmissionFactor;
  if(tFactor <= MIN_TRANSMISSION)
  {
    return float3(0.0);
  }

#if USE_CAUSTICS
  // Smooth glass in front of a primary receiver is opaque to its light samples: the photons carry
  // that light, focused (caustics.h.slang)
  if(blockCasters && isCausticCasterAtHit(renderNode, renderPrim, triangleID, barycentrics, rayDirection))
    return float3(0.0);
#endif

  uint3 indices = getTriangleIndices(renderPrim, triangleID);

  // From here on, follow evaluateMaterial texel by texel, so the shadow ray agrees with the surface.
  if(isTexturePresent(mat.transmissionTexture))
    tFactor *= sampleShadowTexture(renderPrim, texInfos[mat.transmissionTexture], indices, barycentrics).r;

  // thicknessFactor alone selects thin-walled vs. volume; the thickness texture is a rasterizer
  // stand-in for the path length, which a traced ray measures (hitT).
  float thickness = 0.0;
#if GLTF_USE_VOLUME
  thickness = mat.thicknessFactor;
#endif

#if GLTF_USE_SCATTER
  // Thin-walled KHR_materials_scatter turns `scatterStrength` of the transmission into a diffuse
  // lobe (see evaluateMaterial), which a straight-through shadow ray must not pass.
  if(thickness <= 0.0 && mat.scatterStrengthFactor > 0.0)
  {
    float scatterStrength = mat.scatterStrengthFactor;
    if(isTexturePresent(mat.scatterStrengthTexture))
      scatterStrength *= sampleShadowTexture(renderPrim, texInfos[mat.scatterStrengthTexture], indices, barycentrics).a;
    tFactor *= 1.0 - scatterStrength;
  }
#endif

  if(tFactor <= MIN_TRANSMISSION)
  {
    return float3(0.0);
  }

  // The shading normal, so the Fresnel of the crossing varies smoothly over a faceted mesh as the
  // BSDF's does; the geometric normal is the fallback of a mesh without normals.
  float3 normal;
  if(hasVertexNormal(renderPrim))
  {
    normal = normalize(float3(mul(worldToObject, getInterpolatedVertexNormal(renderPrim, indices, barycentrics)).xyz));
    // The length is corrected only where this surface bounds the medium the ray was in: a thin sheet
    // (thickness 0) inside it does not, and its normals must not change that medium's absorption.
    // The flat triangle's normal is needed only for this.
    if(isInside && thickness > 0.0)
    {
      float3 v0 = getVertexPosition(renderPrim, indices.x);
      float3 v1 = getVertexPosition(renderPrim, indices.y);
      float3 v2 = getVertexPosition(renderPrim, indices.z);
      lengthScale = boundaryLengthScale(normalize(float3(mul(worldToObject, cross(v1 - v0, v2 - v0)).xyz)), normal, rayDirection);
    }
  }
  else
  {
    float3 v0 = getVertexPosition(renderPrim, indices.x);
    float3 v1 = getVertexPosition(renderPrim, indices.y);
    float3 v2 = getVertexPosition(renderPrim, indices.z);
    normal    = normalize(float3(mul(worldToObject, cross(v1 - v0, v2 - v0)).xyz));
  }

  float cosTheta = abs(dot(rayDirection, normal));
#if GLTF_USE_IOR
  float fresnel = bsdf::schlick(bsdf::dielectricF0(mat.ior), 1.0F, cosTheta);
#if GLTF_USE_VOLUME
  if(isIndexMatchedVolume(mat, tFactor))
    fresnel = 0.0F;
#endif
#else
  float fresnel = bsdf::schlick(bsdf::dielectricF0(1.5F), 1.0F, cosTheta);
#endif

  float3 currentTransmission = tFactor * mat.pbrBaseColorFactor.rgb;
  currentTransmission *= (1.0F - fresnel);

#if GLTF_USE_VOLUME
  if(thickness > 0.0)
  {
    if(!isInside)
    {
      // The TOTAL extinction sigma_t = sigma_a + sigma_s: the out-scattering portion is already
      // included, so the scatter coefficient must not be added on top (that would double-count it
      // and over-darken the ray). The same call as the path's medium (makeVolumeMedium), so the
      // shadow ray sees the medium the random walk does. CPU sanitizes attenuationDistance to
      // FLT_MAX for the spec-invalid value 0; dividing by FLT_MAX gives ~0 (= no attenuation).
      extinction = bsdf::extinctionCoefficient(mat.attenuationColor, mat.attenuationDistance);
    }
    isInside = !isInside;
  }
#endif

  float transmissionAttenuation = 1.0;
  {
    float roughness = mat.pbrRoughnessFactor;
    float metallic  = mat.pbrMetallicFactor;
    if(isTexturePresent(mat.pbrMetallicRoughnessTexture))
    {
      float4 mr_sample = sampleShadowTexture(renderPrim, texInfos[mat.pbrMetallicRoughnessTexture], indices, barycentrics);
      roughness *= mr_sample.g;
      metallic *= mr_sample.b;
    }

    transmissionAttenuation *= (1.0 - metallic);

    float roughnessEffect = 1.0 - (roughness * roughness);
    transmissionAttenuation *= lerp(0.65, 1.0, roughnessEffect);
  }
  currentTransmission *= transmissionAttenuation;

  return currentTransmission;
#endif
}

// Beer-Lambert transmittance of a shadow-ray segment: every segment travelled inside a medium,
// whatever ends it -- a boundary, another surface, or the light itself.
float3 shadowMediumTransmittance(bool isInside, float3 extinction, float segmentLength)
{
  return isInside ? exp(-segmentLength * extinction) : float3(1.0);
}

// The last segment, from the last boundary (or the origin) to the end of a shadow ray that ends
// inside a medium: a light in a fog, or a surface and its light in the same medium. A ray to
// infinity cannot end inside a closed medium; one that thinks it does crossed an open mesh, and is
// left unattenuated rather than black.
float3 shadowTailTransmittance(RayDesc ray, bool isInside, float3 extinction, float lastHitT)
{
  return shadowMediumTransmittance(isInside && ray.TMax < INFINITE, extinction, ray.TMax - lastHitT);
}


//-----------------------------------------------------------------------
// Raytracer interface
//-----------------------------------------------------------------------

#include "raytracer_interface.h.slang"


//-----------------------------------------------------------------------
// Direct lighting and environment
//-----------------------------------------------------------------------

// Punctual lights the sampler can choose from: the scene's, plus the sky's own sun when the
// renderer is supplying one. Every count and every index has to agree with this, or the selection
// pdf stops matching what was actually sampled.
int punctualLightCount()
{
  return pushConst.gltfScene.numLights + (pushConst.frameInfo->rendererSunLight != 0 ? 1 : 0);
}

// Index into that set. The scene's lights come first, so the sky's sun is the last one.
GltfLight getPunctualLight(int index)
{
  if(index >= pushConst.gltfScene.numLights)
    return makeSkySunLight(pushConst.frameInfo);

  GltfLight light = pushConst.gltfScene.lights[index];
  applySkySunLight(light, index, pushConst.frameInfo);  // no-op unless this is the marked sun
  return light;
}

// Index of the sky's sun in that set, or -1: the renderer's own, else the scene's marked one. It is
// the one punctual light a BSDF ray can also reach, because its disk is drawn in the sky.
int skySunPunctualIndex()
{
  if(pushConst.frameInfo->rendererSunLight != 0)
    return pushConst.gltfScene.numLights;
  return pushConst.frameInfo->sunLightIndex;
}

LightingTechniqueProbabilities getDirectLightingTechniqueProbabilities()
{
  LightingTechniqueProbabilities probs;

  bool  hasPunctual = punctualLightCount() > 0;
  bool  hasEmissive = pushConst.gltfScene.numEmissiveTriangles > 0;
  float lightWeight = (hasPunctual || hasEmissive) ? 0.5f : 0.0f;
  bool  hasEnv      = !hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneUseNoEnvironment)
                && (!hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneUseHdrEnvironment)
                    || pushConst.frameInfo->envIntensity.x > 0.0f);
  float envWeight = hasEnv ? 0.5f : 0.0f;

  float totalWeight = lightWeight + envWeight;
  if(totalWeight > 0.0f)
  {
    lightWeight /= totalWeight;
    envWeight /= totalWeight;
  }

  // Split the light technique between punctual lights and emissive triangles so that adding many
  // emissive triangles does not dilute punctual-light sampling (and vice versa).
  float punctualWeight = hasPunctual ? (hasEmissive ? 0.5f : 1.0f) : 0.0f;
  float emissiveWeight = hasEmissive ? (hasPunctual ? 0.5f : 1.0f) : 0.0f;

  probs.lightWeight    = lightWeight;
  probs.envWeight      = envWeight;
  probs.punctualWeight = punctualWeight;
  probs.emissiveWeight = emissiveWeight;
  return probs;
}

//-----------------------------------------------------------------------
// Emissive-mesh area lights (next-event estimation)
//
// Emissive triangles are sampled directly and MIS-combined with BSDF sampling, mirroring the
// environment-light MIS. Selection is POWER-WEIGHTED: triangle i is chosen with probability
// proportional to (world area * luminance), in O(1) via a Vose alias table. The key simplification
// is that the world area cancels in the solid-angle pdf:
//     pdf(i) = P(select i) * dist^2 / (area_i * cos) = luminance_i * dist^2 / (W_total * cos)
// so the MIS pdf for a BSDF ray landing on an emitter is still recovered from local hit geometry
// (its own radiance + W_total) with NO per-triangle lookup table. Triangles are stored as
// references, so vertices/transforms are read live here.
//-----------------------------------------------------------------------
// Defensive luminance: pull the emitter's luminance toward the scene's area-weighted mean so a dim
// emitter is never starved. Uses the shared Rec. 709 luminance() (nvshaders/functions.h.slang); the
// host weight (gltf_scene_vk.cpp uploadEmissiveTriangles) must use the same coefficients.
float emitterDefensiveLuminance(float3 radiance)
{
  float f = EMISSIVE_DEFENSIVE_FRACTION;
  return (1.0f - f) * luminance(radiance) + f * pushConst.gltfScene.emissiveMeanLum;
}

struct EmissiveSample
{
  float3 direction;  // from the shading point toward the sampled point on the emitter
  float  distance;   // shadow-ray TMax (stops just short of the emitter surface)
  float2 bary;       // sampled barycentrics on the emitter
  float  pdf;        // solid-angle pdf of the sample; 0 when the sample is invalid
};

// World-space vertices of a referenced emissive triangle.
void getEmissiveTriangleWorld(EmissiveTriangle et, out float3 p0, out float3 p1, out float3 p2)
{
  GltfRenderNode      node = pushConst.gltfScene.renderNodes[et.renderNodeID];
  GltfRenderPrimitive prim = pushConst.gltfScene.renderPrimitives[et.renderPrimID];
  uint3               idx  = getTriangleIndices(prim, int(et.triangleID));
  p0                       = mul(float4(getVertexPosition(prim, idx.x), 1.0), node.objectToWorld).xyz;
  p1                       = mul(float4(getVertexPosition(prim, idx.y), 1.0), node.objectToWorld).xyz;
  p2                       = mul(float4(getVertexPosition(prim, idx.z), 1.0), node.objectToWorld).xyz;
}

// Select an emissive triangle proportional to its selection weight in O(1) via a Vose alias table.
// One uniform picks a bin; its fractional part chooses between that bin and its alias.
int selectEmissiveTriangle(float u01)
{
  int              n      = pushConst.gltfScene.numEmissiveTriangles;
  float            scaled = u01 * float(n);
  int              bin    = min(int(scaled), n - 1);
  float            uf     = scaled - float(bin);  // reuse the fractional part as the second uniform
  EmissiveTriangle et     = pushConst.gltfScene.emissiveTriangles[bin];
  return (uf < et.aliasProb) ? bin : int(et.aliasIndex);
}

// The light sampler and photon emitter both use mip zero. Texture and directional coat
// attenuation affect radiance only. Triangle selection and MIS use et.radiance.
float3 emittedRadiance(EmissiveTriangle et, float b1, float b2, float3 outgoing)
{
  const bool textured = hasFlag(int(et.flags), EmissiveTriangleFlags::eEmissiveTriangleTextured);
#if !GLTF_USE_CLEARCOAT
  if(!textured)
    return et.radiance;
#endif

  GltfRenderNode      node     = pushConst.gltfScene.renderNodes[et.renderNodeID];
  GltfRenderPrimitive prim     = pushConst.gltfScene.renderPrimitives[et.renderPrimID];
  GltfShadeMaterial   mat      = pushConst.gltfScene->materials[max(0, node.materialID)];
  GltfTextureInfo*    texInfos = pushConst.gltfScene->textureInfos;
  const float3        bary     = float3(1.0 - b1 - b2, b1, b2);
  float3              Le       = et.radiance;
  if(textured && isTexturePresent(mat.emissiveTexture))
  {
    uint3 idx = getTriangleIndices(prim, int(et.triangleID));
    Le *= max(float3(0.0F), sampleShadowTexture(prim, texInfos[mat.emissiveTexture], idx, bary).rgb);
  }
#if GLTF_USE_CLEARCOAT
  if(mat.clearcoatFactor > 0.0F)
  {
    HitState  hit  = getHitState(prim, bary, node.worldToObject, node.objectToWorld, int(et.triangleID), -outgoing);
    MeshState mesh = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, 0.0F);
    float     clearcoat;
    float3    Nc;
    evaluateClearcoat(mat, mesh, allImages, allSamplers, texInfos, clearcoat, Nc);
    Le *= 1.0 - bsdf::coatShare(clearcoat, Nc, outgoing);
  }
#endif
  return Le;
}

// Power-weighted sample of emissive triangle `emissiveIndex` as seen from `shadingPos`.
EmissiveSample sampleEmissiveTriangle(int emissiveIndex, float3 shadingPos, inout uint seed)
{
  EmissiveSample es = {float3(0, 0, 1), 0.0, float2(0), 0.0};

  EmissiveTriangle et = pushConst.gltfScene.emissiveTriangles[emissiveIndex];
  float3           p0, p1, p2;
  getEmissiveTriangleWorld(et, p0, p1, p2);

  // Uniform barycentric sample over the triangle area.
  float2 u        = float2(rand(seed), rand(seed));
  float  su0      = sqrt(u.x);
  float  b1       = 1.0 - su0;
  float  b2       = u.y * su0;
  float3 lightPos = p0 * (1.0 - b1 - b2) + p1 * b1 + p2 * b2;

  float3 toLight = lightPos - shadingPos;
  float  dist2   = dot(toLight, toLight);
  if(dist2 <= 1e-12)
    return es;
  float  dist = sqrt(dist2);
  float3 dir  = toLight / dist;

  float3 ng      = cross(p1 - p0, p2 - p0);
  float  twoArea = length(ng);
  if(twoArea <= 1e-12)
    return es;  // degenerate triangle
  float3 lightN = ng / twoArea;

  float cosLight = dot(lightN, -dir);
  if(hasFlag(int(et.flags), EmissiveTriangleFlags::eEmissiveTriangleDoubleSided))
    cosLight = abs(cosLight);
  if(cosLight <= 1e-6)
    return es;  // one-sided emitter facing away, or grazing

  float wtot = pushConst.gltfScene.emissiveTotalWeight;
  if(wtot <= 0.0)
    return es;

  es.direction = dir;
  // Stop short of the emitter surface so the shadow ray does not self-intersect it. Use a small
  // absolute offset rather than a dist-relative one: scaling by dist skips a large segment in front
  // of a far emitter (missed occluders -> light leak). Clamp so very near emitters stay positive.
  es.distance = dist - min(dist * 0.5f, 1e-2f);
  es.bary     = float2(b1, b2);

  // Power-weighted solid-angle pdf; the triangle area cancels (see header). Uses the defensive
  // luminance so it matches the host selection weight.
  es.pdf = emitterDefensiveLuminance(et.radiance) * dist2 / (wtot * cosLight);
  return es;
}

// NEE solid-angle pdf (within the light technique) of sampling the hit emissive triangle in the hit
// direction. Power-weighted selection makes the area cancel, so this needs only the emitter's own
// radiance, the geometric normal, and W_total -- no per-triangle lookup. 0 if not a valid emitter dir.
float emitterHitSolidAnglePdf(float3 radiance, float3 geoNormal, float3 rayDir, float hitDist)
{
  float wtot = pushConst.gltfScene.emissiveTotalWeight;
  if(pushConst.gltfScene.numEmissiveTriangles <= 0 || wtot <= 0.0)
    return 0.0;
  // No sidedness gate needed: one-sided emitters cull their back faces (SceneRtx omits the
  // FACING_CULL_DISABLE bit for them, and the path-trace rays use RAY_FLAG_CULL_BACK_FACING_TRIANGLES),
  // so only front faces are hit -- exactly the side the sampler samples. abs() gives the right cosine
  // magnitude for both one-sided (front) and double-sided (either face, sampler also uses abs) emitters.
  float cosLight = abs(dot(geoNormal, rayDir));  // geonrm is pre-flipped toward the ray
  if(cosLight <= 1e-6)
    return 0.0;
  return emitterDefensiveLuminance(radiance) * (hitDist * hitDist) / (wtot * cosLight);
}

// MIS weight for a BSDF ray that landed on an emissive triangle, weighted against the emissive-NEE
// technique. Mirrors computeEnvHitMisWeight; the competing NEE pdf is
// lightWeight * emissiveWeight * (emitter solid-angle pdf).
float computeEmitterHitMisWeight(float lastSamplePdf, float3 radiance, float3 geoNormal, float3 rayDir, float hitDist)
{
  if(lastSamplePdf == DIRAC)
    return 1.0f;
  LightingTechniqueProbabilities probs = getDirectLightingTechniqueProbabilities();
  float emitterNeePdf = probs.lightWeight * probs.emissiveWeight * emitterHitSolidAnglePdf(radiance, geoNormal, rayDir, hitDist);
  if(emitterNeePdf <= 0.0)
    return 1.0f;
  return lastSamplePdf / (lastSamplePdf + emitterNeePdf);
}

// `normal` is used to reject punctual lights that sit below the surface's hemisphere.
// `lightsFromBothSides` disables that rejection for shading points that receive light from the
// back hemisphere as well: volume scattering events, and surfaces with a transmitting lobe: the
// diffuse transmission (KHR_materials_diffuse_transmission, and the thin-walled mode of
// KHR_materials_scatter -- a backlit leaf or sheet of paper) and the specular BTDF
// (KHR_materials_transmission), whose sampled directions below the surface need the light sample's
// share of the MIS weight.
void sampleLights(in float3       pos,
                  float3          normal,
                  in float3       worldRayDirection,
                  inout uint      seed,
                  out DirectLight directLight,
                  in bool         isVolumeSample      = false,
                  in bool         lightsFromBothSides = false,
                  in bool         deferEmission       = false)
{
  float3 radiance             = float3(0.0f);
  directLight.emitter         = {-1, float2(0.0F)};
  directLight.pdf             = 0.0f;
  directLight.distance        = INFINITE;
  directLight.radianceOverPdf = float3(0.0f);
  float envPdf                = 0.0f;

  LightingTechniqueProbabilities probs          = getDirectLightingTechniqueProbabilities();
  float                          lightWeight    = probs.lightWeight;
  float                          envWeight      = probs.envWeight;
  float                          emissiveWeight = probs.emissiveWeight;

  if(lightWeight == 0.0f && envWeight == 0.0f)
  {
    return;
  }

  bool sampleLight = (rand(seed) < lightWeight);

  if(sampleLight)
  {
    // Within the light technique, pick punctual vs emissive (punctualWeight + emissiveWeight = 1).
    // Guard the categories explicitly: rand() can return exactly 1.0, so never fall into a branch
    // whose category is empty (e.g. the punctual branch when there are no punctual lights).
    bool pickEmissive;
    if(probs.emissiveWeight <= 0.0f)
      pickEmissive = false;  // no emitters -> punctual
    else if(probs.punctualWeight <= 0.0f)
      pickEmissive = true;  // no punctual lights -> emissive
    else
      pickEmissive = (rand(seed) < emissiveWeight);

    if(!pickEmissive)
    {
      int       numPunctual  = punctualLightCount();
      float     selectionPdf = probs.punctualWeight / numPunctual;
      int       lightIndex   = min(int(rand(seed) * numPunctual), numPunctual - 1);
      GltfLight light        = getPunctualLight(lightIndex);

      // singleLightContribution() drops any punctual light below the hemisphere of the normal it
      // is given (see lightCullNormal for the points lit from both sides).
      const float3 cullNormal = lightCullNormal(light, pos, normal, isVolumeSample || lightsFromBothSides);
      LightContrib contrib    = singleLightContribution(light, pos, cullNormal, float2(rand(seed), rand(seed)));
      contrib.intensity *= evalIesFactor(pushConst.gltfScene, light, pos);  // EXT_lights_ies

      directLight.direction = -contrib.incidentVector;
      directLight.distance  = contrib.distance;
      radiance              = contrib.intensity / (selectionPdf * lightWeight);

      // DIRAC even for a sphere light sampled over a cone: no BSDF ray can reach it, so this is
      // the only technique that produces its radiance and its MIS weight is 1. The sky's sun is
      // the exception -- a BSDF ray that escapes onto its disk sees it -- so it carries a pdf, the
      // same one skySunNeePdf() gives computeSkySunHitMisWeight().
      const float sunSolidAngle = (lightIndex == skySunPunctualIndex()) ? skySunSolidAngle(pushConst.frameInfo) : 0.0F;
      directLight.pdf           = (sunSolidAngle > 0.0F) ? selectionPdf / sunSolidAngle : DIRAC;
    }
    else
    {
      // Emissive triangle (area light): power-weighted selection, then divide by the solid-angle pdf.
      int            tri    = selectEmissiveTriangle(rand(seed));
      EmissiveSample es     = sampleEmissiveTriangle(tri, pos, seed);
      directLight.direction = es.direction;
      directLight.distance  = es.distance;
      if(es.pdf > 0.0)
      {
        // es.pdf already includes the power-weighted selection; fold in the emissive sub-weight.
        directLight.pdf = emissiveWeight * es.pdf;
#if GLTF_USE_CLEARCOAT
        // At a surface we can wait for visibility before building the emitter's second shading frame.
        // Volume lighting and the shadow catcher need the incident radiance immediately.
        if(deferEmission)
        {
          directLight.emitter = {tri, es.bary};
          radiance            = float3(1.0F);
        }
        else
#endif
        {
          EmissiveTriangle et = pushConst.gltfScene.emissiveTriangles[tri];
          radiance = emittedRadiance(et, es.bary.x, es.bary.y, -es.direction) / (lightWeight * directLight.pdf);
        }
      }
    }
  }

  if(!sampleLight && envWeight > 0)
  {
    // One environment representation, whatever the sky is. Every EnvSystem that reaches this point
    // is a lat-long image by now: the HDR file is one, and the analytic skies are baked into one
    // (see GltfRenderer::isBakedEnvironment). eNone returns before here.
    float3 rand_val = float3(rand(seed), rand(seed), rand(seed));
    // The alias table may be coarser than the image (a baked sky), so sample on its own grid.
    const uint2 samplingGrid = uint2(pushConst.frameInfo->envSamplingGridWidth, pushConst.frameInfo->envSamplingGridHeight);
    float4 radiance_pdf =
        environmentSample(texturesHdr[HDR_IMAGE_INDEX], envSamplingData, samplingGrid, rand_val, directLight.direction);
    envPdf = radiance_pdf.w;
    if(envPdf > 0.0)
    {
      radiance              = radiance_pdf.xyz * pushConst.frameInfo->envIntensity / (envPdf * envWeight);
      directLight.direction = quatRotate(pushConst.frameInfo->envRotation, directLight.direction);
      directLight.pdf       = envPdf;  // left as 0 otherwise -> caller skips NEE
    }
  }

  // The pdf the caller weighs against the BSDF, which is the only other technique that can produce
  // this sample's radiance: a BSDF ray can hit the emitter or escape to the environment, but the
  // light and environment techniques never produce each other's radiance, so they are not weighted
  // against each other. These are the same pdfs computeEmitterHitMisWeight and
  // computeEnvHitMisWeight use on the BSDF side. Punctual lights stay DIRAC (weight 1), all but
  // the sky's sun, whose BSDF side is computeSkySunHitMisWeight.
  if(directLight.pdf != DIRAC)
    directLight.pdf *= sampleLight ? lightWeight : envWeight;

  directLight.radianceOverPdf = radiance;
}

void sampleEnvironment(float3 direction, SceneFrameInfo* frameInfo, out float3 envColor, out float envPdf)
{
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
  {
    // No environment: contributes no radiance and cannot be importance-sampled.
    envColor = float3(0.0f);
    envPdf   = 0.0f;
    return;
  }

  // Same as the sampling branch above: by the time a ray escapes, every sky is a lat-long image.
  float3 dir = quatRotateInverse(frameInfo->envRotation, direction);
  float2 uv  = getSphericalUv(dir);
  float4 env = texturesHdr[HDR_IMAGE_INDEX].SampleLevel(uv, 0);
  envColor   = env.rgb * frameInfo->envIntensity;
  envPdf     = env.w;
}

float computeEnvHitMisWeight(float lastSamplePdf, float envPdf)
{
  if(lastSamplePdf == DIRAC)
    return 1.0f;

  LightingTechniqueProbabilities probs     = getDirectLightingTechniqueProbabilities();
  float                          envWeight = probs.envWeight;

  return lastSamplePdf / (lastSamplePdf + envWeight * envPdf);
}

// Solid-angle pdf with which sampleLights() lands on the sky's sun: its selection terms over the
// disk's solid angle, exactly as it computes them. Only called where the disk exists, so the
// solid angle is not zero.
float skySunNeePdf()
{
  const LightingTechniqueProbabilities probs = getDirectLightingTechniqueProbabilities();
  return probs.lightWeight * (probs.punctualWeight / punctualLightCount()) / skySunSolidAngle(pushConst.frameInfo);
}

// MIS weight for a BSDF ray that escaped onto the sky's sun disk, against the sun's NEE sample.
// Never called after a delta bounce: the caller adds the disk unweighted there.
float computeSkySunHitMisWeight(float lastSamplePdf)
{
  return lastSamplePdf / (lastSamplePdf + skySunNeePdf());
}

//-----------------------------------------------------------------------
// The camera-visible background
//-----------------------------------------------------------------------

// What a ray that hits nothing shows along `direction`. This is the *background* field, which is
// not always the lighting one: a solid colour, an authored sky evaluated analytically, a blurred
// HDR and the physical sky's per-ray radiance each stand in for the baked lighting image, and a
// sky whose sun is kept out of that image gets its disk added here.
//
// Two readers share it, which is why it is a function: the primary miss (tryPrimaryMissBackplate)
// and the shadow catcher, which multiplies it by the ratio of what the ground receives. The order
// of the tests is the order of those cases and must stay as it is -- a blurred physical sky is the
// blurred bake plus the disk, not the per-ray radiance.
float3 evalCameraBackground(float3 direction, SceneFrameInfo* frameInfo)
{
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseSolidBackground))
    return frameInfo->backgroundColor;

  const float3 dir = quatRotateInverse(frameInfo->envRotation, direction);

  if(hasAuthoredSkyBackground(frameInfo->envSkyType))
    return evalAuthoredSkyBackground(dir, frameInfo) * frameInfo->envIntensity;

  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseHdrEnvironment) && frameInfo->envBlur > 0)
  {
    const float2 uv = getSphericalUv(dir);
    return (smoothHDRBlur(texturesHdr[HDR_IMAGE_INDEX], uv, frameInfo->envBlur).xyz + evalSunDiskBackground(dir, frameInfo))
           * frameInfo->envIntensity;
  }

  if(frameInfo->sunDisk != nullptr)
    return evalPhysicalSkyBackground(direction, frameInfo) * frameInfo->envIntensity;

  // The lighting field itself: the baked image for a sky, the file for an HDR. Already scaled by
  // the environment intensity, and for these environments it is also what the camera sees.
  float3 envColor;
  float  envPdf;
  sampleEnvironment(direction, frameInfo, envColor, envPdf);
  return envColor;
}

//-----------------------------------------------------------------------
// Infinite plane and shadow catcher
//-----------------------------------------------------------------------

// The shadow catcher: a ground that lights the scene and casts its shadows, but shows nothing of
// itself. Its two sums go straight into the pixel's ShadowCatcherPixel rather than back through
// the path: the catcher writes them at the end of a camera ray, and carrying them in
// PathTracerState would keep them live across every Trace() of the bounce loop, which costs about
// twice as much. The background behind the catcher is not evaluated here for the same reason --
// processPixel does it once a frame, along the camera ray of a sample that landed here.
//
// What the catcher keeps is the *change* the scene makes to the light the ground receives, so this
// estimates that light twice from one light sample -- once as the scene occludes it, once as if the
// scene were not there -- and leaves the division to processPixel, which divides the two sums per
// channel once they are accumulated. Dividing sums rather than averaging per-sample ratios is what
// makes a bright light count for more than a dim one.
//
// The ground's BRDF and its albedo appear in both estimates and cancel in the ratio, so neither is
// evaluated: an unoccluded catcher returns the background unchanged, whatever colour the plane is,
// and a shadow carries the colour and the strength of the light it blocks. The catcher ends the
// path here; whether it goes on to reflect is shadeInfinitePlane's. See docs/shadow_catcher.md.
void handleShadowCatcher(IRaytracer            raytracer,
                         HitState              hit,
                         RayDesc               ray,
                         inout PathTracerState pt,
                         inout uint            seed,
                         bool                  shadowInside,      // the catcher lies inside a medium...
                         float3                shadowExtinction,  // ...of this extinction
                         SceneFrameInfo*       frameInfo)
{
  // The same light sample on both sides of the ratio cancels most of the sampling noise, and
  // sampleLights() covers the environment, the punctual lights and the emitters. One paired sample
  // makes a ratio of 0 or 1 and nothing between, though, and a pixel whose sample was blocked
  // composes pure black on a fully opaque matte; a frame that traces one path per pixel -- every
  // frame, with DLSS -- has no accumulation for that to average into, so there the one catcher hit
  // pairs several light samples. The count is a specialization constant: a second shadow ray in
  // the compiled shader costs the whole launch about a tenth of its throughput whether it runs or
  // not, and at 1 this loop is not in the shader at all.
  float3 weight   = float3(0.0f);  // the two sums of this catcher sample, over its light samples
  float3 shadowed = float3(0.0f);
  for(int i = 0; i < CATCHER_LIGHT_SAMPLES; i++)
  {
    DirectLight directLight;
    sampleLights(hit.pos, hit.nrm, ray.Direction, seed, directLight);

    const float cosTheta = dot(directLight.direction, hit.nrm);
    if(cosTheta <= 0.0f || directLight.pdf == 0.0f)
      continue;

    // radianceOverPdf already carries the division by the sampling density, selection included.
    const float3 sampleWeight = pt.throughput * directLight.radianceOverPdf * cosTheta;

    RayDesc shadowRay;
    shadowRay.Origin    = hit.pos;
    shadowRay.Direction = directLight.direction;
    shadowRay.TMin      = 0.0;
    shadowRay.TMax      = directLight.distance;  // bounded by the light: nothing beyond it shadows it

    weight += sampleWeight;
    shadowed += sampleWeight * raytracer.TraceShadow(shadowRay, seed, shadowInside, shadowExtinction);
  }
  const float invSamples = 1.0f / float(CATCHER_LIGHT_SAMPLES);

  // One 16-byte word each, and the sample's coverage rides in the first.
  pushConst.shadowCatcher[g_shadowCatcherPixel].visible += float4(shadowed * invSamples, 1.0f);
  pushConst.shadowCatcher[g_shadowCatcherPixel].reference += float4(weight * invSamples, 0.0f);

  // What the pixel shows is the background along its camera ray, scaled by the ratio these sums
  // make; processPixel composes it once the frame's samples are in.
  pt.catcherHit = true;
  pt.solid      = false;  // not a surface: the catcher writes its own alpha, from the ratio
}

bool checkInfinitePlaneIntersection(RayDesc ray, inout HitPayload payload, inout HitState hit, SceneFrameInfo* frameInfo)
{
  if(!hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseInfinitePlane))
    return false;

  float3 normal      = float3(0, 1, 0);
  float  planeHeight = frameInfo->infinitePlaneDistance;

  if(ray.Origin.y <= planeHeight)
    return false;

  float Dn = dot(ray.Direction, normal);
  if(abs(Dn) <= 1e-6)
    return false;

  float On               = dot(ray.Origin, normal);
  float intersectionDist = (-On + planeHeight) / Dn;
  if(intersectionDist <= 0 || (intersectionDist >= payload.hitT))
    return false;

  payload.hitT  = intersectionDist;
  hit.pos       = ray.Origin + ray.Direction * payload.hitT;
  hit.shadowPos = hit.pos;
  hit.nrm       = normal;
  hit.geonrm    = normal;
  hit.tangent   = float3(1, 0, 0);
  hit.bitangent = float3(0, 0, 1);
  // Intersected here, analytically, never by a traced ray: the only error is the rounding of
  // origin + direction * t
  hit.offsetDistance = roundingGamma(3) * dot(abs(normal), abs(ray.Origin) + abs(ray.Direction * payload.hitT));

  return true;
}


//-----------------------------------------------------------------------
// In-volume step: Beer's-law absorption (always when GLTF_USE_VOLUME) +
// Henyey-Greenstein scatter sampling (only when GLTF_USE_SCATTER).
//-----------------------------------------------------------------------
// IMPORTANT: this function exists whenever GLTF_USE_VOLUME is on, NOT only when
// GLTF_USE_SCATTER is on. KHR_materials_volume by itself (no scatter
// extension) still needs per-segment Beer's-law absorption applied along the
// camera ray, which is what makes a glass with attenuationColor="green" look
// green. Earlier the entire function was gated on GLTF_USE_SCATTER which
// silently dropped that absorption pass in optimal mode for any scene that
// uses volume but not scatter (e.g. CompareVolume.gltf).
//
// Returns true only when a real scatter event happened (GLTF_USE_SCATTER
// must be on for that to be possible). Returns false when only absorption was
// applied. The bounce-loop caller uses the return value to decide whether to
// run scatter-only follow-up work (NEE at the scatter point, scatterBounces++).
#if GLTF_USE_VOLUME
bool handleVolumeScatter(VolumeMedium medium, float hitDistance, inout RayDesc ray, inout float3 throughput, inout float lastSamplePdf, inout uint seed)
{
  float3 extinction = volumeExtinction(medium);

#if GLTF_USE_SCATTER
  float3 scatterCoeff = float3(medium.scatterCoefficient);
  float  maxScatter   = max(scatterCoeff.x, max(scatterCoeff.y, scatterCoeff.z));
  if(maxScatter > VOLUME_MIN_SCATTER)
  {
    // KHR_materials_volume media are homogeneous, so the free-flight distance can be sampled
    // analytically -- no delta tracking and no majorant. The medium is chromatic (sigma_t and
    // sigma_s are per-channel), so one channel is picked to sample the distance and the three
    // per-channel distance pdfs are combined with the balance heuristic (spectral MIS). Every
    // channel then keeps exactly its own transmittance and its own scattering rate.
    //
    // A single-majorant tracker would instead scatter every channel at the majorant's rate:
    // the low-extinction channels would random-walk far too often, and since their extra
    // "collisions" are lossless null collisions, their effective per-collision albedo -- which
    // is what sets the perceived color of a dense medium -- would drift towards 1. That breaks
    // the multi-scatter albedo mapping the extension is built on (a yellow multiscatterColor
    // over a slightly red attenuationColor came out pink).
    float3 channelProb = max(throughput, float3(0.0));
    float  probSum     = channelProb.x + channelProb.y + channelProb.z;
    channelProb        = (probSum > 0.0) ? channelProb / probSum : float3(1.0 / 3.0);

    // Pick the channel whose free-flight distribution is sampled, then draw the distance. The
    // selection consumes only the bucket it lands in, so rescaling within that bucket recovers a
    // fresh uniform for the distance -- one rand() per scatter event instead of two, and in a
    // dense medium there is one of these per event.
    float u             = min(rand(seed), VOLUME_RAND_CEIL);
    float sigmaTChannel = extinction.z;
    if(u < channelProb.x)
    {
      sigmaTChannel = extinction.x;
      u /= channelProb.x;
    }
    else if(u < channelProb.x + channelProb.y)
    {
      sigmaTChannel = extinction.y;
      u             = (u - channelProb.x) / channelProb.y;
    }
    else
    {
      u = (u - channelProb.x - channelProb.y) / channelProb.z;
    }
    float scatterDist = (sigmaTChannel > 0.0) ? -log(max(u, VOLUME_RAND_FLOOR)) / sigmaTChannel : hitDistance;

    if(scatterDist < hitDistance)
    {
      // Scattering event: pdf_i(t) = sigma_t_i * exp(-sigma_t_i * t), combined over the channels.
      float3 transmittance = exp(-extinction * scatterDist);
      float  pdf           = dot(channelProb, extinction * transmittance);
      if(pdf <= 0.0)
      {
        // Every channel's transmittance underflowed: the medium is opaque along this segment.
        throughput = float3(0.0);
        return false;
      }
      throughput *= scatterCoeff * transmittance / pdf;

      ray.Origin        = ray.Origin + ray.Direction * scatterDist;
      float3 wi         = ray.Direction;
      float  anisotropy = float(medium.scatterAnisotropy);
      ray.Direction     = bsdf::sampleHenyeyGreenstein(float2(rand(seed), rand(seed)), anisotropy, wi);

      lastSamplePdf = bsdf::henyeyGreensteinPdf(dot(wi, ray.Direction), anisotropy);

      return true;  // scatter event
    }

    // Reached the surface without scattering: the probability of that is exp(-sigma_t_i * d) per
    // channel, again combined with the balance heuristic.
    float3 transmittance = exp(-extinction * hitDistance);
    float  pdf           = dot(channelProb, transmittance);
    throughput *= (pdf > 0.0) ? transmittance / pdf : float3(0.0);
    return false;
  }
#endif  // GLTF_USE_SCATTER

  // Pure-absorption path (no scatter coefficient, or GLTF_USE_SCATTER disabled):
  // straight Beer's law applied over the segment length. This is the case for plain
  // KHR_materials_volume materials and is what produces the colored tint of a glass
  // filled with an absorbing medium.
  throughput *= exp(-hitDistance * extinction);
  return false;
}
#endif  // GLTF_USE_VOLUME

//-----------------------------------------------------------------------
// DLSS guide buffers
//-----------------------------------------------------------------------

#if USE_DLSS_SHADER
float3 dlssEnforceMinAlbedo(float3 albedo, float3 specularAlbedo)
{
  float sumAlbedo = albedo.x + albedo.y + albedo.z;
  float sumSpec   = specularAlbedo.x + specularAlbedo.y + specularAlbedo.z;
  if(sumAlbedo + sumSpec < 0.05f)
  {
    return max(albedo, float3(0.2f));
  }
  return albedo;
}

bool dlssIsClearGlass(bsdf::Material mat)
{
  return (mat.transmission > 0.9f) && (mat.core.alpha.x < 0.05f) && (mat.core.opacity >= 0.99f);
}

// Clear-glass test from the material factors alone, without sampling a texture: 1 = clear glass,
// 0 = not, -1 = a texture decides (evaluate the material). Textures only scale the factors down,
// so a low transmission factor or an already-smooth roughness factor is final. Mirrors
// dlssIsClearGlass; opacity is checked separately (getOpacity). Scatter and anisotropy change
// the evaluated transmission / roughness, so they defer to the evaluation too.
int dlssClearGlassFromFactors(GltfShadeMaterial* mat)
{
  if(mat.pbrModel != PbrModel::ePbrModelMetallicRoughness || mat.transmissionFactor <= 0.9f)
    return 0;
  if(isTexturePresent(mat.transmissionTexture) || mat.scatterStrengthFactor > 0.0f || mat.anisotropyStrength > 0.0f)
    return -1;
  if(mat.pbrRoughnessFactor * mat.pbrRoughnessFactor < 0.05f)
    return 1;
  return isTexturePresent(mat.pbrMetallicRoughnessTexture) ? -1 : 0;
}

bool dlssIsThinWalled(GltfShadeMaterial* mat)
{
#if GLTF_USE_VOLUME
  return mat.thicknessFactor <= 0.0f;
#else
  return true;
#endif
}

// One traversal to the next surface the clear-glass chain has to look at. Thin clear glass and
// cut-out texels are rejected inside the traversal itself, so a stack of glass panes costs a
// single ray; alpha-blend texels count as a surface from half opacity, which keeps the result
// deterministic. FORCE_NON_OPAQUE makes the (opaque-flagged) glass report candidates.
//
// `glassCount` grows by the panes skipped in front of the hit. Candidates arrive in no set order,
// so a pane is counted when it is nearer than the hit committed so far; one found before a nearer
// commit is still counted, which only errs toward too many (see dlssTraceClearGlass).
HitPayload dlssTraceSkipThinGlass(RayDesc ray, inout int glassCount)
{
  GltfShadeMaterial*   materials        = pushConst.gltfScene->materials;
  GltfRenderNode*      renderNodes      = pushConst.gltfScene->renderNodes;
  GltfRenderPrimitive* renderPrimitives = pushConst.gltfScene->renderPrimitives;

  HitPayload payload = {};
  payload.hitT       = INFINITE;

  float    committedT = INFINITE;
  RayQuery rayQuery;
  rayQuery.TraceRayInline(topLevelAS, RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xFF, ray);
  while(rayQuery.Proceed())
  {
    GltfRenderNode     node       = renderNodes[rayQuery.CandidateInstanceIndex()];
    GltfShadeMaterial* mat        = materials + max(0, node.materialID);
    const float        candidateT = rayQuery.CandidateTriangleRayT();
    const bool         clearGlass = dlssClearGlassFromFactors(mat) == 1 && dlssIsThinWalled(mat);
    float              opacity    = 1.0f;
    if(!clearGlass || mat.alphaMode != AlphaMode::eAlphaModeOpaque)
    {
      const float2 bary = rayQuery.CandidateTriangleBarycentrics();
      opacity = getOpacity(node, renderPrimitives[rayQuery.CandidateInstanceID()], rayQuery.CandidatePrimitiveIndex(),
                           float3(1.0 - bary.x - bary.y, bary.x, bary.y));
    }

    if(clearGlass && opacity >= 0.99f)
    {
      if(candidateT < committedT)
        glassCount++;  // Skipped pane in front of the hit so far
    }
    else if(opacity >= 0.5f)
    {
      rayQuery.CommitNonOpaqueTriangleHit();
      committedT = candidateT;
    }
  }

  if(rayQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
  {
    payload.hitT        = rayQuery.CommittedRayT();
    payload.rprimID     = rayQuery.CommittedInstanceID();
    payload.rnodeID     = rayQuery.CommittedInstanceIndex();
    payload.primitiveID = rayQuery.CommittedPrimitiveIndex();
    payload.bary        = rayQuery.CommittedTriangleBarycentrics();
  }
  return payload;
}

// Primary surface replacement (PSR) through clear glass. Follows the specular transmission
// direction -- straight through a thin-walled surface, refracted through a volume -- across every
// clear-glass layer, and returns the first surface that is not clear glass. DLSS-RR then gets the
// guides of what the camera actually sees through the glass: its albedo, normal, roughness, and a
// virtual position along the camera ray at the full path length, whose depth and motion move with
// the content behind the glass rather than with the glass itself.
//
// The chain is deterministic, so the guides do not flicker from frame to frame: alpha is resolved
// by a fixed threshold instead of the path's stochastic test. Thin clear glass costs nothing
// beyond the one traversal (dlssTraceSkipThinGlass); only refracting glass, or glass whose
// clarity depends on a texture, starts another one.
//
// The guides must agree with the noisy color. The path spends one bounce per glass surface, so
// when the chain crosses as many surfaces as the path has bounces (maxDepth), the path never
// reached the surface behind and the pixel is dark there; the glass keeps its own guides.
static const int DLSS_MAX_GLASS_LAYERS = 8;

struct DlssGlassPsr
{
  bool   valid      = false;         // A non-glass surface was found behind the glass
  float3 albedo     = float3(0.5f);  // Its base color (0.5 grey when the chain left the scene)
  float3 normal     = float3(0.0f);  // Its shading normal
  float  roughness  = 0.0f;          // Its roughness
  float  pathLength = 0.0f;          // Distance from the first glass hit to it, along the chain
  float3 posDelta   = float3(0.0f);  // Its instance motion: previous-frame position minus current position
};

DlssGlassPsr dlssTraceClearGlass(bsdf::Material glassMat, HitState glassHit, float3 dir, bool isInside)
{
  GltfShadeMaterial*   materials       = pushConst.gltfScene->materials;
  GltfRenderNode*      renderNodes     = pushConst.gltfScene->renderNodes;
  GltfRenderPrimitive* renderPrimitive = pushConst.gltfScene->renderPrimitives;
  GltfTextureInfo*     texInfos        = pushConst.gltfScene->textureInfos;

  DlssGlassPsr result = {false, float3(0.5f), float3(0.0f), 0.0f, 0.0f, float3(0.0f)};

  bsdf::Material mat          = glassMat;
  float3         origin       = glassHit.pos;
  float3         originNormal = glassHit.geonrm;          // The geometric normal at `origin`...
  float          originOffset = glassHit.offsetDistance;  // ...and the step off it (safeOffsetRay)
  int            glassCount   = 1;                        // Glass surfaces crossed, the primary hit included
  for(int layer = 0; layer < DLSS_MAX_GLASS_LAYERS; layer++)
  {
    // Smooth thin-walled transmission does not bend the ray (see the transmission group of bsdf::sampleGroup); a volume refracts,
    // or reflects on total internal reflection.
    if(mat.thickness > 0.0f)
    {
      const float3 N       = dot(mat.core.frame.N, dir) < 0.0f ? mat.core.frame.N : -mat.core.frame.N;
      const float3 refrDir = refract(dir, N, mat.eta.x / mat.eta.y);
      if(dot(refrDir, refrDir) > 0.0f)
      {
        dir      = refrDir;
        isInside = !isInside;
      }
      else
        dir = reflect(dir, N);
    }

    RayDesc guideRay;
    guideRay.Origin = safeOffsetRay(origin, dot(dir, originNormal) > 0.0f ? originNormal : -originNormal, originOffset);
    guideRay.Direction = dir;
    guideRay.TMin      = 0.0f;
    guideRay.TMax      = INFINITE;
    HitPayload payload = dlssTraceSkipThinGlass(guideRay, glassCount);
    if(payload.hitT == INFINITE || glassCount >= pushConst.maxDepth)
      return result;
    result.pathLength += payload.hitT;

    GltfRenderNode      node  = renderNodes[payload.rnodeID];
    GltfRenderPrimitive prim  = renderPrimitive[payload.rprimID];
    float3              barys = float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y);
    HitState  hit  = getHitState(prim, barys, node.worldToObject, node.objectToWorld, payload.primitiveID, dir);
    MeshState mesh = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, isInside, 0.0f);
    mesh.baseColorVertexMul = hit.color;
    mat          = evaluateMaterial(max(0, node.materialID), mesh, allImages, allSamplers, texInfos, materials);
    origin       = hit.pos;
    originNormal = hit.geonrm;
    originOffset = hit.offsetDistance;

    if(dlssIsClearGlass(mat))
    {
      glassCount++;
      continue;  // Refracting glass, or glass only a texture showed to be clear
    }

    result.valid     = true;
    result.albedo    = mat.core.baseColor.xyz;
    result.normal    = mat.core.frame.N;
    result.roughness = mat.core.alpha.x;
    if(pushConst.prevRenderNodeObjectToWorld != nullptr)
    {
      float3 objPos   = mul(float4(hit.pos, 1.0), node.worldToObject).xyz;
      result.posDelta = mul(float4(objPos, 1.0), pushConst.prevRenderNodeObjectToWorld[payload.rnodeID]).xyz - hit.pos;
    }
    return result;
  }
  return result;  // Too many layers: keep the glass's own guides
}
#endif  // USE_DLSS_SHADER


//-----------------------------------------------------------------------
// Wireframe overlay
//-----------------------------------------------------------------------

#if WIREFRAME

float computeMeshWireframe(float4x4 objectToWorld, float3 v0, float3 v1, float3 v2, float2 bary, float hitT, float pixelAngle, float3 N, float3 V)
{
  float3 wp0 = mul(float4(v0, 1.0), objectToWorld).xyz;
  float3 wp1 = mul(float4(v1, 1.0), objectToWorld).xyz;
  float3 wp2 = mul(float4(v2, 1.0), objectToWorld).xyz;

  float3 barys = float3(1.0 - bary.x - bary.y, bary.x, bary.y);

  float3 e1 = wp1 - wp0;
  float3 e2 = wp2 - wp0;

  float worldFoot = hitT * pixelAngle / max(abs(dot(N, V)), 1e-3);

  float  twoArea  = length(cross(e1, e2));
  float3 edgesOpp = float3(length(wp2 - wp1), length(wp0 - wp2), length(wp1 - wp0));
  float3 deltas   = worldFoot * edgesOpp / max(twoArea, 1e-20);

  return processWireframe(WIREFRAME_PRESETS[WIREFRAME_THIN], barys, deltas);
}

#endif  // WIREFRAME


//-----------------------------------------------------------------------
// Camera and selection ray
//-----------------------------------------------------------------------

// Box-Muller transform: two uniform numbers in [0, 1] to two independent standard normal values.
// rand() returns exactly 0 once in 2^32 draws, and log(0) would make the sample infinite and the
// camera ray NaN. The floor is the smallest non-zero value rand() returns, which keeps r finite
// (about 6.7). It must be a normal float: a denormal such as 1e-38 is flushed to zero on the GPU.
float2 sampleGaussian(float2 u)
{
  const float r     = sqrt(-2.0f * log(max(u.x, 2.3283064e-10f)));
  const float theta = 2.0f * M_PI * u.y;
  return r * float2(cos(theta), sin(theta));
}


uint traceSelectionRay(IRaytracer raytracer, float2 samplePos, float2 imageSize)
{
  const bool isOrthographic = hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneIsOrthographic);
  RayDesc ray = getRay(samplePos, float2(0.5f), imageSize, pushConst.frameInfo->projInv, pushConst.frameInfo->viewInv, isOrthographic);
  HitPayload payload = {};
  raytracer.TraceLow(ray, payload);
  return (payload.hitT != INFINITE) ? uint(payload.rnodeID + 1) : 0;
}


//-----------------------------------------------------------------------
// Path trace iteration
//-----------------------------------------------------------------------

// Step results for the path tracing
enum PathStepResult
{
  eSurfaceHit,      // The ray reached a surface and it was shaded: the next ray and the shadow ray are ready
  eVolumeContinue,  // The ray scattered inside a medium before the surface: trace the new ray, no surface bounce counted
  eBounceDone,      // The step produced the next ray itself and wants no shadow ray (the shadow catcher's reflection)
  eBreak,           // The path ends here
}


// Path tracer state
//
// isInside / volumeMedium / scatterBounces / guide are only carried in builds that
// actually use them. Each field dropped removes that many live registers from the
// per-thread state that survives across every Trace() call in the bounce loop,
// which is what determines warps-per-SM (occupancy) on the megakernel.
//
// isInside is conditional on either GLTF_USE_TRANSMISSION (toggled at refraction)
// or GLTF_USE_VOLUME (used to gate the in-volume scatter check).
//
// firstHitPos is always present (drives the selection/picking NDC depth) even
// when DLSS/OptiX is disabled; it is written on the first hit (or by the
// primary-miss backplate path).
struct PathTracerState
{
  float3  radiance       = float3(0.0F, 0.0F, 0.0F);
  float3  throughput     = float3(1.0F, 1.0F, 1.0F);
  float3  firstHitPos    = float3(1e34f);  // matches SampleResult::hitPosition sentinel
  float   lastSamplePdf  = DIRAC;
  float2  maxRoughness   = float2(0.0);
  bool    solid          = true;
  bool    firstHitHazed  = true;   // false when the camera ray landed on the shadow catcher
  bool    catcherHit     = false;  // the camera ray landed on the shadow catcher (USE_SHADOW_CATCHER)
  bool    catcherMuteEnv = false;  // this segment is the catcher's reflection: it may show the scene, not the backdrop
  RayCone cone           = {0.0F, pushConst.pixelAngle};
  int     surfaceDepth   = 0;
#if GLTF_USE_TRANSMISSION || GLTF_USE_VOLUME
  bool isInside = false;
#endif
#if GLTF_USE_VOLUME
  VolumeMedium volumeMedium = {};
#endif
#if GLTF_USE_DISPERSION
  float wavelength = 0.0F;  // nm, chosen once at the first refraction into dispersive glass; 0 = not yet
#endif
#if GLTF_USE_SCATTER
  int scatterBounces = 0;
#endif
#if USE_CAUSTICS
  int    causticChain     = 0;      // Casters crossed since the last surface that is not one
  int    causticReceivers = 0;      // Surfaces that are not casters reached so far
  bool   causticReceiver  = false;  // The last surface that is not a caster is one the photons carry the light of
  float3 causticRadiance  = float3(0.0F);  // What the photon map gave the path so far
#endif
#if USE_GUIDE_SHADER
  GuideScratch guide           = {};
  float3       firstHitPosPrev = float3(1e34f);  // Previous-frame world position of the first hit (instance motion).
#endif
#if WIREFRAME
  float firstHitWireframeAlpha = 0.0;
#endif
};

struct BounceScratch
{
  bool   nextEventValid = false;
  float3 contribution   = float3(0.0F);
#if GLTF_USE_CLEARCOAT
  EmitterPoint emitter;
  float3       emitterOutgoing;
  float        emitterPdf;
  float3       bsdfWeight;
#endif
  // Keep shadow rays full precision: half packing erases the self-intersection offset.
  float3 shadowRayPos        = float3(0.0F);
  float3 shadowRayDir        = float3(0.0F);
  float  shadowRayDist       = 0.0F;
  bool   shadowRayInside     = false;         // The shadow ray starts inside a medium...
  float3 shadowRayExtinction = float3(0.0F);  // ...of this extinction.
#if USE_CAUSTICS
  bool shadowBlockCasters = false;  // The light sample is a covered receiver's: casters are opaque to it
#endif
};

// Ray queries defer visibility to the surface shadow call site. The ray tracing
// pipeline keeps its original trace and multiplication order across the continuation.
#if GLTF_USE_SCATTER
float3 volumeScatterNEE(IRaytracer          raytracer,
                        VolumeMedium        medium,
                        float3              scatterPos,
                        float3              wiBeforeScatter,
                        float3              throughput,
                        inout uint          seed,
                        inout BounceScratch bounce)
{
  DirectLight directLight;
  sampleLights(scatterPos, /*normal=*/wiBeforeScatter, wiBeforeScatter, seed, directLight, /*isVolumeSample=*/true);

  // pdf 0 is a failed sample; a punctual light is DIRAC (negative) and must go through, since no
  // phase-sampled ray can reach it. Skip lights that give nothing here (a spot whose cone misses
  // this point) before paying for the shadow ray.
  if(directLight.pdf == 0.0F || all(directLight.radianceOverPdf == 0.0F))
    return float3(0.0F);

  float cosTheta = dot(wiBeforeScatter, directLight.direction);
  float phasePdf = bsdf::henyeyGreensteinPdf(cosTheta, float(medium.scatterAnisotropy));

  float misWeight = (directLight.pdf == DIRAC) ? 1.0F : directLight.pdf / (directLight.pdf + phasePdf);

  if(raytracer is TraditionalRaytracer)
  {
    RayDesc shadowRay;
    shadowRay.Origin    = scatterPos;
    shadowRay.Direction = directLight.direction;
    shadowRay.TMin      = 0.0F;
    shadowRay.TMax      = directLight.distance;
    float3 shadowFactor = raytracer.TraceShadow(shadowRay, seed, /*initialInside=*/true, volumeExtinction(medium));

    return throughput * directLight.radianceOverPdf * misWeight * phasePdf * shadowFactor;
  }

  bounce.nextEventValid      = true;
  bounce.contribution        = throughput * directLight.radianceOverPdf * misWeight * phasePdf;
  bounce.shadowRayPos        = scatterPos;
  bounce.shadowRayDir        = directLight.direction;
  bounce.shadowRayDist       = directLight.distance;
  bounce.shadowRayInside     = true;
  bounce.shadowRayExtinction = volumeExtinction(medium);
#if GLTF_USE_CLEARCOAT
  bounce.emitter.index = -1;  // sampleLights already evaluated emission for this scatter
  bounce.bsdfWeight    = float3(1.0F);
#endif
#if USE_CAUSTICS
  bounce.shadowBlockCasters = false;
#endif
  return float3(0.0F);
}
#endif  // GLTF_USE_SCATTER

// Safe accessor for pt.isInside. The field only exists when GLTF_USE_TRANSMISSION or
// GLTF_USE_VOLUME is compiled in (without those, a ray can never enter a medium so the
// answer is always false). Used by call sites that aren't themselves gated, e.g.
// MeshState construction in the mesh-hit path or the DLSS clear-glass guide.
bool ptIsInside(PathTracerState pt)
{
#if GLTF_USE_TRANSMISSION || GLTF_USE_VOLUME
  return pt.isInside;
#else
  return false;
#endif
}

// Apply the medium once per segment. A scatter advances the ray and cone, then
// pathTrace handles direct lighting and roulette without consuming a surface bounce.
PathStepResult processVolumeSegment(float hitDistance, inout RayDesc ray, inout PathTracerState pt, inout uint seed)
{
#if GLTF_USE_VOLUME
  if(pt.isInside && hasVolumeMedium(pt.volumeMedium))
  {
#if GLTF_USE_SCATTER
    // handleVolumeScatter may rotate/translate the ray during a true scatter event.
    // Keep the origin for the cone travel update.
    const float3 originBeforeScatter = ray.Origin;
#endif

    if(handleVolumeScatter(pt.volumeMedium, hitDistance, ray, pt.throughput, pt.lastSamplePdf, seed))
    {
#if GLTF_USE_SCATTER
      pt.scatterBounces++;

      // Scatter events translate the cone through the medium segment (no slant correction).
      pt.cone.width += pt.cone.spreadAngle * length(ray.Origin - originBeforeScatter);
      return PathStepResult.eVolumeContinue;  // skips surface-depth increment in the main loop
#endif                                        // GLTF_USE_SCATTER
    }
  }
#endif  // GLTF_USE_VOLUME

  return PathStepResult.eSurfaceHit;
}


// Primary ray missed geometry: DLSS far hit + optional backplate (not part of the lighting integral).
// Returns true when radiance is final and path tracing should stop.
bool tryPrimaryMissBackplate(RayDesc ray, SceneFrameInfo* frameInfo, inout PathTracerState pt)
{
  pt.solid = false;
  // Sky/background: represent it as a point at infinity along the (world-space) view direction.
  // processPixel projects this with w=0 (camera translation cancels). NDC depth for a miss is written
  // as far (1.0) on the !hasSolidHit branch, so this value is consumed only by motion vectors.
  pt.firstHitPos = ray.Direction;
#if USE_GUIDE_SHADER
  // Sky is fixed in world space; the previous-frame view direction is identical (w=0 yields camera-only motion).
  pt.firstHitPosPrev = ray.Direction;
#endif

  // The environments whose visible background is not the lighting field: a solid colour, an
  // authored sky evaluated analytically (sampling the baked lat-long would show a sky with no sun
  // in it -- see sky_background.h.slang) and a blurred HDR. evalCameraBackground computes all
  // three; the test here only decides whether the path can end now, before the MIS-weighted miss.
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseSolidBackground) || hasAuthoredSkyBackground(frameInfo->envSkyType)
     || (hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseHdrEnvironment) && frameInfo->envBlur > 0))
  {
    pt.radiance = evalCameraBackground(ray.Direction, frameInfo);
    return true;
  }

  return false;
}

SampleResult packSampleResult(PathTracerState pt)
{
  SampleResult sampleResult = {};
  sampleResult.radiance     = float4(pt.radiance, pt.solid ? 1 : 0);
  sampleResult.catcherHit   = pt.catcherHit;
#if USE_CAUSTICS
  sampleResult.caustic = pt.causticRadiance;
#endif
  sampleResult.hitPosition = pt.firstHitPos;
#if USE_GUIDE_SHADER
  sampleResult.hitPositionPrev             = pt.firstHitPosPrev;
  sampleResult.guideOutput.albedo          = float16_t4(pt.guide.albedo, pt.solid ? 1.0h : 0.0h);
  sampleResult.guideOutput.normalRoughness = pt.guide.normalRoughness;
#if USE_DLSS_SHADER
  sampleResult.guideOutput.specularAlbedo  = pt.guide.specularAlbedo;
  sampleResult.guideOutput.specularHitDist = pt.guide.specularHitDist;
#if MAT_EXT_DLSS_NR
  sampleResult.guideOutput.nrMask = pt.guide.nrMask;
#endif  // MAT_EXT_DLSS_NR
  sampleResult.guideOutput.psrValid = pt.guide.psrValid;
  sampleResult.guideOutput.psrPos   = pt.guide.psrPos;
#endif  // USE_DLSS_SHADER
#endif  // USE_GUIDE_SHADER
  return sampleResult;
}


#endif  // PATHTRACE_FUNCTIONS_H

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

#ifndef AVAILABLE_SER
#define AVAILABLE_SER 1
#endif

#ifndef WIREFRAME
#define WIREFRAME 0
#endif

// VK_KHR_opacity_micromap: an entry point whose ray queries traverse a BLAS carrying an opacity
// micromap must opt in with the OpacityMicromapIdKHR execution mode (VUID-vkCmdTraceRaysKHR-micromap-11636).
// The capability it declares is only valid on a device with the extension, so the host sets USE_OMM
// only when the loaded scene has micromaps; the embedded SPIR-V is built without it.
#ifndef USE_OMM
#define USE_OMM 0
#endif

// Beta caustics (see caustics.h.slang). Set by the host only while the setting is on, so the
// photon pass and the path tracer's side of the partition are compiled out of every other build.
#ifndef USE_CAUSTICS
#define USE_CAUSTICS 0
#endif
// clang-format off: the SPIR-V ids (%ommEnable) must stay as written
#if USE_OMM
#define RAYQUERY_USE_OPACITY_MICROMAP(entryPoint)                                                                      \
  spirv_asm                                                                                                            \
  {                                                                                                                    \
    OpCapability RayTracingOpacityMicromapExecutionModeKHR;                                                            \
    OpExtension "SPV_KHR_opacity_micromap";                                                                            \
    %ommEnable = OpSpecConstantTrue $$bool;                                                                            \
    OpExecutionModeId $entryPoint OpacityMicromapIdKHR %ommEnable                                                      \
  }
#else
#define RAYQUERY_USE_OPACITY_MICROMAP(entryPoint)
#endif
// clang-format on

// This is a debug flag to enable/disable debug output
// For example, to use print statements in the shader, set this to true.
// Add printf and enable the Validation layer debug output.
static bool doDebug = false;
// Shadow catcher (USE_SHADOW_CATCHER): the pixel this thread is tracing, so handleShadowCatcher can
// add to its sums without the path carrying them. Set once per pixel by processPixel.
static uint g_shadowCatcherPixel = 0;

#include "gltf_material_eval.h.slang"
#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
#include "shaderio.h"
#include "get_hit.h.slang"
#include "dlss_util.h"
#include "common.h.slang"
#include "aerial_perspective.h.slang"
#include "sky_bruneton_radiance.h.slang"

// NVSHADERS are under: https://github.com/nvpro-samples/nvpro_core2/tree/main/nvshaders
#include "nvshaders/functions.h.slang"
#include "nvshaders/random.h.slang"
#include "bsdf/bsdf_sample.h.slang"
#include "bsdf/bsdf_tables.h.slang"
#include "nvshaders/hdr_env_sampling.h.slang"
#include "nvshaders/light_contrib.h.slang"
#include "nvshaders/ray_utils.h.slang"
#include "nvshaders/sample_blur.h.slang"
#if WIREFRAME
#include "nvshaders/wireframe.h.slang"
#endif


// clang-format off

// Bindings
[[vk::push_constant]]                           ConstantBuffer<PathtracePushConstant> pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]    Texture2D allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]    SamplerState allSamplers[];
[[vk::binding(BindingPoints::eTexturesHdr, 0)]] Sampler2D texturesHdr[];
[[vk::binding(BindingPoints::eTlas, 1)]]        RaytracingAccelerationStructure topLevelAS;
[[vk::binding(BindingPoints::eOutImages, 1)]]   RWTexture2D<float4> outImages[];
[[vk::binding(BindingPoints::eOutDepth, 1)]]    RWTexture2D<float>  outDepth;

// HDR Environment
[[vk::binding(EnvBindings::eImpSamples, 2)]]    StructuredBuffer<EnvAccel> envSamplingData;

// Set 3 is SkyBruneton's runtime set -- the four scattering LUTs and the atmosphere they were
// built from -- bound for aerial perspective alone. The bake reads the same set at index 1 of its
// own layout; a set number is a property of the pipeline, not of the resources, so the shared
// header takes them as arguments rather than declaring them.
[[vk::binding(0, 3)]] Sampler2D<float3>                       g_transmittance;
[[vk::binding(1, 3)]] Sampler3D<float4>                       g_scattering;
[[vk::binding(2, 3)]] Sampler3D<float4>                       g_singleMie;
[[vk::binding(3, 3)]] Sampler2D<float3>                       g_irradiance;
[[vk::binding(4, 3)]] ConstantBuffer<SkyAtmosphereParameters> g_atmosphere;

// What a camera ray or a mirror bounce sees of the physical sky: its radiance, evaluated per ray
// through the same function the bake uses, plus the solar disk. Per ray rather than read from the
// baked image so what the camera sees does not depend on the bake resolution -- the horizon, where
// sky meets ground in a hard edge, is what a lat-long would otherwise smear.
float3 evalPhysicalSkyBackground(float3 worldDir, SceneFrameInfo* frameInfo)
{
  const float3 dir    = quatRotateInverse(frameInfo->envRotation, worldDir);
  const float3 sunDir = quatRotateInverse(frameInfo->envRotation, frameInfo->sunDirection);
  // observerRadius is the bake's: selecting the physical sky commits a bake at the top of the frame,
  // before any frame that draws it is recorded (GltfRenderer::applyPendingEnvironmentRefresh).
  const float3 sky = evalBrunetonSkyRadiance(g_atmosphere, g_transmittance, g_scattering, g_singleMie, g_irradiance,
                                             frameInfo->sunDisk->observerRadius, dir, sunDir);
  return sky + evalSunDiskBackground(dir, frameInfo);
}

// Specialization constants
[[vk::constant_id(0)]]  int USE_SER = 1;
[[vk::constant_id(1)]]  int USE_DLSS_TRANSP = 0; // Dlss::TransparencyMode: 1 = primary surface replacement through clear glass
[[vk::constant_id(2)]]  int USE_SHADOW_CATCHER = 0; // 0 = off, 1 = the infinite plane is a shadow catcher (ratio estimator + its buffer), 2 = it reflects too
[[vk::constant_id(3)]]  int CATCHER_LIGHT_SAMPLES = 1; // light samples a catcher hit pairs; >1 only where the frame traces one path per pixel (DLSS)

// clang-format on

#include "pathtrace_functions.h.slang"
#if USE_CAUSTICS
#include "caustics.h.slang"
#endif

//-----------------------------------------------------------------------
// The infinite plane: its material, and the shadow catcher. Returns eSurfaceHit when the plane is
// shaded as a surface like any other (mat is its material), anything else ends the bounce here.
//-----------------------------------------------------------------------
PathStepResult shadeInfinitePlane(IRaytracer            raytracer,
                                  HitState              hit,
                                  HitPayload            payload,
                                  float                 worldFoot,
                                  bool                  firstRay,
                                  inout RayDesc         ray,
                                  inout PathTracerState pt,
                                  inout uint            seed,
                                  out bsdf::Material mat)
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  mat                       = bsdf::makeMaterial(frameInfo->infinitePlaneBaseColor, frameInfo->infinitePlaneMetallic,
                                                 frameInfo->infinitePlaneRoughness, hit.nrm);

  // Shadow catcher: an invisible ground that shows only what the scene does to the light it
  // receives. Both tests agree -- the host specializes the pipeline from the same setting -- and
  // the constant is what folds the catcher's state away when it is off.
  if(USE_SHADOW_CATCHER == 0 || pushConst.shadowCatcher == nullptr
     || !hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher))
    return PathStepResult.eSurfaceHit;

  // The medium in front of the plane, as for a mesh: the ray may scatter before
  // it reaches the catcher, and the catcher's shadow ray starts in that medium.
  PathStepResult volumeStep = processVolumeSegment(payload.hitT, ray, pt, seed);
  if(volumeStep != PathStepResult.eSurfaceHit)
    return volumeStep;
  float3 shadowExtinction = float3(0.0F);
#if GLTF_USE_VOLUME
  shadowExtinction = volumeExtinction(pt.volumeMedium);
#endif

  // Propagate cone through plane bounce before potential early continue from shadow-catcher path.
  pt.cone.width = worldFoot;
  // What the catcher shows is the environment behind it, which already carries the whole
  // atmosphere; aerial perspective at the plane would haze it a second time.
  if(firstRay)
    pt.firstHitHazed = false;
  handleShadowCatcher(raytracer, hit, ray, pt, seed, ptIsInside(pt), shadowExtinction, frameInfo);

  // The ground's reflection, when it is asked for: an extra ray for every catcher sample that
  // survives the roulette below, which a ground seen at grazing incidence mostly does. The
  // specialization constant keeps all of it out of a shader built for the shadow alone.
  if(USE_SHADOW_CATCHER < 2)
    return PathStepResult.eBreak;

  // The ratio above is the ground's *diffuse* response, and that is the only one
  // that cancels: a specular lobe is not proportional to the same incident-light integral, so it
  // cannot be folded into the ratio and is carried as its own, additive term -- the path simply
  // continues on it, and what it brings back lands in the pixel's radiance like any other bounce.
  // Only kLobeGgx is drawn: the diffuse lobe is what the ratio already stands for.
  const bsdf::View reflView =
      bsdf::makeView(mat, -ray.Direction,
                     bsdf::lookupAlbedos(mat, -ray.Direction, texturesHdr[HDR_LUT_INDEX], texturesHdr[HDR_SHEEN_INDEX]));
  if(!(reflView.selGgx > 0.0f))
    return PathStepResult.eBreak;
  const bsdf::LutAlbedoTable reflTable = { texturesHdr[HDR_LUT_INDEX] };
  const bsdf::SampleResult   reflSample =
      bsdf::sampleLobe(mat, reflView, float3(rand(seed), rand(seed), rand(seed)), bsdf::kLobeGgx, reflTable);
  if(reflSample.event == bsdf::kEventNone)
    return PathStepResult.eBreak;

  // sampleLobe divides the lobe's value by the probability of *drawing* it; this caller always
  // draws it, so that probability goes back in and what is left is the GGX lobe alone.
  const float3 reflWeight = reflSample.weight * reflView.selGgx;

  // A dielectric ground reflects about 4% head-on. Tracing every one of those rays would cost as
  // much as the shadow and show almost nothing, so the lobe is carried by Russian roulette: the
  // estimate stays unbiased and the cost follows how reflective the ground actually is -- a matte
  // ground pays for the fewest rays, a mirror for every one. Neither is free; the measurements are
  // in docs/shadow_catcher.md.
  const float reflContinue = min(max(reflWeight.x, max(reflWeight.y, reflWeight.z)), 1.0f);
  if(!(reflContinue > 0.0f) || rand(seed) >= reflContinue)
    return PathStepResult.eBreak;
  pt.throughput *= reflWeight / reflContinue;

  pt.maxRoughness = max(mat.core.alpha, pt.maxRoughness);
  ray.Origin = safeOffsetRay(hit.pos, dot(reflSample.L, hit.geonrm) > 0 ? hit.geonrm : -hit.geonrm, hit.offsetDistance);
  ray.Direction = reflSample.L;
  // The catcher samples no light of its own (its next-event estimate feeds the ratio, not the
  // radiance), so no light technique shares the weight of what this ray finds: it takes all of it.
  pt.lastSamplePdf = DIRAC;
  // ... and what it finds must be the scene. An invisible ground that mirrored the backdrop would
  // draw a second horizon over the one already behind it; only the change the objects make shows.
  pt.catcherMuteEnv = true;

#if USE_DLSS_SHADER
  // #DLSS - the reflection is this pixel's specular hit, as a glossy bounce off a mesh would be
  if(firstRay && ptDlssActive())
    pt.guide.captureSpecularHit = true;
#endif

  return PathStepResult.eBounceDone;
}

//-----------------------------------------------------------------------
// What the camera ray's first hit records besides its light: the position (NDC depth, picking)
// always, and the denoiser guides (motion, albedo, normal, roughness) when a denoiser reads them.
//-----------------------------------------------------------------------
void captureFirstHit(HitState              hit,
                     bsdf::Material        mat,
                     RayDesc               ray,
                     HitPayload            payload,
                     GltfRenderNode        renderNode,
                     bool                  hitInfinitePlane,
                     int                   materialIndex,
                     inout PathTracerState pt)
{
  // Always record the first hit position; drives the NDC depth output used by
  // selection/picking, independent of the denoisers.
  pt.firstHitPos = hit.pos;

#if USE_GUIDE_SHADER
  if(!ptGuideActive())
    return;

  // #DLSS instance motion - Previous-frame world position of this surface point.
  pt.firstHitPosPrev = hit.pos;
  if(!hitInfinitePlane && pushConst.prevRenderNodeObjectToWorld != nullptr)
  {
    float3 objPos      = mul(float4(hit.pos, 1.0), renderNode.worldToObject).xyz;
    pt.firstHitPosPrev = mul(float4(objPos, 1.0), pushConst.prevRenderNodeObjectToWorld[payload.rnodeID]).xyz;
  }

  // Base-color guide albedo (shared by DLSS and the other denoisers). Stored temporarily, written at end to
  // reduce live state.
  float3 guideAlbedo = mat.core.baseColor.xyz;
#if USE_DLSS_SHADER
  if(ptDlssActive())
  {
    // #DLSS specular guide - specular albedo + clear-glass albedo refinement. DLSS-only quality
    // path; the other denoisers need neither, so it is compiled out of their variant.
    // KHR_materials_specular: dielectric_f0 = min(f0_from_ior * specularColor, 1.0) * specular, in the material
    float3 specularAlbedo = EnvBRDFApprox2(mat.f0, mat.core.alpha.x, dot(mat.core.frame.N, ray.Direction));
    float3 guideNormal    = mat.core.frame.N;
    float  guideRoughness = mat.core.alpha.x;
    if(USE_DLSS_TRANSP == 1 && !hasFlag(pushConst.flags, PathtracerFlags::ePtDenoiserGuides) && dlssIsClearGlass(mat))
    {
      // #DLSS primary surface replacement: describe what is seen through the glass. The albedo
      // keeps the glass's Fresnel share; depth and motion come from the replaced surface.
      DlssGlassPsr psr   = dlssTraceClearGlass(mat, hit, ray.Direction, ptIsInside(pt));
      float        ndotv = saturate(dot(mat.core.frame.N, -ray.Direction));
      float fresnel = bsdf::schlick(bsdf::dielectricF0((mat.eta.y > 0.0f) ? (mat.eta.y / mat.eta.x) : 1.5f), 1.0f, ndotv);
      guideAlbedo = dlssEnforceMinAlbedo(lerp(psr.albedo, mat.core.baseColor.xyz, fresnel), specularAlbedo);
      if(psr.valid)
      {
        guideNormal        = psr.normal;
        guideRoughness     = psr.roughness;
        pt.guide.psrValid  = true;
        pt.guide.psrPos    = hit.pos + ray.Direction * psr.pathLength;
        pt.firstHitPosPrev = pt.guide.psrPos + psr.posDelta;
      }
    }
    pt.guide.specularAlbedo = float16_t3(specularAlbedo);
#if MAT_EXT_DLSS_NR
    if(materialIndex >= 0)
      pt.guide.nrMask = float16_t4(pushConst.gltfScene->materials[materialIndex].nrMask);
#endif  // MAT_EXT_DLSS_NR
    pt.guide.normalRoughness = float16_t4(float16_t3(guideNormal), float16_t(guideRoughness));
  }
  else
#endif  // USE_DLSS_SHADER
  {
    pt.guide.normalRoughness = float16_t4(float16_t3(mat.core.frame.N), float16_t(mat.core.alpha.x));
  }
  pt.guide.albedo = float16_t3(guideAlbedo);
#endif  // USE_GUIDE_SHADER
}

#if USE_VISUALIZE
//-----------------------------------------------------------------------
// Debug visualization (Visualization != eRendered). Returns true when the camera ray's hit shows a
// flat debug color and the path ends; the clay mode, and every later bounce, go on shading.
//-----------------------------------------------------------------------
bool applyDebugVisualization(inout bsdf::Material  mat,
                             HitState              hit,
                             HitPayload            payload,
                             bool                  hitInfinitePlane,
                             int                   materialIndex,
                             float                 worldFoot,
                             bool                  firstRay,
                             inout PathTracerState pt)
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  if(frameInfo->visualization == Visualization::eRendered)
    return false;

  float3 vizColor;
  // Only the Opacity Micromap view reads the micromap buffers; the infinite plane has no micromap.
  OmmDebugInfo omm = ommNone();
  if(frameInfo->visualization == Visualization::eOpacityMicromap && !hitInfinitePlane)
  {
    omm = ommDebugInfo(pushConst.gltfScene->ommPrimitives, payload.rprimID, payload.primitiveID,
                       float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y), payload.ommUnknown);
  }
  VisualizationResult vizResult =
      applyVisualization(mat, hit, frameInfo->visualization, payload.rprimID, payload.primitiveID, omm, vizColor);
  if(frameInfo->visualization == Visualization::eTextureIsolate)
  {
    TextureIsolateHit isolateHit;
    isolateHit.materialIndex = hitInfinitePlane ? -1 : materialIndex;
    isolateHit.tc            = hit.uv;
    isolateHit.texGrad       = worldFoot * hit.texelDensity * pushConst.texGradScale;
    vizResult = applyTextureIsolate(allImages, allSamplers, pushConst.gltfScene->textureInfos, isolateHit,
                                    frameInfo->isolate, vizColor);
  }
  if(vizResult == VisualizationResult::eColorOverride && firstRay)
  {
    pt.radiance.xyz = vizColor;
    // A flat debug color is the value itself: the air between the eye and the surface would tint it
    pt.firstHitHazed = false;
    return true;
  }
  return false;
}
#endif  // USE_VISUALIZE

//-----------------------------------------------------------------------
// PATH TRACE ONE BOUNCE
//
// This function performs a single bounce of path tracing in the renderer. It traces a ray through the scene,
// handles intersection and shading logic for the first or subsequent bounces, and updates path tracing state
// and bounce scratch data accordingly. It manages ray-scene intersections, material retrieval, handling
// of missed rays (e.g., environment hits), and prepares data for direct/indirect lighting and next events.
//-----------------------------------------------------------------------
// `bounce` arrives default-initialized (BounceScratch's member defaults) and is filled in here.
PathStepResult pathTraceOneBounce(IRaytracer raytracer, inout RayDesc ray, inout uint seed, inout PathTracerState pt, inout BounceScratch bounce)
{
  {
    //DirectLight directLight;
    SceneFrameInfo* frameInfo = pushConst.frameInfo;
    HitPayload      payload   = {};

    // Trace the ray through the scene
    raytracer.Trace(ray, payload, seed);

    bool segmentProcessed = false;
#if GLTF_USE_SCATTER && !USE_VISUALIZE
    // A secondary ray can scatter before reaching the mesh. Keep first-hit captures,
    // the ground plane and any pending guide hit on the normal shading path.
    if(pt.surfaceDepth > 0 && pt.isInside && payload.hitT != INFINITE
#if USE_DLSS_SHADER
       && !pt.guide.captureSpecularHit
#endif
       && !hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseInfinitePlane))
    {
      const int          id = max(0, pushConst.gltfScene->renderNodes[payload.rnodeID].materialID);
      GltfShadeMaterial* m  = &pushConst.gltfScene->materials[id];
      // The path roughness clamp includes the boundary even when the ray scatters.
      // Only skip shading if its exact alpha is available without a texture lookup.
      if(hasConstantIsotropicRoughness(m))
      {
        segmentProcessed          = true;
        const PathStepResult step = processVolumeSegment(payload.hitT, ray, pt, seed);
        if(step != PathStepResult.eSurfaceHit)
        {
          pt.maxRoughness   = max(pt.maxRoughness, metallicRoughnessAlpha(m->pbrRoughnessFactor));
          pt.catcherMuteEnv = false;
          return step;
        }
      }
    }
#endif

    // Getting the scene information
    GltfRenderNode*      renderNodes     = pushConst.gltfScene->renderNodes;
    GltfRenderPrimitive* renderPrimitive = pushConst.gltfScene->renderPrimitives;

    // If we hit something, get the hit state
    HitState            hit        = {};
    GltfRenderNode      renderNode = {};
    GltfRenderPrimitive renderPrim = {};
    if(payload.hitT != INFINITE)
    {
      renderNode   = renderNodes[payload.rnodeID];
      renderPrim   = renderPrimitive[payload.rprimID];
      float3 barys = float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y);
      hit = getHitState(renderPrim, barys, renderNode.worldToObject, renderNode.objectToWorld, payload.primitiveID, ray.Direction);
    }

    // Check if we are on the first ray
    bool firstRay = (pt.surfaceDepth == 0);

    // Check if we hit the infinite plane. A shadow catcher is there for the camera alone: every
    // other ray passes through it, so an invisible ground never comes back in a reflection or
    // through glass, and never bounces light onto the scene.
    const bool catcherHidesPlane = (USE_SHADOW_CATCHER != 0) && !firstRay && pushConst.shadowCatcher != nullptr
                                   && hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher);
    bool hitInfinitePlane = !catcherHidesPlane && checkInfinitePlaneIntersection(ray, payload, hit, frameInfo);

    //-----------------------------------------------------------------------
    // Hitting the environment
    //-----------------------------------------------------------------------
    if(payload.hitT == INFINITE)
    {
      // Check if we hit the backplate
      if(firstRay && tryPrimaryMissBackplate(ray, frameInfo, pt))
        return PathStepResult.eBreak;

#if USE_CAUSTICS
      // Light that reached a primary receiver through casters is the photons' (caustics.h.slang)
      if(causticCovered(pt))
        return PathStepResult.eBreak;
#endif

#if USE_DLSS_SHADER
      // #DLSS - If capturing specular hit and we hit environment, use max distance (65504 = fp16 max)
      // This happens when a glossy reflection bounces into the sky.
      if(pt.guide.captureSpecularHit)
      {
        pt.guide.specularHitDist    = float16_t(65504.0f);
        pt.guide.captureSpecularHit = false;
      }
#endif  // USE_DLSS_SHADER

      // A ray that left a delta/specular event -- a camera ray, or a mirror bounce -- must see the
      // *background* field, not the lighting one: a mirror has to show a sharp sun. That is safe
      // precisely here and nowhere else -- next-event estimation cannot reach a delta lobe, so the
      // sun cannot be counted twice. Any other bounce gets the disk-free lighting field, plus the
      // sun disk weighted against the NEE sample that also reaches it. See sky_background.h.slang.
      //
      // Every sky that has a background field evaluates it per ray, so what the camera sees does
      // not depend on the bake resolution. The physical sky's is its per-ray radiance plus the disk
      // (sunDisk is non-null for that sky alone); the lighting field it replaces is the same
      // function, baked, so the two agree everywhere but in sharpness.
      // The catcher's reflection shows the scene, not the backdrop: a ray that reached nothing
      // brings nothing back. Only this one segment is muted -- light that reaches an *object* in
      // the reflection still comes from the environment, and still counts.
      if(pt.catcherMuteEnv)
        return PathStepResult.eBreak;

      float3     envColor;
      float      envPdf = 0.0F;  // unread on a delta bounce: the MIS weight there is 1 whatever it is
      const bool delta  = pt.lastSamplePdf == DIRAC;
      if(delta && hasAuthoredSkyBackground(frameInfo->envSkyType))
      {
        const float3 bgDir = quatRotateInverse(frameInfo->envRotation, ray.Direction);
        envColor           = evalAuthoredSkyBackground(bgDir, frameInfo) * frameInfo->envIntensity;
      }
      else if(delta && frameInfo->sunDisk != nullptr)
      {
        envColor = evalPhysicalSkyBackground(ray.Direction, frameInfo) * frameInfo->envIntensity;
      }
      else
      {
        // The lighting field: the baked image for a sky, the file for an HDR.
        sampleEnvironment(ray.Direction, frameInfo, envColor, envPdf);
      }

      // We may hit the environment twice: once via sampleLights() and once when hitting the sky while probing
      // for more indirect hits. This is the counter part of the MIS weighting in sampleLights()
      float misWeight = computeEnvHitMisWeight(pt.lastSamplePdf, envPdf);

      pt.radiance += pt.throughput * misWeight * envColor;

      // The sun the lighting field leaves out. Without it a lobe narrower than the disk -- smooth
      // glass, a polished mirror -- shows no sun at all, as NEE's cone samples almost never land in it.
      if(!delta)
      {
        const float3 bgDir = quatRotateInverse(frameInfo->envRotation, ray.Direction);
        const float3 disk  = evalSkySunDisk(bgDir, frameInfo);
        if(any(disk > 0.0F))
          pt.radiance += pt.throughput * computeSkySunHitMisWeight(pt.lastSamplePdf) * disk * frameInfo->envIntensity;
      }

      return PathStepResult.eBreak;
    }

    // The muted segment reached the scene, which is what it was allowed to show: from here the
    // path is an ordinary one again, environment included.
    pt.catcherMuteEnv = false;

    GltfShadeMaterial* materials     = pushConst.gltfScene->materials;
    GltfTextureInfo*   texInfos      = pushConst.gltfScene->textureInfos;
    int                materialIndex = -1;
    bsdf::Material     mat;

    // Compute the ray-cone footprint at the hit point which is used to compute the texture-LOD gradient
    float worldFoot = rayConeWorldFootprint(pt.cone, payload.hitT, hit.geonrm, -ray.Direction);

    //-----------------------------------------------------------------------
    // Hitting the infinite plane
    //-----------------------------------------------------------------------
    if(hitInfinitePlane)
    {
#if USE_GUIDE_SHADER
      // shadeInfinitePlane turns `ray` into the continuation ray when the catcher reflects, so the
      // direction the camera looked along is kept for the guides below (nothing else needs it, and
      // the variants without guides do not carry it across the call).
      const float3 viewDirection = ray.Direction;
#endif
      const PathStepResult planeStep = shadeInfinitePlane(raytracer, hit, payload, worldFoot, firstRay, ray, pt, seed, mat);
      if(planeStep != PathStepResult.eSurfaceHit)
      {
        // The catcher leaves the shading path early, but geometrically it is still a surface at a
        // finite distance, and the denoisers have to be told so. Left to the miss defaults it
        // reaches DLSS as sky -- far depth, the sky's motion, a zero normal and no albedo -- and
        // the shadow on it crawls and flickers, since none of its history lines up.
        if(firstRay && pt.catcherHit)
        {
          RayDesc viewRay = ray;
#if USE_GUIDE_SHADER
          viewRay.Direction = viewDirection;
#endif
          captureFirstHit(hit, mat, viewRay, payload, renderNode, /*hitInfinitePlane=*/true, /*materialIndex=*/-1, pt);
        }
        return planeStep;
      }
    }
    //-----------------------------------------------------------------------
    // Hitting the mesh
    //-----------------------------------------------------------------------
    else
    {
      // Find material at the hit point and evaluate the material (PBR material evaluation)

      materialIndex = max(0, renderNode.materialID);

      float     texGrad = worldFoot * hit.texelDensity * pushConst.texGradScale;
      MeshState mesh    = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, ptIsInside(pt), texGrad);
      mesh.baseColorVertexMul = hit.color;
      mat                     = evaluateMaterial(materialIndex, mesh, allImages, allSamplers, texInfos, materials);

#if WIREFRAME
      // Wireframe is only used for the camera-visible surface, so compute it once here on the
      // first hit (instead of every Trace() like the old payload-routed version did). All inputs
      // are already in scope, so this avoids carrying wireframeAlpha + pixelAngle in the payload.
      if(firstRay)
      {
        uint3 triIdx = getTriangleIndices(renderPrim, payload.primitiveID);
        pt.firstHitWireframeAlpha =
            computeMeshWireframe(renderNode.objectToWorld, getVertexPosition(renderPrim, triIdx.x),
                                 getVertexPosition(renderPrim, triIdx.y), getVertexPosition(renderPrim, triIdx.z),
                                 payload.bary, payload.hitT, pushConst.pixelAngle, hit.geonrm, -ray.Direction);
      }
#endif
    }

#if USE_DLSS_SHADER
    // #DLSS - Capture specular hit distance on depth 1 (first reflection bounce)
    if(pt.guide.captureSpecularHit)
    {
      pt.guide.specularHitDist    = float16_t(payload.hitT);
      pt.guide.captureSpecularHit = false;
    }
#endif  // USE_DLSS_SHADER

    //-----------------------------------------------------------------------
    // First-hit captures (NDC-depth always; denoiser guide buffers when on).
    //-----------------------------------------------------------------------
    if(firstRay)
      captureFirstHit(hit, mat, ray, payload, renderNode, hitInfinitePlane, materialIndex, pt);

#if USE_CAUSTICS
    // Classified before the roughness clamp below, which would make a path's glass look rough once it
    // has left a rough surface; the photons see the material as authored
    const bool causticCaster = !hitInfinitePlane && isCausticCaster(mat);
#endif

    // Keep track of the maximum roughness to prevent firefly artifacts by forcing subsequent bounces to be at least as rough
    pt.maxRoughness = max(mat.core.alpha, pt.maxRoughness);
    mat.core.alpha  = pt.maxRoughness;

    //-----------------------------------------------------------------------
    // Visualization override (Debug mode)
    // Note: clay visualization mode continues shading; flat-color modes break
    //-----------------------------------------------------------------------
    // Debug-only; compiled out of the normal render path (USE_VISUALIZE, set by the host when the
    // visualization mode is not eRendered).
#if USE_VISUALIZE
    if(applyDebugVisualization(mat, hit, payload, hitInfinitePlane, materialIndex, worldFoot, firstRay, pt))
      return PathStepResult.eBreak;
#endif

    //-----------------------------------------------------------------------
    // The medium in front of the surface
    //-----------------------------------------------------------------------
    // Before anything the surface gives: the ray may scatter on its way and never reach it, and what
    // does reach it -- its emission included -- comes through the medium's transmittance.
    if(!segmentProcessed)
    {
      PathStepResult volumeStep = processVolumeSegment(payload.hitT, ray, pt, seed);
      if(volumeStep != PathStepResult.eSurfaceHit)
        return volumeStep;
    }

    //-----------------------------------------------------------------------
    // Adding emissive
    //-----------------------------------------------------------------------
    // Emitters that are also sampled as area lights get hit by BSDF rays too; MIS-weight
    // those against the light technique, mirroring the env-hit MIS above.
    bool pathCovered = false;  // The photons have what the path would find from here on
#if USE_CAUSTICS
    pathCovered = causticCovered(pt) && !hitInfinitePlane;
#endif
    if(!pathCovered && any(mat.core.emissive > float3(0.0)))
    {
      float emissiveMis = 1.0;
      if(!hitInfinitePlane)
      {
        // Power-weighted MIS pdf needs only the emitter's list radiance, its geometric normal, and
        // W_total (the area cancels) -- no per-triangle lookup. The list radiance is the constant
        // factor (emissiveFactor * strength), NOT the texture-modulated mat.core.emissive: the light
        // sampler selects triangles by the factor alone, so the pdf must too or the MIS weights
        // of the two techniques no longer sum to 1.
        emissiveMis = computeEmitterHitMisWeight(pt.lastSamplePdf, materials[materialIndex].emissiveFactor, hit.geonrm,
                                                 ray.Direction, payload.hitT);
      }
      float3 emission = mat.core.emissive;
#if GLTF_USE_CLEARCOAT
      emission *= 1.0 - bsdf::coatShare(mat, mat.core.frame.toLocal(-ray.Direction));
#endif
      pt.radiance += emissiveMis * emission * pt.throughput;
    }

    //-----------------------------------------------------------------------
    // Unlit
    //-----------------------------------------------------------------------
#if GLTF_USE_UNLIT
    if(materialIndex >= 0 && materials[materialIndex].unlit > 0)
    {
      pt.radiance += pt.throughput * mat.core.baseColor;
      return PathStepResult.eBreak;
    }
#endif

#if USE_CAUSTICS
    const bool causticGathers = causticAdvance(pt, causticCaster);
    // A covered receiver's light samples must not see through casters: their light is the photons'
    bounce.shadowBlockCasters = !causticCaster && pt.causticReceiver;
    // Reached through casters: the photon map has the light that came the same way
    if(causticGathers)
    {
      // A gather that is not finite would poison the pixel's running average for good
      const float3 gathered = pt.throughput * causticGather(hit, mat, -ray.Direction, seed);
      if(all(isfinite(gathered)))
        pt.causticRadiance += gathered;
    }
#endif

    // Normal surface bounce: propagate the cone footprint to the next segment. The new ray
    // starts at hit.pos with the slant-corrected worldFoot as its starting width, so the
    // next Trace()'s texture LOD inherits the full accumulated footprint.
    pt.cone.width = worldFoot;

    //-----------------------------------------------------------------------
    // Sampling the lights
    // - Get the light contribution from one light source or the HDR environment
    //-----------------------------------------------------------------------
#if GLTF_USE_DISPERSION
    // Dispersion: the wavelength the path carries or, for a path that reaches dispersive glass without one, a wavelength sampled
    // for this hit, which the view, the next-event evaluation and the BSDF sample below share. It comes first because the view reads
    // it: the transmitted share wT (the Fresnel's total internal reflection test) uses the indices at the wavelength, so a view built
    // before it would zero wT for a dispersed ray that can leave the glass. The transmission lobe takes the weight of the
    // wavelength as a tint, so the lobe carries it in both; the path keeps the wavelength only if the sample refracts into the
    // glass (below), a reflection off the surface stays white. Thin-walled transmission does not bend the ray: no wavelength.
    mat.wavelength               = pt.wavelength;
    const bool proposeWavelength = bsdf::needsWavelength(mat, pt.wavelength);
    if(proposeWavelength)
      bsdf::takeWavelength(mat, rand(seed));
#endif

    // The tables the BSDF reads at this view: the GGX albedo (multiple scattering) and the Charlie sheen albedo
    // (KHR_materials_sheen). The rasterizer bakes both into the shared texturesHdr array.
#if GLTF_CORE_ONLY
    // The core material has no view-dependent terms to prepare, and no albedo table
    const float3 coreV = -ray.Direction;
#else
    const bsdf::View bsdfView =
        bsdf::makeView(mat, -ray.Direction,
                       bsdf::lookupAlbedos(mat, -ray.Direction, texturesHdr[HDR_LUT_INDEX], texturesHdr[HDR_SHEEN_INDEX]));
    const bsdf::LutAlbedoTable albedoTable = { texturesHdr[HDR_LUT_INDEX] };  // the diffuse reads the GGX table at the light too
#endif

    // A surface that transmits light, diffusely or through the specular BTDF, is lit from both sides: the BSDF sample can reach
    // the back hemisphere, and its MIS weight there assumes the light sample could too.
    const bool transmissive = mat.diffuseTransmission > 0.0f || mat.transmission > 0.0f;

    DirectLight directLight;
    sampleLights(hit.pos, mat.core.frame.N, ray.Direction, seed, directLight, /*isVolumeSample=*/false,
                 /*lightsFromBothSides=*/transmissive, /*deferEmission=*/true);

    // This checks if the light could contribute, but doesn't send a next event estimation (NEE) shadow ray yet.
    // The actual test and contribution are delayed to minimize per-bounce state.
    // A material that is only mirrors (bsdf::isMirror) gets no next-event estimation for an area light or the environment: the BSDF
    // sample finds them by itself and takes the whole weight (the density DIRAC below), which is exact. A point light has no area for
    // a BSDF ray to hit, so its highlight keeps the light sample.
#if GLTF_CORE_ONLY
    const bool mirrorOnly = bsdf::isMirrorCore(mat.core);
#else
    const bool mirrorOnly = bsdf::isMirror(mat);
#endif
    bounce.nextEventValid = (dot(directLight.direction, hit.nrm) > 0.0f || transmissive) && directLight.pdf != 0.0f
                            && (directLight.pdf == DIRAC || !mirrorOnly);
#if USE_CAUSTICS
    // A caster that extends a chain from the primary receiver: its light is the photons' (a receiver
    // after the chain resets it, and samples light as usual)
    if(causticCovered(pt))
      bounce.nextEventValid = false;
#endif

    //-----------------------------------------------------------------------
    // Evaluating the BSDF for the light
    //-----------------------------------------------------------------------
    if(bounce.nextEventValid)
    {
      // Evaluating the BSDF at the hit point for the light: each of the six lobes is evaluated and weighted for MIS
      // against the light sample (bsdf::evaluateMis)
#if GLTF_CORE_ONLY
      const bsdf::MisResult evalData = bsdf::evaluateMisCore(mat.core, coreV, directLight.direction, directLight.pdf);
#else
      const bsdf::MisResult evalData = bsdf::evaluateMis(mat, bsdfView, directLight.direction, directLight.pdf, albedoTable);
#endif

      // If the PDF is greater than 0, then we can sample the BSDF
      if(evalData.pdf > 0.0)
      {
        // sample weight (MIS is already in the evaluation)
        const float3 w = pt.throughput * directLight.radianceOverPdf;
#if GLTF_USE_CLEARCOAT
        // Keep the original product order even when the light is shaded after visibility.
        bounce.contribution = w;
        bounce.bsdfWeight   = evalData.value;
#else
        bounce.contribution += w * evalData.value;
#endif
      }
      else
      {
        // The BSDF cannot scatter toward the light, so the shadow ray could only multiply zero
        bounce.nextEventValid = false;
      }

#if GLTF_USE_VOLUME
      // The medium the shadow ray starts in, read before the BSDF sample below moves the path into
      // another one: the medium the ray arrived through, unless the light is behind a surface that
      // bounds a volume (diffuse transmission), which the shadow ray then starts on the far side of.
      bounce.shadowRayInside     = pt.isInside;
      bounce.shadowRayExtinction = volumeExtinction(pt.volumeMedium);
      if(dot(directLight.direction, hit.nrm) <= 0.0F && mat.thickness > 0.0F)
      {
        bounce.shadowRayInside     = !pt.isInside;
        bounce.shadowRayExtinction = volumeExtinction(makeVolumeMedium(mat));
      }
#endif
    }

    //-----------------------------------------------------------------------
    // Sampling the BSDF :
    // - Finding the next direction and updating the throughput
    //-----------------------------------------------------------------------
    {
      // Sampling the BSDF at the hit point
#if GLTF_CORE_ONLY
      const bsdf::SampleResult sampleData = bsdf::sampleCore(mat.core, coreV, float3(rand(seed), rand(seed), rand(seed)));
#else
      const bsdf::SampleResult sampleData = bsdf::sample(mat, bsdfView, float3(rand(seed), rand(seed), rand(seed)), albedoTable);
#endif

      // Update the pt.throughput
      pt.throughput *= sampleData.weight;

#if GLTF_USE_DISPERSION
      // The path refracted into dispersive glass: from now on it carries this wavelength (its weight is already in the lobe
      // that was sampled)
      if(proposeWavelength && sampleData.event == bsdf::kEventGlossyTransmission)
        pt.wavelength = mat.wavelength;
#endif
      ray.Direction    = sampleData.L;                         // new direction
      pt.lastSamplePdf = mirrorOnly ? DIRAC : sampleData.pdf;  // no light sample shares the weight of a mirror's

#if USE_DLSS_SHADER
      // #DLSS - Enable specular hit distance capture on first bounce if this is a glossy reflection
      // Matches reference implementation: only capture for a glossy reflection
      if(firstRay && ptDlssActive() && sampleData.event == bsdf::kEventGlossyReflection)
      {
        pt.guide.captureSpecularHit = true;
      }
#endif  // USE_DLSS_SHADER

      // The ray wasn't absorbed, so we can continue the path
      if(sampleData.event != bsdf::kEventNone)
      {
        // Continue path (bounce)
        bool isTransmission = (sampleData.event & bsdf::kEventTransmission) != 0;

        // Compute the offset position for the next bounce
        float3 offsetDir = dot(ray.Direction, hit.geonrm) > 0 ? hit.geonrm : -hit.geonrm;
        ray.Origin       = safeOffsetRay(hit.pos, offsetDir, hit.offsetDistance);

        // Toggle 'pt.isInside' to track whether the ray is currently inside or outside geometry.
        // This update is necessary for correctly handling transmission (refraction) through solid (non-thin-walled) materials.
        // For thin-walled surfaces - like decals or leaves - this state isn't toggled, because there's no real "inside":
        // thickness 0 is the same test the BSDF uses to pass straight through instead of refracting, and the one shadow
        // rays use to count boundaries.
        //
        // Gated on GLTF_USE_TRANSMISSION: scenes without transmission never produce
        // a transmission event, so this branch is dead. makeVolumeMedium only when
        // GLTF_USE_VOLUME is on (medium has nowhere to live otherwise).
#if GLTF_USE_TRANSMISSION
        if(isTransmission && mat.thickness > 0.0F)
        {
          pt.isInside = !pt.isInside;
#if GLTF_USE_VOLUME
          if(pt.isInside)
            pt.volumeMedium = makeVolumeMedium(mat);  // Entering volume: capture the medium for scatter/absorption
#endif
        }
#endif
      }
      else  // If the ray is absorbed , then break
      {
        // Exit tracing rays, but still finish this iteration; in particular the visibility test
        // for the light that we may have hit.
        pt.surfaceDepth = pushConst.maxDepth;
      }

      // End scope to free live states
    }

    //-----------------------------------------------------------------------
    // Finding the shadow ray position and direction (only for a shadow ray pathTrace() will trace)
    //-----------------------------------------------------------------------
    if(bounce.nextEventValid)
    {
#if GLTF_USE_CLEARCOAT
      bounce.emitter         = directLight.emitter;
      bounce.emitterOutgoing = -directLight.direction;  // before re-aiming the offset shadow ray
      bounce.emitterPdf      = directLight.pdf;
#endif
      bool   shadowSideForward = dot(directLight.direction, hit.nrm) > 0.0F;
      float3 shadowOffsetDir   = shadowSideForward ? hit.geonrm : -hit.geonrm;
      float3 shadowOffsetBase  = shadowSideForward ? hit.shadowPos : hit.pos;
      bounce.shadowRayPos      = safeOffsetRay(shadowOffsetBase, shadowOffsetDir, hit.offsetDistance);
      bounce.shadowRayDir      = directLight.direction;
      bounce.shadowRayDist     = directLight.distance;

      // The light was sampled from `hit.pos`, stopping just short of the emitter. The terminator
      // offset moves the origin, so aim at that same end point: keeping direction and distance would
      // shift it through a grazing emissive triangle, which then shadows itself.
      if(directLight.distance < INFINITE)
      {
        const float3 toTarget = hit.pos + directLight.direction * directLight.distance - bounce.shadowRayPos;
        bounce.shadowRayDist  = length(toTarget);
        bounce.shadowRayDir   = toTarget / max(bounce.shadowRayDist, 1e-12F);
      }
    }
  }

  return PathStepResult.eSurfaceHit;
}

//-----------------------------------------------------------------------
// PATH TRACE
//
// This function performs the main path tracing loop. It initializes the path tracer state,
// traces a ray through the scene, handles intersection and shading logic for the first or subsequent bounces,
// and updates path tracing state and bounce scratch data accordingly. It manages ray-scene intersections,
// material retrieval, handling of missed rays (e.g., environment hits),
// and prepares data for direct/indirect lighting and next events.
//-----------------------------------------------------------------------
SampleResult pathTrace(IRaytracer raytracer, RayDesc ray, inout uint seed)
{
  PathTracerState pt = {};

#if GLTF_USE_VOLUME
  // A camera path starts in the medium the camera is in (probeCameraMedium). No pointer: the scene
  // has no medium to be in.
  if(pushConst.cameraMedium != nullptr && pushConst.cameraMedium->inside != 0)
  {
    const CameraMedium cameraMedium    = *pushConst.cameraMedium;
    pt.isInside                        = true;
    pt.volumeMedium.absorption         = float32_t3(cameraMedium.absorption);
    pt.volumeMedium.scatterCoefficient = float32_t3(cameraMedium.scattering);
    pt.volumeMedium.scatterAnisotropy  = float32_t(cameraMedium.anisotropy);
  }
#endif

  while(pt.surfaceDepth < pushConst.maxDepth)
  {
    ray.Direction = normalize(ray.Direction);

    //-----------------------------------------------------------------------
    // Tracing the ray and finding the radiance, the throughput and the next event valid flag
    //-----------------------------------------------------------------------
#if GLTF_USE_SCATTER
    const float3 wiBeforeScatter = ray.Direction;
#endif
    BounceScratch  bounce = {};
    PathStepResult step   = pathTraceOneBounce(raytracer, ray, seed, pt, bounce);
    if(step == PathStepResult.eBreak)
      break;
#if GLTF_USE_SCATTER
    if(step == PathStepResult.eVolumeContinue)
      pt.radiance += volumeScatterNEE(raytracer, pt.volumeMedium, ray.Origin, wiBeforeScatter, pt.throughput, seed, bounce);
#endif
    // eBounceDone falls through: `bounce` was never filled, so no shadow ray is traced, and the
    // segment still costs a bounce and faces Russian roulette like any other.

    //-----------------------------------------------------------------------
    // Ray queries share this shadow trace between surfaces and volume scatters.
    //-----------------------------------------------------------------------
    if(bounce.nextEventValid)
    {
      RayDesc shadowRay;
      shadowRay.Origin    = bounce.shadowRayPos;
      shadowRay.Direction = bounce.shadowRayDir;
      shadowRay.TMin      = 0.0;
      shadowRay.TMax      = bounce.shadowRayDist;
#if USE_CAUSTICS
      float3 shadowFactor = raytracer.TraceShadow(shadowRay, seed, bounce.shadowRayInside, bounce.shadowRayExtinction,
                                                  bounce.shadowBlockCasters);
#else
      float3 shadowFactor = raytracer.TraceShadow(shadowRay, seed, bounce.shadowRayInside, bounce.shadowRayExtinction);
#endif
#if GLTF_USE_CLEARCOAT
      if(bounce.emitter.index >= 0 && any(shadowFactor > 0.0F))
      {
        const EmissiveTriangle et = pushConst.gltfScene.emissiveTriangles[bounce.emitter.index];
        const float2           uv = bounce.emitter.bary;
        bounce.contribution *= emittedRadiance(et, uv.x, uv.y, bounce.emitterOutgoing) / bounce.emitterPdf;
      }
      bounce.contribution *= bounce.bsdfWeight;
#endif
      pt.radiance += bounce.contribution * shadowFactor;
    }

    //-----------------------------------------------------------------------
    // Russian roulette. Scattering uses its own budget and consumes no surface bounce.
    //-----------------------------------------------------------------------
    if(step == PathStepResult.eVolumeContinue)
    {
#if GLTF_USE_SCATTER
      if(pt.scatterBounces >= VOLUME_FREE_BUDGET)
      {
        float rrPcont = min(max(pt.throughput.x, max(pt.throughput.y, pt.throughput.z)) + RR_PCONT_FLOOR, RR_PCONT_CAP_VOLUME);
        if(rand(seed) >= rrPcont)
          break;
        pt.throughput /= rrPcont;
      }
#endif
      continue;
    }

    if(pt.surfaceDepth >= RR_MIN_DEPTH)
    {
      float rrPcont = min(max(pt.throughput.x, max(pt.throughput.y, pt.throughput.z)) + RR_PCONT_FLOOR, RR_PCONT_CAP);
      if(rand(seed) >= rrPcont)
        break;
      pt.throughput /= rrPcont;
    }

    // Consume one surface bounce
    pt.surfaceDepth++;
  }

#if WIREFRAME
  if(pt.firstHitWireframeAlpha > 0.0)
    pt.radiance = lerp(pt.radiance, float3(0.9, 0.0, 0.0), pt.firstHitWireframeAlpha);
#endif

  // Aerial perspective, applied once to the finished path rather than per bounce: what it
  // models is the air in the *first* segment, between the eye and whatever the camera ray
  // hit, and every later bounce reaches the eye through exactly that same segment.
  //
  // `pt.solid` is the primary-hit test -- a miss saw the sky, which already integrated the whole
  // atmosphere, and hazing it a second time would grey out the horizon it just drew.
  if(pt.solid && pt.firstHitHazed && hasAerialPerspective(pushConst.frameInfo))
  {
    const float3 eye = pushConst.frameInfo->viewInv[3].xyz;
    const float2 u   = float2(rand(seed), rand(seed));
    AerialMarch  march =
        evalAerialPerspective(pt.firstHitPos, eye, pushConst.frameInfo, g_atmosphere, g_transmittance, g_irradiance, u);

    // The atmosphere lights every point of the segment with the sun; the scene may not. One
    // shadow ray from a point picked in proportion to the sun's share turns that share into an
    // unbiased estimate of what actually reaches the air -- so the air inside a helmet, a room or
    // a canyon is dark, and shafts form where the sun gets through. Only the sun's direct term:
    // the multiple scattering is light from the whole sky and is left unshadowed.
    float3 inScatter = march.inScatter;
    if(any(march.sunEstimate > 0.0F))
    {
      RayDesc shadowRay;
      shadowRay.Origin        = lerp(eye, pt.firstHitPos, march.sunPoint);
      shadowRay.Direction     = pushConst.frameInfo->sunDirection;
      shadowRay.TMin          = 0.0F;
      shadowRay.TMax          = INFINITE;
      const float3 visibility = raytracer.TraceShadow(shadowRay, seed);
      inScatter += visibility * march.sunEstimate - march.sunInScatter;
    }
    pt.radiance = pt.radiance * march.transmittance + inScatter;
  }

  return packSampleResult(pt);
}


//-----------------------------------------------------------------------
// Sampling the pixel
// This function samples a pixel (trace a path of rays through the scene)
// and returns the result
//-----------------------------------------------------------------------
// cameraRayDirection returns the direction the sample was actually traced along, aperture
// included; the catcher reads it to evaluate the background its pixel shows.
SampleResult samplePixel(IRaytracer raytracer,
                         out float3 cameraRayDirection,
                         inout uint seed,
                         float2     samplePos,
                         float2     subpixelJitter,
                         float2     imageSize,
                         float4x4   projMatrixI,
                         float4x4   viewMatrixI,
                         float      focalDist,
                         float      aperture)
{
  const bool isOrthographic = hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneIsOrthographic);
  RayDesc    ray            = getRay(samplePos, subpixelJitter, imageSize, projMatrixI, viewMatrixI, isOrthographic);

  // Depth-of-Field (disabled for orthographic cameras)
  if(!isOrthographic)
  {
    float3 focalPoint        = focalDist * ray.Direction;
    float  cam_r1            = rand(seed) * M_TWO_PI;
    float  cam_r2            = rand(seed) * aperture;
    float4 cam_right         = mul(viewMatrixI, float4(1, 0, 0, 0));
    float4 cam_up            = mul(viewMatrixI, float4(0, 1, 0, 0));
    float3 randomAperturePos = (cos(cam_r1) * cam_right.xyz + sin(cam_r1) * cam_up.xyz) * sqrt(cam_r2);
    float3 finalRayDir       = normalize(focalPoint - randomAperturePos);

    // Set the new ray origin and direction with depth-of-field
    ray.Origin += randomAperturePos;
    ray.Direction = finalRayDir;
  }

  cameraRayDirection = ray.Direction;

  SampleResult sampleResult = pathTrace(raytracer, ray, seed);

  // Removing fireflies (threshold <= 0 disables the clamp)
  float lum = dot(sampleResult.radiance.xyz, float3(1.0F / 3.0F));
  if(pushConst.fireflyClampThreshold > 0.0F && lum > pushConst.fireflyClampThreshold)
  {
    sampleResult.radiance.xyz *= pushConst.fireflyClampThreshold / lum;
  }
#if USE_CAUSTICS
  // The photon map's light is an estimate with its own bounded variance (a gather holds a limited number of
  // photons), and it is the bright peaks that are the caustic: the clamp would dim them, as it does not the splats
  sampleResult.radiance.xyz += sampleResult.caustic;
#endif

  return sampleResult;
}

//-----------------------------------------------------------------------
// Antialiasing: position of a sample inside the pixel, a Gaussian around its center. Every sample
// of a pixel uses it, so the converged image does not depend on the samples per frame.
//-----------------------------------------------------------------------
float2 gaussianSubpixelJitter(inout uint seed)
{
  return float2(0.5f, 0.5f) + ANTIALIASING_STANDARD_DEVIATION * sampleGaussian(float2(rand(seed), rand(seed)));
}

#if USE_GUIDE_SHADER
// Adds one sample's denoiser guides. The normal is the world-space shading normal, zero on a miss.
// Where nothing is hit, the albedo is the normalized background color, as Open Image Denoise
// recommends for emitters: that radiance is signal, not noise.
void addDenoiserGuides(SampleResult sampleResult, inout float3 albedoSum, inout float3 normalSum)
{
  float3 albedo = sampleResult.guideOutput.albedo.xyz;
  if(sampleResult.catcherHit)
  {
    // The catcher is not a surface: what its pixel shows is the backdrop scaled by the ratio, and
    // processPixel adds that once the frame's sums are in. Neither the plane's own base colour
    // (which captureFirstHit left here for the depth and normal guides) nor the radiance a
    // reflection off it may carry is that colour, and counting either would put two albedos on
    // the same pixel.
    albedo = float3(0.0f);
  }
  else if(sampleResult.radiance.w <= 0.0f)
  {
    const float3 background = max(sampleResult.radiance.xyz, float3(0.0f));
    const float  maxComp    = max(background.x, max(background.y, background.z));
    albedo                  = maxComp > 0.0f ? saturate(background / maxComp) : float3(0.0f);
  }
  albedoSum += albedo;
  normalSum += sampleResult.guideOutput.normalRoughness.xyz;
}
#endif  // USE_GUIDE_SHADER

// Shadow catcher: the per-channel ratio of what the ground received to what it would have received
// with nothing in the way, formed from the two sums -- their sample count cancels, so neither is
// averaged first. Where the ground was lit by (almost) nothing there is no evidence of a change,
// so the neutral 1 leaves the background as it is, which is also what an empty scene gives
// everywhere. The threshold is relative to the brightest channel, so exposure does not move it.
float3 shadowCatcherRatio(float3 visible, float3 reference)
{
  const float minRef = max(reference.x, max(reference.y, reference.z)) * 1e-4f;
  float3      ratio  = float3(1.0f);
  ratio.x            = (reference.x > minRef) ? visible.x / reference.x : 1.0f;
  ratio.y            = (reference.y > minRef) ? visible.y / reference.y : 1.0f;
  ratio.z            = (reference.z > minRef) ? visible.z / reference.z : 1.0f;
  return max(ratio, float3(0.0f));
}

//-----------------------------------------------------------------------
// Per-pixel accumulation and GBuffer output
//-----------------------------------------------------------------------
void processPixel(IRaytracer raytracer, float2 samplePos, float2 imageSize)
{
  // Check if the sample position is within the image bounds
  if(samplePos.x >= imageSize.x || samplePos.y >= imageSize.y)
    return;

  // Check if the sample position is the mouse coordinate
  if(samplePos.x == pushConst.mouseCoord.x && samplePos.y == pushConst.mouseCoord.y)
  {
    // Set the debug flag to true (used for printing debug information)
    doDebug = true;
  }

  // Initialize the random number
  // pushConst.seed selects another sequence (0: the default one), e.g. for a reference independent of a test render
  uint seed = xxhash32(uint3(uint2(samplePos.xy), uint(pushConst.frameCount) + uint(pushConst.seed) * 0x9E3779B9u));

  bool firstFrame = hasFlag(pushConst.flags, PathtracerFlags::ePtFirstFrame);

  // Subpixel jitter: send the ray through a different position inside the pixel each time, to provide antialiasing.
  // If DLSS is used, the jitter is on the entire frame, not just the pixel.
  float2 subpixelJitter = float2(0.5f, 0.5f);

  // #DLSS - use the DLSS jitter and frame index (not resetting to zero)
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss))
  {
    subpixelJitter += pushConst.frameInfo.jitter;
  }
  else
  {
    subpixelJitter = gaussianSubpixelJitter(seed);
  }

  float4 pixelColor = float4(0.0f);

#if USE_GUIDE_SHADER
  // The denoiser guides average every sample of the frame, like the color
  const bool denoiserGuides = hasFlag(pushConst.flags, PathtracerFlags::ePtDenoiserGuides);
  float3     albedoSum      = float3(0.0f);
  float3     normalSum      = float3(0.0f);
  int        guideCount     = 0;
#endif

  // The frame traces exactly the samples the host counts (numSamples): the host decides, per frame.
  // A frame DLSS denoises gets 1 (DLSS does its own temporal accumulation); with OptiX or OIDN also
  // on, the frames after DLSS's frame 0 get Auto SPP's or ptSamples' count. One call site for all of
  // them: a first sample outside the loop and the others inside would inline the path tracer twice.
  // Nothing accumulated yet (the first frame, or the first after DLSS's frame 0): replace the value
  // in the buffer, never weigh it by 0, which an infinite value would turn into NaN
  const bool replaceAccum = firstFrame || pushConst.totalSamples == 0 || hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss);

  // Shadow catcher: the samples of this frame add to the pixel's sums as they are traced, so the
  // pixel has to be named, and its sums cleared, before the first of them.
  const bool hasCatcher           = (USE_SHADOW_CATCHER != 0) && pushConst.shadowCatcher != nullptr;
  float      catcherSamplesBefore = 0.0f;  // to tell this frame's catcher samples from the earlier ones
  if(hasCatcher)
  {
    g_shadowCatcherPixel = uint(samplePos.y) * pushConst.renderSize.x + uint(samplePos.x);
    if(replaceAccum)
    {
      pushConst.shadowCatcher[g_shadowCatcherPixel].visible    = float4(0.0f);
      pushConst.shadowCatcher[g_shadowCatcherPixel].reference  = float4(0.0f);
      pushConst.shadowCatcher[g_shadowCatcherPixel].background = float4(0.0f);
    }
    else
    {
      catcherSamplesBefore = pushConst.shadowCatcher[g_shadowCatcherPixel].visible.w;
    }
  }

  float3       catcherDirection = float3(0.0f);  // of the last sample that landed on the catcher
  SampleResult sampleResult     = {};
  for(int s = 0; s < max(pushConst.numSamples, 1); s++)
  {
    if(s > 0)
      subpixelJitter = gaussianSubpixelJitter(seed);  // the same pixel filter as the first sample
    float3 sampleDirection;
    sampleResult =
        samplePixel(raytracer, sampleDirection, seed, samplePos, subpixelJitter, imageSize, pushConst.frameInfo->projInv,
                    pushConst.frameInfo->viewInv, pushConst.focalDistance, pushConst.aperture);
    pixelColor += sampleResult.radiance;
    // The background behind the catcher is evaluated once a frame rather than once a sample: the
    // sums already count the samples, and the subpixel jitter moves this direction from frame to
    // frame, so the accumulation still averages it over the pixel. Kept off the path, where
    // evaluating it cost as much again as the sums do. The direction is the sample's own, so a
    // ray bent by the aperture shows the backdrop depth of field puts behind it.
    if(USE_SHADOW_CATCHER != 0 && sampleResult.catcherHit)
      catcherDirection = sampleDirection;
#if USE_GUIDE_SHADER
    if(denoiserGuides)
    {
      addDenoiserGuides(sampleResult, albedoSum, normalSum);
      guideCount++;
    }
#endif
  }
  pixelColor /= pushConst.numSamples;

#if USE_CAUSTICS
  // This frame's photons, already averaged over the frame's samples (the host traced them in
  // proportion): one more estimate of the same pixel, added to the paths' average
  if(pushConst.caustics != nullptr)
  {
    const uint splat = (uint(samplePos.y) * pushConst.renderSize.x + uint(samplePos.x)) * 3;
    const float3 photons = float3(asfloat(pushConst.caustics->splats[splat]), asfloat(pushConst.caustics->splats[splat + 1]),
                                  asfloat(pushConst.caustics->splats[splat + 2]));
    if(all(isfinite(photons)))
      pixelColor.rgb += photons;
  }
#endif

  // NDC depth from first-hit world position (Vulkan [0,1] range, 1.0 = far/miss).
  // Written to two targets: outDepth (main GBuffer, full viewport resolution, frame 0 only)
  // and eDlssDepth (DLSS guide buffer, DLSS render resolution, every frame when DLSS active).
  // Both use the same NDC value but the images differ in resolution.
  // The catcher is not solid -- its alpha is the matte, and that stays -- but its depth and its
  // motion are the ground plane's. Reprojecting it as sky is what makes DLSS flicker on it.
  const bool hasSolidHit = sampleResult.radiance.w > 0.0f || sampleResult.catcherHit;
  float4     clipPos =
      hasSolidHit ? mul(float4(sampleResult.hitPosition, 1.0), pushConst.frameInfo->viewProjMatrix) : float4(0, 0, 1, 1);
  float ndcDepth = hasSolidHit ? (clipPos.z / clipPos.w) : 1.0f;

  // Only on the first frame, trace the selection ray to get the object IDs and save the NDC depth
  if(firstFrame)
  {
    // Trace the selection ray to get the object IDs
    uint objectID                                              = traceSelectionRay(raytracer, samplePos, imageSize);
    outImages[int(OutputImage::eSelectImage)][int2(samplePos)] = float4(asfloat(objectID), 0.0, 0.0, 0.0);
    outDepth[int2(samplePos)]                                  = ndcDepth;
  }

  // The catcher's share of the albedo guide: its samples add nothing to albedoSum (they are not a
  // surface), so the colour they do show is put back here, normalized as a miss pixel's is. The
  // shadow is deliberately left out of it -- an albedo guide is what a denoiser divides the image
  // by, so a ratio in it is a guide that carries the very noise it is meant to steady. Measured
  // both ways: with the matte in the guide DLSS keeps the shadow's shape and its grain with it;
  // without, it smooths both, and the shadow reads a little lighter than the accumulated render.
  // The clean one is the one to look at.
  float3 catcherGuideAlbedo = float3(0.0f);

  // Saving result
  if(hasCatcher)
  {
    // The ratio is only meaningful once its two halves are accumulated, so with a catcher the
    // accumulation moves into the catcher's buffer and the result image holds the composed image
    // alone. The sums the samples just wrote are already there; the path radiance, which only this
    // function sees, is averaged into it here. A frame DLSS renders replaces all of it like the
    // colour: the ratio is then that frame's, and DLSS denoises the composed result as it does any
    // other one-sample image. The sums are a screen-space history with no reprojection, so keeping
    // them across a DLSS frame would stand still where the image moves: stale at the horizon, and
    // frozen into a pattern DLSS can no longer average away.
    ShadowCatcherPixel px = pushConst.shadowCatcher[g_shadowCatcherPixel];

    // What the camera sees behind the catcher, weighted by the catcher samples this frame, so the
    // sum stays in step with the two the path wrote. One evaluation a frame instead of one a
    // sample: on the path it cost as much again as the sums themselves.
    const float catcherSamplesNow    = px.visible.w - catcherSamplesBefore;
    float3      catcherBackgroundNow = float3(0.0f);
    if(catcherSamplesNow > 0.0f)
    {
      catcherBackgroundNow = evalCameraBackground(catcherDirection, pushConst.frameInfo);
      px.background.rgb += catcherBackgroundNow * catcherSamplesNow;
    }

    if(replaceAccum)
    {
      px.radiance     = float4(pixelColor.rgb, pixelColor.a);
      px.background.w = float(pushConst.numSamples);
    }
    else
    {
      const float total = float(pushConst.totalSamples + pushConst.numSamples);
      const float wOld  = float(pushConst.totalSamples) / total;
      const float wNew  = float(pushConst.numSamples) / total;
      px.radiance       = px.radiance * wOld + float4(pixelColor.rgb, pixelColor.a) * wNew;
      px.background.w += float(pushConst.numSamples);
    }
    pushConst.shadowCatcher[g_shadowCatcherPixel].background = px.background;
    pushConst.shadowCatcher[g_shadowCatcherPixel].radiance   = px.radiance;

    // Compose: everything the paths saw, plus the background scaled by what the scene took from
    // the ground in front of it. Coverage averages like the background, so an edge where the
    // catcher meets an object blends without a separate weight.
    const float3 ratio         = shadowCatcherRatio(px.visible.rgb, px.reference.rgb);
    const float  coverage      = (px.background.w > 0.0f) ? px.visible.w / px.background.w : 0.0f;
    const float3 avgBackground = (px.visible.w > 0.0f) ? px.background.rgb / px.visible.w : float3(0.0f);

    // One alpha cannot carry a coloured shadow: for a transparent background the shadow is written
    // as its luminance, as the compositing renderers do, and the colour survives in RGB.
    const float shadowAlpha = coverage * (1.0f - dot(ratio, float3(0.2126f, 0.7152f, 0.0722f)));

    const float3 catcherColor = avgBackground * coverage * ratio;
    outImages[int(OutputImage::eResultImage)][int2(samplePos)] =
        float4(px.radiance.rgb + catcherColor, saturate(px.radiance.w + shadowAlpha));

    // From this frame's catcher samples, not the accumulated coverage above: the guide has its own
    // accumulation below, and a term already averaged over the history would be averaged twice --
    // and mixed with an albedoSum that is this frame's. Under DLSS the two are the same thing,
    // since the sums are that frame's.
    const float frameCoverage = catcherSamplesNow / float(max(pushConst.numSamples, 1));
    const float maxComp       = max(catcherBackgroundNow.x, max(catcherBackgroundNow.y, catcherBackgroundNow.z));
    if(maxComp > 0.0f)
      catcherGuideAlbedo = saturate(catcherBackgroundNow / maxComp) * frameCoverage;
  }
  else if(replaceAccum)
  {
    outImages[int(OutputImage::eResultImage)][int2(samplePos)] = pixelColor;
  }
  else
  {
    // Do accumulation over time using uniform weighting
    float  totalSamplesAfter = float(pushConst.totalSamples + pushConst.numSamples);
    float4 old_color         = outImages[0][int2(samplePos)];
    outImages[int(OutputImage::eResultImage)][int2(samplePos)] =
        (old_color * pushConst.totalSamples + pixelColor * pushConst.numSamples) / totalSamplesAfter;
  }

#if USE_DLSS_SHADER
  // #DLSS - Storing the GBuffer for the DLSS denoiser (DLSS-only variant; the specular guide targets
  // do not exist in the build for the other denoisers or none).
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss))
  {
    // Combined camera + instance motion. w selects the projection model: surface hits use w=1 (the
    // previous position carries object motion); sky/background uses w=0, i.e. a point at infinity along
    // the view direction, so camera translation cancels and only rotation moves the sky (no far-plane
    // magic). sampleResult.hitPosition holds a world position for surfaces and a view direction for sky.
    //
    // Through clear glass in the Improved transparency mode, depth and motion describe the surface
    // seen through it (primary surface replacement); hitPositionPrev already holds its previous
    // position. The main depth (outDepth) keeps the glass, which picking and overlays rely on.
    float  hitW       = hasSolidHit ? 1.0f : 0.0f;
    float3 guidePos   = sampleResult.hitPosition;
    float  guideDepth = ndcDepth;
    if(sampleResult.guideOutput.psrValid)
    {
      guidePos             = sampleResult.guideOutput.psrPos;
      const float4 psrClip = mul(float4(guidePos, 1.0), pushConst.frameInfo->viewProjMatrix);
      guideDepth           = psrClip.z / psrClip.w;
    }
    float2 motionVec = calculateMotionVector(float4(guidePos, hitW), float4(sampleResult.hitPositionPrev, hitW),
                                             pushConst.frameInfo->prevMVP, pushConst.frameInfo->viewProjMatrix, imageSize);
    outImages[int(OutputImage::eDlssDepth)][int2(samplePos)]           = float4(guideDepth);
    outImages[int(OutputImage::eDlssMotion)][int2(samplePos)]          = float4(motionVec, 0, 0);
    outImages[int(OutputImage::eDlssNormalRoughness)][int2(samplePos)] = sampleResult.guideOutput.normalRoughness;
    // A catcher sample carries the plane's base colour, which is not what the pixel shows: the
    // pixel shows the backdrop. Hand DLSS that instead, so demodulation leaves it the shadow.
    outImages[int(OutputImage::eDlssAlbedo)][int2(samplePos)] =
        sampleResult.catcherHit ? float4(catcherGuideAlbedo, 1.0f) : sampleResult.guideOutput.albedo;
    outImages[int(OutputImage::eDlssSpecAlbedo)][int2(samplePos)] = float4(sampleResult.guideOutput.specularAlbedo.xyz, 1.0f);
    outImages[int(OutputImage::eDlssSpecularHitDist)][int2(samplePos)] = float4(sampleResult.guideOutput.specularHitDist);
    outImages[int(OutputImage::eNrMask)][int2(samplePos)] = float4(sampleResult.guideOutput.nrMask);
  }
#endif  // USE_DLSS_SHADER

#if USE_GUIDE_SHADER
  if(denoiserGuides)
  {
    // The guides of the denoiser of the accumulation are averaged over the samples like the color,
    // so their edges are anti-aliased (and blurred by depth of field) the same way. They have their
    // own sample count: they restart when the denoiser is turned on, while the color goes on. Each
    // denoiser converts them to what it reads.
    const float3 albedo = albedoSum / float(guideCount) + catcherGuideAlbedo;
    const float3 normal = normalSum / float(guideCount);
    const int2   pixel  = int2(samplePos);
    if(firstFrame || pushConst.guideSamples == 0)
    {
      outImages[int(OutputImage::eDenoiserAlbedo)][pixel] = float4(albedo, 1.0f);
      outImages[int(OutputImage::eDenoiserNormal)][pixel] = float4(normal, 1.0f);
    }
    else
    {
      const float weight = float(guideCount) / float(pushConst.guideSamples + guideCount);
      outImages[int(OutputImage::eDenoiserAlbedo)][pixel] =
          lerp(outImages[int(OutputImage::eDenoiserAlbedo)][pixel], float4(albedo, 1.0f), weight);
      outImages[int(OutputImage::eDenoiserNormal)][pixel] =
          lerp(outImages[int(OutputImage::eDenoiserNormal)][pixel], float4(normal, 1.0f), weight);
    }
  }
#endif  // USE_GUIDE_SHADER
}

//-----------------------------------------------------------------------
// The medium the camera is in
//
// A path knows it is inside a volume only by having crossed into one, and a camera ray starts in
// clear air. From a camera inside a fog, the path would take the fog's far wall for its near one:
// no fog in front of the camera, and fog behind the wall. So once per accumulation of a scene with a
// KHR_materials_volume material, the host runs the path tracer's own pipeline with
// ePtProbeCameraMedium (a picked material, CameraMediumMode::eOn, skips the ray: see below), and one thread follows the center camera ray to the nearest surface that
// bounds a medium: met from behind, the camera is inside it. Other surfaces are passed through, so
// an object between the camera and the wall does not hide it. A path is in one medium at a time, so
// the nearest boundary is the only one that counts. Depth of field moves the origin within the
// aperture, which is assumed to stay in the same medium.
//
// It traces and evaluates surfaces exactly as the paths do. Being compiled into the path-tracing
// kernel costs it 1-2% of ray-query throughput (Sponza), most of it for the branch alone: a leaner
// probe (opaque, material factors only) measured the same, so only a pipeline of its own would
// remove it.
//-----------------------------------------------------------------------
static const int CAMERA_MEDIUM_MAX_SURFACES = 32;  // Surfaces passed through before giving up (clear air)

void probeCameraMedium(IRaytracer raytracer)
{
  CameraMedium result = {};

#if GLTF_USE_VOLUME
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  GltfTextureInfo*   texInfos  = pushConst.gltfScene->textureInfos;

  // The user says which medium the camera is in (CameraMediumMode::eOn): no ray to follow, the
  // medium is the picked material's, as makeVolumeMedium reads it at the texture origin.
  if(pushConst.cameraMediumMaterial >= 0)
  {
    const float2 uv[2] = { float2(0), float2(0) };
    MeshState    mesh  = MeshState(float3(0, 0, 1), float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1), uv, true, 0.0F);
    bsdf::Material mat = evaluateMaterial(pushConst.cameraMediumMaterial, mesh, allImages, allSamplers, texInfos, materials);
    const VolumeMedium medium = makeVolumeMedium(mat);
    result.inside             = 1;
    result.absorption         = float3(medium.absorption);
    result.scattering         = float3(medium.scatterCoefficient);
    result.anisotropy         = float(medium.scatterAnisotropy);
    *pushConst.cameraMedium   = result;
    return;
  }

  GltfRenderNode*      renderNodes     = pushConst.gltfScene->renderNodes;
  GltfRenderPrimitive* renderPrimitive = pushConst.gltfScene->renderPrimitives;

  const float2 imageSize      = float2(pushConst.renderSize);
  const bool   isOrthographic = hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneIsOrthographic);
  RayDesc      ray            = getRay(imageSize * 0.5F, float2(0.0F), imageSize, pushConst.frameInfo->projInv,
                                       pushConst.frameInfo->viewInv, isOrthographic);
  uint         seed           = xxhash32(uint3(0, 0, uint(pushConst.frameCount)));

  for(int i = 0; i < CAMERA_MEDIUM_MAX_SURFACES; i++)
  {
    HitPayload payload;
    raytracer.Trace(ray, payload, seed);
    if(payload.hitT == INFINITE)
      break;

    GltfRenderNode      node  = renderNodes[payload.rnodeID];
    GltfRenderPrimitive prim  = renderPrimitive[payload.rprimID];
    float3              barys = float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y);
    HitState hit = getHitState(prim, barys, node.worldToObject, node.objectToWorld, payload.primitiveID, ray.Direction);

    // A boundary the path would cross into a medium through (see the pt.isInside toggle). The mesh
    // bounds the medium, so the material's factors decide, not their textured values at the hit: a
    // texel with no transmission (a logo on glass) is still the medium's wall, and passing it would
    // take the far wall, met from behind, for the camera being inside.
    // Only the transmissions this shader evaluates count, as in evaluateMaterial(): a path cannot
    // cross into a medium through the others.
    const GltfShadeMaterial factors      = materials[max(0, node.materialID)];
    bool                    transmissive = false;
#if GLTF_USE_TRANSMISSION
    transmissive = transmissive || factors.transmissionFactor > 0.0F;
#endif
#if GLTF_USE_DIFFUSE_TRANSMISSION
    transmissive = transmissive || factors.diffuseTransmissionFactor > 0.0F;
#endif
    if(factors.thicknessFactor > 0.0F && transmissive)
    {
      if(!hit.frontFace)
      {
        MeshState mesh = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, !hit.frontFace, 0.0F);
        mesh.baseColorVertexMul = hit.color;
        bsdf::Material mat = evaluateMaterial(max(0, node.materialID), mesh, allImages, allSamplers, texInfos, materials);

        const VolumeMedium medium = makeVolumeMedium(mat);
        result.inside             = 1;
        result.absorption         = float3(medium.absorption);
        result.scattering         = float3(medium.scatterCoefficient);
        result.anisotropy         = float(medium.scatterAnisotropy);
      }
      break;
    }

    // Past this surface: the same ray, from just beyond the hit. The hardware finds the same distance
    // to the same triangle again, so the next float excludes it, with no offset to size.
    ray.TMin = nextFloatUp(payload.hitT);
  }
#endif

  *pushConst.cameraMedium = result;
}

//-----------------------------------------------------------------------
// RAY-QUERY COMPUTE
//-----------------------------------------------------------------------
[shader("compute")]
[numthreads(PT_WORKGROUP_X, PT_WORKGROUP_Y, 1)]
void computeMain(uint3 threadIdx: SV_DispatchThreadID)
{
  RAYQUERY_USE_OPACITY_MICROMAP(computeMain);
  // The render size, not the output image's: OptiX 2x upscale traces only its top-left quarter.
  RayQueryRaytracer raytracer;
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtProbeCameraMedium))
  {
    if(all(threadIdx.xy == 0))
      probeCameraMedium(raytracer);
    return;
  }
  float2 samplePos = (float2)threadIdx.xy;
  processPixel(raytracer, samplePos, (float2)pushConst.renderSize);
}

//-----------------------------------------------------------------------
// RAY GENERATION
//-----------------------------------------------------------------------
[shader("raygeneration")]
void rgenMain()
{
  RAYQUERY_USE_OPACITY_MICROMAP(rgenMain);  // Ray queries here too (e.g. dlssTraceSkipThinGlass)
  TraditionalRaytracer raytracer;
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtProbeCameraMedium))
  {
    if(all(DispatchRaysIndex().xy == 0))
      probeCameraMedium(raytracer);
    return;
  }
  float2 samplePos = (float2)DispatchRaysIndex().xy;
  processPixel(raytracer, samplePos, (float2)pushConst.renderSize);
}

//-----------------------------------------------------------------------
// CLOSEST HIT
//-----------------------------------------------------------------------
[shader("closesthit")]
void rchitMain(inout HitPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
  payload.hitT        = RayTCurrent();
  payload.rprimID     = InstanceID();
  payload.rnodeID     = InstanceIndex();
  payload.primitiveID = PrimitiveIndex();
  payload.bary        = attr.barycentrics;
}

[shader("closesthit")]
void rchitShadow(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
  // When we reach the closest hit for shadow rays, it means we've accepted a hit
  // in rahitShadow due to low transmission. The transmission has already been
  // processed in rahitShadow, so we just ensure it's set to fully occluded.
  payload.totalTransmission = float3(0.0);
}


//-----------------------------------------------------------------------
// MISS
//-----------------------------------------------------------------------
[shader("miss")]
void rmissMain(inout HitPayload payload)
{
  payload.hitT = INFINITE;
}

[shader("miss")]
void rmissShadow(inout ShadowPayload payload)
{
  // When we miss, we've passed through all surfaces along the ray.
  // Keep the accumulated transmission -- don't reset it. totalTransmission already contains
  // the accumulated value from rahitShadow.
}

//-----------------------------------------------------------------------
// INTERSECTION (Any Hit)
//-----------------------------------------------------------------------
[shader("anyhit")]
void rahitMain(inout HitPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
#if USE_VISUALIZE
  // Opacity-micromap debug view: any-hit only runs for "unknown" micro-triangles (OMM-opaque
  // ones are committed by the hardware without any-hit, transparent ones are culled). Flag it and
  // accept the hit so it is colored as unknown; the path breaks at the first hit anyway.
  if(pushConst.frameInfo->visualization == Visualization::eOpacityMicromap)
  {
    payload.ommUnknown = true;
    AcceptHitAndEndSearch();
  }
#endif

  float3 barycentrics = float3(1 - attr.barycentrics.x - attr.barycentrics.y, attr.barycentrics.x, attr.barycentrics.y);

  uint instanceID   = InstanceIndex();
  uint renderPrimID = InstanceID();
  uint triangleID   = PrimitiveIndex();

  // Retrieve the Primitive mesh buffer information
  GltfRenderNode      renderNode = pushConst.gltfScene->renderNodes[instanceID];
  GltfRenderPrimitive renderPrim = pushConst.gltfScene->renderPrimitives[renderPrimID];

  float opacity = getOpacity(renderNode, renderPrim, triangleID, barycentrics);
  if(rand(payload.seed) > opacity)
  {
    IgnoreHit();
  }
}


[shader("anyhit")]
void rahitShadow(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
  float3 barycentrics = float3(1 - attr.barycentrics.x - attr.barycentrics.y, attr.barycentrics.x, attr.barycentrics.y);

  uint instanceID   = InstanceIndex();
  uint renderPrimID = InstanceID();
  uint primitiveID  = PrimitiveIndex();

  // Get the built-in ray tracing variables
  float4x3 worldToObject = WorldToObject4x3();
  float3   worldRayDir   = WorldRayDirection();
  float    hitT          = RayTCurrent();

  // Retrieve the Primitive mesh buffer information
  GltfRenderNode      renderNode = pushConst.gltfScene->renderNodes[instanceID];
  GltfRenderPrimitive renderPrim = pushConst.gltfScene->renderPrimitives[renderPrimID];

  float opacity = getOpacity(renderNode, renderPrim, primitiveID, barycentrics);
  float r       = rand(payload.seed);
  if(r < opacity)
  {
    // Segment length for Beer's law (only used when isInside == true).
    // abs() guards against any-hit invocations arriving out of spatial order, which Vulkan/DXR
    // do not guarantee. This is an approximation; a fully correct version would chain
    // closest-hit traces along the ray instead of accumulating in any-hit.
    float segmentLength = abs(hitT - payload.prevHitT);
    payload.prevHitT    = hitT;  // keep the actual previous hit T, not the segment length

    bool   isInside   = payload.isInside;
    float3 extinction = payload.extinction;
#if USE_CAUSTICS
    const bool blockCasters = payload.blockCasters;
#else
    const bool blockCasters = false;
#endif
    // The segment is travelled in the medium the ray was in before this crossing
    const bool   wasInside     = isInside;
    const float3 wasExtinction = extinction;
    float        lengthScale   = 1.0F;
    const float3 crossing      = getShadowTransmission(renderNode, renderPrim, primitiveID, barycentrics, worldToObject,
                                                       worldRayDir, isInside, extinction, lengthScale, blockCasters);
    payload.totalTransmission *= shadowMediumTransmittance(wasInside, wasExtinction, segmentLength * lengthScale) * crossing;
    payload.isInside   = isInside;
    payload.extinction = extinction;

    if(max(max(payload.totalTransmission.r, payload.totalTransmission.g), payload.totalTransmission.b) <= MIN_TRANSMISSION)
    {
      payload.totalTransmission = float3(0.0);
      AcceptHitAndEndSearch();
    }
  }
  // We want all possible intersections
  IgnoreHit();
}

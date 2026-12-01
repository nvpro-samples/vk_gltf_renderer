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

#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
// Raster runs in a fragment shader, where implicit-LOD .Sample() has valid screen-space
// derivatives and gives correct hardware mipmapping. Opt into that path in getTexture();
// the path tracer (compute/raygen) has no such derivatives and uses explicit mip 0 instead.
#define RASTER_PIPELINE 1
#include "gltf_material_eval.h.slang"
#include "shaderio.h"
#ifdef HAS_DLSS_MOTION
#include "dlss_util.h"  // calculateMotionVector (clip-pos overload) - only when DLAA motion attachment is built in
#endif
#include "get_hit.h.slang"
#include "common.h.slang"

// NVSHADERS are under: https://github.com/nvpro-samples/nvpro_core2/tree/main/nvshaders
#include "nvshaders/functions.h.slang"
#include "nvshaders/hdr_env_sampling.h.slang"
#include "nvshaders/light_contrib.h.slang"

#include "sky_background.h.slang"  // makeSkySunLight
#include "aerial_perspective.h.slang"
#include "gltf_light_ies.h.slang"
#include "bsdf/bsdf_tables.h.slang"   // lookupAlbedos
#include "bsdf/bsdf_ambient.h.slang"  // ambient: the environment's light on the six lobes
#include "nvshaders/ray_utils.h.slang"
#include "nvshaders/sample_blur.h.slang"


// Bindings
// clang-format off
[[vk::push_constant]]                                       ConstantBuffer<RasterPushConstant>  pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]                Texture2D                           allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]                SamplerState                        allSamplers[];
[[vk::binding(BindingPoints::eTexturesHdr, 0)]]             Sampler2D                           texturesHdr[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]            SamplerCube                         texturesCube[];

// Set 1 is SkyBruneton's runtime set -- the scattering LUTs and the atmosphere they were built
// from -- bound for aerial perspective alone. The path tracer binds the same set at index 3 of its
// own layout; a set number belongs to the pipeline, not to the resources, which is why the shared
// header takes them as arguments rather than declaring them.
[[vk::binding(0, 1)]] Sampler2D<float3>                       g_transmittance;
[[vk::binding(1, 1)]] Sampler3D<float4>                       g_scattering;
[[vk::binding(2, 1)]] Sampler3D<float4>                       g_singleMie;
[[vk::binding(3, 1)]] Sampler2D<float3>                       g_irradiance;
[[vk::binding(4, 1)]] ConstantBuffer<SkyAtmosphereParameters> g_atmosphere;
// clang-format on


// Define the vertex attributes that will be provided by the vertex buffer
// Note: In Slang, we use semantic annotations (: POSITION, etc.) to specify
// how these fields map to vertex buffer data
struct VertexInput
{
  [[vk::binding(0)]]
  float3 position : POSITION;  // Vertex position in model space
};

// Define the data that will be interpolated and passed from vertex to fragment shader
// Note: SV_Position is a special semantic in Slang/HLSL for the clip-space position
//
// currClipUnjit/prevClipUnjit are clip-space positions WITHOUT the DLSS sub-pixel jitter.
// They are used in the fragment shader to compute screen-space motion vectors that the
// DLSS network expects (NGX wants un-jittered MVs and de-jitters them itself via
// InJitterOffsetX/Y). When DLAA is disabled `position` and `currClipUnjit` are identical
// because frameInfo.jitter defaults to (0,0). The unjittered fields are only emitted in
// builds that ship the motion attachment (USE_DLSS=ON); USE_DLSS=OFF builds drop them so
// Slang's DCE removes the prevMVP multiply and the extra interpolators.
struct VertexOutput
{
  float4 position : SV_Position;  // Clip space position (jittered when DLAA on) - required
  float3 worldPos;
#ifdef HAS_DLSS_MOTION
  float4 currClipUnjit;  // Current-frame unjittered clip-space position
  float4 prevClipUnjit;  // Previous-frame unjittered clip-space position
#endif
};

// Define the final output of the fragment shader. Color attachments:
//   0 = shaded color (or DLAA input when enabled)
//   1 = render-node ID for silhouette/picking
//   2 = screen-space motion vector ([prev - curr] in normalized 0..1 screen UV) for DLAA -
//       ONLY in USE_DLSS=ON builds. USE_DLSS=OFF binaries drop this attachment entirely so
//       the rasterizer pipeline has 2 color outputs and the rasterizer's Dlss (Kind::SR)
//       instance never allocates a motion image. HAS_DLSS_MOTION is passed by CMake when USE_DLSS=ON.
struct PixelOutput
{
  float4 color : SV_TARGET0;
  float4 selection : SV_TARGET1;
#ifdef HAS_DLSS_MOTION
  float2 motion : SV_TARGET2;
#endif
};


// ---------- Screen-space transmission (KHR_materials_transmission, ibl.glsl:58-114) ----------
//
// `texturesHdr[HDR_OPAQUE_INDEX]` was filled by the rasterizer's first pass with the resolved
// opaque image downsized to OPAQUE_COLOR_SIZE x OPAQUE_COLOR_SIZE plus a full mip chain.
// Roughness drives the mip LOD via `applyIorToRoughness(roughness, ior) * log2(size)`, the same
// mapping the Khronos reference uses.

// The Khronos reference's mapping from roughness to the blur of the screen-space sample (ibl.glsl). It only picks the mip of the
// captured image the refracted ray reads; the BSDF's own transmission lobe takes alpha as it is.
float applyIorToRoughness(float roughness, float ior)
{
  return roughness * clamp(ior * 2.0 - 2.0, 0.0, 1.0);
}

float3 getTransmissionSample(float2 uv, float roughness, float ior)
{
  float framebufferLod = log2(float(OPAQUE_COLOR_SIZE)) * applyIorToRoughness(roughness, ior);
  return texturesHdr[HDR_OPAQUE_INDEX].SampleLevel(uv, framebufferLod).rgb;
}

// The radiance arriving through the surface along the view: the captured opaque image where the view ray, refracted through
// a slab of the material's thickness, leaves it, attenuated by the medium it crossed. The tint of the glass (transmissionColor) is
// the BSDF's: ambient() and shadeLight() apply it.
float3 getIBLVolumeRefraction(float3 n, float3 v, float perceptualRoughness, float3 worldPos, float3x3 modelMatrix3, float ior, float thickness, float3 sigmaT, float dispersion)
{
  // Khronos uses a 4x4 model matrix; we only need column lengths for thickness scaling. We pass
  // a mat3 of the upper-left of objectToWorld which is sufficient.
  // Emulate getVolumeTransmissionRay() inline using mat3.
  // (Keeps signatures simple and avoids passing full mat4.)

  float3 modelScale;
  modelScale.x = length(modelMatrix3[0]);
  modelScale.y = length(modelMatrix3[1]);
  modelScale.z = length(modelMatrix3[2]);

  float3 transmittedLight;
  float  transmissionRayLength = 0.0;

  if(dispersion > 0.0)
  {
    // Per-channel IOR for chromatic dispersion (ibl.glsl:73-95).
    float halfSpread = bsdf::dispersionHalfSpread(ior, dispersion);
    float iors[3]    = { ior - halfSpread, ior, ior + halfSpread };

    [unroll]
    for(int i = 0; i < 3; i++)
    {
      float3 refractionVector = refract(-v, normalize(n), 1.0 / iors[i]);
      float3 transmissionRay  = normalize(refractionVector) * thickness * modelScale;
      transmissionRayLength   = length(transmissionRay);  // overwritten by blue ray; matches reference
      float3 refractedRayExit = worldPos + transmissionRay;

      float4 ndcPos           = mul(float4(refractedRayExit, 1.0), pushConst.frameInfo.viewProjMatrix);
      float2 refractionCoords = ndcPos.xy / max(abs(ndcPos.w), 1e-6);
      refractionCoords        = refractionCoords * 0.5 + 0.5;

      transmittedLight[i] = getTransmissionSample(refractionCoords, perceptualRoughness, iors[i])[i];
    }
  }
  else
  {
    float3 refractionVector = refract(-v, normalize(n), 1.0 / ior);
    float3 transmissionRay  = normalize(refractionVector) * thickness * modelScale;
    transmissionRayLength   = length(transmissionRay);
    float3 refractedRayExit = worldPos + transmissionRay;

    float4 ndcPos           = mul(float4(refractedRayExit, 1.0), pushConst.frameInfo.viewProjMatrix);
    float2 refractionCoords = ndcPos.xy / max(abs(ndcPos.w), 1e-6);
    refractionCoords        = refractionCoords * 0.5 + 0.5;

    transmittedLight = getTransmissionSample(refractionCoords, perceptualRoughness, ior);
  }

  return bsdf::volumeTransmittance(sigmaT, transmissionRayLength) * transmittedLight;
}

// The prefiltered environment as the BSDF's ambient light reads it (shaders/bsdf/bsdf_ambient.h.slang): the Lambert- and the
// GGX-prefiltered cubemaps, in the frame the environment is rotated to and scaled by its intensity. Every sky type goes through them:
// the analytic skies are baked into them by EnvBaker and a loaded HDR fills them on load.
struct RasterEnvironment : bsdf::IEnvironment
{
  SamplerCube diffuseCube;
  SamplerCube glossyCube;
  float4      rotation;  // unit quaternion taking the cubemaps' frame to world
  float       intensity;
  bool        enabled;  // false: no environment, no indirect light (SceneFrameInfoFlags::eSceneUseNoEnvironment)

  float3 diffuse(float3 n)
  {
    if(!enabled)
      return float3(0.0);
    return diffuseCube.SampleLevel(quatRotateInverse(rotation, n), 0.0).rgb * intensity;
  }

  // The GGX prefilter is mip-mapped: the perceptual roughness scales linearly to [0, mipCount - 1].
  float3 glossy(float3 dir, float perceptualRoughness)
  {
    if(!enabled)
      return float3(0.0);
    uint2 size;
    uint  mipCount;
    glossyCube.GetDimensions(0, size.x, size.y, mipCount);
    return glossyCube.SampleLevel(quatRotateInverse(rotation, dir), perceptualRoughness * float(mipCount - 1)).rgb * intensity;
  }
};

// KHR_materials_volume: what Beer's law leaves of the light after `distance` in the material's medium.
float3 slabTransmittance(bsdf::Material m, float distance)
{
  return distance > 0.0 ? bsdf::volumeTransmittance(bsdf::extinctionCoefficient(m.medium), distance) : float3(1.0);
}

// One punctual light: f(V, L) |N.L| of the six lobes, times the light's intensity (singleLightContribution, attenuation in it).
// `m` is thin-walled (the rasterizer reads the thickness and does not refract, see the fragment shader): the reflecting lobes see
// the light where it is, the specular transmission sees it where the light would be after the slab -- shifted by the
// transmission ray, as the Khronos reference does -- and both transmitting lobes lose what the medium absorbs. The attenuations
// are what slabTransmittance gave for each one's path.
float3 shadeLight(bsdf::Material m, bsdf::View v, bsdf::LutAlbedoTable albedoTable, float3 pointToLight, float3 intensity, float3 transmissionRay, float3 btdfAttenuation, float3 dtAttenuation)
{
  if(v.V.z <= 0.0)
    return float3(0.0);
  const float3 L = normalize(pointToLight);
  float3       f = bsdf::evaluateReflection(m, v, L, albedoTable);
  float        pdf;  // the densities belong to the sampler
  if(m.transmission > 0.0)
    f += btdfAttenuation
         * bsdf::lobeValue(m, v, bsdf::kLobeBtdf, v.V, m.core.frame.toLocal(normalize(pointToLight - transmissionRay)), albedoTable, pdf);
  if(m.diffuseTransmission > 0.0)
    f += dtAttenuation * bsdf::lobeValue(m, v, bsdf::kLobeDt, v.V, m.core.frame.toLocal(L), albedoTable, pdf);
  return f * intensity;
}

//------------------------------------------------------------------------------
// Vertex Shader
//
// SV_Position is the UN-JITTERED clip-space position with a post-projection NDC
// shift applied from frameInfo.jitter so the rasterizer samples sub-pixel offsets
// for DLAA. The shift mirrors the standard "translate viewProj in clip-space"
// trick (`clip.xy -= jitter * 2/imageSize * clip.w`)
//
// NOTE: per-object animation/skinning is NOT yet propagated into prevMVP, so
// MVs only reflect camera motion. Animated meshes will still antialias correctly
// from the screen-space MV at the camera level; deferring object-level MVs.
//------------------------------------------------------------------------------
[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
  GltfRenderNode renderNode = pushConst.gltfScene.renderNodes[pushConst.renderNodeID];

  float3 pos = mul(float4(input.position, 1.0), renderNode.objectToWorld).xyz;

  VertexOutput output;
  output.worldPos = pos;

#ifdef HAS_DLSS_MOTION
  // DLSS path: emit unjittered clip-space positions for fragment-side MV calc, then
  // post-multiply by the per-frame jitter shift to produce the rasterizer's sample positions.
  output.currClipUnjit = mul(float4(pos, 1.0), pushConst.frameInfo.viewProjMatrix);
  output.prevClipUnjit = mul(float4(pos, 1.0), pushConst.frameInfo.prevMVP);

  // Apply DLAA sub-pixel jitter as a post-projection clip-space shift. Equivalent to multiplying
  // by `translate(-jitter*(2/imgSize, 2/imgSize, 0)) * viewProj` on the host. When DLAA is
  // disabled at runtime the host writes jitter=(0,0) so output.position == currClipUnjit.
  float4 jittered = output.currClipUnjit;
  jittered.xy -= pushConst.frameInfo.jitter * (2.0 / pushConst.frameInfo.imageSize) * jittered.w;
  output.position = jittered;
#else
  // Non-DLSS build: no jitter, no MV - the standard rasterizer clip-space position is enough.
  output.position = mul(float4(pos, 1.0), pushConst.frameInfo.viewProjMatrix);
#endif

  return output;
}

//------------------------------------------------------------------------------
// Fragment/Pixel Shader
//------------------------------------------------------------------------------
// Pixel-space motion vector shared with the path tracer (dlss_util.h::calculateMotionVector).
// We pass UN-JITTERED clip-space positions before the perspective divide (interpolated across
// the triangle by the rasterizer) so the projective interpolation is correct, then the helper
// performs the /w per fragment. NGX's InMVScaleX/Y stays at 1.0, matching DLSS-RR.
[shader("fragment")]
PixelOutput fragmentMain(VertexOutput input, uint primitiveID: SV_PrimitiveID, float3 baryWeights: SV_Barycentrics)
{
  PixelOutput output;
  output.color.a = 1.0;
#ifdef HAS_DLSS_MOTION
  output.motion = calculateMotionVector(input.currClipUnjit, input.prevClipUnjit, pushConst.frameInfo.imageSize);
#endif

  // Setting up scene info
  GltfShadeMaterial material   = pushConst.gltfScene->materials[pushConst.materialID];      // Buffer of materials
  GltfRenderNode    renderNode = pushConst.gltfScene->renderNodes[pushConst.renderNodeID];  // Buffer of render nodes
  GltfRenderPrimitive renderPrimitive = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];  // Buffer of meshes

  float3 cameraPos =
      float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
  float3 worldRayDirection;
  if(hasFlag(pushConst.frameInfo.flags, SceneFrameInfoFlags::eSceneIsOrthographic))
  {
    worldRayDirection = normalize(mul(float4(0, 0, -1, 0), pushConst.frameInfo.viewInv).xyz);
  }
  else
  {
    worldRayDirection = normalize(input.worldPos - cameraPos);
  }

  HitState hit = getHitState(renderPrimitive, baryWeights, renderNode.worldToObject, renderNode.objectToWorld,
                             primitiveID, worldRayDirection);

  // Evaluate the material at the hit point
  MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, 0.0f);
  mesh.baseColorVertexMul = hit.color;
  bsdf::Material bsdfMat  = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);

  output.color.xyz = bsdfMat.core.baseColor;
  output.color.a   = bsdfMat.core.opacity * (1.0 - bsdfMat.transmission);

  // Write ObjectID for silhouette (0 = no hit, N+1 = render node N); silhouette uses bitmask for selection
  output.selection = float4(asfloat(pushConst.renderNodeID + 1), 0, 0, 0);


  if(pushConst.frameInfo.visualization != Visualization::eRendered)
  {
    float3              vizColor;
    VisualizationResult vizResult = applyVisualization(bsdfMat, hit, pushConst.frameInfo.visualization,
                                                       pushConst.renderPrimID, primitiveID, ommNone(), vizColor);
    if(pushConst.frameInfo.visualization == Visualization::eTextureIsolate)
    {
      TextureIsolateHit isolateHit;
      isolateHit.materialIndex = pushConst.materialID;
      isolateHit.tc            = hit.uv;
      isolateHit.texGrad       = 0.0f;  // implicit derivatives: hardware mipmapping in the fragment shader
      vizResult = applyTextureIsolate(allImages, allSamplers, pushConst.gltfScene->textureInfos, isolateHit,
                                      pushConst.frameInfo.isolate, vizColor);
    }
    if(vizResult == VisualizationResult::eColorOverride)
    {
      output.color.xyz = vizColor;
      output.color.a   = 1.0;
      return output;
    }
  }

  if(material.alphaMode == AlphaMode::eAlphaModeMask)
  {
    if(bsdfMat.core.opacity < material.alphaCutoff)
      discard;
  }

#if GLTF_USE_TRANSMISSION
  // The opaque pass also draws the double-sided transmissive materials (they are in the scene's solid double-sided bucket as well as the
  // blend one). Before the capture exists they have nothing to refract: the second pass draws them, and a surface drawn here would be
  // captured and then seen through itself.
  if(bsdfMat.transmission > 0.0 && pushConst.opaqueColorReady == 0)
    discard;
#endif

#if GLTF_USE_UNLIT
  // KHR_materials_unlit: skip lighting entirely. Match Khronos pbr.frag (color = baseColor + emissive).
  if(material.unlit > 0)
  {
    float finalA = (material.alphaMode == AlphaMode::eAlphaModeBlend) ? bsdfMat.core.opacity : 1.0;
    output.color = float4(bsdfMat.core.baseColor + bsdfMat.core.emissive, finalA);
    return output;
  }
#endif

  const float3 V = -worldRayDirection;

  // The rasterizer cannot measure the path through a medium, so it reads the thickness and treats the surface as a thin wall: the
  // lobes are the thin-walled ones (no refraction), and what the slab does comes from the screen-space sample of the refracted view
  // (below), the shifted light (shadeLight) and Beer's law over the slab's length.
  const float thickness = bsdfMat.thickness;
  bsdfMat.thickness     = 0.0;

  // The lobes of shaders/bsdf, the same functions the path tracer calls, at this view. The environment and the lights below only
  // choose what light arrives; what the surface does with it is the BSDF's.
  float            ggxB;  // the table's B, for the environment light
  const bsdf::View view =
      bsdf::makeView(bsdfMat, V, bsdf::lookupAlbedos(bsdfMat, V, texturesHdr[HDR_LUT_INDEX], texturesHdr[HDR_SHEEN_INDEX], ggxB));
  const bsdf::LutAlbedoTable albedoTable = {texturesHdr[HDR_LUT_INDEX]};  // the diffuse reads the GGX table at the light too

  // Effective IOR for transmission ray and screen-space refraction (path tracer uses ior2/ior1
  // already; we mirror that to keep raster geometry identical).
  const float effectiveIor        = bsdfMat.eta.y / max(bsdfMat.eta.x, 1e-5);
  const float perceptualRoughness = sqrt(bsdfMat.core.alpha.y);

  // Model scale (length of each objectToWorld column) is needed by the volume transmission ray
  // and by the diffuse-transmission thickness scaling. Compute once.
  const float3 modelScale = float3(length(renderNode.objectToWorld[0].xyz), length(renderNode.objectToWorld[1].xyz),
                                   length(renderNode.objectToWorld[2].xyz));

  // World-space thickness for KHR_materials_diffuse_transmission's volume attenuation
  // (`pbr.frag:145`). Hoisted here so it's available to the punctual evaluator regardless of
  // the env mode.
  const float dttThickness = (thickness > 0.0) ? (thickness * (modelScale.x + modelScale.y + modelScale.z) / 3.0) : 0.0;

  // Pre-compute the volume transmission ray (object-space refraction direction * thickness *
  // model scale). Used by both the screen-space sample and the punctual BTDF.
  float3 transmissionRay = float3(0.0);
#if GLTF_USE_TRANSMISSION
  if(bsdfMat.transmission > 0.0 && thickness > 0.0)
  {
    float3 refractionVector = refract(-V, normalize(bsdfMat.core.frame.N), 1.0 / max(effectiveIor, 1e-5));
    transmissionRay         = normalize(refractionVector) * thickness * modelScale;
  }
#endif

  // The prefiltered environment: every sky type goes through the same cubemaps. There used to be a branch with a hardcoded
  // hemispherical ambient plus a punctual sun standing in whenever the environment was not an HDR -- which meant raster sky
  // lighting never matched the path tracer, for any sky. There is now one path and no stand-in.
  RasterEnvironment environment;
  environment.diffuseCube = texturesCube[HDR_DIFFUSE_INDEX];
  environment.glossyCube  = texturesCube[HDR_GLOSSY_INDEX];
  environment.rotation    = pushConst.frameInfo.envRotation;
  environment.intensity   = pushConst.frameInfo.envIntensity;
  environment.enabled     = !hasFlag(pushConst.frameInfo.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment);

  // What arrives through a transmissive surface (KHR_materials_transmission): the captured opaque image the refracted view reads
  // (screen-space transmission, ibl.glsl:58-114), which is independent of the environment, so a transmissive material composes it
  // with no environment too.
  float3 behind = float3(0.0);
#if GLTF_USE_TRANSMISSION
  if(bsdfMat.transmission > 0.0)
  {
    float3x3 m3 = float3x3(renderNode.objectToWorld[0].xyz, renderNode.objectToWorld[1].xyz, renderNode.objectToWorld[2].xyz);
    behind = getIBLVolumeRefraction(bsdfMat.core.frame.N, V, perceptualRoughness, hit.pos, m3, effectiveIor, thickness,
                                    bsdf::extinctionCoefficient(bsdfMat.medium), bsdfMat.dispersion);
  }
#endif

  // Indirect light: the six lobes' split sum over the environment. KHR_materials_scatter needs no separate term: evaluateMaterial()
  // maps it onto the diffuse-transmission / diffuse-reflection lobes for the raster pipeline (the spec's thin-walled approximation of
  // volumetric scattering), so it is in the lobes. Ambient occlusion applies to the indirect light only (matches Khronos pbr.frag).
  float3 contribution = bsdf::ambient(bsdfMat, view, ggxB, environment, behind, slabTransmittance(bsdfMat, dttThickness))
                        * bsdfMat.core.occlusion;

  // Emissive under the clearcoat layer (`pbr.frag:373`).
  contribution += bsdfMat.core.emissive * (1.0 - view.kc);

  // Punctual lights: spec-correct KHR_lights_punctual attenuation via `singleLightContribution`, then the lobes per light.
  // Intensity is computed once per light at the front-surface position; only the transmission lobe gets the shifted light and the
  // slab's absorption (intentional fix vs. `pbr.frag:316`, which recomputes the intensity at the exit).
  // One past the scene's lights when the sky supplies its own sun, matching the path tracer's
  // punctualLightCount(); getSkySunLightRaster() returns it for that last index.
  const float3 btdfAttenuation  = slabTransmittance(bsdfMat, length(transmissionRay));
  const float3 dtAttenuation    = slabTransmittance(bsdfMat, dttThickness);
  const int    rasterLightCount = pushConst.gltfScene.numLights + (pushConst.frameInfo->rendererSunLight != 0 ? 1 : 0);
  const bool transmissive = bsdfMat.diffuseTransmission > 0.0 || bsdfMat.transmission > 0.0;  // as the path tracer's test
  for(int i = 0; i < rasterLightCount; i++)
  {
    GltfLight light =
        (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(pushConst.frameInfo) : pushConst.gltfScene.lights[i];
    applySkySunLight(light, i, pushConst.frameInfo);  // no-op unless this is the marked sun
    // A surface with a transmitting lobe is lit from behind as well (a backlit leaf, a sheet of glass): as in the path tracer, the
    // light is not culled by the shading normal there, and the lobes decide what it does.
    const float3 cullNormal = lightCullNormal(light, hit.pos, bsdfMat.core.frame.N, transmissive);
    LightContrib contrib    = singleLightContribution(light, hit.pos, cullNormal);
    contrib.intensity *= evalIesFactor(pushConst.gltfScene, light, hit.pos);  // EXT_lights_ies
    if(all(contrib.intensity == 0.0))
      continue;

    // contrib.incidentVector points from the light toward the surface (= propagation direction).
    // The transmission lobe wants the unnormalized surface-to-light vector: its length matters for the
    // shift by the transmission ray (`pbr.frag:303`).
    float3 pointToLight;
    if(light.type == LightType::eLightTypeDirectional)
      pointToLight = -contrib.incidentVector;
    else
      pointToLight = -contrib.incidentVector * contrib.distance;

    contribution += shadeLight(bsdfMat, view, albedoTable, pointToLight, contrib.intensity, transmissionRay, btdfAttenuation, dtAttenuation);
  }


  // Final alpha. Khronos pbr.frag writes a=1.0 for opaque/mask and `baseColor.a` for blend, and
  // relies on the screen-space transmission sample to make transmissive surfaces see-through: the
  // fragment color already contains the refracted backdrop, so alpha stays at the authored opacity.
  float finalAlpha = 1.0;
  if(material.alphaMode == AlphaMode::eAlphaModeBlend)
    finalAlpha = bsdfMat.core.opacity;

  // Aerial perspective: the air between the eye and this fragment. The same function the path
  // tracer calls, on the same inputs, so the two paths' haze cannot drift. Unshadowed -- the
  // rasterizer has no acceleration structure, so it cannot ask whether the sun is visible from a
  // point in the air; light shafts are a path-tracer capability and a phase of their own.
  if(hasAerialPerspective(pushConst.frameInfo))
  {
    const float3 eye =
        float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
    contribution = applyAerialPerspective(contribution, hit.pos, eye, pushConst.frameInfo, g_atmosphere, g_transmittance, g_irradiance);
  }

  output.color = float4(contribution, finalAlpha);


  return output;
}

//------------------------------------------------------------------------------
// Wireframe Shader
// Return a constant color for wireframe rendering. Selection/motion are zero - the
// wireframe pass is a visual debug overlay and doesn't participate in DLAA.
[shader("fragment")]
PixelOutput fragmentWireframeMain(VertexOutput input)
{
  PixelOutput output;
  output.color     = float4(0.4, 0.01, 0.01, 1);
  output.selection = float4(0.0);
#ifdef HAS_DLSS_MOTION
  output.motion = float2(0.0);
#endif
  return output;
}

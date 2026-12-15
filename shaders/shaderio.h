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

#ifndef HOST_DEVICE_H
#define HOST_DEVICE_H

#include "nvshaders/slang_types.h"
#include "sky_omi_shaderio.h.slang"
// Bruneton atmosphere parameters. Its own header rather than part of this bundle: only the sky
// subsystem needs it, and it carries an upstream BSD-3 notice that should stay with its content.
#include "sky_bruneton_io.h.slang"
#include "gltf_scene_io.h.slang"
#include "nvshaders/hdr_io.h.slang"

NAMESPACE_SHADERIO_BEGIN()

#define WORKGROUP_SIZE 16
// The ray-query path tracer's workgroup (computeMain), apart from WORKGROUP_SIZE because its size
// steers how the compiler budgets registers for that one large kernel. At 16x16 (256 threads) the
// kernel with the DLSS guides got 202 registers and 8 warps per SM; at 128 threads or fewer, 168
// registers with a small spill and 12 warps -- ~25% faster path tracing with DLSS, ~6-18% without
// (RTX PRO 4500 Blackwell). The shape among those barely matters; 8x8 keeps rays coherent.
#define PT_WORKGROUP_X 8
#define PT_WORKGROUP_Y 8
#define SILHOUETTE_WORKGROUP_SIZE 16


// Indices into `texturesCube[]` (eTexturesCube binding).
#define HDR_DIFFUSE_INDEX 0  // Lambert-prefiltered HDR environment cubemap
#define HDR_GLOSSY_INDEX 1   // GGX-prefiltered HDR environment cubemap

// Indices into `texturesHdr[]` (eTexturesHdr binding). Grouped here because they are all 2D
// Sampler2D slots consumed together at shade time for IBL + KHR_materials_transmission.
#define HDR_IMAGE_INDEX 0    // Lat-long HDR environment image
#define HDR_LUT_INDEX 1      // GGX split-sum BRDF LUT (hdr_integrate_brdf)
#define HDR_SHEEN_INDEX 2    // Charlie sheen directional-albedo LUT (hdr_charlie_brdf_lut)
#define HDR_OPAQUE_INDEX 3   // Raster-only opaque-pass color capture (screen-space transmission)
#define HDR_TEXTURE_COUNT 4  // Count for descriptor binding

// Environment types.
//
// Values are explicit and appended, never reordered: `envSystem` is persisted as a raw integer in
// the .ini and is part of the command-line and MCP surface, so inserting a value would silently
// remap every existing user's setting. The UI shows them in a different, more readable order
// through an explicit label/value table rather than a positional combo string.
enum class EnvSystem
{
  eSky      = 0,  // Procedural physical sky
  eHdr      = 1,  // Lat-long HDR image
  eNone     = 2,  // No environment: no sky/HDR lighting or background (black backdrop)
  ePlain    = 3,  // OMI_environment_sky `plain`: one authored solid color
  eGradient = 4,  // OMI_environment_sky `gradient`: authored bottom/horizon/top bands + sun
};

// Output image types
enum OutputImage
{
  eResultImage = 0,      // Output image (RGBA32)
  eSelectImage,          // Selection image (R32)
  eDlssAlbedo = 2,       // Diffuse albedo (RGBA8)
  eDlssSpecAlbedo,       // Specular albedo (RGBA32)
  eDlssNormalRoughness,  // Normal and roughness (RGBA32)
  eDlssMotion,           // Motion (RGBA32)
  eDlssDepth,            // Depth (R32)
  eDlssSpecularHitDist,  // Specular hit distance (R16F)
  eNrMask,               // NR per-material control mask (RGBA16F)
  eDenoiserAlbedo = 2,   // Accumulated albedo guide of the denoiser of the accumulation (RGBA32)
  eDenoiserNormal = 3,   // Accumulated world-space normal guide (RGBA32). Both alias DLSS slots: the
                         // images of the denoiser on (OptiX or OIDN) are bound there, never with DLSS
};

// Binding points for descriptors
enum BindingPoints
{
  eTlas = 0,      // Top level acceleration structure
  eOutImages,     // Output image (RGBA32); eSelectImage slot = ObjectID in .r (R32_SFLOAT)
  eOutDepth,      // Scene depth output (D32_SFLOAT as r32f storage image)
  eTextures,      // glTF material images (bindless SAMPLED_IMAGE array; indexed by GltfTextureInfo.index)
  eTexturesCube,  // Prefiltered HDR env cubemaps (HDR_DIFFUSE_INDEX, HDR_GLOSSY_INDEX)
  eTexturesHdr,   // 2D IBL/transmission textures (HDR_{IMAGE,LUT,SHEEN,OPAQUE}_INDEX)
  eSamplers,      // glTF samplers (bindless SAMPLER array; indexed by GltfTextureInfo.samplerIndex, slot 0 = default)
};

// Fixed resolution of the opaque-pass color capture used for screen-space transmission.
// Matches the Khronos reference (1024x1024). Square so the LOD = log2(size) is unambiguous.
#define OPAQUE_COLOR_SIZE 1024

enum OptixBindingPoints
{
  eInRgba = 0,  // Incoming image (RGBA32)
  eInAlbedo,    // Incoming accumulated albedo guide (RGBA32)
  eInNormal,    // Incoming accumulated world-space normal guide (RGBA32)
  eOutRgba,     // Outgoing image in buffer
  eOutAlbedo,   // Outgoing albedo in buffer
  eOutNormal,   // Outgoing normal in buffer
};

// DLSS hand-off (denoiser_handoff.slang): storage images, in VK_IMAGE_LAYOUT_GENERAL
enum DenoiserHandoffBindings
{
  eHandoffDlss,      // In: DLSS's image, kept from frame 0 (RGBA32F)
  eHandoffDenoised,  // In: the accumulation denoiser's image (RGBA32F)
  eHandoffOut,       // Out: the image shown (RGBA16F)
};

// Binding points for descriptors
enum SilhouetteBindings
{
  eObjectID,          // In: the object ID image (R32_UINT)
  eRGBAIImage,        // Out: the output image
  eSelectionBitMask,  // In: storage buffer of uint32_t (one bit per render node)
};

enum Visualization
{
  eRendered,
  eBaseColor,
  eMetallic,
  eRoughness,
  eNormalShading,
  eNormalGeometric,
  eTangent,
  eBitangent,
  eEmissive,
  eOpacity,
  eTexCoord0,
  eTexCoord1,
  eClay,
  eTriangleID,
  eFaceOrientation,
  // Khronos glTF-Sample-Renderer DEBUG_* parity (subset — only the modes that map to fields
  // already populated in bsdf::Material; otherwise we render the base color as a fallback).
  eOcclusion,
  eClearcoatFactor,
  eClearcoatRoughness,
  eClearcoatNormal,
  eSheenColor,
  eSheenRoughness,
  eSpecularFactor,
  eSpecularColor,
  eTransmissionFactor,
  eIridescenceFactor,
  eIridescenceThickness,
  eAnisotropyStrength,
  eDiffuseTransmissionFactor,
  eDiffuseTransmissionColor,
  eOpacityMicromap,
  // One material texture, raw and unlit, picked with the eye button in the Inspector. Set by the
  // host together with SceneFrameInfo::isolate*; applyTextureIsolate() draws it.
  eTextureIsolate,
};


// Bit flags for SceneFrameInfo::flags
enum SceneFrameInfoFlags
{
  eSceneIsOrthographic             = 1 << 0,
  eSceneUseSolidBackground         = 1 << 1,
  eSceneUseHdrEnvironment          = 1 << 2,
  eSceneUseInfinitePlane           = 1 << 3,
  eSceneInfinitePlaneShadowCatcher = 1 << 4,
  eSceneUseNoEnvironment           = 1 << 5,  // No sky/HDR environment lighting or background
};

// Camera info
// The solar disk the Bruneton bake leaves out of its image, written by that bake and read by the
// background passes. Kept out of SceneFrameInfo's own storage because the value is produced on the
// GPU -- the transmittance toward the sun comes from the atmosphere LUTs -- and the host never
// learns it. See publishSunDisk() in shaders/env_bake.slang.
struct SkySunDisk
{
  float3 radiance;          // already in the baked image's units
  float  cosAngularRadius;  // cos of the sun's angular radius; the disk test is a dot product
  float  angularRadius;     // radians. Stored rather than derived so no one pays an acos per ray
  // Cosine of the zenith angle at which the ground starts, for the observer the sky was baked
  // from. Rays below it end on the planet, so the sun is behind it and must not be drawn.
  float horizonMu;
  // Distance of that observer from the planet's centre, in km. A per-ray evaluation of the sky has
  // to stand exactly where the bake stood -- see sky_bruneton_radiance.h.slang.
  float observerRadius;
  float _pad;
};

// The texture Visualization::eTextureIsolate shows: a material and the GltfTextureInfo slot (an index
// into textureInfos; 0 = none) it binds the texture through. Every other surface is drawn grey.
// `channel` is 0 for RGB, then 1..4 for R, G, B, A. `srgb` is set for color data (base color, emissive,
// ...) so it is shown the way it is authored; data textures stay raw.
struct TextureIsolate
{
  int material = -1;
  int texInfo  = 0;
  int channel  = 0;
  int srgb     = 0;
};

struct SceneFrameInfo
{
  float4x4 viewMatrix;      // View matrix
  float4x4 projInv;         // Inverse projection matrix
  float4x4 viewInv;         // Inverse view matrix
  float4x4 viewProjMatrix;  // View-projection matrix (P*V)
  float4x4 prevMVP;         // Previous view-projection matrix
  float2   jitter;          // DLSS sub-pixel jitter in pixel units, range [-0.5, +0.5]
  float2   imageSize;       // Render extent in pixels (W,H)
  int      flags = 0;       // Bit flags: see SceneFrameInfoFlags
  float4 envRotation;  // Environment orientation: unit quaternion (x, y, z, w), environment frame -> world. Lookups use quatRotateInverse(envRotation, worldDir)
  float         envBlur;             // Level of blur for the environment map (0.0: no blur, 1.0: full blur)
  float         envIntensity = 1.f;  // Environment intensity
  float3        backgroundColor;     // Background color when using solid background
  Visualization visualization          = Visualization::eRendered;  // Visualization mode
  float         infinitePlaneDistance  = 0;
  float3        infinitePlaneBaseColor = float3(0.5, 0.5, 0.5);  // Default gray color
  float         infinitePlaneMetallic  = 0.0;                    // Default non-metallic
  float         infinitePlaneRoughness = 1.0;                    // Overwritten each frame; matches Settings' default

  // Background field for the authored sky types. This is what a camera ray -- and a ray leaving a
  // mirror -- sees, and it is evaluated analytically per ray rather than read from the baked
  // lat-long: the bake is the *lighting* field and deliberately has no sun in it. Ignored unless
  // `envSkyType` names an authored type.
  //
  // The solar disk for the physical sky, or null for every other environment -- which is also how
  // a background pass knows whether to draw one. `sunDirection` is the world-space direction the
  // bake used, so the disk lands on the aureole the bake drew around it.
  SkySunDisk* sunDisk      = nullptr;
  float3      sunDirection = {0.0F, 1.0F, 0.0F};
  // 1 when the renderer supplies the sun as a light of its own: the sky has one and the scene
  // carries no marked sun light. It is not a glTF node -- nothing to save, nothing to undo, and no
  // scene edit as a side effect of picking an environment.
  int rendererSunLight = 0;
  // Index into the scene's punctual lights of the light the sky's sun *is*, or -1. Set only for a
  // light the scene marks as the sky's sun (gltf_environment_sky.hpp): that one is driven by the
  // sky, every other light is used exactly as authored.
  int sunLightIndex = -1;

  // `envSkyType` is a SkyType, or -1 when the environment is not an authored sky (a loaded HDR,
  // the procedural sky, or none) and the existing background paths apply instead.
  int              envSkyType = -1;
  SkyOmiParameters skyOmi;

  // Aerial perspective -- the air between the camera and a surface. Physical sky only; the gate
  // is `sunDisk != nullptr`, the same one the solar disk uses, so there is no second flag to
  // keep in step with the first. See shaders/aerial_perspective.h.slang.
  //
  // The scale is a *distance* multiplier on top of glTF's metre rather than an opacity: 2.0 says
  // the scene is twice as big, which stays inside the model. 0 switches the term off.
  //
  // **Appended, not inserted.** These two first went in beside `envSkyType`, where the host and
  // Slang disagreed about the resulting layout and every field read back as garbage -- silently,
  // because a wrong float is still a float. Nothing in this struct may be inserted into; new
  // fields go on the end.
  float aerialPerspectiveScale = 1.0F;
  // Aerial perspective's eye, in km above the planet surface. Not the bake's observer: that one is
  // fixed, while this follows the camera -- see GltfRenderer::aerialPerspectiveEyeAltitudeKm(). The
  // bake's is SkySunDisk::observerRadius.
  float observerAltitudeKm = 0.3F;

  // Illuminance of the gradient sky's sun, before `envIntensity`. Unused by every other
  // environment: the physical sky's sun is measured by the bake and read from `sunDisk`, and no
  // other sky has one.
  //
  // It is computed on the host rather than in makeSkySunLight() because the gradient sky's sun has
  // no radiance to convert -- `sunColor` says what the disk is drawn in, not how bright it is --
  // so the number comes from integrating the dome it sits under. See
  // GltfRenderer::gradientSunIlluminance(). (Appended, per the note above.)
  float3 skySunIlluminance = {0.0F, 0.0F, 0.0F};

  // Resolution of the environment's alias table -- HdrIbl::getSamplingGrid() -- which a baked sky
  // builds coarser than its image. environmentSample() needs it to turn an alias entry back into a
  // direction; the image's own size would be wrong. Two scalars rather than a uint2, so the host and
  // Slang cannot disagree about alignment after the float3 above. (Appended, per the note above.)
  uint envSamplingGridWidth  = 1;
  uint envSamplingGridHeight = 1;

  // Visualization::eTextureIsolate: which texture to show. (Appended, per the note above.)
  TextureIsolate isolate;
};

enum PathtracerFlags
{
  ePtUseDlss            = 1 << 0,
  ePtFirstFrame         = 1 << 2,
  ePtShadowTransmission = 1 << 3,  // Biased: shadow rays pass straight through transmissive surfaces
  ePtDenoiserGuides     = 1 << 4,  // Accumulate the albedo/normal guides (eDenoiserAlbedo, eDenoiserNormal)
  ePtProbeCameraMedium  = 1 << 5,  // Trace nothing but the camera's medium, into PathtracePushConstant::cameraMedium
};

// The participating medium the camera is in, for every camera path to start in. Written once per
// accumulation by the path tracer's own pipeline (ePtProbeCameraMedium, probeCameraMedium()).
struct CameraMedium
{
  float3 absorption;  // sigma_a, when `inside`
  int    inside;      // The camera is inside a KHR_materials_volume medium
  float3 scattering;  // sigma_s
  float  anisotropy;  // Henyey-Greenstein g
};


// Beta caustics (USE_CAUSTICS): one slot of the photon map, the place a photon that followed
// casters landed. A slot with no flux (0) is empty. 20 bytes: the scalar layout of the shaders is
// what makes it so (compile_slang's -force-glsl-scalar-layout). See docs/caustics.md.
struct CausticPhoton
{
  float3 position  = {0.0F, 0.0F, 0.0F};
  uint   flux      = 0;  // The power it carries, times the photons the frame traced: 8-bit RGB and a shared exponent
  uint   direction = 0;  // The way it travelled, octahedral
};

// Beta caustics (USE_CAUSTICS): a sphere the photons aim at, around a cluster of the casters, and how many of the
// photons it gets (a weight: relative to the other spheres').
#define CAUSTIC_MAX_CASTERS 16
struct CausticSphere
{
  float3 center = {0.0F, 0.0F, 0.0F};
  float  radius = 0.0F;
  float  weight = 1.0F;
};

// Beta caustics (USE_CAUSTICS): what the light-tracing pass needs. Written by the host once per
// frame and read through PathtracePushConstant::caustics, so the push constant grows by one pointer.
// See docs/caustics.md.
struct CausticParams
{
  CausticSphere casters[CAUSTIC_MAX_CASTERS];  // Around clusters of the smooth casters (glass, polished metal): photons aim at them
  uint casterCount = 0;
  float3 sceneCenter = {0.0F, 0.0F, 0.0F};  // Bounding sphere of the whole scene: where a photon from the sky or the sun starts
  float sceneRadius = 0.0F;
  uint* splats      = nullptr;  // 3 floats (as uints, for the atomic add) per pixel: this frame's photon estimate
  uint  photonCount = 0;        // Photons traced this frame
  uint photonFirst = 0;  // Emission index of this frame's first photon: the sequence goes on for as long as the app runs

  // The photon map: this frame's photons that landed, and a grid over them built by a counting sort: the
  // photons ordered by hash cell, so that a cell's photons are contiguous. Nothing outlives the frame, so
  // there is nothing to keep valid. Null photons: there is no map, and only the camera's primary receivers
  // are covered (by the splats).
  CausticPhoton* photons    = nullptr;  // One slot per photon of the frame, in emission order
  CausticPhoton* sorted     = nullptr;  // The ones that landed, by hash cell
  uint*          cellStarts = nullptr;  // Hash cells + 1 entries: where each cell's photons start in `sorted`, the
                                        // last the count; after them, one running total per block of 256 cells
  uint  mapSlots     = 0;               // Slots of `photons`: the photons of the frame beyond them are not kept
  uint  cellMask     = 0;               // Hash cells - 1 (a power of two minus one)
  float cellSize     = 1.0F;            // Of the grid, in world units
  float gatherPixels = 0.0F;            // Radius of a gather in pixels of the camera at the receiver, this frame
  float gatherWorld  = 0.0F;            // ...and at most this, in world units: both shrink as the accumulation grows
  uint  gatherMax    = 0;               // Where more photons are in the disk, the disk shrinks to hold this many
};

// Shadow catcher (eSceneInfinitePlaneShadowCatcher): what one pixel accumulates for the ratio
// estimator. The catcher keeps only what the scene does to the light reaching the ground, so the
// path tracer builds two estimates of the ground's direct illumination -- one shadowed by the
// scene, one not -- and processPixel divides the accumulated pair per channel. Numerator and
// denominator have to be accumulated before they are divided, which is why none of this fits in
// the result image. Allocated only while the catcher is on, one entry per pixel of the traced
// region, read through PathtracePushConstant::shadowCatcher. See docs/shadow_catcher.md.
//
// Two of these words are written by the path itself, once per sample that lands on the catcher
// (handleShadowCatcher), and the other two once per frame by processPixel -- which is why they are
// float4 and not float3 + float: a sample on the hot path then touches exactly two 16-byte words.
// Carrying the same values back through PathTracerState instead was measured at twice the cost:
// ten floats live across every Trace() of the bounce loop weigh more on this megakernel than the
// traffic does.
//
// They are sums, not running averages. The sample counts in the spare `w` say what each holds, and
// the ratio divides by none of them: the count cancels between numerator and denominator.
struct ShadowCatcherPixel
{
  // Written per sample, on the path
  float4 visible = {0.0F, 0.0F, 0.0F, 0.0F};    // rgb: summed illumination of the catcher as the scene shadows it
                                                // a:   samples that landed on the catcher (its coverage)
  float4 reference = {0.0F, 0.0F, 0.0F, 0.0F};  // rgb: the same with nothing in the way
                                                // a:   unused; the pair is written as two 16-byte words

  // Written per frame, by processPixel
  float4 background = {0.0F, 0.0F, 0.0F, 0.0F};  // rgb: summed camera-visible background behind the catcher
                                                 // a:   samples every sum above holds
  float4 radiance = {0.0F, 0.0F, 0.0F, 0.0F};    // rgb: accumulated path radiance of everything but that
                                                 // background; a: the accumulated coverage of solid surfaces
};

// Push constant
struct PathtracePushConstant
{
  int             maxDepth              = 5;     // Maximum depth of the ray
  int             frameCount            = 0;     // Frame number
  float           fireflyClampThreshold = 0.f;   // Firefly clamp threshold, 0 = off
  float           texGradScale          = 0.f;   // Ray-footprint gradient scale
  int             numSamples            = 1;     // Number of samples per pixel per frame
  int             totalSamples          = 0;     // Total samples accumulated so far
  float           focalDistance         = 0.0f;  // Focal distance for depth of field
  float           aperture              = 0.0f;  // Aperture for depth of field
  int             flags                 = 0;     // Bit flags: see PathtracerFlags
  float           pixelAngle            = 0.0f;  // Angular size of one pixel (radians) for ray-cone footprint LOD
  int             seed                  = 0;     // Random sequence: another value gives independent noise
  int             guideSamples          = 0;     // Samples in the denoiser guides (0: replace them)
  int             cameraMediumMaterial  = -1;  // Camera medium probe: the volume material the user picked, -1 to probe
  int             pad0                  = 0;   // Keeps the float2 below 8-byte aligned
  float2          mouseCoord            = {0, 0};  // Mouse coordinates (use for debug)
  uint2           renderSize = {0, 0};          // Traced region: smaller than the output images under OptiX 2x upscale
  SceneFrameInfo* frameInfo;                    // Camera info (incl. SceneFrameInfo::jitter when DLSS is active)
  GltfScene*      gltfScene;                    // GLTF scene
  float4x4*       prevRenderNodeObjectToWorld;  // #DLSS instance motion: previous-frame objectToWorld per render node
  CameraMedium*   cameraMedium;                 // The medium camera paths start in; null when the scene has none
  CausticParams*  caustics;                     // Beta caustics (see CausticParams); null when off
  ShadowCatcherPixel* shadowCatcher;                // Shadow catcher accumulation, one entry per pixel; null when off
};

// OptiX: copy of the images to the linear buffers it reads (optix_image_to_buffer.slang)
struct OptixCopyPushConstant
{
  uint2           imageSize;  // Input (render) size
  SceneFrameInfo* frameInfo;  // View matrix: the guide normal is converted to camera space
};

// Push constant
struct RasterPushConstant
{
  int             materialID       = 0;       // Material used by the rendering instance
  int             renderNodeID     = 0;       // Node used by the rendering instance
  int             renderPrimID     = 0;       // Primitive used by the rendering instance
  int             opaqueColorReady = 0;       // 1 = transmission framebuffer ready (mip chain valid)
  float2          mouseCoord       = {0, 0};  // Mouse coordinates (use for debug)
  SceneFrameInfo* frameInfo;                  // Camera info (incl. viewProjMatrix, prevMVP, jitter)
  GltfScene*      gltfScene;                  // GLTF scene
};


// Background pass for authored skies (rasterizer). The sky parameters ride in SceneFrameInfo
// rather than in the push constant: SkyOmiParameters plus a 4x4 matrix would exceed the 128-byte
// push-constant size Vulkan guarantees, and the frame info already carries them for the path
// tracer, so both paths read the same numbers from the same place.
enum SkyBackgroundBindings
{
  eSkyBackgroundOutImage = 0,
};

// What the rasterizer's background pass should do with the pixel it owns.
enum SkyBackgroundMode
{
  eSkyBackgroundAuthored = 0,  // Write the authored sky's radiance (plain, gradient)
  eSkyBackgroundSunDisk  = 1,  // Add the solar disk on top of a backdrop already drawn
};

struct SkyBackgroundPushConstant
{
  SceneFrameInfo* frameInfo;  // Sky type + parameters + intensity/rotation, and the camera
  int             mode;       // SkyBackgroundMode
  int             _pad[3];
};

struct DenoiserHandoffPushConstant
{
  float weight = 0.0F;  // Share of the denoised image (handoffWeight)
};

struct SilhouettePushConstant
{
  float3 color;
  uint   selectionBitMaskWordCount;  // Number of uint32 words in selection bitmask (for bounds check)
};

NAMESPACE_SHADERIO_END()

#endif  // HOST_DEVICE_H

/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// Creates and manages Vulkan GPU resources for rendering a glTF scene.
// Uploads geometry buffers (vertices, indices), loads and creates texture
// images, builds scene-data buffers (materials, instances, render nodes),
// and maintains descriptor sets. Handles resource updates for animations.
//

#include <algorithm>
#include <volk.h>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <span>


#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "gltf_scene_editor.hpp"          // SceneEditor::canReloadImageInPlace
#include "shaders/gltf_scene_io.h.slang"  // Shared between host and device (local fork)

#include "nvutils/file_mapping.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include "nvvk/debug_util.hpp"
#include "nvvk/mipmaps.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/default_structs.hpp"
#include "nvvk/mipmaps.hpp"

#include "gltf_scene_vk.hpp"
#include "gltf_scene_loading.hpp"
#include "load_progress.hpp"
#include "gltf_scene_animation.hpp"
#include "gltf_image_loader.hpp"
#include "ies_profile.hpp"
#include "staging_config.hpp"
#include "tinygltf_utils.hpp"
#include "nvutils/parallel_work.hpp"
#include "nvvk/helpers.hpp"

namespace nvvkgltf {
namespace {

// After images are decoded for upload, mirror width/height into tinygltf::Image for UI/tools (same
// path as loadFromMemory: DDS, KTX, WebP, stb, etc.).
void syncTinyGltfImageDimensionsFromLoadedImages(tinygltf::Model& model, const std::vector<SceneVk::SceneImage>& images)
{
  if(model.images.size() != images.size())
    return;
  for(size_t i = 0; i < model.images.size(); ++i)
  {
    const VkExtent2D& ext = images[i].size;
    if(ext.width > 0 && ext.height > 0)
    {
      model.images[i].width  = static_cast<int>(ext.width);
      model.images[i].height = static_cast<int>(ext.height);
    }
  }
}

}  // namespace
}  // namespace nvvkgltf

// GPU memory category names for scene resources
namespace {
constexpr std::string_view kMemCategoryGeometry  = "Geometry";
constexpr std::string_view kMemCategorySceneData = "SceneData";
constexpr std::string_view kMemCategoryImages    = "Images";

// Gets the friendly name of a TinyGLTF image for logs and UIs.
std::string getImageName(const tinygltf::Image& img, size_t index)
{
  if(!img.uri.empty())
  {
    return img.uri;
  }

  if(!img.name.empty())
  {
    return img.name;
  }

  return "Embedded image " + std::to_string(index);
}

// Resolves disk path of a tinygltf::Image from its URI; returns an empty path
// if the image is embedded instead.
std::filesystem::path resolveImagePath(const std::filesystem::path& basedir, const tinygltf::Image& img)
{
  if(img.uri.empty())
  {
    return {};
  }

  // UTF-8; TinyGlTF uses `char` instead of `char8_t`. `decodePathFromUri` reverses the encoding
  // applied by `encodePathAsUri` (and any %20 / %HH the source .gltf itself used).
  const std::string uriDecoded = tinygltf::utils::decodePathFromUri(img.uri);
  return basedir / nvutils::pathFromUtf8(uriDecoded);
}

// Returns the Y-axis dimension of the format's texel block (in texels): 1 for
// uncompressed formats, 4 for BC/ETC/EAC block-compressed formats, and the ASTC
// block height for VK_FORMAT_ASTC_*x*_*_BLOCK (4, 5, 6, 8, 10 or 12). Used to
// keep row-strip uploads on block boundaries; see `uploadMipLevel` in
// `SceneVk::createImage`.
uint32_t getFormatBlockHeight(VkFormat format)
{
  switch(format)
  {
    // BC1..BC7 -- all 4x4.
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
    // ETC2 / EAC -- all 4x4.
    case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
    case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
    case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
    case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
    case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
    case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
    case VK_FORMAT_EAC_R11_UNORM_BLOCK:
    case VK_FORMAT_EAC_R11_SNORM_BLOCK:
    case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
    case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
    // ASTC with block height 4.
    case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
    case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
    case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
    case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
      return 4;
    // ASTC with block height 5.
    case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
    case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
    case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
    case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
    case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
    case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
    case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
    case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
      return 5;
    // ASTC with block height 6.
    case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
    case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
    case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
    case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
    case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
    case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
      return 6;
    // ASTC with block height 8.
    case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
    case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
    case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
    case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
      return 8;
    // ASTC with block height 10.
    case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
    case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
    case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
    case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
      return 10;
    // ASTC with block height 12.
    case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
    case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
      return 12;
    default:
      return 1;
  }
}

// Gets the size in bytes of the compressed data of a tinygltf::Image.
size_t getImageByteSize(const tinygltf::Model& model, const tinygltf::Image& img, const std::filesystem::path& diskPath)
{
  // This needs to match the order of preference in loadImage, in case of ambiguity.
  if(img.bufferView >= 0)
  {
    return model.bufferViews[img.bufferView].byteLength;
  }

  if(!img.image.empty())
  {
    return img.image.size();
  }

  std::error_code ec;
  auto            size = std::filesystem::file_size(diskPath, ec);
  return ec ? 0 : size;
}


}  // namespace

//--------------------------------------------------------------------------------------------------
// Forward declaration
std::vector<shaderio::GltfLight> getShaderLights(const std::vector<nvvkgltf::RenderLight>& rlights,
                                                 const std::vector<tinygltf::Light>&       gltfLights);

//--------------------------------------------------------------------------------------------------
// SceneVk implementation grouped by work area:
//   1. Init / Deinit  - allocator setup and teardown
//   2. Create         - full or partial resource creation (create, createGeometry, buffers, textures)
//   3. Sync / Upload  - push scene data to GPU (syncFromScene, upload*)
//   4. Destroy        - release geometry or all resources (destroyGeometry, destroy)
//--------------------------------------------------------------------------------------------------

//========== Init / Deinit ==========

//--------------------------------------------------------------------------------------------------
// Initialize the Vulkan scene with allocator and sampler pool. Must be called before create().
void nvvkgltf::SceneVk::init(nvvk::ResourceAllocator* alloc, nvvk::SamplerPool* samplerPool)
{
  assert(!m_alloc);

  m_device         = alloc->getDevice();
  m_physicalDevice = alloc->getPhysicalDevice();
  m_alloc          = alloc;
  m_samplerPool    = samplerPool;
  m_memoryTracker.init(alloc);
  m_sceneOmm.init(alloc);
}

//--------------------------------------------------------------------------------------------------
// Tear down allocator reference and release all resources. Idempotent if already deinit.
void nvvkgltf::SceneVk::destroyBufferDeferred(nvvk::Buffer& buf)
{
  if(buf.buffer == VK_NULL_HANDLE)
    return;

  nvvk::Buffer             oldBuf  = buf;
  nvvk::ResourceAllocator* alloc   = m_alloc;
  GpuMemoryTracker*        tracker = &m_memoryTracker;
  auto                     cleanup = [=]() mutable {
    tracker->untrack(kMemCategorySceneData, oldBuf.allocation);
    alloc->destroyBuffer(oldBuf);
  };
  buf = {};

  if(m_deferredFree)
  {
    m_deferredFree(std::move(cleanup));
  }
  else
  {
    if(m_graphicsQueue)
      vkQueueWaitIdle(m_graphicsQueue);
    cleanup();
  }
}

//--------------------------------------------------------------------------------------------------
// Destroy a GPU image after the current in-flight frames are done. Used by syncTextureTail's shrink,
// where a removed image's view may still be referenced by a now-unused descriptor slot. Mirrors
// destroyBufferDeferred: defers via m_deferredFree, or falls back to a graphics-queue wait.
void nvvkgltf::SceneVk::destroyImageDeferred(nvvk::Image& image)
{
  if(image.image == VK_NULL_HANDLE)
    return;

  nvvk::Image              oldImage = image;
  nvvk::ResourceAllocator* alloc    = m_alloc;
  GpuMemoryTracker*        tracker  = &m_memoryTracker;
  auto                     cleanup  = [=]() mutable {
    tracker->untrack(kMemCategoryImages, oldImage.allocation);
    alloc->destroyImage(oldImage);
  };
  image = {};

  if(m_deferredFree)
  {
    m_deferredFree(std::move(cleanup));
  }
  else
  {
    if(m_graphicsQueue)
      vkQueueWaitIdle(m_graphicsQueue);
    cleanup();
  }
}

//--------------------------------------------------------------------------------------------------
// Release a VkSampler back to the pool after the current in-flight frames are done. Used by
// updateSampler(), where the old handle may still be read through the (UPDATE_AFTER_BIND) eSamplers
// descriptor slot by a frame still executing on the GPU. Mirrors destroyImageDeferred: defers via
// m_deferredFree, or falls back to a graphics-queue wait. releaseSampler() itself only decrements a
// refcount and destroys the VkSampler once it hits zero, so a shared (deduped) sampler is unaffected.
void nvvkgltf::SceneVk::releaseSamplerDeferred(VkSampler sampler)
{
  if(sampler == VK_NULL_HANDLE)
    return;

  nvvk::SamplerPool* pool    = m_samplerPool;
  auto               cleanup = [=]() { pool->releaseSampler(sampler); };

  if(m_deferredFree)
  {
    m_deferredFree(std::move(cleanup));
  }
  else
  {
    if(m_graphicsQueue)
      vkQueueWaitIdle(m_graphicsQueue);
    cleanup();
  }
}

void nvvkgltf::SceneVk::deinit()
{
  if(!m_alloc)
  {
    return;
  }

  destroy();
  m_sceneOmm.deinit();

  m_alloc          = nullptr;
  m_samplerPool    = nullptr;
  m_physicalDevice = VK_NULL_HANDLE;
  m_device         = VK_NULL_HANDLE;
}

//========== Create ==========

//--------------------------------------------------------------------------------------------------
// Create all Vulkan resources for the given scene: materials, render nodes, vertex/index buffers,
// textures, lights, and scene descriptor. Calls destroy() first to ensure a clean state.
// Note: does NOT apply morph/skinning deformation to vertex buffers. The caller is responsible
// for running the initial animation pass (GPU compute or CPU fallback) after creation.
void nvvkgltf::SceneVk::create(VkCommandBuffer cmd,

                               nvvk::CmdUploaderInterface& staging,
                               nvvkgltf::Scene&            scn,

                               bool generateMipmaps /*= true*/,

                               bool enableRayTracing /*= true*/)

{
  nvutils::ScopedTimer st(__FUNCTION__);
  destroy();  // Make sure not to leave allocated buffers

  m_generateMipmaps   = generateMipmaps;
  m_rayTracingEnabled = enableRayTracing;

  std::vector<std::filesystem::path> imageSearchPaths = resolveImageSearchPaths(scn);

  // Textures come first: uploadMaterials() bakes the per-texture sampler slots and source-format
  // flags into GltfTextureInfo, and the format flags are only known once the images are decoded.
  createTextureImages(cmd, staging, scn, imageSearchPaths);

  if(LoadProgress* progress = scn.loadProgress())
    progress->stage("Creating GPU buffers (materials, geometry, lights)");
  uploadMaterials(staging, scn);
  uploadRenderNodes(staging, scn);
  createVertexBuffers(cmd, staging, scn);
  uploadLights(staging, scn);
  loadIesProfiles(staging, scn);
  uploadEmissiveTriangles(staging, scn);

  (void)flushSceneDescIfDirty(staging, scn);

  // Build opacity micromaps last: this flushes pending uploads and records the micromap builds so
  // they complete before the BLAS build reads them (no-op when disabled or unused by the scene).
  if(m_rayTracingEnabled)
  {
    m_sceneOmm.create(cmd, staging, scn);
    m_sceneDescDirty = true;  // the micromap debug-view pointer is only known now; the caller uploads it
    (void)flushSceneDescIfDirty(staging, scn);
  }
}

//========== Sync / Upload ==========

//--------------------------------------------------------------------------------------------------
// Sync GPU buffers from Scene dirty flags. Uploads materials, lights, and/or render nodes according
// to mask; clears the corresponding dirty sets. Returns a bitmask of which categories were updated.
uint32_t nvvkgltf::SceneVk::syncFromScene(nvvk::CmdUploaderInterface& staging, nvvkgltf::Scene& scn, uint32_t mask)
{
  uint32_t result = eSyncNone;
  auto&    df     = scn.getDirtyFlags();

  constexpr float fullUpdateRatio = nvvkgltf::kFullUpdateRatio;

  // Checked before the upload below consumes df.materials: does an edited material emit differently?
  const bool emissionChanged = (mask & eSyncMaterials) && materialEmissionChanged(scn, df.materials);

  if(mask & eSyncMaterials)
  {
    const auto&                            dirty     = df.materials;
    const std::vector<tinygltf::Material>& materials = scn.getModel().materials;
    const VkDeviceSize requiredMaterialBytes         = materials.size() * sizeof(shaderio::GltfShadeMaterial);
    if(!dirty.empty() || m_bMaterial.buffer == VK_NULL_HANDLE || m_bMaterial.bufferSize < requiredMaterialBytes)
    {
      uploadMaterials(staging, scn, dirty);
      df.materials.clear();
      result |= eSyncMaterials;
    }
  }

  if(mask & eSyncLights)
  {
    const auto&                     dirty         = df.lights;
    const std::vector<RenderLight>& rlights       = scn.getRenderLights();
    const VkDeviceSize              requiredBytes = rlights.size() * sizeof(shaderio::GltfLight);
    const bool                      sizeChanged   = (m_bLights.bufferSize != requiredBytes);
    // Handle the "lights went to zero" case explicitly: uploadLights() early-outs on empty, so if we
    // relied on it alone the GPU would keep the old buffer AND the scene descriptor would keep the old
    // numLights -- e.g. deleting the last light node would leave it lighting the scene. Free the buffer
    // and mark the scene descriptor dirty so numLights=0 reaches the GPU.
    if(rlights.empty() && sizeChanged && m_bLights.buffer != VK_NULL_HANDLE)
    {
      destroyBufferDeferred(m_bLights);
      m_bLights                    = {};
      m_directionalPeakIlluminance = 0.0f;
      m_sceneDescDirty             = true;
      df.lights.clear();
      result |= eSyncLights;
    }
    else if(!rlights.empty() && (!dirty.empty() || m_bLights.buffer == VK_NULL_HANDLE || sizeChanged))
    {
      uploadLights(staging, scn, dirty);
      df.lights.clear();
      result |= eSyncLights;
    }
  }

  if(mask & eSyncRenderNodes)
  {
    const auto&        dirty         = df.renderNodesVk;
    const auto&        renderNodes   = scn.getRenderNodes();
    const VkDeviceSize requiredBytes = renderNodes.size() * sizeof(shaderio::GltfRenderNode);
    const bool         needsUpdate = df.allRenderNodesDirty || !dirty.empty() || m_bRenderNode.buffer == VK_NULL_HANDLE
                             || m_bRenderNode.bufferSize != requiredBytes;
    if(needsUpdate)
    {
      const bool useFullUpdate = df.allRenderNodesDirty || renderNodes.empty()
                                 || float(dirty.size()) / float(renderNodes.size()) >= fullUpdateRatio;
      uploadRenderNodes(staging, scn, useFullUpdate ? std::unordered_set<int>{} : dirty);
      df.renderNodesVk.clear();
      df.allRenderNodesDirty = false;
      result |= eSyncRenderNodes;
    }
  }

  // Emissive area-light list is derived from materials (which triangles emit) and the render-node set
  // (node/primitive references). df.emissiveDirty latches emissive-membership changes and is consumed
  // independently of the sync `mask`, so the GPU-transform path -- which syncs only materials+lights --
  // still rebuilds the list on a render-node reassignment/structural change. (result & eSyncRenderNodes)
  // additionally catches transform-only edits that shift a triangle's world area in the CPU path. A
  // material edit counts only when it changes what the material emits (emissionChanged): dragging a
  // base colour must not rebuild a list of millions of emissive triangles every frame.
  if(emissionChanged || (result & eSyncRenderNodes) || df.emissiveDirty)
  {
    uploadEmissiveTriangles(staging, scn);
    df.emissiveDirty = false;
  }

  if(flushSceneDescIfDirty(staging, scn))
    result |= eSyncRenderNodes;  // Staging was appended; ensure caller flushes.

  return result;
}

//--------------------------------------------------------------------------------------------------
// Recreate only geometry (vertex/index buffers). Call after destroyGeometry(); preserves textures
// and materials. The caller is responsible for running the initial animation pass after this.
void nvvkgltf::SceneVk::createGeometry(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  m_sceneDescDirty = true;  // Geometry buffers may be recreated below.
  createVertexBuffers(cmd, staging, scn);
  // Ensure m_bRenderNode is resized with a full upload since geometry-only rebuilds can change the render-node count, avoiding GPU buffer overflows.
  uploadRenderNodes(staging, scn, {});
  (void)flushSceneDescIfDirty(staging, scn);
}

//--------------------------------------------------------------------------------------------------
// Update or create the scene descriptor buffer (GPU pointer to materials, textures, primitives,
// render nodes, lights). Called when buffer addresses change (e.g. after create or buffer resize).
void nvvkgltf::SceneVk::updateSceneDescBuffer(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  // Buffer references
  shaderio::GltfScene scene_desc{};
  scene_desc.materials             = (shaderio::GltfShadeMaterial*)m_bMaterial.address;
  scene_desc.textureInfos          = (shaderio::GltfTextureInfo*)m_bTextureInfos.address;
  scene_desc.renderPrimitives      = (shaderio::GltfRenderPrimitive*)m_bRenderPrim.address;
  scene_desc.renderNodes           = (shaderio::GltfRenderNode*)m_bRenderNode.address;
  scene_desc.lights                = (shaderio::GltfLight*)m_bLights.address;
  scene_desc.ommPrimitives         = (shaderio::OmmPrimitive*)m_sceneOmm.primitiveInfoAddress();
  scene_desc.numLights             = static_cast<int>(scn.getRenderLights().size());
  scene_desc.iesProfiles           = (float*)m_bIesProfiles.address;
  scene_desc.iesProfileSampleCount = nvvkgltf::kIesProfileSampleCount;
  scene_desc.emissiveTriangles     = (shaderio::EmissiveTriangle*)m_bEmissiveTriangles.address;
  scene_desc.numEmissiveTriangles  = static_cast<int>(m_numEmissiveTriangles);
  scene_desc.emissiveTotalWeight   = m_emissiveTotalWeight;
  scene_desc.emissiveMeanLum       = m_emissiveMeanLum;

  if(m_bSceneDesc.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(m_bSceneDesc, std::span(&scene_desc, 1).size_bytes(),
                                     VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_bSceneDesc.buffer);
    m_memoryTracker.track(kMemCategorySceneData, m_bSceneDesc.allocation);  // Only track when creating!
  }
  NVVK_CHECK(staging.appendBuffer(m_bSceneDesc, 0, std::span(&scene_desc, 1)));
}

//--------------------------------------------------------------------------------------------------
// Flush scene descriptor buffer once per sync cycle if any buffer address changed.
bool nvvkgltf::SceneVk::flushSceneDescIfDirty(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  if(!m_sceneDescDirty)
    return false;
  m_sceneDescDirty = false;
  updateSceneDescBuffer(staging, scn);
  return true;
}

//--------------------------------------------------------------------------------------------------
// Upload material and texture-info data to GPU. dirtyIndices = material indices to update;
// empty = full upload. Supports surgical update when few materials change.
void nvvkgltf::SceneVk::uploadMaterials(nvvk::CmdUploaderInterface& staging,

                                        const nvvkgltf::Scene& scn,

                                        const std::unordered_set<int>& dirtyIndices)

{
  // nvutils::ScopedTimer st(__FUNCTION__);

  using namespace tinygltf;
  const std::vector<tinygltf::Material>& materials = scn.getModel().materials;

  const std::vector<shaderio::GltfShadeMaterial>& shadeMaterials = m_materialCache.getShadeMaterials();
  const std::vector<shaderio::GltfTextureInfo>&   textureInfos   = m_materialCache.getTextureInfos();

  // Ensure that the buffer has the required capacity to avoid resizing the buffer
  // If the buffer is already large enough, return false
  // If the buffer is not large enough, destroy the buffer and create a new one
  // Return true if the buffer was resized
  auto ensureBufferCapacity = [&](nvvk::Buffer& buffer, VkDeviceSize requiredBytes) {
    if(buffer.buffer != VK_NULL_HANDLE && buffer.bufferSize >= requiredBytes)
      return false;

    if(buffer.buffer != VK_NULL_HANDLE)
    {
      destroyBufferDeferred(buffer);
    }

    NVVK_CHECK(m_alloc->createBuffer(buffer, requiredBytes,
                                     VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(buffer.buffer);
    m_memoryTracker.track(kMemCategorySceneData, buffer.allocation);
    return true;
  };

  // Ensure that the material and texture buffers have the required capacity to avoid resizing the buffers
  // If the buffers are already large enough, return false
  // If the buffers are not large enough, destroy the buffers and create new ones
  // Return true if the buffers were resized
  auto ensureMaterialBuffers = [&]() {
    const VkDeviceSize materialBytes = std::span(shadeMaterials).size_bytes();
    const VkDeviceSize textureBytes  = std::span(textureInfos).size_bytes();

    bool resized = false;
    resized |= ensureBufferCapacity(m_bMaterial, materialBytes);
    resized |= ensureBufferCapacity(m_bTextureInfos, textureBytes);
    return resized;
  };

  const bool doFullUpdate = dirtyIndices.empty() || float(dirtyIndices.size()) / float(materials.size()) >= nvvkgltf::kFullUpdateRatio;

  // Rebuild all materials and texture infos into cache
  if(doFullUpdate)
  {
    m_materialCache.buildFromMaterials(materials, m_textureSlots);
  }

  const bool buffersResized = ensureMaterialBuffers();
  if(buffersResized && m_bSceneDesc.buffer != VK_NULL_HANDLE)
    m_sceneDescDirty = true;

  // Full update: upload all materials and texture infos (faster when many materials changed)
  if(doFullUpdate || buffersResized)
  {
    staging.appendBuffer(m_bMaterial, 0, std::span(shadeMaterials));
    staging.appendBuffer(m_bTextureInfos, 0, std::span(textureInfos));
    return;
  }

  //--------------------------------------------------------------------------------------------------
  // From here, we are doing a surgical update: only process dirty materials,
  // but fall back to full rebuild if texture slots change

  struct PendingUpload
  {
    int             idx = -1;
    TextureInfoSpan span{};
  };

  std::vector<PendingUpload> pendingUploads;
  pendingUploads.reserve(dirtyIndices.size());
  bool topologyChanged = false;

  for(int idx : dirtyIndices)
  {
    if(idx < 0 || idx >= static_cast<int>(materials.size()) || idx >= static_cast<int>(shadeMaterials.size()))
      continue;

    MaterialUpdateResult update = m_materialCache.updateMaterial(idx, materials[idx], m_textureSlots);
    if(update.topologyChanged)
    {
      topologyChanged = true;
      break;
    }
    pendingUploads.push_back({idx, update.span});
  }

  if(topologyChanged)
  {
    m_materialCache.buildFromMaterials(materials, m_textureSlots);
    const bool resized = ensureMaterialBuffers();
    if(resized)
      m_sceneDescDirty = true;
    const std::vector<shaderio::GltfShadeMaterial>& shadeMaterialsRebuilt = m_materialCache.getShadeMaterials();
    const std::vector<shaderio::GltfTextureInfo>&   textureInfosRebuilt   = m_materialCache.getTextureInfos();
    staging.appendBuffer(m_bMaterial, 0, std::span(shadeMaterialsRebuilt));
    staging.appendBuffer(m_bTextureInfos, 0, std::span(textureInfosRebuilt));
    return;
  }

  for(const PendingUpload& upload : pendingUploads)
  {
    const shaderio::GltfShadeMaterial& cachedMat = m_materialCache.getShadeMaterials()[upload.idx];

    size_t matOffset = upload.idx * sizeof(shaderio::GltfShadeMaterial);
    staging.appendBuffer(m_bMaterial, matOffset, sizeof(shaderio::GltfShadeMaterial), &cachedMat);

    if(upload.span.hasAny())
    {
      const size_t spanSize = upload.span.spanSize();
      assert(spanSize == upload.span.count && "Texture infos for a material are expected to be contiguous");

      size_t texOffset = upload.span.minIdx * sizeof(shaderio::GltfTextureInfo);
      staging.appendBuffer(m_bTextureInfos, texOffset, spanSize * sizeof(shaderio::GltfTextureInfo),
                           &m_materialCache.getTextureInfos()[upload.span.minIdx]);
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Upload render node (instance) data to GPU SSBO. dirtyIndices = render node indices to update;
// empty = full upload. Resizes buffer if node count changed.
// Convert CPU render node to GPU format.
static shaderio::GltfRenderNode buildRenderNodeInfo(const nvvkgltf::RenderNode& renderNode)
{
  shaderio::GltfRenderNode info{};
  info.objectToWorld = renderNode.worldMatrix;
  info.worldToObject = glm::inverse(renderNode.worldMatrix);
  info.materialID    = renderNode.materialID;
  info.renderPrimID  = renderNode.renderPrimID;
  return info;
}

//--------------------------------------------------------------------------------------------------
// Ensure the render node GPU buffer matches the required size. Destroys and nulls the buffer if
// the current size doesn't match, so the caller can detect wasNullBuffer and recreate.
void nvvkgltf::SceneVk::ensureRenderNodeBuffer(nvvk::CmdUploaderInterface& staging, size_t renderNodeCount)
{
  const size_t requiredBytes = renderNodeCount * sizeof(shaderio::GltfRenderNode);
  if(m_bRenderNode.bufferSize != requiredBytes)
  {
    if(m_bRenderNode.buffer != VK_NULL_HANDLE)
    {
      destroyBufferDeferred(m_bRenderNode);
    }
    m_bRenderNode = {};
  }

  if(renderNodeCount == 0)
    return;

  if(m_bRenderNode.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(m_bRenderNode, requiredBytes,
                                     VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_bRenderNode.buffer);
    m_memoryTracker.track(kMemCategorySceneData, m_bRenderNode.allocation);
    m_sceneDescDirty = true;
  }
}

void nvvkgltf::SceneVk::uploadRenderNodes(nvvk::CmdUploaderInterface& staging,

                                          const nvvkgltf::Scene& scn,

                                          const std::unordered_set<int>& dirtyIndices)

{
  const std::vector<nvvkgltf::RenderNode>& renderNodes = scn.getRenderNodes();

  const VkDeviceSize prevSize = m_bRenderNode.bufferSize;
  ensureRenderNodeBuffer(staging, renderNodes.size());
  if(renderNodes.empty())
  {
#ifndef NDEBUG
    debugUpdateShadowCopy(scn);
#endif
    return;
  }

  const bool bufferRecreated = (m_bRenderNode.bufferSize != prevSize) || (prevSize == 0);
  if(bufferRecreated || dirtyIndices.empty())
  {
    std::vector<shaderio::GltfRenderNode> instanceInfo;
    instanceInfo.reserve(renderNodes.size());
    for(const nvvkgltf::RenderNode& rn : renderNodes)
      instanceInfo.emplace_back(buildRenderNodeInfo(rn));
    NVVK_CHECK(appendBufferChunked(staging, m_bRenderNode, 0, std::span<const shaderio::GltfRenderNode>(instanceInfo)));
  }
  else
  {
    for(int renderNodeIdx : dirtyIndices)
    {
      if(renderNodeIdx < 0 || static_cast<size_t>(renderNodeIdx) >= renderNodes.size())
        continue;
      const shaderio::GltfRenderNode info   = buildRenderNodeInfo(renderNodes[renderNodeIdx]);
      const size_t                   offset = static_cast<size_t>(renderNodeIdx) * sizeof(shaderio::GltfRenderNode);
      staging.appendBuffer(m_bRenderNode, offset, sizeof(shaderio::GltfRenderNode), &info);
    }
  }

#ifndef NDEBUG
  debugUpdateShadowCopy(scn);
#endif
}

//--------------------------------------------------------------------------------------------------
// Upload light data to GPU. dirtyIndices = glTF light indices that changed; empty = full upload.
void nvvkgltf::SceneVk::uploadLights(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn, const std::unordered_set<int>& dirtyIndices)
{
  const std::vector<nvvkgltf::RenderLight>& rlights = scn.getRenderLights();
  m_directionalPeakIlluminance                      = 0.0f;
  if(rlights.empty())
    return;

  std::vector<shaderio::GltfLight> shaderLights = getShaderLights(rlights, scn.getModel().lights);
  for(const shaderio::GltfLight& light : shaderLights)
  {
    if(light.type == shaderio::eLightTypeDirectional)
      m_directionalPeakIlluminance =
          std::max(m_directionalPeakIlluminance, light.intensity * std::max({light.color.x, light.color.y, light.color.z}));
  }

  const VkDeviceSize requiredBytes = std::span(shaderLights).size_bytes();
  const VkDeviceSize prevSize      = m_bLights.bufferSize;

  if(m_bLights.bufferSize != requiredBytes)
  {
    if(m_bLights.buffer != VK_NULL_HANDLE)
      destroyBufferDeferred(m_bLights);
    m_bLights = {};
  }

  if(m_bLights.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(m_bLights, requiredBytes,
                                     VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_bLights.buffer);
    m_memoryTracker.track(kMemCategorySceneData, m_bLights.allocation);
    m_sceneDescDirty = true;
  }

  const bool bufferRecreated = (m_bLights.bufferSize != prevSize) || (prevSize == 0);
  if(bufferRecreated || dirtyIndices.empty())
  {
    staging.appendBuffer(m_bLights, 0, std::span(shaderLights));
  }
  else
  {
    for(size_t renderLightIdx = 0; renderLightIdx < rlights.size(); ++renderLightIdx)
    {
      // Pure EXT_lights_ies lights have no KHR light index (light == -1) and are never tracked
      // in dirtyIndices; re-upload them alongside any dirty KHR light so their world matrix
      // (updated every frame by updateMatrices) always reaches the GPU.
      const bool isPureIes = (rlights[renderLightIdx].light < 0);
      if(isPureIes || dirtyIndices.contains(rlights[renderLightIdx].light))
      {
        size_t offset = renderLightIdx * sizeof(shaderio::GltfLight);
        staging.appendBuffer(m_bLights, offset, sizeof(shaderio::GltfLight), &shaderLights[renderLightIdx]);
      }
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Rebuild + upload the emissive-triangle area-light list. Derived data: regenerated wholesale from
// the model (which triangles emit + their radiance), never patched. Triangles are stored as
// references (node/prim/triangle); the shader reads live geometry. Each triangle carries a
// prefix-sum selection weight (world area * luminance) so the path tracer can power-importance-sample
// emitters (bright/large triangles picked more often); the total is passed via the scene descriptor.
// World area is computed from the render node's transform, so the list is rebuilt on material or
// render-node changes (see syncFromScene). A null buffer with count 0 is a valid "no emitters" state.
// True when a dirty material changed what the emissive list takes from it (constant emitted radiance,
// doubleSided, an emissive texture or not) since the list was last built, or the material count
// changed. Records the new state.
nvvkgltf::SceneVk::MaterialEmission nvvkgltf::SceneVk::materialEmissionOf(const tinygltf::Material& material)
{
  return {tinygltf::utils::getConstantEmissiveRadiance(material), material.doubleSided, material.emissiveTexture.index >= 0};
}

bool nvvkgltf::SceneVk::materialEmissionChanged(const nvvkgltf::Scene& scn, const std::unordered_set<int>& dirtyMaterials)
{
  const std::vector<tinygltf::Material>& materials = scn.getModel().materials;
  if(m_materialEmission.size() != materials.size())
    return true;  // uploadEmissiveTriangles() refills the table
  bool changed = false;
  for(int idx : dirtyMaterials)
  {
    if(idx < 0 || idx >= static_cast<int>(materials.size()))
      continue;
    const MaterialEmission emission = materialEmissionOf(materials[idx]);
    if(!(emission == m_materialEmission[idx]))
    {
      m_materialEmission[idx] = emission;
      changed                 = true;
    }
  }
  return changed;
}

void nvvkgltf::SceneVk::uploadEmissiveTriangles(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  const tinygltf::Model&                        model       = scn.getModel();
  const std::vector<nvvkgltf::RenderNode>&      renderNodes = scn.getRenderNodes();
  const std::vector<nvvkgltf::RenderPrimitive>& renderPrims = scn.getRenderPrimitives();
  const std::vector<tinygltf::Material>&        materials   = model.materials;

  m_materialEmission.resize(materials.size());
  for(size_t i = 0; i < materials.size(); ++i)
    m_materialEmission[i] = materialEmissionOf(materials[i]);

  // First pass: gather emissive triangles + per-triangle world area, and accumulate the totals used
  // to derive the area-weighted mean luminance for defensive sampling.
  std::vector<shaderio::EmissiveTriangle> tris;
  std::vector<float>                      triArea;  // parallel to tris (used by the CDF pass below)
  double                                  sumArea = 0.0, sumAreaLum = 0.0;
  float                                   peakRadiance = 0.0f;
  for(uint32_t nodeIdx = 0; nodeIdx < static_cast<uint32_t>(renderNodes.size()); ++nodeIdx)
  {
    const nvvkgltf::RenderNode& rn = renderNodes[nodeIdx];
    if(rn.materialID < 0 || rn.materialID >= static_cast<int>(materials.size()) || rn.renderPrimID < 0
       || rn.renderPrimID >= static_cast<int>(renderPrims.size()))
      continue;

    const tinygltf::Material& mat = materials[rn.materialID];

    // Constant radiance: 0 for non-emitters, and an emissive texture is not part of it.
    const glm::vec3 radiance = tinygltf::utils::getConstantEmissiveRadiance(mat);
    const bool      textured = mat.emissiveTexture.index >= 0;
    // Rec. 709 luminance; must match the shader's luminance() (nvshaders/functions.h.slang) so the
    // pdf's area term cancels.
    const float lum = 0.2126f * radiance.x + 0.7152f * radiance.y + 0.0722f * radiance.z;
    if(lum <= 0.0f)
      continue;

    const tinygltf::Primitive* prim = renderPrims[rn.renderPrimID].pPrimitive;
    if(prim == nullptr)
      continue;
    const auto posIt = prim->attributes.find("POSITION");
    if(posIt == prim->attributes.end())
      continue;

    std::vector<glm::vec3>     posStorage;
    std::span<const glm::vec3> positions =
        tinygltf::utils::getAccessorData<glm::vec3>(model, model.accessors[posIt->second], &posStorage);

    // Indices: read the accessor, or synthesize 0..N-1 for unindexed primitives. This mirrors the
    // 0..N-1 fallback used when building the GPU index buffer (createVertexBuffers), so host and
    // shader agree on the triangle set; otherwise unindexed emitters would emit but be excluded from
    // NEE, and their BSDF-hit emission would be MIS-weighted against a phantom NEE pdf (energy loss).
    std::vector<uint32_t>     idxStorage;
    std::span<const uint32_t> indices;
    if(prim->indices >= 0)
    {
      indices = tinygltf::utils::getAccessorData<uint32_t>(model, model.accessors[prim->indices], &idxStorage);
    }
    else
    {
      idxStorage.resize(positions.size());
      for(uint32_t i = 0; i < static_cast<uint32_t>(positions.size()); ++i)
        idxStorage[i] = i;
      indices = idxStorage;
    }
    if(positions.empty() || indices.size() < 3)
      continue;

    const glm::mat4& worldMatrix = rn.worldMatrix;
    const uint32_t   numTri      = static_cast<uint32_t>(indices.size() / 3);
    const uint32_t   flags       = (mat.doubleSided ? shaderio::eEmissiveTriangleDoubleSided : 0u)
                           | (textured ? shaderio::eEmissiveTriangleTextured : 0u);
    for(uint32_t t = 0; t < numTri; ++t)
    {
      const uint32_t i0 = indices[3 * t + 0], i1 = indices[3 * t + 1], i2 = indices[3 * t + 2];
      if(i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size())
        continue;
      const glm::vec3 w0   = glm::vec3(worldMatrix * glm::vec4(positions[i0], 1.0f));
      const glm::vec3 w1   = glm::vec3(worldMatrix * glm::vec4(positions[i1], 1.0f));
      const glm::vec3 w2   = glm::vec3(worldMatrix * glm::vec4(positions[i2], 1.0f));
      const float     area = 0.5f * glm::length(glm::cross(w1 - w0, w2 - w0));
      if(area <= 0.0f)
        continue;  // skip degenerate (zero-area) triangles
      sumArea += area;
      sumAreaLum += static_cast<double>(area) * lum;
      peakRadiance = std::max(peakRadiance, std::max({radiance.x, radiance.y, radiance.z}));

      shaderio::EmissiveTriangle et{};
      et.radiance     = radiance;
      et.renderNodeID = nodeIdx;
      et.renderPrimID = static_cast<uint32_t>(rn.renderPrimID);
      et.triangleID   = t;
      et.flags        = flags;
      // aliasProb / aliasIndex are filled in the alias-table pass below.
      tris.push_back(et);
      triArea.push_back(area);
    }
  }

  // Second pass: defensive selection. Pull each emitter's luminance toward the area-weighted mean so
  // a dim emitter is never starved (lum' = (1-f)*lum + f*meanLum); the weight is area * lum'. The area
  // still cancels in the solid-angle pdf, so the shader recovers it from radiance + meanLum + totals.
  const float         meanLum = (sumArea > 0.0) ? static_cast<float>(sumAreaLum / sumArea) : 0.0f;
  const float         f       = shaderio::EMISSIVE_DEFENSIVE_FRACTION;
  std::vector<double> triWeight(tris.size());
  double              totalWeight = 0.0;
  for(size_t i = 0; i < tris.size(); ++i)
  {
    const float lum    = 0.2126f * tris[i].radiance.x + 0.7152f * tris[i].radiance.y + 0.0722f * tris[i].radiance.z;
    const float lumDef = (1.0f - f) * lum + f * meanLum;
    triWeight[i]       = static_cast<double>(triArea[i]) * lumDef;
    totalWeight += triWeight[i];
  }

  // Third pass: build a Vose alias table so the shader selects a triangle in O(1) (no CDF binary
  // search). It samples the exact same distribution P(i) = weight_i / totalWeight, so the pdf is
  // unchanged. See https://en.wikipedia.org/wiki/Alias_method.
  if(!tris.empty() && totalWeight > 0.0)
  {
    const size_t          n = tris.size();
    std::vector<float>    scaled(n);  // p_i * n; a bin with scaled < 1 borrows from a "large" bin
    std::vector<uint32_t> smallBins, largeBins;
    smallBins.reserve(n);
    largeBins.reserve(n);
    for(size_t i = 0; i < n; ++i)
    {
      scaled[i] = static_cast<float>(triWeight[i] / totalWeight * static_cast<double>(n));
      (scaled[i] < 1.0f ? smallBins : largeBins).push_back(static_cast<uint32_t>(i));
    }
    while(!smallBins.empty() && !largeBins.empty())
    {
      const uint32_t l = smallBins.back();
      smallBins.pop_back();
      const uint32_t g = largeBins.back();
      largeBins.pop_back();
      tris[l].aliasProb  = scaled[l];
      tris[l].aliasIndex = g;
      scaled[g]          = (scaled[g] + scaled[l]) - 1.0f;  // g keeps the leftover probability
      (scaled[g] < 1.0f ? smallBins : largeBins).push_back(g);
    }
    for(uint32_t g : largeBins)  // numerical remainder: these bins are always taken as themselves
    {
      tris[g].aliasProb  = 1.0f;
      tris[g].aliasIndex = g;
    }
    for(uint32_t l : smallBins)
    {
      tris[l].aliasProb  = 1.0f;
      tris[l].aliasIndex = l;
    }
  }

  const uint32_t newCount  = static_cast<uint32_t>(tris.size());
  const float    newWeight = static_cast<float>(totalWeight);
  // The scene descriptor carries numEmissiveTriangles + emissiveTotalWeight + emissiveMeanLum; the pdf
  // normalization divides by emissiveTotalWeight and uses emissiveMeanLum. A radiance-only edit (e.g.
  // emissive strength) changes those WITHOUT changing the triangle count, so the buffer isn't resized
  // -- refresh the descriptor here too, otherwise the pdf uses stale totals and the emitter is scaled wrong.
  if(newCount != m_numEmissiveTriangles || newWeight != m_emissiveTotalWeight || meanLum != m_emissiveMeanLum)
  {
    LOGI("[emissive-NEE] %u triangles, total selection weight %.4f (meanLum %.4f)\n", newCount, newWeight, meanLum);
    m_sceneDescDirty = true;
  }
  m_numEmissiveTriangles           = newCount;
  m_emissiveTotalWeight            = newWeight;
  m_emissiveMeanLum                = meanLum;
  m_emissivePeakRadiance           = peakRadiance;
  const VkDeviceSize requiredBytes = std::span(tris).size_bytes();

  // Resize (or drop to empty) on count change. Mirrors uploadLights().
  if(m_bEmissiveTriangles.bufferSize != requiredBytes)
  {
    if(m_bEmissiveTriangles.buffer != VK_NULL_HANDLE)
      destroyBufferDeferred(m_bEmissiveTriangles);
    m_bEmissiveTriangles = {};
    m_sceneDescDirty     = true;  // pointer and/or count changed -> scene descriptor must refresh
  }

  if(tris.empty())
    return;

  if(m_bEmissiveTriangles.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(m_bEmissiveTriangles, requiredBytes,
                                     VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_bEmissiveTriangles.buffer);
    m_memoryTracker.track(kMemCategorySceneData, m_bEmissiveTriangles.allocation);
    m_sceneDescDirty = true;
  }

  // Scales with the scene's emissive triangles: tens of millions of them overflow one staging block.
  NVVK_CHECK(appendBufferChunked(staging, m_bEmissiveTriangles, 0, std::span<const shaderio::EmissiveTriangle>(tris)));
}

//--------------------------------------------------------------------------------------------------
// Upload render primitive info (and morph/skin vertex data) to GPU. Used for morph targets and skinning.
void nvvkgltf::SceneVk::uploadPrimitives(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, nvvkgltf::Scene& scn)
{
  scn.animation().computeMorphTargets();
  scn.animation().computeSkinning();

  // ** Morph **
  for(size_t i = 0; i < scn.animation().getMorphPrimitives().size(); i++)
  {
    const auto& morph = scn.animation().getMorphResult(i);
    if(morph.renderPrimID < 0)
      continue;

    staging.cmdUploadAppended(cmd);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VertexBuffers& vertexBuffers = m_vertexBuffers[morph.renderPrimID];
    staging.appendBuffer(vertexBuffers.position, 0, std::span(morph.blendedPositions));

    if(morph.blendedNormals.empty() != (vertexBuffers.normal.buffer == VK_NULL_HANDLE))
      LOGW("Morph prim %d: normal buffer/data mismatch\n", morph.renderPrimID);
    if(morph.blendedTangents.empty() != (vertexBuffers.tangent.buffer == VK_NULL_HANDLE))
      LOGW("Morph prim %d: tangent buffer/data mismatch\n", morph.renderPrimID);

    if(!morph.blendedNormals.empty() && vertexBuffers.normal.buffer != VK_NULL_HANDLE)
      staging.appendBuffer(vertexBuffers.normal, 0, std::span(morph.blendedNormals));

    if(!morph.blendedTangents.empty() && vertexBuffers.tangent.buffer != VK_NULL_HANDLE)
      staging.appendBuffer(vertexBuffers.tangent, 0, std::span(morph.blendedTangents));
  }

  // ** Skin **
  for(size_t i = 0; i < scn.animation().getSkinTasks().size(); i++)
  {
    const auto& task    = scn.animation().getSkinTasks()[i];
    const auto& skinned = scn.animation().getSkinningResult(i);

    staging.cmdUploadAppended(cmd);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VertexBuffers& vertexBuffers = m_vertexBuffers[task.renderPrimID];
    staging.appendBuffer(vertexBuffers.position, 0, std::span(skinned.positions));

    if(skinned.normals.empty() != (vertexBuffers.normal.buffer == VK_NULL_HANDLE))
      LOGW("Skin prim %d: normal buffer/data mismatch\n", task.renderPrimID);
    if(skinned.tangents.empty() != (vertexBuffers.tangent.buffer == VK_NULL_HANDLE))
      LOGW("Skin prim %d: tangent buffer/data mismatch\n", task.renderPrimID);

    if(!skinned.normals.empty() && vertexBuffers.normal.buffer != VK_NULL_HANDLE)
      staging.appendBuffer(vertexBuffers.normal, 0, std::span(skinned.normals));

    if(!skinned.tangents.empty() && vertexBuffers.tangent.buffer != VK_NULL_HANDLE)
      staging.appendBuffer(vertexBuffers.tangent, 0, std::span(skinned.tangents));
  }
}

//--------------------------------------------------------------------------------------------------
// Create or update a vertex attribute buffer for a primitive. Returns true if a new buffer was created.
template <typename T>
bool nvvkgltf::SceneVk::updateAttributeBuffer(const std::string& attributeName,

                                              const tinygltf::Model& model,

                                              const tinygltf::Primitive& primitive,

                                              nvvk::ResourceAllocator* alloc,

                                              nvvk::CmdUploaderInterface* staging,

                                              nvvk::Buffer& attributeBuffer)

{
  const auto& findResult = primitive.attributes.find(attributeName);
  if(findResult != primitive.attributes.end())
  {
    const int accessorIdx = findResult->second;
    if(accessorIdx < 0 || accessorIdx >= static_cast<int>(model.accessors.size()))
      return false;
    const tinygltf::Accessor& accessor = model.accessors[accessorIdx];
    std::vector<T>            tempStorage;
    const std::span<const T>  data = tinygltf::utils::getAccessorData(model, accessor, &tempStorage);
    if(data.empty())
    {
      return false;  // The data was invalid
    }

    if(attributeBuffer.buffer == VK_NULL_HANDLE)
    {
      // We add VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT so it can be bound to
      // a vertex input binding:
      VkBufferUsageFlags2 bufferUsageFlag = getBufferUsageFlags() | VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT;
      NVVK_CHECK(alloc->createBuffer(attributeBuffer, std::span(data).size_bytes(), bufferUsageFlag));
      NVVK_CHECK(staging->appendBuffer(attributeBuffer, 0, std::span(data)));
      m_memoryTracker.track(kMemCategoryGeometry, attributeBuffer.allocation);
      return true;
    }
    else
    {
      staging->appendBuffer(attributeBuffer, 0, std::span(data));
    }
  }
  return false;
}

//--------------------------------------------------------------------------------------------------
// Common buffer usage flags for scene buffers (storage, device address, transfer). Adds ray tracing bit if enabled.
VkBufferUsageFlags2 nvvkgltf::SceneVk::getBufferUsageFlags() const
{
  VkBufferUsageFlags2 bufferUsageFlag =
      VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT           // Buffer read/write access within shaders, without size limitation
      | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT  // The buffer can be referred to using its address instead of a binding
      | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT           // Buffer can be copied into
      | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT;          // Buffer can be copied from (e.g. for inspection)

  if(m_rayTracingEnabled)
  {
    // Usage as a data source for acceleration structure builds
    bufferUsageFlag |= VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  }

  return bufferUsageFlag;
}

//--------------------------------------------------------------------------------------------------
// Create vertex/index buffers and render-primitive info for all primitives. One vertex buffer set
// per primitive; primitive buffer references vertex/index buffers and material id.
void nvvkgltf::SceneVk::createVertexBuffers(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  nvutils::ScopedTimer st(__FUNCTION__);

  const auto& model = scn.getModel();

  std::vector<shaderio::GltfRenderPrimitive> renderPrim;  // The array of all primitive information

  size_t numUniquePrimitive = scn.getNumRenderPrimitives();
  m_bIndices.resize(numUniquePrimitive);
  m_vertexBuffers.resize(numUniquePrimitive);
  renderPrim.resize(numUniquePrimitive);

  for(size_t primID = 0; primID < scn.getNumRenderPrimitives(); primID++)
  {
    const tinygltf::Primitive& primitive     = *scn.getRenderPrimitive(primID).pPrimitive;
    const tinygltf::Mesh&      mesh          = model.meshes[scn.getRenderPrimitive(primID).meshID];
    VertexBuffers&             vertexBuffers = m_vertexBuffers[primID];

    updateAttributeBuffer<glm::vec3>("POSITION", model, primitive, m_alloc, &staging, vertexBuffers.position);
    updateAttributeBuffer<glm::vec3>("NORMAL", model, primitive, m_alloc, &staging, vertexBuffers.normal);
    updateAttributeBuffer<glm::vec2>("TEXCOORD_0", model, primitive, m_alloc, &staging, vertexBuffers.texCoord0);
    updateAttributeBuffer<glm::vec2>("TEXCOORD_1", model, primitive, m_alloc, &staging, vertexBuffers.texCoord1);
    updateAttributeBuffer<glm::vec4>("TANGENT", model, primitive, m_alloc, &staging, vertexBuffers.tangent);

    // Color is packed into one uint per vertex. A color we can't read (wrong type, a component type
    // we don't convert, or a failed read) is treated as absent, like the other optional attributes:
    // no buffer, address 0. Never upload a partly filled buffer, which would turn it black.
    const auto            colorIt = primitive.attributes.find("COLOR_0");
    std::vector<uint32_t> packedColors;
    if(colorIt != primitive.attributes.end() && colorIt->second >= 0
       && colorIt->second < static_cast<int>(model.accessors.size()))
    {
      const tinygltf::Accessor& accessor = model.accessors[colorIt->second];
      if(accessor.type == TINYGLTF_TYPE_VEC3)
      {
        std::vector<glm::vec3> tempStorage;
        for(const glm::vec3& color : tinygltf::utils::getAccessorData(model, accessor, &tempStorage))
          packedColors.push_back(glm::packUnorm4x8(glm::vec4(color, 1)));
      }
      else if(accessor.type == TINYGLTF_TYPE_VEC4)
      {
        std::vector<glm::vec4> tempStorage;
        for(const glm::vec4& color : tinygltf::utils::getAccessorData(model, accessor, &tempStorage))
          packedColors.push_back(glm::packUnorm4x8(color));
      }
      if(packedColors.size() != accessor.count)
        packedColors.clear();
    }
    if(!packedColors.empty())
    {
      NVVK_CHECK(m_alloc->createBuffer(vertexBuffers.color, std::span(packedColors).size_bytes(),
                                       getBufferUsageFlags() | VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT));
      NVVK_CHECK(staging.appendBuffer(vertexBuffers.color, 0, std::span(packedColors)));
      m_memoryTracker.track(kMemCategoryGeometry, vertexBuffers.color.allocation);
    }

    // Debug name
    if(vertexBuffers.position.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.position.buffer);
    if(vertexBuffers.normal.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.normal.buffer);
    if(vertexBuffers.texCoord0.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.texCoord0.buffer);
    if(vertexBuffers.texCoord1.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.texCoord1.buffer);
    if(vertexBuffers.tangent.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.tangent.buffer);
    if(vertexBuffers.color.buffer != VK_NULL_HANDLE)
      NVVK_DBG_NAME(vertexBuffers.color.buffer);


    // Buffer of indices
    std::vector<uint32_t> indexBuffer;
    if(primitive.indices > -1)
    {
      const tinygltf::Accessor& accessor = model.accessors[primitive.indices];
      bool                      ok       = tinygltf::utils::copyAccessorData(model, accessor, indexBuffer);
      assert(ok);
    }
    else
    {  // Primitive without indices, creating them
      const tinygltf::Accessor& accessor = model.accessors[primitive.attributes.at("POSITION")];

      indexBuffer.resize(accessor.count);
      for(auto i = 0; i < accessor.count; i++)
        indexBuffer[i] = i;
    }

    // Creating the buffer for the indices
    nvvk::Buffer& i_buffer = m_bIndices[primID];
    NVVK_CHECK(m_alloc->createBuffer(i_buffer, std::span(indexBuffer).size_bytes(),
                                     getBufferUsageFlags() | VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT));
    NVVK_CHECK(staging.appendBuffer(i_buffer, 0, std::span(indexBuffer)));
    NVVK_DBG_NAME(i_buffer.buffer);
    m_memoryTracker.track(kMemCategoryGeometry, i_buffer.allocation);

    // Filling the primitive information
    renderPrim[primID].indices = (glm::uvec3*)i_buffer.address;

    shaderio::VertexBuffers vBuf = {};
    vBuf.positions               = (glm::vec3*)vertexBuffers.position.address;
    vBuf.normals                 = (glm::vec3*)vertexBuffers.normal.address;
    vBuf.tangents                = (glm::vec4*)vertexBuffers.tangent.address;
    vBuf.texCoord0               = (glm::vec2*)vertexBuffers.texCoord0.address;
    vBuf.texCoord1               = (glm::vec2*)vertexBuffers.texCoord1.address;
    vBuf.colors                  = (glm::uint*)vertexBuffers.color.address;

    renderPrim[primID].vertexBuffer = vBuf;
  }

  // Creating the buffer of all primitive information.
  // A glTF with no drawable primitives (e.g. only a camera) has none to store, and Vulkan rejects a
  // zero-size allocation. The buffer is then simply absent -- address 0, the same contract the
  // lights buffer follows -- which is safe because nothing can index it: render nodes are derived
  // from primitives, so an empty primitive list means an empty render-node list too.
  if(!renderPrim.empty())
  {
    NVVK_CHECK(m_alloc->createBuffer(m_bRenderPrim, std::span(renderPrim).size_bytes(), getBufferUsageFlags()));
    NVVK_CHECK(staging.appendBuffer(m_bRenderPrim, 0, std::span(renderPrim)));
    NVVK_DBG_NAME(m_bRenderPrim.buffer);
    m_memoryTracker.track(kMemCategorySceneData, m_bRenderPrim.allocation);
  }

  // Barrier to make sure the data is in the GPU
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  if(m_rayTracingEnabled)
  {
    barrier.dstAccessMask |= VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  }
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0,
                       nullptr, 0, nullptr);
}

//--------------------------------------------------------------------------------------------------
// Re-upload all vertex buffers (e.g. after tangent recompute). Updates primitives that changed.
void nvvkgltf::SceneVk::uploadVertexBuffers(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scene)
{
  const auto& model = scene.getModel();

  for(size_t primID = 0; primID < scene.getNumRenderPrimitives(); primID++)
  {
    const tinygltf::Primitive& primitive     = *scene.getRenderPrimitive(primID).pPrimitive;
    VertexBuffers&             vertexBuffers = m_vertexBuffers[primID];
    bool                       newBuffer     = false;
    updateAttributeBuffer<glm::vec3>("POSITION", model, primitive, m_alloc, &staging, vertexBuffers.position);
    newBuffer |= updateAttributeBuffer<glm::vec3>("NORMAL", model, primitive, m_alloc, &staging, vertexBuffers.normal);
    newBuffer |= updateAttributeBuffer<glm::vec2>("TEXCOORD_0", model, primitive, m_alloc, &staging, vertexBuffers.texCoord0);
    newBuffer |= updateAttributeBuffer<glm::vec2>("TEXCOORD_1", model, primitive, m_alloc, &staging, vertexBuffers.texCoord1);
    newBuffer |= updateAttributeBuffer<glm::vec4>("TANGENT", model, primitive, m_alloc, &staging, vertexBuffers.tangent);

    // A buffer was created (most likely tangent buffer), we need to update the RenderPrimitive buffer
    if(newBuffer)
    {
      shaderio::GltfRenderPrimitive renderPrim{};  // The array of all primitive information
      renderPrim.indices                = (glm::uvec3*)m_bIndices[primID].address;
      renderPrim.vertexBuffer.positions = (glm::vec3*)vertexBuffers.position.address;
      renderPrim.vertexBuffer.normals   = (glm::vec3*)vertexBuffers.normal.address;
      renderPrim.vertexBuffer.tangents  = (glm::vec4*)vertexBuffers.tangent.address;
      renderPrim.vertexBuffer.texCoord0 = (glm::vec2*)vertexBuffers.texCoord0.address;
      renderPrim.vertexBuffer.texCoord1 = (glm::vec2*)vertexBuffers.texCoord1.address;
      renderPrim.vertexBuffer.colors    = (glm::uint*)vertexBuffers.color.address;
      staging.appendBuffer(m_bRenderPrim, sizeof(shaderio::GltfRenderPrimitive) * primID, std::span(&renderPrim, 1));
    }
  }
}


//--------------------------------------------------------------------------------------------------------------
// glTF filter/wrap enums -> Vulkan. Unknown values fall back to the glTF default instead of
// throwing (std::map::at) -- a malformed asset should degrade, not abort the load.

static VkFilter toVkFilter(int gltfFilter)
{
  switch(gltfFilter)
  {
    case TINYGLTF_TEXTURE_FILTER_NEAREST:
    case TINYGLTF_TEXTURE_FILTER_NEAREST_MIPMAP_NEAREST:
    case TINYGLTF_TEXTURE_FILTER_NEAREST_MIPMAP_LINEAR:
      return VK_FILTER_NEAREST;
    default:
      return VK_FILTER_LINEAR;
  }
}

// Only minFilter carries mip behaviour in glTF: magFilter is NEAREST or LINEAR and says nothing
// about mips. The two non-mipmapped minFilters (NEAREST / LINEAR) leave mip selection undefined,
// so keep trilinear -- the mip chain exists and using it is what avoids minification aliasing.
static VkSamplerMipmapMode toVkMipmapMode(int gltfMinFilter)
{
  switch(gltfMinFilter)
  {
    case TINYGLTF_TEXTURE_FILTER_NEAREST_MIPMAP_NEAREST:
    case TINYGLTF_TEXTURE_FILTER_LINEAR_MIPMAP_NEAREST:
      return VK_SAMPLER_MIPMAP_MODE_NEAREST;
    default:
      return VK_SAMPLER_MIPMAP_MODE_LINEAR;
  }
}

static VkSamplerAddressMode toVkAddressMode(int gltfWrap)
{
  switch(gltfWrap)
  {
    case TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case TINYGLTF_TEXTURE_WRAP_MIRRORED_REPEAT:
      return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    default:
      return VK_SAMPLER_ADDRESS_MODE_REPEAT;
  }
}

//--------------------------------------------------------------------------------------------------------------
// Returning the Vulkan sampler information from the information in the tinygltf
//
static VkSamplerCreateInfo getSampler(const tinygltf::Model& model, int index)
{
  VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  samplerInfo.minFilter  = VK_FILTER_LINEAR;
  samplerInfo.magFilter  = VK_FILTER_LINEAR;
  samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  samplerInfo.maxLod     = VK_LOD_CLAMP_NONE;

  if(index < 0 || static_cast<size_t>(index) >= model.samplers.size())
    return samplerInfo;

  const auto& sampler = model.samplers[index];

  if(sampler.minFilter > -1)
  {
    samplerInfo.minFilter  = toVkFilter(sampler.minFilter);
    samplerInfo.mipmapMode = toVkMipmapMode(sampler.minFilter);
  }
  if(sampler.magFilter > -1)
    samplerInfo.magFilter = toVkFilter(sampler.magFilter);

  samplerInfo.addressModeU = toVkAddressMode(sampler.wrapS);
  samplerInfo.addressModeV = toVkAddressMode(sampler.wrapT);

  return samplerInfo;
}

//========== Shared image/texture/sampler building blocks ==========
// These are the per-item bodies shared by the batch loader (createTextureImages) and the incremental
// tail reconcile (syncTextureTail), so both stay in lockstep. createTextureImages still owns the
// parallel decode; these helpers only cover path resolution, GPU creation, and array bookkeeping.

//--------------------------------------------------------------------------------------------------
// Directories searched for image URIs: the scene's own search paths, or the glTF folder as a fallback.
std::vector<std::filesystem::path> nvvkgltf::SceneVk::resolveImageSearchPaths(const nvvkgltf::Scene& scn) const
{
  std::vector<std::filesystem::path> imageSearchPaths = scn.getImageSearchPaths();
  if(imageSearchPaths.empty())
  {
    std::error_code       ec;
    std::filesystem::path baseDir = std::filesystem::absolute(scn.getFilename().parent_path(), ec);
    if(!ec)
      imageSearchPaths.push_back(baseDir);
  }
  return imageSearchPaths;
}

//--------------------------------------------------------------------------------------------------
// Resolve model.images[imageId]'s on-disk path from its URI. Empty for embedded (bufferView) images,
// data: URIs, or when the file is not found in the search paths.
std::filesystem::path nvvkgltf::SceneVk::resolveImageDiskPath(const tinygltf::Model& model,
                                                              const std::vector<std::filesystem::path>& imageSearchPaths,
                                                              size_t imageId) const
{
  const tinygltf::Image& gltfImage = model.images[imageId];
  std::filesystem::path  diskPath;
  if(!gltfImage.uri.empty() && gltfImage.bufferView < 0 && (gltfImage.uri.size() < 5 || gltfImage.uri.compare(0, 5, "data:") != 0))
  {
    const std::string uriDecoded = tinygltf::utils::decodePathFromUri(gltfImage.uri);
    diskPath                     = detail::findImageFile(nvutils::pathFromUtf8(uriDecoded), imageSearchPaths);
  }
  return diskPath;
}

//--------------------------------------------------------------------------------------------------
// EXT_lights_ies (load-only): parse every profile in extensions.EXT_lights_ies.lights[] and upload
// the flattened [profile][sample] table shaders/gltf_light_ies.h.slang looks up by GltfLight.iesProfile.
// `uri` is resolved like an image URI (external file); `bufferView` reads straight from the model's
// buffers; `data:` URIs are not decoded (rare for IES profiles) and fall back to a neutral table.
void nvvkgltf::SceneVk::loadIesProfiles(nvvk::CmdUploaderInterface& staging, const nvvkgltf::Scene& scn)
{
  const tinygltf::Model&              model    = scn.getModel();
  std::vector<EXT_lights_ies_profile> profiles = tinygltf::utils::getIesProfiles(model);

  destroyBufferDeferred(m_bIesProfiles);
  if(profiles.empty())
    return;

  std::vector<std::filesystem::path> searchPaths = resolveImageSearchPaths(scn);

  // Neutral (all-1.0) default: a profile that fails to resolve/parse just leaves its referencing
  // lights at their unmodified KHR_lights_punctual distribution instead of erroring out.
  std::vector<float> table(profiles.size() * size_t(nvvkgltf::kIesProfileSampleCount), 1.0f);
  for(size_t i = 0; i < profiles.size(); i++)
  {
    const auto&          profile = profiles[i];
    std::vector<uint8_t> bytes;

    if(profile.bufferView >= 0)
    {
      if(static_cast<size_t>(profile.bufferView) < model.bufferViews.size())
      {
        const tinygltf::BufferView& bv = model.bufferViews[profile.bufferView];
        if(bv.buffer >= 0 && static_cast<size_t>(bv.buffer) < model.buffers.size())
        {
          const tinygltf::Buffer& buf = model.buffers[bv.buffer];
          if(bv.byteOffset < buf.data.size() && bv.byteLength <= buf.data.size() - bv.byteOffset)
            bytes.assign(buf.data.begin() + bv.byteOffset, buf.data.begin() + bv.byteOffset + bv.byteLength);
        }
      }
    }
    else if(!profile.uri.empty() && (profile.uri.size() < 5 || profile.uri.compare(0, 5, "data:") != 0))
    {
      const std::string     uriDecoded = tinygltf::utils::decodePathFromUri(profile.uri);
      std::filesystem::path diskPath   = nvutils::findFile(nvutils::pathFromUtf8(uriDecoded), searchPaths, false);

      nvutils::FileReadMapping fileMapping;
      if(!diskPath.empty() && fileMapping.open(diskPath))
      {
        const auto* data = reinterpret_cast<const uint8_t*>(fileMapping.data());
        bytes.assign(data, data + fileMapping.size());
      }
      else
      {
        LOGW("EXT_lights_ies: could not open IES profile file '%s'.\n", profile.uri.c_str());
      }
    }
    else if(!profile.uri.empty())
    {
      LOGW("EXT_lights_ies: data: URIs are not supported for IES profiles ('%s' skipped).\n", profile.name.c_str());
    }

    if(!bytes.empty())
    {
      std::vector<float> samples;
      if(nvvkgltf::parseIesProfile(bytes, samples) && samples.size() == size_t(nvvkgltf::kIesProfileSampleCount))
      {
        std::copy(samples.begin(), samples.end(), table.begin() + i * nvvkgltf::kIesProfileSampleCount);
      }
      else
      {
        LOGW("EXT_lights_ies: failed to parse IES profile '%s'.\n",
             profile.name.empty() ? profile.uri.c_str() : profile.name.c_str());
      }
    }
  }

  NVVK_CHECK(m_alloc->createBuffer(m_bIesProfiles, std::span(table).size_bytes(),
                                   VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(m_bIesProfiles.buffer);
  m_memoryTracker.track(kMemCategorySceneData, m_bIesProfiles.allocation);
  NVVK_CHECK(staging.appendBuffer(m_bIesProfiles, 0, std::span(table)));
  m_sceneDescDirty = true;  // buffer was (re)created; scene descriptor's iesProfiles pointer must be rewritten
}

//--------------------------------------------------------------------------------------------------
// Replace m_images[idx] with a 1x1 solid-color dummy. The texture descriptor array cannot contain
// gaps, so unused / failed / empty-scene slots get a dummy (magenta on failure, white for an empty
// scene) to keep every texture source index valid.
void nvvkgltf::SceneVk::createDefaultImage(nvvk::CmdUploaderInterface& staging, uint32_t idx, const std::array<uint8_t, 4>& color)
{
  VkImageCreateInfo image_create_info = DEFAULT_VkImageCreateInfo;
  image_create_info.extent            = {1, 1, 1};
  image_create_info.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  nvvk::Image image;
  NVVK_CHECK(m_alloc->createImage(image, image_create_info, DEFAULT_VkImageViewCreateInfo));
  NVVK_CHECK(staging.appendImage(image, std::span<const uint8_t>(color.data(), 4), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
  NVVK_DBG_NAME(image.image);
  m_images[idx] = SceneImage{.imageTexture = image};
  nvvk::DebugUtil::getInstance().setObjectName(m_images[idx].imageTexture.image, "Dummy");
}

//--------------------------------------------------------------------------------------------------
// Create the GPU image for the already-loaded m_images[imageId]; substitute the magenta default when
// the source was missing, unreadable, or an unsupported format (createImage returns false).
void nvvkgltf::SceneVk::materializeImage(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, size_t imageId)
{
  if(!createImage(cmd, staging, m_images[imageId]))
  {
    createDefaultImage(staging, static_cast<uint32_t>(imageId), {255, 0, 255, 255});  // not present or failed to load
    m_images[imageId].placeholder = true;
  }
}

//--------------------------------------------------------------------------------------------------
// Append the fallback texture view (image 0) so every texture entry references some image view.
// Samplers are a separate array, so a texture entry carries only the image view.
void nvvkgltf::SceneVk::pushDefaultTextureView()
{
  assert(!m_images.empty());
  m_textures.push_back(m_images[0].imageTexture);
}

//--------------------------------------------------------------------------------------------------
// Append model.textures[textureIndex] to m_textures, resolving its source image view (default on a
// missing / out-of-range source).
void nvvkgltf::SceneVk::appendTextureView(const tinygltf::Model& model, size_t textureIndex)
{
  const int source_image = tinygltf::utils::getTextureImageIndex(model.textures[textureIndex]);
  if(source_image < 0 || source_image >= static_cast<int>(m_images.size()))
    pushDefaultTextureView();  // Incorrect source image
  else
    m_textures.push_back(m_images[source_image].imageTexture);  // image view only; sampler is separate
}

//--------------------------------------------------------------------------------------------------
// Ensure m_samplers holds slot 0 (default) followed by one deduplicated sampler per model.samplers.
// Only the missing tail slots are acquired, so this both builds the array from scratch (after destroy)
// and extends it incrementally when new samplers appear.
void nvvkgltf::SceneVk::ensureSamplers(const tinygltf::Model& model)
{
  if(m_samplers.empty())
  {
    VkSampler defaultSampler{};
    // Slot 0 must be the glTF default sampler, not the pool's: acquireSampler()'s own default
    // create info leaves maxLod at 0, which clamps every fetch to mip 0. A texture with no
    // "sampler" property (the common case -- an exporter that writes none) would then never
    // mipmap, no matter what LOD the shader asks for. getSampler(model, -1) returns the spec
    // default: LINEAR/LINEAR, MIPMAP_LINEAR, REPEAT, maxLod unclamped.
    NVVK_CHECK(m_samplerPool->acquireSampler(defaultSampler, getSampler(model, -1)));  // slot 0
    m_samplers.push_back(defaultSampler);
  }
  // m_samplers[0] is the default; m_samplers[1..] mirror model.samplers[0..]. Acquire only the new tail.
  for(size_t j = m_samplers.size() - 1; j < model.samplers.size(); ++j)
  {
    VkSampler                 smp{};
    const VkSamplerCreateInfo ci = getSampler(model, static_cast<int>(j));
    NVVK_CHECK(m_samplerPool->acquireSampler(smp, ci));
    m_samplers.push_back(smp);
  }
}

//--------------------------------------------------------------------------------------------------
// Recreate the VkSampler for model.samplers[samplerIndex] in place (wrap/filter edit from the
// Inspector). m_samplers[0] is the default slot, so model sampler i lives at slot i+1 -- see
// ensureSamplers(). Only the sampler pool entry changes; m_images / m_textures are never touched, so
// this cannot trigger an image reload. The old handle is released via releaseSamplerDeferred() (not
// releaseSampler() directly): the eSamplers slot is UPDATE_AFTER_BIND, so a frame still in flight may
// still be reading the old sampler through it, and releaseSampler() would destroy it immediately once
// its refcount hits zero (ref-counted; a dedup hit elsewhere keeps it alive in the meantime).
void nvvkgltf::SceneVk::updateSampler(const tinygltf::Model& model, int samplerIndex)
{
  const size_t slot = static_cast<size_t>(samplerIndex) + 1;
  if(samplerIndex < 0 || samplerIndex >= static_cast<int>(model.samplers.size()) || slot >= m_samplers.size())
    return;

  VkSampler                 newSampler{};
  const VkSamplerCreateInfo ci = getSampler(model, samplerIndex);
  NVVK_CHECK(m_samplerPool->acquireSampler(newSampler, ci));
  releaseSamplerDeferred(m_samplers[slot]);
  m_samplers[slot] = newSampler;
}

//--------------------------------------------------------------------------------------------------
// Create GPU images for all textures referenced by the scene. Loads from disk or embedded data.
void nvvkgltf::SceneVk::createTextureImages(VkCommandBuffer             cmd,
                                            nvvk::CmdUploaderInterface& staging,

                                            nvvkgltf::Scene&                          scn,
                                            const std::vector<std::filesystem::path>& imageSearchPaths)
{
  nvutils::ScopedTimer   st(std::string(__FUNCTION__) + "\n");
  const tinygltf::Model& model = scn.getModel();

  // Find all textures/images that should be sRgb encoded.
  findSrgbImages(model);

  // Collect images that are in use by textures. Unused images are not loaded; materializeImage()
  // substitutes a dummy so texture source indices stay valid.
  std::set<int> usedImages;
  for(const auto& texture : model.textures)
    usedImages.insert(tinygltf::utils::getTextureImageIndex(texture));
  usedImages.insert(model.asset.thumbnail);  // glTF 2.1 asset.thumbnail: not a texture, but the UI shows it

  // Load images in parallel, sorting by their size so larger images come first
  // for better multi-thread utilization. While we do this we also resolve
  // file paths and image names.
  m_images.resize(model.images.size());
  struct ImageLoadItem
  {
    std::filesystem::path diskPath{};
    size_t                numBytes{};
    uint64_t              imageId{};
  };
  std::vector<ImageLoadItem> imageLoadItems;
  const std::string          indent = st.indent();
  for(size_t i = 0; i < model.images.size(); i++)
  {
    if(usedImages.find(static_cast<int>(i)) == usedImages.end())
      continue;  // Skip unused images

    ImageLoadItem item{.imageId = i};
    item.diskPath       = resolveImageDiskPath(model, imageSearchPaths, i);
    item.numBytes       = getImageByteSize(model, model.images[i], item.diskPath);
    m_images[i].imgName = getImageName(model.images[i], i);

    imageLoadItems.push_back(std::move(item));
    LOGI("%s(%" PRIu64 ") %s \n", indent.c_str(), i, m_images[i].imgName.c_str());
  }

  std::sort(imageLoadItems.begin(), imageLoadItems.end(),
            [](const ImageLoadItem& a, const ImageLoadItem& b) { return a.numBytes > b.numBytes; });

  // A scene without images has no texture stages to report.
  LoadProgress* progress = imageLoadItems.empty() ? nullptr : scn.loadProgress();
  if(progress)
    progress->stage("Decoding textures", static_cast<uint32_t>(imageLoadItems.size()));

  std::atomic<uint32_t> failedImageCount{0};
  nvutils::parallel_batches<1>(  // Not batching
      imageLoadItems.size(), [&](uint64_t i) {
        const ImageLoadItem& item = imageLoadItems[i];
        if(!loadImage(item.diskPath, model, item.imageId))
        {
          ++failedImageCount;
        }
        if(progress)
          progress->advance(1, m_images[item.imageId].imgName);
      });
  if(failedImageCount > 0)
  {
    LOGW("%" PRIu32 " of %zu image(s) failed to load.\n", failedImageCount.load(), imageLoadItems.size());
  }

  syncTinyGltfImageDimensionsFromLoadedImages(scn.getModel(), m_images);

  // Create Vulkan images (magenta default substituted for unused / failed slots)
  if(progress)
    progress->stage("Staging textures for the GPU", static_cast<uint32_t>(m_images.size()));
  for(size_t i = 0; i < m_images.size(); i++)
  {
    materializeImage(cmd, staging, i);
    if(progress)
      progress->advance(1, m_images[i].imgName);
  }

  // Add default image if nothing was loaded
  if(model.images.empty())
  {
    m_images.resize(1);
    createDefaultImage(staging, 0, {255, 255, 255, 255});
  }

  // Creating the textures using the above images
  m_textures.reserve(model.textures.size());
  for(size_t i = 0; i < model.textures.size(); i++)
    appendTextureView(model, i);

  // Add a default texture, cannot work with empty descriptor set
  if(model.textures.empty())
    pushDefaultTextureView();

  // Build the separate sampler array (slot 0 = default, slots 1..N = model.samplers).
  ensureSamplers(model);

  // Per-texture tables consumed by MaterialCache -> GltfTextureInfo. Both are built here, after the
  // images exist, because the format flags depend on the decoded m_images[].format.
  buildTextureSamplerSlots(model);
  buildTextureFormatFlags(model);
}

//--------------------------------------------------------------------------------------------------
// Incremental tail reconcile -- see header. Reuses the shared building blocks above to bring GPU
// residency in line with the model when the only edits were at the tail (import / undo / redo of an
// imported texture). The caller guarantees a tail-only, non-empty-on-both-sides change (via
// DirtyFlags::texturesTailChanged), so m_images / m_textures already match the pre-edit model sizes.
void nvvkgltf::SceneVk::syncTextureTail(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, nvvkgltf::Scene& scn)
{
  const tinygltf::Model& model = scn.getModel();

  // New tail images may need sRGB (e.g. imported into a base-color slot); refresh from the current
  // material assignments before loading them. findSrgbImages recomputes the set from the model, so a
  // stale classification for a tail index removed by a prior undo does not carry over.
  findSrgbImages(model);

  const size_t oldImageCount   = m_images.size();
  const size_t newImageCount   = model.images.size();
  const size_t oldTextureCount = m_textures.size();
  const size_t newTextureCount = model.textures.size();

  // --- Shrink (undo): deferred-free the removed tail images; their views may still be referenced by
  // in-flight frames through a now-unused descriptor slot. Texture entries are shallow image-view
  // copies (owned by m_images), so shrinking m_textures frees nothing on its own.
  for(size_t i = newImageCount; i < oldImageCount; ++i)
    destroyImageDeferred(m_images[i].imageTexture);
  if(newImageCount < oldImageCount)
    m_images.resize(newImageCount);
  if(newTextureCount < oldTextureCount)
    m_textures.resize(newTextureCount);

  // --- Grow (import / redo): load + create the new tail images.
  if(newImageCount > oldImageCount)
  {
    const std::vector<std::filesystem::path> imageSearchPaths = resolveImageSearchPaths(scn);
    m_images.resize(newImageCount);
    for(size_t i = oldImageCount; i < newImageCount; ++i)
    {
      m_images[i].imgName = getImageName(model.images[i], i);
      loadImage(resolveImageDiskPath(model, imageSearchPaths, i), model, i);  // failure -> magenta default below
    }
    syncTinyGltfImageDimensionsFromLoadedImages(scn.getModel(), m_images);
    for(size_t i = oldImageCount; i < newImageCount; ++i)
      materializeImage(cmd, staging, i);
  }

  // Import / undo never change samplers, but keep the array consistent with the model in general.
  ensureSamplers(model);

  // --- Grow textures: append the new tail texture views.
  if(newTextureCount > oldTextureCount)
  {
    m_textures.reserve(newTextureCount);
    for(size_t t = oldTextureCount; t < newTextureCount; ++t)
      appendTextureView(model, t);
  }

  // Refresh the per-texture tables (cheap, CPU only) so uploadMaterials bakes the correct samplerIndex
  // and source-format flags for any new textures.
  buildTextureSamplerSlots(model);
  buildTextureFormatFlags(model);

  // Flush pending appends (default images from failed loads). No-op when createImage already flushed.
  staging.cmdUploadAppended(cmd);
}

//--------------------------------------------------------------------------------------------------
// Reload one unused image in place -- see header. Same load + materialize steps as the grow branch of
// syncTextureTail, for a single slot that already exists.
void nvvkgltf::SceneVk::replaceImage(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, nvvkgltf::Scene& scn, size_t imageIndex)
{
  const tinygltf::Model& model = scn.getModel();
  if(imageIndex >= m_images.size() || imageIndex >= model.images.size()
     || !scn.editor().canReloadImageInPlace(static_cast<int>(imageIndex)))
    return;  // a texture would keep the retired view

  destroyImageDeferred(m_images[imageIndex].imageTexture);  // an in-flight frame may still sample the old view
  m_images[imageIndex] = SceneImage{};

  m_images[imageIndex].imgName = getImageName(model.images[imageIndex], imageIndex);
  loadImage(resolveImageDiskPath(model, resolveImageSearchPaths(scn), imageIndex), model, imageIndex);  // failure -> default below
  syncTinyGltfImageDimensionsFromLoadedImages(scn.getModel(), m_images);
  materializeImage(cmd, staging, imageIndex);
  staging.cmdUploadAppended(cmd);
}

//--------------------------------------------------------------------------------------------------
// Merge/reference append rebuild -- see header. Mirrors create()'s sequence but replaces destroy() with
// destroyGeometry() (existing textures/images/samplers/material buffers survive) and createTextureImages()
// with syncTextureTail() (only the new tail images are loaded). Geometry, render nodes, materials and
// lights are re-derived in full from the grown model; that is CPU-cheap and touches no disk.
void nvvkgltf::SceneVk::recreatePreservingTextures(VkCommandBuffer cmd, nvvk::CmdUploaderInterface& staging, nvvkgltf::Scene& scn)
{
  nvutils::ScopedTimer   st(__FUNCTION__);
  const tinygltf::Model& model = scn.getModel();

  destroyGeometry();        // frees vertex/index/renderPrim/sceneDesc buffers only -- textures/materials survive
  m_sceneDescDirty = true;  // sceneDesc buffer was freed above; force flushSceneDescIfDirty to recreate it

  // Reconcile textures first so the new tail's sampler slots and source-format flags are resolved
  // before uploadMaterials bakes them into GltfTextureInfo.
  syncTextureTail(cmd, staging, scn);  // preserve existing images/textures; load + append only the new tail

  uploadMaterials(staging, scn);  // empty dirty set -> full material-cache rebuild + buffer grow/upload
  uploadRenderNodes(staging, scn);
  createVertexBuffers(cmd, staging, scn);
  uploadLights(staging, scn);
  loadIesProfiles(staging, scn);  // re-derived in full -- cheap, and picks up profiles from a merged-in file

  (void)flushSceneDescIfDirty(staging, scn);

  if(m_rayTracingEnabled)
  {
    m_sceneOmm.create(cmd, staging, scn);
    m_sceneDescDirty = true;  // see SceneVk::create
    (void)flushSceneDescIfDirty(staging, scn);
  }
}

void nvvkgltf::SceneVk::buildTextureSamplerSlots(const tinygltf::Model& model)
{
  m_textureSlots.samplerSlots.resize(model.textures.size());
  for(size_t i = 0; i < model.textures.size(); ++i)
  {
    const int s                    = model.textures[i].sampler;
    m_textureSlots.samplerSlots[i] = (s >= 0 && s < static_cast<int>(model.samplers.size())) ? (s + 1) : 0;
  }
}

//--------------------------------------------------------------------------------------------------
// Number of color components a sampled VkFormat actually carries. Vulkan synthesizes the missing
// ones (0 for G/B, 1 for A), so a consumer that needs a component the format does not store must
// know. Only the formats our image loaders can produce are listed; anything else falls back to 4,
// which disables the special-casing rather than guessing wrong.
static uint32_t vkFormatColorComponentCount(VkFormat format)
{
  switch(format)
  {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_SRGB:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
    case VK_FORMAT_EAC_R11_UNORM_BLOCK:
    case VK_FORMAT_EAC_R11_SNORM_BLOCK:
      return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_SRGB:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
    case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      return 2;
    default:
      return 4;
  }
}

//--------------------------------------------------------------------------------------------------
// Flag textures whose source image decoded to an exactly two-channel format. Such a texture samples
// real X and Y with a synthetic 0 for blue, which is what a tangent-space normal map needs to rebuild
// Z from instead of decoding that 0 to -1 (BC5 / R8G8 normal maps store only X and Y).
//
// Single-channel formats are deliberately excluded: their green channel is synthetic too, so there is
// no second axis to reconstruct from -- and the loader already expands one-channel images to RRR1
// (see gltf_image_loader.cpp), which means their blue channel is not a synthetic 0 in the first place.
void nvvkgltf::SceneVk::buildTextureFormatFlags(const tinygltf::Model& model)
{
  m_textureSlots.twoChannelSource.assign(model.textures.size(), 0);
  for(size_t i = 0; i < model.textures.size(); ++i)
  {
    const int sourceImage = tinygltf::utils::getTextureImageIndex(model.textures[i]);
    if(sourceImage < 0 || sourceImage >= static_cast<int>(m_images.size()))
      continue;

    // m_images[].format is the decoded source format; it stays VK_FORMAT_UNDEFINED for images that
    // failed to load (a 4-channel magenta default is substituted), which maps to 4 components below.
    m_textureSlots.twoChannelSource[i] = vkFormatColorComponentCount(m_images[sourceImage].format) == 2 ? 1 : 0;
  }
}

//--------------------------------------------------------------------------------------------------
// Identify images that must use sRGB format (e.g. base color). Stored in m_sRgbImages for createImage.
void nvvkgltf::SceneVk::findSrgbImages(const tinygltf::Model& model)
{
  // Recompute from scratch so the set reflects only the current model. The incremental import path
  // (syncTextureTail) calls this without a preceding destroy(), so a stale sRGB flag for an image index
  // that undo removed must not survive and misclassify a different image later appended at that index.
  m_sRgbImages.clear();

  // Lambda helper functions
  auto addImage = [&](int texID) {
    if(texID > -1)
    {
      const tinygltf::Texture& texture = model.textures[texID];
      m_sRgbImages.insert(tinygltf::utils::getTextureImageIndex(texture));
    }
  };

  // For images in extensions
  auto addImageFromExtension = [&](const tinygltf::Material& mat, const std::string extName, const std::string name) {
    const auto& ext = mat.extensions.find(extName);
    if(ext != mat.extensions.end())
    {
      if(ext->second.Has(name))
      {
        const auto& texInfo = ext->second.Get(name);
        if(texInfo.Has("index"))
          addImage(texInfo.Get("index").GetNumberAsInt());
      }
    }
  };

  // Loop over all materials and find the sRgb textures
  for(tinygltf::Material const& mat : model.materials)
  {
    // https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metallic-roughness-material
    addImage(mat.pbrMetallicRoughness.baseColorTexture.index);
    addImage(mat.emissiveTexture.index);

    // https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_specular/README.md#extending-materials
    addImageFromExtension(mat, "KHR_materials_specular", "specularColorTexture");

    // https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_sheen/README.md#sheen
    addImageFromExtension(mat, "KHR_materials_sheen", "sheenColorTexture");

    // https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_diffuse_transmission
    addImageFromExtension(mat, "KHR_materials_diffuse_transmission", "diffuseTransmissionColorTexture");

    // KHR_materials_scatter: multiscatterColorTexture is "stored in the RGB channels and encoded
    // in sRGB". The legacy KHR_materials_volume_scatter name is still read on load, so flag both.
    addImageFromExtension(mat, KHR_MATERIALS_SCATTER_EXTENSION_NAME, "multiscatterColorTexture");
    addImageFromExtension(mat, KHR_MATERIALS_VOLUME_SCATTER_EXTENSION_NAME, "multiscatterColorTexture");

    // **Deprecated** but still used with some scenes
    // https://kcoley.github.io/glTF/extensions/2.0/Khronos/KHR_materials_pbrSpecularGlossiness
    addImageFromExtension(mat, "KHR_materials_pbrSpecularGlossiness", "diffuseTexture");
    addImageFromExtension(mat, "KHR_materials_pbrSpecularGlossiness", "specularGlossinessTexture");
  }

  // Special, if the 'extra' in the texture has a gamma defined greater than 1.0, it is sRGB
  for(tinygltf::Texture const& texture : model.textures)
  {
    if(texture.extras.Has("gamma") && texture.extras.Get("gamma").GetNumberAsDouble() > 1.0)
    {
      m_sRgbImages.insert(tinygltf::utils::getTextureImageIndex(texture));
    }
  }

  // glTF 2.1 asset.thumbnail is deliberately NOT here: ImGui writes the texels straight to the gamma-space
  // swapchain, so it wants the stored bytes (UNORM view); an sRGB view would decode them and look dark.
  // (A texture that also uses the image as base color still makes it sRGB.)
}

//--------------------------------------------------------------------------------------------------
// Load glTF image by ID from disk or embedded buffer; populate m_images[imageID] (size, format, mipData).
bool nvvkgltf::SceneVk::loadImage(const std::filesystem::path& diskPath, const tinygltf::Model& model, uint64_t imageID)
{
  const tinygltf::Image& gltfImage = model.images[imageID];
  SceneImage&            outImage  = m_images[imageID];

  // Is this an embedded image?
  const int bufferViewIndex = gltfImage.bufferView;
  if(bufferViewIndex >= 0)
  {
    // Get the buffer data; make sure it's in range.
    // Images use buffer views, so we can't use nvvkgltf's Accessor utilities
    // and must load it manually.
    if(static_cast<size_t>(bufferViewIndex) >= model.bufferViews.size())
    {
      LOGW("The buffer view index (%i) for image %" PRIu64 " was out of range.\n", bufferViewIndex, imageID);
      return false;
    }

    const tinygltf::BufferView& bufferView  = model.bufferViews[bufferViewIndex];
    const int                   bufferIndex = bufferView.buffer;
    if(bufferIndex < 0 || static_cast<size_t>(bufferIndex) >= model.buffers.size())
    {
      LOGW("The buffer index (%i) from the buffer view (%i) for image %" PRIu64 " was out of range.\n", bufferIndex,
           bufferViewIndex, imageID);
      return false;
    }

    const tinygltf::Buffer& buffer = model.buffers[bufferIndex];
    // Make sure the data's in-bounds. TinyGLTF doesn't seem to verify this (!)
    const size_t byteOffset = bufferView.byteOffset;
    const size_t byteLength = bufferView.byteLength;
    if(byteOffset >= buffer.data.size() || byteLength > buffer.data.size() - byteOffset)
    {
      LOGW("The buffer offset (%zu) and length (%zu) were out-of-range for buffer %i, which has length %zu, for image %" PRIu64 ".\n",
           byteOffset, byteLength, bufferIndex, buffer.data.size(), imageID);
      return false;
    }

    loadImageFromMemory(imageID, &buffer.data[byteOffset], byteLength);
  }
  else if(!gltfImage.image.empty())
  {
    // Image data was stored by our callback (e.g., from a data URI)
    loadImageFromMemory(imageID, gltfImage.image.data(), gltfImage.image.size());
  }
  else if(!diskPath.empty())
  {
    // Image from disk
    nvutils::FileReadMapping fileMapping;
    if(!fileMapping.open(diskPath))
    {
      LOGW("The file for image %" PRIu64 " (%s) could not be opened.\n", imageID, nvutils::utf8FromPath(diskPath).c_str());
      return false;
    }

    loadImageFromMemory(imageID, fileMapping.data(), fileMapping.size());
  }
  else
  {
    if(!gltfImage.uri.empty())
      LOGW("The file for image %" PRIu64 " (%s) could not be found.\n", imageID, gltfImage.uri.c_str());
    else
      LOGW("Image %" PRIu64 " has no data source (no bufferView, no stored data, and no URI).\n", imageID);
    return false;
  }

  return true;
}

//--------------------------------------------------------------------------------------------------
// Load image from memory (e.g. embedded glTF buffer). Fills m_images[imageID] size, format, mipData.
// Custom callback is tried first; then ImageLoader decodes DDS, KTX, WebP, or stb_image formats.
void nvvkgltf::SceneVk::loadImageFromMemory(uint64_t imageID, const void* data, size_t byteLength)
{
  SceneImage& image = m_images[imageID];
  image.srgb        = m_sRgbImages.find(static_cast<int>(imageID)) != m_sRgbImages.end();

  if(m_imageLoadCallback && m_imageLoadCallback(image, data, byteLength))
    return;

  LoadedImageData loaded;
  if(!nvvkgltf::loadFromMemory(loaded, data, byteLength, image.srgb, imageID))
    return;

  image.format           = loaded.format;
  image.size             = loaded.size;
  image.mipData          = std::move(loaded.mipData);
  image.componentMapping = loaded.componentMapping;
}

//--------------------------------------------------------------------------------------------------
// Create a Vulkan image from a populated SceneImage (size, format, mipData). Returns false if invalid.
bool nvvkgltf::SceneVk::createImage(const VkCommandBuffer& cmd, nvvk::CmdUploaderInterface& staging, SceneImage& image)
{
  if(image.size.width == 0 || image.size.height == 0)
    return false;

  VkFormat   format  = image.format;
  VkExtent2D imgSize = image.size;

  // Check if we can generate mipmap with the the incoming image
  bool               canGenerateMipmaps = false;
  VkFormatProperties formatProperties;
  vkGetPhysicalDeviceFormatProperties(m_physicalDevice, format, &formatProperties);

  // Skip formats the device cannot sample (e.g. ASTC from EXT_texture_astc on desktop GPUs).
  // Returning false lets the caller substitute a default image instead of crashing in vkCreateImage.
  if((formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
  {
    LOGW("Image '%s' uses a format (%d) not supported by this device; skipping (using default image).\n",
         image.imgName.c_str(), static_cast<int>(format));
    return false;
  }

  if((formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) == VK_FORMAT_FEATURE_BLIT_DST_BIT)
  {
    canGenerateMipmaps = true;
  }
  VkImageCreateInfo imageCreateInfo = DEFAULT_VkImageCreateInfo;
  imageCreateInfo.extent            = VkExtent3D{imgSize.width, imgSize.height, 1};
  imageCreateInfo.format            = format;
  imageCreateInfo.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

  // Mip-mapping images were defined (.ktx, .dds), use the number of levels defined
  if(image.mipData.size() > 1)
  {
    imageCreateInfo.mipLevels = static_cast<uint32_t>(image.mipData.size());
  }
  else if(canGenerateMipmaps && m_generateMipmaps)
  {
    // Compute the number of mipmaps levels
    imageCreateInfo.mipLevels = nvvk::mipLevels(imgSize);
  }

  // Use custom view info with component mapping (e.g. for grayscale textures)
  VkImageViewCreateInfo imageViewCreateInfo = DEFAULT_VkImageViewCreateInfo;
  imageViewCreateInfo.components            = image.componentMapping;

  nvvk::Image resultImage;
  NVVK_CHECK(m_alloc->createImage(resultImage, imageCreateInfo, imageViewCreateInfo));
  NVVK_DBG_NAME(resultImage.image);
  NVVK_DBG_NAME(resultImage.descriptor.imageView);

  // Track the image allocation
  m_memoryTracker.track(kMemCategoryImages, resultImage.allocation);

  // Set the initial layout to TRANSFER_DST_OPTIMAL
  resultImage.descriptor.imageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;  // Setting this, tells the appendImage that the image is in this layout (no need to transfer)
  nvvk::cmdImageMemoryBarrier(cmd, {resultImage.image, VK_IMAGE_LAYOUT_UNDEFINED, resultImage.descriptor.imageLayout});

  // Upload one mip level as a full-image append when it fits, or split it into
  // horizontal row-strips when it exceeds the staging block-size limit
  // (nvvk::BufferCircularAllocator asserts size <= blockSize per subAllocate).
  // Row-strip chunking keeps the pattern used by SceneVk (linear per-row layout)
  // and works for arbitrarily large mips (e.g. 8K/16K, 16-bpc, HDR32F).
  auto uploadMipLevel = [&](uint32_t mip, const VkExtent3D& mipExtent, std::span<const char> mipBytes) {
    VkImageSubresourceLayers subresource{};
    subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    subresource.layerCount = 1;
    subresource.mipLevel   = mip;

    // Per-append cap matches the FrameUploader block size configured in renderer.cpp
    // (`kFrameUploaderBlockSize` in staging_config.hpp). Sharing the single symbol
    // keeps this chunking in lock-step with the app-owned `blockSize`, so lowering
    // that value cannot silently reintroduce the assertion at
    // buffer_circular_allocator.cpp:236 (`size <= blockSize`).
    constexpr size_t kAppendCap = static_cast<size_t>(kFrameUploaderBlockSize);

    const size_t   mipSize     = mipBytes.size();
    const uint32_t height      = std::max(1u, mipExtent.height);
    const size_t   bytesPerRow = mipSize / height;

    // If the mip fits in one shot, or we can't derive a clean per-row size
    // (e.g. compressed formats with padding), fall back to a single append.
    // Compressed KTX/DDS payloads today are far smaller than kAppendCap, so this
    // is a safe fall-back for the current asset formats.
    if(mipSize <= kAppendCap || bytesPerRow == 0 || bytesPerRow * height != mipSize)
    {
      NVVK_CHECK(staging.appendImageSub(resultImage, {0, 0, 0}, mipExtent, subresource, mipSize, mipBytes.data(),
                                        resultImage.descriptor.imageLayout));
      return;
    }

    // Rows per strip = as many full rows as fit under the cap, aligned down to the
    // format's texel-block height so block-compressed formats stay on block
    // boundaries: 1 for uncompressed, 4 for BC/ETC/EAC, and 4/5/6/8/10/12 for the
    // various ASTC variants (see getFormatBlockHeight()). Cropping a strip mid-block
    // would send partial blocks to vkCmdCopyBufferToImage and corrupt the upload.
    const uint32_t blockH       = getFormatBlockHeight(image.format);
    uint32_t       rowsPerStrip = static_cast<uint32_t>(kAppendCap / bytesPerRow);
    rowsPerStrip -= rowsPerStrip % blockH;  // align down to a whole number of block rows
    if(rowsPerStrip == 0)
    {
      // The cap can't hold even a single block row. Fall back to a single append;
      // if the mip still exceeds the cap the underlying allocator will assert, matching
      // the pre-existing behaviour for pathologically wide compressed mips.
      NVVK_CHECK(staging.appendImageSub(resultImage, {0, 0, 0}, mipExtent, subresource, mipSize, mipBytes.data(),
                                        resultImage.descriptor.imageLayout));
      return;
    }
    rowsPerStrip = std::min(rowsPerStrip, height);

    for(uint32_t y = 0; y < height; y += rowsPerStrip)
    {
      const uint32_t   stripH = std::min(rowsPerStrip, height - y);
      const VkOffset3D offset{0, static_cast<int32_t>(y), 0};
      const VkExtent3D extent{mipExtent.width, stripH, 1};
      const size_t     stripBytes = static_cast<size_t>(stripH) * bytesPerRow;
      NVVK_CHECK(staging.appendImageSub(resultImage, offset, extent, subresource, stripBytes,
                                        mipBytes.data() + static_cast<size_t>(y) * bytesPerRow, resultImage.descriptor.imageLayout));
    }
  };

  uploadMipLevel(0, imageCreateInfo.extent, std::span<const char>(image.mipData[0]));
  staging.cmdUploadAppended(cmd);  // Upload the first mip level

  // The image require to generate the mipmaps
  if(image.mipData.size() == 1 && (canGenerateMipmaps && m_generateMipmaps))
  {
    nvvk::cmdGenerateMipmaps(cmd, resultImage.image, imgSize, imageCreateInfo.mipLevels, 1, resultImage.descriptor.imageLayout);
  }
  else
  {
    for(uint32_t mip = 1; mip < (uint32_t)imageCreateInfo.mipLevels; mip++)
    {
      const VkExtent3D mipExtent{std::max(1u, image.size.width >> mip), std::max(1u, image.size.height >> mip), 1};

      if(mipExtent.width > 0 && mipExtent.height > 0)
      {
        uploadMipLevel(mip, mipExtent, std::span<const char>(image.mipData[mip]));
      }
    }
    // Upload all the mip levels
    staging.cmdUploadAppended(cmd);
  }
  // Barrier to change the layout to SHADER_READ_ONLY_OPTIMAL
  resultImage.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  nvvk::cmdImageMemoryBarrier(cmd, {resultImage.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, resultImage.descriptor.imageLayout});

  if(!image.imgName.empty())
  {
    nvvk::DebugUtil::getInstance().setObjectName(resultImage.image, image.imgName);
  }
  else
  {
    NVVK_DBG_NAME(resultImage.image);
  }

  // Clear image.mipData as it is no longer needed
  // image.srgb and image.imgName are preserved
  image.imageTexture = resultImage;
  image.mipData.clear();

  return true;
}

std::vector<shaderio::GltfLight> getShaderLights(const std::vector<nvvkgltf::RenderLight>& renderlights,
                                                 const std::vector<tinygltf::Light>&       gltfLights)
{
  std::vector<shaderio::GltfLight> lightsInfo;
  lightsInfo.reserve(renderlights.size());
  for(auto& l : renderlights)
  {
    shaderio::GltfLight info{};
    info.position  = l.worldMatrix[3];
    info.direction = glm::normalize(glm::vec3(-l.worldMatrix[2]));

    if(l.light >= 0 && l.light < static_cast<int>(gltfLights.size()))
    {
      // KHR_lights_punctual light (possibly also carrying EXT_lights_ies).
      const auto& gltfLight = gltfLights[l.light];
      info.innerAngle       = static_cast<float>(gltfLight.spot.innerConeAngle);
      info.outerAngle       = static_cast<float>(gltfLight.spot.outerConeAngle);
      info.color = gltfLight.color.size() == 3 ? glm::vec3(gltfLight.color[0], gltfLight.color[1], gltfLight.color[2]) :
                                                 glm::vec3(1.0f);
      info.intensity = static_cast<float>(gltfLight.intensity);
      info.type      = gltfLight.type == "point" ? shaderio::eLightTypePoint :
                       gltfLight.type == "spot"  ? shaderio::eLightTypeSpot :
                                                   shaderio::eLightTypeDirectional;
      info.radius = gltfLight.extras.Has("radius") ? float(gltfLight.extras.Get("radius").GetNumberAsDouble()) : 0.0f;
      if(info.type == shaderio::eLightTypeDirectional)
      {
        const double sun_distance     = 149597870.0;  // km
        double       angular_size_rad = 2.0 * std::atan(info.radius / sun_distance);
        info.angularSizeOrInvRange    = static_cast<float>(angular_size_rad);
      }
      else
      {
        info.angularSizeOrInvRange = (gltfLight.range > 0.0) ? 1.0f / static_cast<float>(gltfLight.range) : 0.0f;
      }
    }
    else
    {
      // Pure EXT_lights_ies (no KHR_lights_punctual): IES profile governs angular distribution;
      // base intensity and color come from the node-level multiplier/color below.
      info.color                 = glm::vec3(1.0f);
      info.intensity             = 1.0f;
      info.type                  = shaderio::eLightTypePoint;
      info.innerAngle            = 0.0f;
      info.outerAngle            = glm::radians(90.0f);
      info.angularSizeOrInvRange = 0.0f;  // infinite range
      info.radius                = 0.0f;
    }

    // EXT_lights_ies: fold the node's multiplier/color tint into the light's own color/intensity
    // (the shader only needs the profile index to reshape the angular distribution; see
    // shaders/gltf_light_ies.h.slang).
    info.iesProfile = l.iesProfile;
    if(info.iesProfile >= 0)
    {
      info.color *= l.iesColor;
      info.intensity *= l.iesMultiplier;
    }

    lightsInfo.emplace_back(info);
  }
  return lightsInfo;
}

//========== Destroy ==========

//--------------------------------------------------------------------------------------------------
// Release only geometry resources (vertex/index buffers, render primitives, scene descriptor).
// Preserves textures and materials. Use for geometry-only rebuilds (e.g. tangent generation).
void nvvkgltf::SceneVk::destroyGeometry()
{
  for(auto& vertexBuffer : m_vertexBuffers)
  {
    if(vertexBuffer.position.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.position.allocation);
      m_alloc->destroyBuffer(vertexBuffer.position);
    }
    if(vertexBuffer.normal.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.normal.allocation);
      m_alloc->destroyBuffer(vertexBuffer.normal);
    }
    if(vertexBuffer.tangent.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.tangent.allocation);
      m_alloc->destroyBuffer(vertexBuffer.tangent);
    }
    if(vertexBuffer.texCoord0.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.texCoord0.allocation);
      m_alloc->destroyBuffer(vertexBuffer.texCoord0);
    }
    if(vertexBuffer.texCoord1.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.texCoord1.allocation);
      m_alloc->destroyBuffer(vertexBuffer.texCoord1);
    }
    if(vertexBuffer.color.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, vertexBuffer.color.allocation);
      m_alloc->destroyBuffer(vertexBuffer.color);
    }
  }
  m_vertexBuffers.clear();

  for(auto& indicesBuffer : m_bIndices)
  {
    if(indicesBuffer.buffer != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryGeometry, indicesBuffer.allocation);
      m_alloc->destroyBuffer(indicesBuffer);
    }
  }
  m_bIndices.clear();

  if(m_bRenderPrim.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bRenderPrim.allocation);
    m_alloc->destroyBuffer(m_bRenderPrim);
    m_bRenderPrim = {};  // Reset to ensure clean state
  }

  if(m_bSceneDesc.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bSceneDesc.allocation);
    m_alloc->destroyBuffer(m_bSceneDesc);
    m_bSceneDesc = {};  // Reset to ensure clean state
  }
}

//--------------------------------------------------------------------------------------------------
// Release all Vulkan resources (geometry, scene data buffers, textures, images). Idempotent.
void nvvkgltf::SceneVk::destroy()
{
  destroyGeometry();
  m_sceneOmm.destroy();

  // Destroy remaining scene data buffers
  if(m_bMaterial.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bMaterial.allocation);
    m_alloc->destroyBuffer(m_bMaterial);
    m_bMaterial = {};  // Reset to ensure clean state
  }
  if(m_bTextureInfos.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bTextureInfos.allocation);
    m_alloc->destroyBuffer(m_bTextureInfos);
    m_bTextureInfos = {};  // Reset to ensure clean state
  }
  if(m_bLights.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bLights.allocation);
    m_alloc->destroyBuffer(m_bLights);
    m_bLights = {};  // Reset to ensure clean state
  }
  if(m_bIesProfiles.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bIesProfiles.allocation);
    m_alloc->destroyBuffer(m_bIesProfiles);
    m_bIesProfiles = {};  // Reset to ensure clean state
  }
  if(m_bEmissiveTriangles.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bEmissiveTriangles.allocation);
    m_alloc->destroyBuffer(m_bEmissiveTriangles);
    m_bEmissiveTriangles = {};  // Reset to ensure clean state
  }
  m_numEmissiveTriangles = 0;
  if(m_bRenderNode.buffer != VK_NULL_HANDLE)
  {
    m_memoryTracker.untrack(kMemCategorySceneData, m_bRenderNode.allocation);
    m_alloc->destroyBuffer(m_bRenderNode);
    m_bRenderNode = {};  // Reset to ensure clean state
  }

  // Destroy samplers, textures and images. Samplers are a deduplicated array now (one release each),
  // and texture entries are shallow image-view copies of m_images (no per-texture sampler to release).
  for(VkSampler sampler : m_samplers)
  {
    m_samplerPool->releaseSampler(sampler);
  }
  for(auto& image : m_images)
  {
    if(image.imageTexture.image != VK_NULL_HANDLE)
    {
      m_memoryTracker.untrack(kMemCategoryImages, image.imageTexture.allocation);
      m_alloc->destroyImage(image.imageTexture);
    }
  }
  m_images.clear();
  m_textures.clear();
  m_samplers.clear();
  m_textureSlots.clear();

  m_sRgbImages.clear();

  m_materialCache.clear();
}

//========== Debug Validation (debug builds only) ==========

#ifndef NDEBUG

void nvvkgltf::SceneVk::debugUpdateShadowCopy(const nvvkgltf::Scene& scn)
{
  const auto& rn = scn.getRenderNodes();
  m_debugLastUploadedRN.resize(rn.size());
  for(size_t i = 0; i < rn.size(); i++)
  {
    m_debugLastUploadedRN[i].materialID   = rn[i].materialID;
    m_debugLastUploadedRN[i].renderPrimID = rn[i].renderPrimID;
  }
}

std::vector<nvvkgltf::SceneVk::GpuSyncMismatch> nvvkgltf::SceneVk::validateGpuSync(const nvvkgltf::Scene& scene,
                                                                                   const std::vector<VkAccelerationStructureInstanceKHR>& tlasInstances) const
{
  std::vector<GpuSyncMismatch> mismatches;
  const auto&                  renderNodes = scene.getRenderNodes();
  char                         buf[256];

  size_t gpuRNCount = m_bRenderNode.bufferSize / sizeof(shaderio::GltfRenderNode);
  if(gpuRNCount != renderNodes.size())
  {
    snprintf(buf, sizeof(buf), "RenderNode count: GPU buffer holds %zu but CPU has %zu", gpuRNCount, renderNodes.size());
    mismatches.push_back({buf});
  }

  if(m_debugLastUploadedRN.size() != renderNodes.size())
  {
    snprintf(buf, sizeof(buf), "RenderNode shadow: uploaded %zu but CPU has %zu", m_debugLastUploadedRN.size(),
             renderNodes.size());
    mismatches.push_back({buf});
  }
  else
  {
    for(size_t i = 0; i < renderNodes.size(); i++)
    {
      if(m_debugLastUploadedRN[i].materialID != renderNodes[i].materialID
         || m_debugLastUploadedRN[i].renderPrimID != renderNodes[i].renderPrimID)
      {
        snprintf(buf, sizeof(buf), "RenderNode[%zu]: GPU mat=%d prim=%d, CPU mat=%d prim=%d", i,
                 m_debugLastUploadedRN[i].materialID, m_debugLastUploadedRN[i].renderPrimID, renderNodes[i].materialID,
                 renderNodes[i].renderPrimID);
        mismatches.push_back({buf});
      }
    }
  }

  if(tlasInstances.size() != renderNodes.size())
  {
    snprintf(buf, sizeof(buf), "TLAS instance count: %zu but CPU has %zu render nodes", tlasInstances.size(),
             renderNodes.size());
    mismatches.push_back({buf});
  }
  else
  {
    for(size_t i = 0; i < renderNodes.size(); i++)
    {
      if(tlasInstances[i].instanceCustomIndex != static_cast<uint32_t>(renderNodes[i].renderPrimID))
      {
        snprintf(buf, sizeof(buf), "TLAS[%zu].instanceCustomIndex=%u but CPU renderPrimID=%d", i,
                 tlasInstances[i].instanceCustomIndex, renderNodes[i].renderPrimID);
        mismatches.push_back({buf});
      }
    }
  }

  size_t gpuMatCount = m_bMaterial.bufferSize / sizeof(shaderio::GltfShadeMaterial);
  if(gpuMatCount < scene.getModel().materials.size())
  {
    snprintf(buf, sizeof(buf), "Material buffer: GPU holds %zu but CPU has %zu", gpuMatCount, scene.getModel().materials.size());
    mismatches.push_back({buf});
  }

  return mismatches;
}

#endif  // NDEBUG

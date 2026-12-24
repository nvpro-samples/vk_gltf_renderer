/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// Core Scene class: loads glTF files (via tinygltf), flattens the node
// hierarchy into render instances, computes bounding boxes, optimizes
// meshes (meshoptimizer), generates tangents, and provides the host-side
// data model that SceneVk uploads to the GPU for rendering.
//

#include <algorithm>
#include <execution>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <glm/gtx/norm.hpp>
#include <fmt/format.h>
#include <meshoptimizer/src/meshoptimizer.h>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/parallel_work.hpp>
#include <nvutils/timers.hpp>

#include "gltf_scene.hpp"
#include "gltf_scene_animation.hpp"
#include "gltf_interactivity_instance.hpp"
#include "gltf_scene_editor.hpp"
#include "gltf_scene_validator.hpp"
#include "gltf_compact_model.hpp"
#include "gltf_environment_sky.hpp"
#include "gltf_animation_pointer.hpp"
#include "gltf_interactivity_scene_animation.hpp"
#include "gltf_interactivity_scene_pointer.hpp"
#include "gltf_scene_loading.hpp"
#include "gltf_scene_merger.hpp"
#include "gltf_version.hpp"
#include "load_progress.hpp"
#include "tinygltf_utils.hpp"
#include "version.hpp"

using namespace nvvkgltf::detail;

namespace {

// A GLB version 2 file holds at most 4 GiB; what the JSON and headers need is kept out of the data.
constexpr uint64_t kGlbV2MaxPayload = 0xFFFFFFFFull - (16ull << 20);

// The container version (2 or 3) of the binary glTF `file`; 0 for anything else.
int glbContainerVersion(const std::filesystem::path& file)
{
  std::ifstream in(file, std::ios::binary);
  unsigned char header[8] = {};
  if(!in.read(reinterpret_cast<char*>(header), sizeof(header)) || std::memcmp(header, "glTF", 4) != 0)
    return 0;
  const uint32_t version = header[4] | (header[5] << 8) | (header[6] << 16) | (uint32_t(header[7]) << 24);
  return version == 2 || version == 3 ? static_cast<int>(version) : 0;
}

}  // namespace

//--------------------------------------------------------------------------------------------------
// Load .gltf or .glb into model using shared TinyGLTF config (no external file limit, image bytes stored raw).
// Returns true on success. On failure, outError and outWarn are set for caller to log.
//--------------------------------------------------------------------------------------------------
bool nvvkgltf::detail::loadGltfFile(const std::filesystem::path&      filename,
                                    tinygltf::Model&                  model,
                                    std::string*                      outError,
                                    std::string*                      outWarn,
                                    const AliasContext*               aliasCtx,
                                    const std::vector<unsigned char>* memory)
{
  const std::string  filenameUtf8 = nvutils::utf8FromPath(filename);
  tinygltf::TinyGLTF tcontext;
  std::string        warn;
  std::string        error;
  tcontext.SetMaxExternalFileSize(-1);
  tcontext.SetImageLoader(
      [](tinygltf::Image* image, const int /* image_idx */, std::string* /* err */, std::string* /* warn */,
         int /* req_width */, int /* req_height */, const unsigned char* bytes, int size, void* /*user_data */) {
        if(bytes != nullptr && size > 0)
        {
          image->image.assign(bytes, bytes + size);
          image->as_is = true;  // still the encoded file, not decoded pixels (see the image writer in save())
        }
        return true;
      },
      nullptr);

  // Points the images whose URI is aliased at what the alias names; set with the alias callbacks below.
  std::function<void(tinygltf::Model&)> applyImageAliases;

  // glTF 2.1: apply this file's aliases by intercepting inner file reads (buffers/images). Any inner
  // URI matching an alias is served from the aliased entry in the owner's files[] table instead.
  if(aliasCtx != nullptr && aliasCtx->aliases != nullptr && !aliasCtx->aliases->empty() && aliasCtx->ownerFiles != nullptr)
  {
    const AliasContext ctx = *aliasCtx;  // capture by value into the callbacks

    // What the alias that `filepath` (a path in the child's folder) matches points at: the bytes of a
    // file the owner stores itself, or else a file on disk. Neither if no alias matches.
    struct Target
    {
      bool                              matched = false;
      const std::vector<unsigned char>* bytes   = nullptr;
      std::string                       path;
    };
    auto resolve = [ctx](const std::string& filepath) {
      Target target;

      std::error_code ec;
      const std::filesystem::path rel = std::filesystem::relative(nvutils::pathFromUtf8(filepath), ctx.childBaseDir, ec);
      if(ec || rel.empty())
        return target;
      const std::string innerUri = rel.generic_string();
      for(const tinygltf::FileAlias& a : *ctx.aliases)
      {
        if(a.alias != innerUri || a.file < 0 || a.file >= static_cast<int>(ctx.ownerFiles->size()))
          continue;
        const tinygltf::File& file = (*ctx.ownerFiles)[a.file];
        if(ctx.targetBytes != nullptr)
          if(const std::map<int, std::vector<unsigned char>>::const_iterator it = ctx.targetBytes->find(a.file);
             it != ctx.targetBytes->end())
          {
            target.matched = true;
            target.bytes   = &it->second;
            return target;
          }
        if(!file.uri.empty())
        {
          target.matched = true;
          target.path =
              nvutils::utf8FromPath(ctx.ownerBaseDir / nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(file.uri)));
        }
        return target;
      }
      return target;
    };

    tinygltf::FsCallbacks fs{};
    fs.ExpandFilePath = &tinygltf::ExpandFilePath;
    fs.WriteWholeFile = &tinygltf::WriteWholeFile;
    fs.user_data      = nullptr;
    // The file reads of a loader check that a file exists and how big it is before reading it, so all
    // three answer for an aliased URI, which need not be a file of its own.
    fs.FileExists = [resolve](const std::string& filepath, void*) -> bool {
      const Target target = resolve(filepath);
      if(target.bytes != nullptr)
        return true;
      return tinygltf::FileExists(target.matched ? target.path : filepath, nullptr);
    };
    fs.GetFileSizeInBytes = [resolve](size_t* size, std::string* err, const std::string& filepath, void*) -> bool {
      const Target target = resolve(filepath);
      if(target.bytes != nullptr)
      {
        *size = target.bytes->size();
        return true;
      }
      return tinygltf::GetFileSizeInBytes(size, err, target.matched ? target.path : filepath, nullptr);
    };
    fs.ReadWholeFile = [resolve](std::vector<unsigned char>* out, std::string* err, const std::string& filepath, void*) -> bool {
      const Target target = resolve(filepath);
      if(target.bytes != nullptr)
      {
        *out = *target.bytes;
        return true;
      }
      return tinygltf::ReadWholeFile(out, err, target.matched ? target.path : filepath, nullptr);
    };
    tcontext.SetFsCallbacks(fs, nullptr);

    // Images are not read by tinygltf (TINYGLTF_NO_EXTERNAL_IMAGE: the scene uploads them from their URI),
    // so the file reads above never see them. An aliased image takes the bytes of an embedded target, which
    // leaves it without a URI, so it is never mistaken for a file of that name on disk; a target on disk
    // becomes the image's URI.
    applyImageAliases = [resolve, ctx](tinygltf::Model& loaded) {
      for(size_t i = 0; i < loaded.images.size(); i++)
      {
        tinygltf::Image& image = loaded.images[i];
        if(image.uri.empty() || image.bufferView >= 0 || image.uri.rfind("data:", 0) == 0)
          continue;
        const std::string decoded = tinygltf::utils::decodePathFromUri(image.uri);
        const Target      target  = resolve(nvutils::utf8FromPath(ctx.childBaseDir / nvutils::pathFromUtf8(decoded)));
        if(target.bytes != nullptr)
        {
          image.image.assign(target.bytes->begin(), target.bytes->end());
          image.as_is = true;
          image.uri.clear();
        }
        else if(target.matched)
        {
          std::error_code             ec;
          const std::filesystem::path path = nvutils::pathFromUtf8(target.path);
          image.uri = tinygltf::utils::encodePathAsUri(nvutils::utf8FromPath(path.lexically_normal()));
        }
      }
    };
  }

  const std::string ext    = nvutils::utf8FromPath(filename.extension());
  bool              result = false;
  if(memory != nullptr)  // a file stored in another one: its folder is the base of its relative URIs
  {
    const std::string    baseDir = nvutils::utf8FromPath(filename.parent_path());
    const unsigned char* data    = memory->empty() ? nullptr : memory->data();
    if(data == nullptr)
      error = "embedded file is empty";
    else if(ext == ".gltf")
    {
      // tinygltf reads a JSON text through a 32-bit length; refuse one it would cut short.
      if(memory->size() > std::numeric_limits<unsigned int>::max())
        error = "embedded .gltf is larger than 4 GiB";
      else
        result = tcontext.LoadASCIIFromString(&model, &error, &warn, reinterpret_cast<const char*>(data),
                                              static_cast<unsigned int>(memory->size()), baseDir);
    }
    else if(ext == ".glb")  // the full byte count: a GLB version 3 can exceed 4 GiB
      result = tcontext.LoadBinaryFromMemory(&model, &error, &warn, data, memory->size(), baseDir);
  }
  else if(ext == ".gltf")
  {
    result = tcontext.LoadASCIIFromFile(&model, &error, &warn, filenameUtf8);
  }
  else if(ext == ".glb")
  {
    result = tcontext.LoadBinaryFromFile(&model, &error, &warn, filenameUtf8);
  }

  if(result && applyImageAliases)
    applyImageAliases(model);

  // Refuse versions we cannot read (another major version, or a minVersion above what we support).
  // A newer minor version loads: its unknown features are ignored, as the spec requires.
  std::string versionError;
  if(result && !nvvkgltf::isGltfVersionLoadable(model.asset, &versionError))
  {
    error  = filenameUtf8 + ": " + versionError;
    result = false;
  }
  else if(result && nvvkgltf::parseGltfVersion(model.asset.version) > nvvkgltf::kMaxSupportedGltfVersion)
  {
    LOGW("%s: glTF %s is newer than %s; features this renderer does not know are ignored and lost on save\n",
         filenameUtf8.c_str(), model.asset.version.c_str(), nvvkgltf::kMaxSupportedGltfVersion.toString().c_str());
  }

  if(result)
  {
    tinygltf::utils::promoteNodeVisibility(model);
    tinygltf::utils::promoteEmissiveStrength(model);
    tinygltf::utils::promoteAnimationPointers(model);
  }

  if(outError)
    *outError = std::move(error);
  if(outWarn)
    *outWarn = std::move(warn);
  return result;
}

//--------------------------------------------------------------------------------------------------
// Rewrite the relative image URIs of `child`, loaded from `childDir`, so they resolve from `ownerDir`,
// the folder of the model it is about to be merged into. Without this, merged images keep URIs
// relative to their own file and are found through the scene-wide image search paths, where the
// first match wins: assets that use the same relative name for different images (every Kenney kit
// ships its own "Textures/colormap.png") would all get the first one found. Absolute, data: and
// bufferView images are left alone. An empty `childDir` (a bare file name) is the working directory;
// an empty `ownerDir` means the owner has no folder yet (a new, unsaved scene), so nothing is rebased.
//--------------------------------------------------------------------------------------------------
void nvvkgltf::detail::rebaseImageUris(tinygltf::Model& child, const std::filesystem::path& childDir, const std::filesystem::path& ownerDir)
{
  if(ownerDir.empty())
    return;
  std::error_code             ec;
  const std::filesystem::path from = std::filesystem::absolute(childDir.empty() ? "." : childDir, ec);
  if(ec)
    return;
  const std::filesystem::path to = std::filesystem::absolute(ownerDir, ec);
  if(ec || from.lexically_normal() == to.lexically_normal())
    return;

  for(size_t imageIndex = 0; imageIndex < child.images.size(); imageIndex++)
  {
    tinygltf::Image& image = child.images[imageIndex];
    if(image.uri.empty() || image.bufferView >= 0 || image.uri.rfind("data:", 0) == 0)
      continue;
    const std::filesystem::path path = nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(image.uri));
    if(path.is_absolute())
      continue;
    const std::filesystem::path target  = (from / path).lexically_normal();
    std::filesystem::path       rebased = target.lexically_relative(to.lexically_normal());
    if(rebased.empty())  // no relative path, e.g. another drive on Windows: keep it absolute
      rebased = target;
    std::string uri = nvutils::utf8FromPath(rebased);
    std::replace(uri.begin(), uri.end(), '\\', '/');
    image.uri = tinygltf::utils::encodePathAsUri(uri);
  }
}

namespace {

// Why the primitive's geometry cannot be read, or empty if it can. Positions and indices are the
// two inputs nothing can render without: the GPU upload, the BLAS build and the tangent generator
// all read them, and an unreadable one would leave them working on missing data. Other attributes
// are optional and simply treated as absent when unreadable.
std::string primitiveGeometryError(const tinygltf::Model& model, const tinygltf::Primitive& primitive)
{
  const auto validAccessor = [&model](int index) {
    return index >= 0 && index < static_cast<int>(model.accessors.size());
  };

  const auto position = primitive.attributes.find("POSITION");
  if(position == primitive.attributes.end() || !validAccessor(position->second))
    return "no POSITION";
  const tinygltf::Accessor& positions = model.accessors[position->second];
  // PROVISIONAL(Khronos MR 15): 2.1 allows 32-bit integer vertex attributes, but existing semantics
  // keep their 2.0 types, so POSITION stays float (or 8/16-bit quantized). int32 positions are skipped.
  if(!tinygltf::utils::canReadAccessor<glm::vec3>(positions))
    return "POSITION has unsupported component type " + std::to_string(positions.componentType);

  // Both renderers draw triangles only. Strips and fans are converted to lists on load
  // (convertStripsAndFans); points and lines have no surface to trace or shade.
  if(primitive.mode >= TINYGLTF_MODE_POINTS && primitive.mode <= TINYGLTF_MODE_LINE_STRIP)
    return "points and lines (mode " + std::to_string(primitive.mode) + ") are not rendered";

  if(primitive.indices >= 0)
  {
    if(!validAccessor(primitive.indices))
      return "invalid indices accessor";
    // Core glTF allows only SCALAR, unsigned 8/16/32-bit indices.
    // PROVISIONAL(Khronos MR 6): 2.1 keeps that restriction for indices.
    const tinygltf::Accessor& indices = model.accessors[primitive.indices];
    if(indices.type != TINYGLTF_TYPE_SCALAR)
      return "indices accessor is not SCALAR";
    if(indices.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE && indices.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT
       && indices.componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT)
      return "indices have unsupported component type " + std::to_string(indices.componentType);
  }
  return {};
}

// Rewrites every triangle strip and triangle fan primitive as a triangle list, keeping the winding
// glTF defines (a strip flips every second triangle; a fan pivots on its first vertex). The renderers
// read every primitive as a list, so a strip or fan left alone would draw as scrambled triangles.
// Primitives that share an index accessor share the converted one. Run before the primitive key map
// is built, so the keys, the tangent generator and the GPU upload all see the list.
void convertStripsAndFans(tinygltf::Model& model)
{
  using ConvertedMap = std::map<std::tuple<int, int, size_t>, int>;
  ConvertedMap converted;  // (indices accessor, mode, vertex count) -> list accessor
  for(size_t meshIndex = 0; meshIndex < model.meshes.size(); ++meshIndex)
  {
    tinygltf::Mesh& mesh = model.meshes[meshIndex];
    for(size_t primIndex = 0; primIndex < mesh.primitives.size(); ++primIndex)
    {
      tinygltf::Primitive& primitive = mesh.primitives[primIndex];
      const bool           strip     = primitive.mode == TINYGLTF_MODE_TRIANGLE_STRIP;
      if(!strip && primitive.mode != TINYGLTF_MODE_TRIANGLE_FAN)
        continue;
      // An unreadable primitive is skipped later with its own message; leave it alone.
      if(!primitiveGeometryError(model, primitive).empty())
        continue;

      const size_t           vertexCount = tinygltf::utils::getVertexCount(model, primitive);
      const auto             key         = std::make_tuple(primitive.indices, primitive.mode, vertexCount);
      ConvertedMap::iterator found       = converted.find(key);
      if(found == converted.end())
      {
        std::vector<uint32_t> storage;
        std::vector<uint32_t> source;
        if(primitive.indices >= 0)
        {
          const std::span<const uint32_t> data =
              tinygltf::utils::getAccessorData(model, model.accessors[primitive.indices], &storage);
          source.assign(data.begin(), data.end());
        }
        else
        {
          source.resize(vertexCount);
          for(size_t i = 0; i < vertexCount; ++i)
            source[i] = uint32_t(i);
        }
        if(source.size() < 3)
          continue;  // no triangle either way

        std::vector<uint32_t> list;
        list.reserve((source.size() - 2) * 3);
        for(size_t i = 0; i + 2 < source.size(); ++i)
        {
          if(strip)
          {
            list.push_back(source[i + (i & 1)]);
            list.push_back(source[i + 1 - (i & 1)]);
            list.push_back(source[i + 2]);
          }
          else
          {
            list.push_back(source[0]);
            list.push_back(source[i + 1]);
            list.push_back(source[i + 2]);
          }
        }
        if(model.buffers.empty())
          model.buffers.emplace_back();
        const int accessor =
            tinygltf::utils::appendAccessor(model, 0, list.data(), list.size() * sizeof(uint32_t),
                                            TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT, TINYGLTF_TYPE_SCALAR, list.size());
        found = converted.emplace(key, accessor).first;
      }
      primitive.indices = found->second;
      primitive.mode    = TINYGLTF_MODE_TRIANGLES;
    }
  }
}

}  // namespace

//--------------------------------------------------------------------------------------------------
// RenderNodeRegistry
//--------------------------------------------------------------------------------------------------

int nvvkgltf::RenderNodeRegistry::addRenderNode(const RenderNode& node, int nodeID, int primIndex, const glm::mat4* local)
{
  const int renderNodeID = static_cast<int>(m_renderNodes.size());
  m_renderNodes.push_back(node);
  m_renderNodeToNodeAndPrim.emplace_back(nodeID, primIndex);

  if(static_cast<size_t>(nodeID) >= m_nodeRanges.size())
    m_nodeRanges.resize(nodeID + 1);
  NodeRange& range = m_nodeRanges[nodeID];
  if(range.count == 0)
  {
    range.first      = renderNodeID;
    range.firstLocal = local ? static_cast<int>(m_localMatrices.size()) : -1;
  }
  assert(range.first + range.count == renderNodeID && "render nodes of a node must be added contiguously");
  assert((range.firstLocal >= 0) == (local != nullptr) && "all or none of a node's render nodes have a local matrix");
  range.count++;
  if(local)
    m_localMatrices.push_back(*local);
  return renderNodeID;
}

int nvvkgltf::RenderNodeRegistry::addInstanceSetRenderNode(const RenderNode& node, int nodeID, int entry, int primitive, const glm::mat4& local)
{
  const int renderNodeID = addRenderNode(node, nodeID, -1, &local);
  m_instanceSetDraws.resize(m_renderNodes.size(), {-1, -1});
  m_instanceSetDraws[renderNodeID] = {entry, primitive};
  return renderNodeID;
}

std::optional<std::pair<int, int>> nvvkgltf::RenderNodeRegistry::getInstanceSetDraw(int renderNodeID) const
{
  if(renderNodeID < 0 || static_cast<size_t>(renderNodeID) >= m_instanceSetDraws.size()
     || m_instanceSetDraws[renderNodeID].first < 0)
    return std::nullopt;
  return m_instanceSetDraws[renderNodeID];
}

// A node's instance-set render nodes are added entry by entry, primitive by primitive, so its range
// is sorted by (entry, primitive): a binary search, not a scan of a set that may hold thousands.
int nvvkgltf::RenderNodeRegistry::getInstanceSetRenderNodeID(int nodeID, int entry, int primitive) const
{
  const RenderNodeRange     ids = getRenderNodesForNode(nodeID);
  const std::pair<int, int> key{entry, primitive};
  const auto it = std::lower_bound(ids.begin(), ids.end(), key, [this](int id, const std::pair<int, int>& k) {
    return static_cast<size_t>(id) < m_instanceSetDraws.size() && m_instanceSetDraws[id] < k;
  });
  return it != ids.end() && static_cast<size_t>(*it) < m_instanceSetDraws.size() && m_instanceSetDraws[*it] == key ? *it : -1;
}

// A node's render nodes are added primitive by primitive (each repeated per EXT_mesh_gpu_instancing
// instance), so its range is sorted by primitive index: the first match is the lower bound.
int nvvkgltf::RenderNodeRegistry::getRenderNodeID(int nodeID, int primIndex) const
{
  const RenderNodeRange ids = getRenderNodesForNode(nodeID);
  const auto            it  = std::lower_bound(ids.begin(), ids.end(), primIndex,
                                               [this](int id, int prim) { return m_renderNodeToNodeAndPrim[id].second < prim; });
  return it != ids.end() && m_renderNodeToNodeAndPrim[*it].second == primIndex ? *it : -1;
}

std::optional<std::pair<int, int>> nvvkgltf::RenderNodeRegistry::getNodeAndPrim(int renderNodeID) const
{
  if(renderNodeID < 0 || static_cast<size_t>(renderNodeID) >= m_renderNodeToNodeAndPrim.size())
    return std::nullopt;
  return m_renderNodeToNodeAndPrim[renderNodeID];
}

nvvkgltf::RenderNodeRegistry::RenderNodeRange nvvkgltf::RenderNodeRegistry::getRenderNodesForNode(int nodeID) const
{
  const NodeRange* range = findRange(nodeID);
  return range ? RenderNodeRange(range->first, range->first + range->count) : RenderNodeRange(0, 0);
}

std::span<const glm::mat4> nvvkgltf::RenderNodeRegistry::getLocalMatrices(int nodeID) const
{
  const NodeRange* range = findRange(nodeID);
  if(range == nullptr || range->firstLocal < 0)
    return {};
  return std::span<const glm::mat4>(m_localMatrices).subspan(range->firstLocal, range->count);
}

const glm::mat4* nvvkgltf::RenderNodeRegistry::getLocalMatrix(int renderNodeID) const
{
  if(m_localMatrices.empty() || renderNodeID < 0 || static_cast<size_t>(renderNodeID) >= m_renderNodeToNodeAndPrim.size())
    return nullptr;
  const NodeRange* range = findRange(m_renderNodeToNodeAndPrim[renderNodeID].first);
  if(range == nullptr || range->firstLocal < 0)
    return nullptr;
  return &m_localMatrices[range->firstLocal + (renderNodeID - range->first)];
}

void nvvkgltf::RenderNodeRegistry::getAllRenderNodesForNodeRecursive(int                                  nodeID,
                                                                     std::function<std::vector<int>(int)> getChildren,
                                                                     std::vector<int>& outRenderNodeIDs) const
{
  for(int rnID : getRenderNodesForNode(nodeID))
    outRenderNodeIDs.push_back(rnID);
  for(int childID : getChildren(nodeID))
    getAllRenderNodesForNodeRecursive(childID, getChildren, outRenderNodeIDs);
}

// clear() keeps the capacity of every array: a re-parse refills them without allocating.
void nvvkgltf::RenderNodeRegistry::clear()
{
  m_renderNodes.clear();
  m_renderNodeToNodeAndPrim.clear();
  m_nodeRanges.clear();
  m_localMatrices.clear();
  m_instanceSetDraws.clear();
}

//--------------------------------------------------------------------------------------------------
// CONSTRUCTION / DESTRUCTION
//--------------------------------------------------------------------------------------------------

nvvkgltf::Scene::Scene()
{
  // Base list of supported extensions; samples can add onto this for custom
  // image formats.
  m_supportedExtensions = {
      "EXT_DLSS_NR",
      "EXT_lights_ies",
      "EXT_mesh_gpu_instancing",
      "EXT_mesh_opacity_micromap",
      "EXT_meshopt_compression",
      "KHR_accessor_float64",
      "KHR_animation_pointer",
      "KHR_interactivity",
      "KHR_lights_punctual",
      "KHR_materials_anisotropy",
      "KHR_materials_clearcoat",
      "KHR_materials_diffuse_transmission",
      "KHR_materials_dispersion",
      "KHR_materials_displacement",
      "KHR_materials_emissive_strength",
      "KHR_materials_ior",
      "KHR_materials_iridescence",
      "KHR_materials_pbrSpecularGlossiness",
      "KHR_materials_retroreflection",
      "KHR_materials_scatter",
      "KHR_materials_sheen",
      "KHR_materials_specular",
      "KHR_materials_transmission",
      "KHR_materials_unlit",
      "KHR_materials_variants",
      "KHR_materials_volume_scatter",
      "KHR_materials_volume",
      "KHR_mesh_quantization",
      "KHR_meshopt_compression",
      "KHR_node_hoverability",
      "KHR_node_selectability",
      "KHR_node_visibility",
      "KHR_texture_transform",
      "KHR_xmp_json_ld",
      "MSFT_texture_dds",
      "NV_attributes_iray",
      "OMI_environment_sky",
      "NV_environment_sky_panorama",
      "NV_environment_sky_atmosphere",
      "NV_node_shadow_casting",
#ifdef USE_DRACO
      "KHR_draco_mesh_compression",
#endif
#ifdef NVP_SUPPORTS_BASISU
      "KHR_texture_basisu",
#endif
  };
}

nvvkgltf::Scene::~Scene()
{
  if(m_externalAssetRelease.joinable())
    m_externalAssetRelease.join();
}

nvvkgltf::SceneEditor& nvvkgltf::Scene::editor()
{
  if(!m_editor)
    m_editor = std::make_unique<SceneEditor>(*this);
  return *m_editor;
}

nvvkgltf::AnimationSystem& nvvkgltf::Scene::animation()
{
  if(!m_animation)
    m_animation = std::make_unique<AnimationSystem>(*this);
  return *m_animation;
}

const nvvkgltf::AnimationSystem& nvvkgltf::Scene::animation() const
{
  if(!m_animation)
    m_animation = std::make_unique<AnimationSystem>(const_cast<Scene&>(*this));
  return *m_animation;
}

nvvkgltf::SceneValidator& nvvkgltf::Scene::validator()
{
  if(!m_validator)
    m_validator = std::make_unique<SceneValidator>(*this);
  return *m_validator;
}

const nvvkgltf::SceneValidator& nvvkgltf::Scene::validator() const
{
  if(!m_validator)
    m_validator = std::make_unique<SceneValidator>(*this);
  return *m_validator;
}

//--------------------------------------------------------------------------------------------------
// FILE I/O
//--------------------------------------------------------------------------------------------------

// The file the scene came from (absolute) and its directory as the base image search path.
// An empty path leaves the scene without either: relative image URIs then resolve against the
// working directory.
void nvvkgltf::Scene::setSourceFilename(const std::filesystem::path& filename)
{
  m_filename.clear();
  m_imageSearchPaths.clear();
  if(filename.empty())
    return;
  std::error_code ec;
  m_filename = std::filesystem::absolute(filename, ec);
  if(ec)
    m_filename = filename;
  m_imageSearchPaths = {m_filename.parent_path()};
}

bool nvvkgltf::Scene::load(const std::filesystem::path& filename)
{
  nvutils::ScopedTimer st(std::string(__FUNCTION__) + "\n");
  const std::string    filenameUtf8 = nvutils::utf8FromPath(filename);

  m_validSceneParsed = false;

  setSourceFilename(filename);
  m_model = {};

  // External-asset provenance persists across parseScene() (which clears only derived render
  // data); reset it here, once per file load. The per-node read-only markers live in the model
  // itself and are reset when m_model is cleared above.
  m_referencedAssets.clear();
  m_externalFileCount = 0;
  m_instanceSets.clear();

  if(m_loadProgress)
    m_loadProgress->stage("Reading glTF");
  std::string error, warn;
  m_loadedGlbVersion = glbContainerVersion(filename);
  if(!loadGltfFile(filename, m_model, &error, &warn))
  {
    if(error.empty())
      LOGW("%sUnknown file extension: %s\n", st.indent().c_str(), nvutils::utf8FromPath(filename.extension()).c_str());
    else
    {
      LOGW("%sError loading file: %s\n", st.indent().c_str(), filenameUtf8.c_str());
      LOGW("%s%s\n", st.indent().c_str(), warn.c_str());
      LOGW("%s%s\n", st.indent().c_str(), error.c_str());
    }
    clearParsedData();
    return false;
  }

  if(!validator().validateModelExtensions(m_model, nullptr))
  {
    clearParsedData();
    return false;
  }

  if(!decompressMeshoptExtension())
  {
    return false;
  }

  m_currentScene   = m_model.defaultScene > -1 ? m_model.defaultScene : 0;
  m_currentVariant = -1;  // No variant selected: every primitive keeps its own material (KHR_materials_variants)
  if(m_animation)
    m_animation->resetPointer();

  // Base image search path (asset directory), set by setSourceFilename(). External assets resolved
  // next append their own import directories so images referenced by merged assets resolve correctly.

  // glTF 2.1: merge referenced external assets into the model before parsing the scene graph.
  if(resolveExternalAssets())
  {
    // Merged assets may bring their own KHR/EXT_meshopt_compression buffer views.
    if(!decompressMeshoptExtension())
      return false;
  }

  if(m_loadProgress)
    m_loadProgress->stage("Building scene graph");
  assignDefaultMaterial();
  parseScene();

  m_validSceneParsed = !m_model.nodes.empty();

  resolveImageURIs();

  return m_validSceneParsed;
}

// The filter / stride combinations the meshopt filters accept (EXT_meshopt_compression): triangles and
// indices carry no filter; octahedral and color work on 4 or 8 byte elements, quaternion on 8, exponential
// on any multiple of 4. The decode filters trust the stride, so it is checked before decoding.
static bool isValidMeshoptFilter(const KHR_meshopt_compression& mcomp)
{
  using C = KHR_meshopt_compression;
  switch(mcomp.compressionFilter)
  {
    case C::MESHOPT_COMPRESSION_FILTER_NONE:
      return true;
    case C::MESHOPT_COMPRESSION_FILTER_OCTAHEDRAL:
    case C::MESHOPT_COMPRESSION_FILTER_COLOR:
      return mcomp.compressionMode == C::MESHOPT_COMPRESSION_MODE_ATTRIBUTES && (mcomp.byteStride == 4 || mcomp.byteStride == 8);
    case C::MESHOPT_COMPRESSION_FILTER_QUATERNION:
      return mcomp.compressionMode == C::MESHOPT_COMPRESSION_MODE_ATTRIBUTES && mcomp.byteStride == 8;
    case C::MESHOPT_COMPRESSION_FILTER_EXPONENTIAL:
      return mcomp.compressionMode == C::MESHOPT_COMPRESSION_MODE_ATTRIBUTES && mcomp.byteStride % 4 == 0;
    default:
      return false;
  }
}

//--------------------------------------------------------------------------------------------------
// Decompress KHR/EXT_meshopt_compression buffer views in-place; remove extension when done.
// Returns true if extension was not used or decompression succeeded, false on failure.
//--------------------------------------------------------------------------------------------------
bool nvvkgltf::detail::decompressMeshopt(tinygltf::Model& model)
{
  bool hasKHR = std::find(model.extensionsUsed.begin(), model.extensionsUsed.end(), KHR_MESHOPT_COMPRESSION_EXTENSION_NAME)
                != model.extensionsUsed.end();
  bool hasEXT = std::find(model.extensionsUsed.begin(), model.extensionsUsed.end(), EXT_MESHOPT_COMPRESSION_EXTENSION_NAME)
                != model.extensionsUsed.end();
  if(!hasKHR && !hasEXT)
  {
    return true;
  }

  for(tinygltf::Buffer& buffer : model.buffers)
  {
    if(buffer.data.empty())
    {
      buffer.data.resize(buffer.byteLength);
      buffer.extensions.erase(KHR_MESHOPT_COMPRESSION_EXTENSION_NAME);
      buffer.extensions.erase(EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);
    }
  }

  // First used to tag buffers that can be removed after decompression
  std::vector<int> isFullyCompressedBuffer(model.buffers.size(), 1);

  for(auto& bufferView : model.bufferViews)
  {
    if(bufferView.buffer < 0)
      continue;

    bool warned = false;

    KHR_meshopt_compression mcomp;
    if(tinygltf::utils::getMeshoptCompression(bufferView, mcomp))
    {
      // Decoding logic derived from `decompressMeshopt` in meshoptimizer/gltf/parsegltf.cpp

      const tinygltf::Buffer& sourceBuffer = model.buffers[mcomp.buffer];
      const unsigned char*    source       = &sourceBuffer.data[mcomp.byteOffset];
      assert(mcomp.byteOffset + mcomp.byteLength <= sourceBuffer.data.size());

      tinygltf::Buffer& resultBuffer = model.buffers[bufferView.buffer];
      unsigned char*    result       = &resultBuffer.data[bufferView.byteOffset];
      assert(bufferView.byteOffset + bufferView.byteLength <= resultBuffer.data.size());

      if(!isValidMeshoptFilter(mcomp))
      {
        LOGW("meshopt_compression: invalid filter or byteStride for this compression mode\n");
        return false;
      }

      int  rc   = -1;
      bool warn = false;

      switch(mcomp.compressionMode)
      {
        case KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_ATTRIBUTES:
          warn = meshopt_decodeVertexVersion(source, mcomp.byteLength) < 0;
          rc   = meshopt_decodeVertexBuffer(result, mcomp.count, mcomp.byteStride, source, mcomp.byteLength);
          break;

        case KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_TRIANGLES:
          warn = meshopt_decodeIndexVersion(source, mcomp.byteLength) < 0;
          rc   = meshopt_decodeIndexBuffer(result, mcomp.count, mcomp.byteStride, source, mcomp.byteLength);
          break;

        case KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_INDICES:
          warn = meshopt_decodeIndexVersion(source, mcomp.byteLength) < 0;
          rc   = meshopt_decodeIndexSequence(result, mcomp.count, mcomp.byteStride, source, mcomp.byteLength);
          break;

        default:
          break;
      }

      if(rc != 0)
      {
        LOGW("meshopt_compression decompression failed\n");
        return false;
      }

      if(warn && !warned)
      {
        LOGW("Warning: meshopt_compression data uses an unsupported or invalid encoding version\n");
        warned = true;
      }

      switch(mcomp.compressionFilter)
      {
        case KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_OCTAHEDRAL:
          meshopt_decodeFilterOct(result, mcomp.count, mcomp.byteStride);
          break;

        case KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_QUATERNION:
          meshopt_decodeFilterQuat(result, mcomp.count, mcomp.byteStride);
          break;

        case KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_EXPONENTIAL:
          meshopt_decodeFilterExp(result, mcomp.count, mcomp.byteStride);
          break;

        case KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_COLOR:
          meshopt_decodeFilterColor(result, mcomp.count, mcomp.byteStride);
          break;

        default:
          break;
      }

      bufferView.extensions.erase(KHR_MESHOPT_COMPRESSION_EXTENSION_NAME);
      bufferView.extensions.erase(EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);
    }

    isFullyCompressedBuffer[bufferView.buffer] = 0;
  }

  // Remove fully compressed buffers; isFullyCompressedBuffer is repurposed as buffer index remap table
  size_t writeIndex = 0;
  for(size_t readIndex = 0; readIndex < model.buffers.size(); readIndex++)
  {
    if(isFullyCompressedBuffer[readIndex])
    {
      isFullyCompressedBuffer[readIndex] = -1;
    }
    else
    {
      isFullyCompressedBuffer[readIndex] = static_cast<int>(writeIndex);
      if(readIndex != writeIndex)
      {
        model.buffers[writeIndex] = std::move(model.buffers[readIndex]);
      }
      writeIndex++;
    }
  }
  model.buffers.resize(writeIndex);

  for(auto& bufferView : model.bufferViews)
  {
    if(bufferView.buffer >= 0)
    {
      bufferView.buffer = isFullyCompressedBuffer[bufferView.buffer];
    }
  }

  std::erase(model.extensionsRequired, KHR_MESHOPT_COMPRESSION_EXTENSION_NAME);
  std::erase(model.extensionsUsed, KHR_MESHOPT_COMPRESSION_EXTENSION_NAME);
  std::erase(model.extensionsRequired, EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);
  std::erase(model.extensionsUsed, EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);
  return true;
}

bool nvvkgltf::Scene::decompressMeshoptExtension()
{
  if(decompressMeshopt(m_model))
    return true;
  clearParsedData();
  return false;
}

//--------------------------------------------------------------------------------------------------
// A .gltf writes each buffer to the file its URI names. Buffers merged or placed from other files
// keep their URIs, so several can name one file (the "model.bin" of every asset folder): each whose
// bytes differ from the first buffer of that name gets a free "<name>_N.<ext>" instead. Same-named
// buffers with the same bytes keep sharing the file.
//--------------------------------------------------------------------------------------------------
static void makeBufferUrisUnique(tinygltf::Model& model)
{
  std::unordered_set<std::string> taken;
  for(const tinygltf::Buffer& buffer : model.buffers)
    taken.insert(buffer.uri);
  std::unordered_map<std::string, size_t> firstByUri;
  std::unordered_map<std::string, int>    nextSuffix;  // by URI: suffixes below it are taken
  for(size_t i = 0; i < model.buffers.size(); i++)
  {
    tinygltf::Buffer& buffer = model.buffers[i];
    if(buffer.uri.empty() || buffer.uri.rfind("data:", 0) == 0)
      continue;
    const auto [first, isFirst] = firstByUri.try_emplace(buffer.uri, i);
    if(isFirst || model.buffers[first->second].data == buffer.data)
      continue;
    const std::string& uri   = buffer.uri;
    const size_t       slash = uri.find_last_of('/');
    size_t             dot   = uri.find_last_of('.');
    if(dot == std::string::npos || (slash != std::string::npos && dot < slash))
      dot = uri.size();
    int&        n = nextSuffix.try_emplace(uri, 2).first->second;
    std::string unique;
    do
      unique = uri.substr(0, dot) + "_" + std::to_string(n++) + uri.substr(dot);
    while(taken.count(unique));
    taken.insert(unique);
    buffer.uri = std::move(unique);
  }
}

//--------------------------------------------------------------------------------------------------
// Make `model` fit a GLB: buffer 0 becomes the BIN chunk (its bytes are already in memory, so the
// uri of a loaded .gltf buffer is dropped) and every image whose encoded bytes are known -- held in
// memory, or in a file the search paths find -- moves into a bufferView appended to that buffer.
// The spec forbids image uris other than a bufferView in a GLB (validator: URI_GLB). Images that
// cannot be read are left as they are.
//
static void packGlbPayload(tinygltf::Model& model, const std::vector<std::filesystem::path>& searchPaths)
{
  namespace fs = std::filesystem;

  if(!model.buffers.empty())
    model.buffers[0].uri.clear();

  // KTX2 only: the full 12-byte identifier. A KTX1 file is not a glTF image format, so it keeps its uri.
  static constexpr unsigned char kKtx2Identifier[12] = {0xAB, 'K',  'T',  'X',  ' ',  '2',
                                                        '0',  0xBB, '\r', '\n', 0x1A, '\n'};

  auto mimeFromBytes = [](const std::vector<unsigned char>& bytes) -> std::string {
    if(bytes.size() >= 4 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G')
      return "image/png";
    if(bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF)
      return "image/jpeg";
    if(bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' && bytes[8] == 'W'
       && bytes[9] == 'E')
      return "image/webp";
    if(bytes.size() >= 4 && bytes[0] == 'D' && bytes[1] == 'D' && bytes[2] == 'S' && bytes[3] == ' ')
      return "image/vnd-ms.dds";
    if(bytes.size() >= sizeof(kKtx2Identifier) && std::memcmp(bytes.data(), kKtx2Identifier, sizeof(kKtx2Identifier)) == 0)
      return "image/ktx2";
    return {};
  };

  auto alignBin = [&model]() {
    std::vector<unsigned char>& data = model.buffers[0].data;
    while(data.size() % 4 != 0)
      data.push_back(0);
  };

  for(size_t i = 0; i < model.images.size(); i++)
  {
    tinygltf::Image& image = model.images[i];
    if(image.bufferView >= 0)
      continue;

    std::vector<unsigned char> bytes;
    if(image.as_is && !image.image.empty())
      bytes = image.image;  // encoded bytes of a data: URI image
    else if(!image.uri.empty() && image.uri.rfind("data:", 0) != 0)
    {
      const fs::path found =
          nvutils::findFile(nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(image.uri)), searchPaths, false);
      std::ifstream file(found, std::ios::binary);
      if(found.empty() || !file)
      {
        LOGW("GLB: image %zu (%s) was not found; its uri stays in the file\n", i, image.uri.c_str());
        continue;
      }
      bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
    if(bytes.empty())
      continue;

    const std::string mime = mimeFromBytes(bytes);
    if(mime.empty())
    {
      LOGW("GLB: image %zu (%s) is not PNG, JPEG, WebP, DDS or KTX2; its uri stays in the file\n", i, image.uri.c_str());
      continue;
    }

    if(model.buffers.empty())
      model.buffers.emplace_back();  // only when there is something to put in it: a buffer needs byteLength >= 1
    alignBin();
    tinygltf::BufferView view;
    view.buffer     = 0;
    view.byteOffset = model.buffers[0].data.size();
    view.byteLength = bytes.size();
    model.buffers[0].data.insert(model.buffers[0].data.end(), bytes.begin(), bytes.end());
    model.bufferViews.push_back(view);

    image.bufferView = int(model.bufferViews.size() - 1);
    image.mimeType   = mime;
    image.uri.clear();
    image.image.clear();
    image.as_is = false;
  }
  if(!model.buffers.empty())
    alignBin();
}

//--------------------------------------------------------------------------------------------------
// Save scene to glTF/GLB file with validation
//
bool nvvkgltf::Scene::save(const std::filesystem::path& filename, bool selfContained, SaveVersionChange* askBeforeChangingVersion)
{
  namespace fs = std::filesystem;

  nvutils::ScopedTimer st(std::string(__FUNCTION__) + "\n");

  // VALIDATE BEFORE SAVE
  auto validation = validator().validateBeforeSave();
  validation.print();

  if(!validation.valid)
  {
    LOGW("Cannot save - validation failed\n");
    return false;  // STRICT: refuse to save invalid model
  }

  // glTF 2.1: when the scene references external assets, transform a copy of the model before
  // writing (the live scene is left untouched). Two forms:
  //   - selfContained=false (default): re-externalize -- write the complex-scene form (the
  //     files/externalAssets tables + instance nodes) instead of the flattened runtime model.
  //   - selfContained=true: flatten -- keep the merged content inline and strip every external
  //     reference, producing a portable file that can be shared without the referenced assets.
  // Everything below (image copy, generator tag, extension reconciliation, serialization) then
  // operates on `outModel`.
  // A .glb is written from a copy too: its images move into the BIN chunk and buffer 0 loses its
  // uri, which must not change the live scene.
  tinygltf::Model  transformedModel;
  tinygltf::Model* outModelPtr = &m_model;
  const bool       glbSave     = nvutils::extensionMatches(filename, ".glb");
  if(!m_referencedAssets.empty() || glbSave)
  {
    transformedModel = m_model;
    if(!m_referencedAssets.empty())
    {
      if(selfContained)
      {
        materializeInstanceSets(transformedModel);  // placed content drawn without nodes: one plain node per entry
        nvvkgltf::flattenExternalAssets(transformedModel);
      }
      else
        nvvkgltf::removeExternalAssetContent(transformedModel);
    }
    outModelPtr = &transformedModel;
  }
  tinygltf::Model& outModel = *outModelPtr;

  // The version the content needs: "2.1" only when a 2.1 feature is used, so everything else stays
  // loadable by 2.0-only clients. The feature scan walks the whole model, so it runs once; it only
  // reads content, which the later passes do not change. It runs before any file is touched so a
  // caller can ask the user first.
  const std::string feature      = nvvkgltf::findGltf21Feature(outModel);
  const std::string savedVersion = nvvkgltf::gltfVersionForSave(outModel, feature);
  if(askBeforeChangingVersion != nullptr && savedVersion != outModel.asset.version)
  {
    *askBeforeChangingVersion = {outModel.asset.version, savedVersion, feature};
    return false;
  }

  std::filesystem::path saveFilename = filename;

  // Make sure the extension is correct
  if(!nvutils::extensionMatches(filename, ".gltf") && !nvutils::extensionMatches(filename, ".glb"))
  {
    // replace the extension
    saveFilename = saveFilename.replace_extension(".gltf");
  }

  const bool saveBinary = nvutils::extensionMatches(filename, ".glb");
  if(!saveBinary)
    makeBufferUrisUnique(outModel);

  // Copy the images to the destination folder using the same search paths as for loading.
  // Images that already resolve next to the saved file (at their current relative URI) are left
  // in place -- this keeps a "save in place" (or a save-as into a folder that already contains the
  // referenced images) from needlessly duplicating them into an "images/" subfolder. Only images
  // that would not be found relative to the destination are copied there and have their URI
  // rewritten.
  if(!outModel.images.empty() && !saveBinary && !getImageSearchPaths().empty())
  {
    const std::vector<fs::path>&    searchPaths = getImageSearchPaths();
    fs::path                        dstPath     = filename.parent_path();
    int                             numCopied   = 0;
    std::unordered_set<std::string> usedRelativeNames;
    // Deduplicate by resolved source file: multiple image entries that point at the same file on
    // disk (e.g. one texture shared by several materials, or reused across a merged scene) share a
    // single destination URI instead of being copied once per entry.
    std::unordered_map<std::string, std::string> uriBySource;
    for(size_t i = 0; i < outModel.images.size(); i++)
    {
      auto& image = outModel.images[i];
      if(image.uri.empty())
        continue;
      if(image.uri.size() >= 5 && image.uri.compare(0, 5, "data:") == 0)
        continue;  // data URI: no file to copy
      const std::string uri_decoded = tinygltf::utils::decodePathFromUri(image.uri);
      fs::path          pathDecoded = nvutils::pathFromUtf8(uri_decoded);
      fs::path          srcFile     = nvutils::findFile(pathDecoded, searchPaths, false);
      if(srcFile.empty())
        continue;

      // Reuse the URI already decided for this source file so a file referenced more than once is
      // never duplicated on disk. Key on the canonical path, falling back to the located path if
      // canonicalization fails -- the key is then always non-empty and stable for that file.
      std::error_code   ec;
      const fs::path    canonical = fs::weakly_canonical(srcFile, ec);
      const std::string srcKey    = (ec ? srcFile : canonical).generic_string();

      if(auto it = uriBySource.find(srcKey); it != uriBySource.end())
      {
        image.uri = it->second;
        continue;
      }

      // If the source already resolves to where the current URI points relative to the destination,
      // leave it in place (no copy, URI unchanged) and reserve its relative name so a later copy
      // cannot target the same path and overwrite it. An absolute URI is never kept: it would write
      // a non-portable path, so it falls through to be copied and rewritten relative.
      fs::path naturalDst = dstPath / pathDecoded;
      if(!pathDecoded.is_absolute() && fs::exists(naturalDst, ec) && fs::equivalent(srcFile, naturalDst, ec))
      {
        usedRelativeNames.insert(pathDecoded.generic_string());
        uriBySource.emplace(srcKey, image.uri);
        continue;
      }

      std::string name      = pathDecoded.filename().string();
      std::string base      = pathDecoded.stem().string();
      std::string ext       = pathDecoded.extension().string();
      std::string candidate = "images/" + name;
      int         suffix    = 0;
      while(usedRelativeNames.count(candidate))
        candidate = "images/" + base + "_" + std::to_string(++suffix) + ext;
      usedRelativeNames.insert(candidate);
      fs::path dstRelative = fs::path(candidate);
      fs::path dstFile     = dstPath / dstRelative;
      if(srcFile != dstFile)
      {
        fs::create_directories(dstFile.parent_path());
        try
        {
          if(fs::copy_file(srcFile, dstFile, fs::copy_options::overwrite_existing))
            numCopied++;
        }
        catch(const fs::filesystem_error& e)
        {
          LOGW("%sError copying image: %s\n", st.indent().c_str(), e.what());
          continue;
        }
      }
      image.uri = tinygltf::utils::encodePathAsUri(dstRelative.generic_string());  // forward slashes for glTF; encoded for URIDecode round-trip
      uriBySource.emplace(srcKey, image.uri);
    }
    if(numCopied > 0)
      LOGI("%sImages copied: %d\n", st.indent().c_str(), numCopied);
  }

  // Append generator tag if not already present
  constexpr const char* generatorPrefix = "NVIDIA vk_gltf_renderer";
  if(outModel.asset.generator.find(generatorPrefix) == std::string::npos)
  {
    if(!outModel.asset.generator.empty())
      outModel.asset.generator += " + ";
    outModel.asset.generator += std::string(generatorPrefix) + " " APP_VERSION_STRING;
  }

  // Let the application contribute extensions that live outside the scene graph -- the
  // environment sky is written here, from renderer state rather than from the model. It has to
  // run against `outModel`: that copy is what gets serialized, so a hook writing into the live
  // model would produce a file missing the extension, with no error to show for it. Runs before
  // syncExtensionsUsed so anything it adds is reflected in extensionsUsed.
  if(m_preSaveHook)
    m_preSaveHook(outModel, filename);

  // A 2.1 file writes the properties Khronos MR 19 promoted instead of their extensions.
  if(savedVersion == "2.1")
    tinygltf::utils::demotePromotedExtensions(outModel);

  // Reconcile top-level extensionsUsed / extensionsRequired with what the model actually
  // contains, so the written asset complies with the glTF 2.0 "Specifying Extensions" rules
  // (tinygltf writes these arrays verbatim). This prunes stale entries left by edits/merges
  // and adds any extension that became used since load.
  tinygltf::utils::syncExtensionsUsed(outModel);

  if(savedVersion != outModel.asset.version)
  {
    // Promoting is a visible event: 2.0-only readers and validators do not know 2.1 content.
    LOGW("%sSaving as glTF %s (was %s)%s; readers that only know glTF 2.0 may not open it\n", st.indent().c_str(),
         savedVersion.c_str(), outModel.asset.version.c_str(), feature.empty() ? "" : (", uses " + feature).c_str());
  }
  // Overrides whatever was loaded: a newer minor version's unknown content was dropped on load, so
  // we must not claim it.
  outModel.asset.version = savedVersion;
  // PROVISIONAL(Khronos MR 16): multiple scenes are deprecated, and 2.1 assets should have one. It
  // is a "should", so keep every scene rather than drop the user's data; just say so.
  if(savedVersion == "2.1" && outModel.scenes.size() > 1)
    LOGW("%sglTF 2.1 assets should have a single scene; keeping all %zu\n", st.indent().c_str(), outModel.scenes.size());

  // A GLB holds its data in the BIN chunk: no uri on buffer 0, and images as bufferViews.
  if(saveBinary)
    packGlbPayload(outModel, getImageSearchPaths());

  // The container version of a .glb: the one it was loaded as, or 3 once the data no longer fits
  // version 2, unless the caller picked one. Decided here, on the model as it will be written (after the
  // pre-save hook), counting the buffers and the images the writer embeds. A scene that does not fit
  // version 2 is not saved as one: its lengths would not be written correctly.
  int glbVersion = 2;
  if(saveBinary)
  {
    if(m_saveGlbVersion != 0 && m_saveGlbVersion != 2 && m_saveGlbVersion != 3)
    {
      LOGE("%sScene::save(): GLB version %d is not supported; use 0 (auto), 2 or 3\n", st.indent().c_str(), m_saveGlbVersion);
      return false;
    }
    uint64_t payload = 0;
    for(size_t i = 0; i < outModel.buffers.size(); i++)
      payload += outModel.buffers[i].data.size();
    // The writer embeds every image as a base64 data: URI in the JSON, which is 4/3 of its bytes. An image
    // stored in a bufferView is already in its buffer.
    for(size_t i = 0; i < outModel.images.size(); i++)
    {
      const tinygltf::Image& image = outModel.images[i];
      if(image.bufferView >= 0)
        continue;
      uint64_t bytes = image.image.size();
      if(bytes == 0 && image.uri.rfind("data:", 0) == 0)
      {
        payload += image.uri.size();  // written back as it is
        continue;
      }
      if(bytes == 0 && !image.uri.empty())
      {
        const fs::path  found = nvutils::findFile(nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(image.uri)),
                                                  getImageSearchPaths(), false);
        std::error_code sizeEc;
        const uintmax_t size = found.empty() ? 0 : fs::file_size(found, sizeEc);
        bytes                = sizeEc ? 0 : size;
      }
      payload += (bytes + 2) / 3 * 4;
    }
    const bool fitsVersion2 = payload < kGlbV2MaxPayload;
    glbVersion = m_saveGlbVersion != 0 ? m_saveGlbVersion : (m_loadedGlbVersion == 3 || !fitsVersion2) ? 3 : 2;
    if(glbVersion == 2 && !fitsVersion2)
    {
      LOGE("%sScene::save(): %.2f GiB of data do not fit a GLB version 2 file (4 GiB); use version 3\n",
           st.indent().c_str(), double(payload) / double(1ull << 30));
      return false;
    }
  }

  // Save the glTF file
  tinygltf::TinyGLTF tcontext;
  // Images that came from a data: URI hold their encoded bytes (set by the image loader in
  // loadGltfFile; file images stay empty, TINYGLTF_NO_EXTERNAL_IMAGE). Write them back embedded
  // even in a .gltf: the default writer would try to export them as files, which fails for
  // anything but freshly decoded pixels. Data URIs tinygltf did not decode (e.g. WebP) kept their
  // uri and are written back unchanged.
  tcontext.SetImageWriter(
      [](const std::string* basepath, const std::string* imageFilename, const tinygltf::Image* image, bool embedImages,
         const tinygltf::FsCallbacks* fsCb, const tinygltf::URICallbacks* uriCb, std::string* outUri, void* userData) {
        if(image->uri.rfind("data:", 0) == 0)
        {
          *outUri = image->uri;
          return true;
        }
        const bool fromDataUri = image->uri.empty() && image->as_is;
        // Encoded bytes with no URI (a data: URI image, or an aliased embedded file) are written as a
        // data: URI whose media type tinygltf takes from the bytes (PNG, JPEG, BMP, GIF, WebP, else octet-stream).
        return tinygltf::WriteImageData(basepath, imageFilename, image, embedImages || fromDataUri, fsCb, uriCb, outUri, userData);
      },
      nullptr);
  const std::string saveFilenameUtf8 = nvutils::utf8FromPath(saveFilename);
  bool              result =
      tcontext.WriteGltfSceneToFile(&outModel, saveFilenameUtf8, saveBinary, saveBinary, true, saveBinary, glbVersion == 3);
  if(result)
  {
    LOGI("%sSaved: %s%s\n", st.indent().c_str(), saveFilenameUtf8.c_str(),
         saveBinary ? (glbVersion == 3 ? " (GLB version 3)" : " (GLB version 2)") : "");
    if(saveBinary)
      m_loadedGlbVersion = glbVersion;  // a .gltf save leaves it: it says which version this scene came as
  }
  else
    LOGE("%sScene::save(): Failed to write: %s\n", st.indent().c_str(), saveFilenameUtf8.c_str());

  // After a successful .gltf save, treat the save location as the new canonical home of the scene.
  // This ensures that subsequent operations (e.g. merging another scene) can resolve images that
  // were copied into the save directory's "images/" subfolder.
  if(result)
  {
    std::error_code pathEc;
    fs::path        saveDir = fs::absolute(saveFilename.parent_path(), pathEc);
    if(pathEc)
      saveDir = saveFilename.parent_path();
    m_filename = saveFilename;
    if(std::find(m_imageSearchPaths.begin(), m_imageSearchPaths.end(), saveDir) == m_imageSearchPaths.end())
      m_imageSearchPaths.push_back(saveDir);
  }

  return result;
}

//--------------------------------------------------------------------------------------------------
// Try alternative image extensions when the original URI doesn't resolve on disk.
// Updates m_model image URIs in-place so all consumers (Vulkan upload, save, display) stay in sync.
//
void nvvkgltf::Scene::resolveImageURIs()
{
  static constexpr std::string_view kFallbackExtensions[] = {".dds", ".ktx2", ".ktx", ".png", ".jpg", ".jpeg"};

  for(auto& image : m_model.images)
  {
    if(image.uri.empty() || image.bufferView >= 0)
      continue;
    if(image.uri.size() >= 5 && image.uri.compare(0, 5, "data:") == 0)
      continue;

    const std::string uriDecoded = tinygltf::utils::decodePathFromUri(image.uri);

    if(!findImageFile(nvutils::pathFromUtf8(uriDecoded), m_imageSearchPaths).empty())
      continue;

    std::filesystem::path origPath = nvutils::pathFromUtf8(uriDecoded);
    std::string           origExt = origPath.extension().string();

    for(auto ext : kFallbackExtensions)
    {
      if(ext == origExt)
        continue;
      const std::string candidate = nvutils::utf8FromPath(std::filesystem::path(origPath).replace_extension(ext));
      if(!findImageFile(nvutils::pathFromUtf8(candidate), m_imageSearchPaths).empty())
      {
        LOGW("Image \"%s\" not found on disk; using \"%s\" instead.\n", image.uri.c_str(), candidate.c_str());
        // `candidate` is a decoded filesystem path; re-encode before storing so URIDecode round-trips it.
        image.uri = tinygltf::utils::encodePathAsUri(candidate);
        break;
      }
    }
  }
}


//--------------------------------------------------------------------------------------------------
// Take ownership of a pre-loaded model
//
void nvvkgltf::Scene::takeModel(tinygltf::Model&& model, const std::filesystem::path& sourceFilename)
{
  m_model = std::move(model);
  setSourceFilename(sourceFilename);
  m_referencedAssets.clear();
  m_externalFileCount = 0;
  m_instanceSets.clear();
  if(m_animation)
    m_animation->resetPointer();
  assignDefaultMaterial();
  parseScene();
}

//--------------------------------------------------------------------------------------------------
// Merge another glTF scene into this one. The imported scene is wrapped under a new root node.
// If maxTextureCount is set and the combined textures would exceed it, returns false.
// Returns true on success, false on failure.
//
int nvvkgltf::Scene::mergeScene(const std::filesystem::path& filename, std::optional<uint32_t> maxTextureCount)
{
  nvutils::ScopedTimer st(std::string(__FUNCTION__) + "\n");
  const std::string    filenameUtf8 = nvutils::utf8FromPath(filename);

  // Invalidate current scene until we know the merge succeeded
  m_validSceneParsed = false;

  tinygltf::Model importedModel;
  std::string     error, warn;
  if(!loadGltfFile(filename, importedModel, &error, &warn))
  {
    if(error.empty())
      LOGW("%sUnknown file extension: %s\n", st.indent().c_str(), nvutils::utf8FromPath(filename.extension()).c_str());
    else
    {
      LOGW("%sError loading file for merge: %s\n", st.indent().c_str(), filenameUtf8.c_str());
      LOGW("%s%s\n", st.indent().c_str(), error.c_str());
    }
    return -1;
  }

  if(!validator().validateModelExtensions(importedModel, "imported scene"))
  {
    return -1;
  }

  const size_t animationCountBeforeMerge = m_model.animations.size();
  const size_t importedAnimationCount    = importedModel.animations.size();

  rebaseImageUris(importedModel, filename.parent_path(), m_filename.parent_path());
  int wrapperNodeIdx = SceneMerger::merge(m_model, importedModel, filename.stem().string(), maxTextureCount);
  if(wrapperNodeIdx < 0)
  {
    return -1;
  }

  std::error_code       pathEc;
  std::filesystem::path importDir = std::filesystem::absolute(filename.parent_path(), pathEc);
  if(pathEc)
    importDir = filename.parent_path();
  m_imageSearchPaths.push_back(importDir);
  resolveImageURIs();

  if(!decompressMeshoptExtension())
  {
    return -1;
  }

  assignDefaultMaterial();
  parseScene();
  m_validSceneParsed = !m_model.nodes.empty();

  // First animation index that belongs to the merged file (clips are appended). Used by the renderer
  // to select merged motion; otherwise currentAnimation often stays on a base-scene clip (index 0).
  if(importedAnimationCount > 0 && m_model.animations.size() > animationCountBeforeMerge)
    m_pendingMergePreferredAnimationIndex = static_cast<int>(animationCountBeforeMerge);
  else
    m_pendingMergePreferredAnimationIndex = -1;

  return wrapperNodeIdx;
}

//--------------------------------------------------------------------------------------------------
int nvvkgltf::Scene::takeMergePreferredAnimationIndex()
{
  int v                                 = m_pendingMergePreferredAnimationIndex;
  m_pendingMergePreferredAnimationIndex = -1;
  return v;
}

//--------------------------------------------------------------------------------------------------
// Element usage: who draws a mesh, uses a material, carries a camera or a light, and what is
// read-only. One pass over the nodes and meshes, kept until the scene graph or a count changes.
//--------------------------------------------------------------------------------------------------
const nvvkgltf::Scene::ElementUsage& nvvkgltf::Scene::elementUsage() const
{
  ElementUsage&               usage = m_elementUsage;
  const std::array<size_t, 5> counts{m_model.nodes.size(), m_model.meshes.size(), m_model.materials.size(),
                                     m_model.cameras.size(), m_model.lights.size()};
  if(usage.revision == m_sceneGraphRevision && usage.counts == counts && usage.currentScene == m_currentScene)
    return usage;
  usage.revision     = m_sceneGraphRevision;
  usage.counts       = counts;
  usage.currentScene = m_currentScene;

  const int nodeCount     = static_cast<int>(counts[0]);
  const int meshCount     = static_cast<int>(counts[1]);
  const int materialCount = static_cast<int>(counts[2]);
  auto      validMesh     = [meshCount](int mesh) { return mesh >= 0 && mesh < meshCount; };

  usage.readOnlyMeshes.assign(meshCount, 0);
  usage.meshNodes.reset(meshCount);
  usage.meshPlacing.reset(meshCount);
  usage.cameraNodes.reset(static_cast<int>(counts[3]));
  usage.lightNodes.reset(static_cast<int>(counts[4]));

  // Every (element, node) use, stated once. It runs twice, to count and then to fill, so the lists are
  // flat arrays (the mesh ones can hold a million entries on a city-scale scene). An instance set
  // lists its placing node once per mesh it draws.
  std::vector<int> lastPlacing(meshCount, -1);
  auto             forEachUse = [this, &usage, &lastPlacing, &validMesh](int nodeIndex, auto&& use) {
    const tinygltf::Node& node = m_model.nodes[nodeIndex];
    use(usage.meshNodes, node.mesh);
    use(usage.cameraNodes, node.camera);
    use(usage.lightNodes, node.light);
    const InstanceSet* set = getInstanceSet(nodeIndex);
    if(set == nullptr)
      return;
    for(size_t entryIndex = 0; entryIndex < set->entries.size(); ++entryIndex)
    {
      const int mesh = set->entries[entryIndex].mesh;
      if(validMesh(mesh) && lastPlacing[mesh] != nodeIndex)
      {
        lastPlacing[mesh] = nodeIndex;
        use(usage.meshPlacing, mesh);
      }
    }
  };
  for(int nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
  {
    forEachUse(nodeIndex, [](NodeLists& lists, int element) { lists.count(element); });
    const tinygltf::Node& node = m_model.nodes[nodeIndex];
    if(validMesh(node.mesh) && hasExternalAssetMarker(node))
      usage.readOnlyMeshes[node.mesh] = 1;
  }
  for(NodeLists* lists : {&usage.meshNodes, &usage.meshPlacing, &usage.cameraNodes, &usage.lightNodes})
    lists->allocate();
  std::fill(lastPlacing.begin(), lastPlacing.end(), -1);
  for(int nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
    forEachUse(nodeIndex, [nodeIndex](NodeLists& lists, int element) { lists.add(element, nodeIndex); });

  // The camera nodes the active scene reaches: a model's other scenes hold nodes the viewport does not show.
  usage.activeCameraNodes.clear();
  if(m_currentScene >= 0 && m_currentScene < static_cast<int>(m_model.scenes.size()) && !usage.cameraNodes.all().empty())
  {
    std::vector<uint8_t> reached(nodeCount, 0);
    std::vector<int>     pending = m_model.scenes[m_currentScene].nodes;
    while(!pending.empty())
    {
      const int node = pending.back();
      pending.pop_back();
      if(node < 0 || node >= nodeCount || reached[node] != 0)
        continue;
      reached[node]                    = 1;
      const std::vector<int>& children = m_model.nodes[node].children;
      for(size_t i = 0; i < children.size(); ++i)
        pending.push_back(children[i]);
    }
    const std::span<const int> cameraNodes = usage.cameraNodes.all();
    for(size_t i = 0; i < cameraNodes.size(); ++i)
      if(reached[cameraNodes[i]] != 0)
        usage.activeCameraNodes.push_back(cameraNodes[i]);
  }

  // Placed content drawn through an instance set has no node of its own and is read-only (Make
  // Editable turns a set into nodes).
  for(int mesh = 0; mesh < meshCount; ++mesh)
    if(!usage.meshPlacing.list(mesh).empty())
      usage.readOnlyMeshes[mesh] = 1;

  // Materials: primitives using each one, and read-only when a read-only mesh uses it. The assigned
  // material only, not KHR_materials_variants mappings: a placed file's variants are not merged
  // (docs/external_assets.md), so a variant-only material is never a referenced file's.
  usage.materialPrimitives.assign(materialCount, 0);
  usage.readOnlyMaterials.assign(materialCount, 0);
  for(int mesh = 0; mesh < meshCount; ++mesh)
  {
    const std::vector<tinygltf::Primitive>& primitives = m_model.meshes[mesh].primitives;
    for(size_t primIndex = 0; primIndex < primitives.size(); ++primIndex)
    {
      const int material = primitives[primIndex].material;
      if(material < 0 || material >= materialCount)
        continue;
      ++usage.materialPrimitives[material];
      usage.readOnlyMaterials[material] |= usage.readOnlyMeshes[mesh];
    }
  }
  return usage;
}

bool nvvkgltf::Scene::isMeshReadOnly(int meshIndex) const
{
  const ElementUsage& usage = elementUsage();
  return meshIndex >= 0 && meshIndex < static_cast<int>(usage.readOnlyMeshes.size()) && usage.readOnlyMeshes[meshIndex] != 0;
}

bool nvvkgltf::Scene::isMaterialReadOnly(int materialIndex) const
{
  const ElementUsage& usage = elementUsage();
  return materialIndex >= 0 && materialIndex < static_cast<int>(usage.readOnlyMaterials.size())
         && usage.readOnlyMaterials[materialIndex] != 0;
}

// The nodes with node.mesh == meshIndex, in node order.
std::span<const int> nvvkgltf::Scene::getMeshNodes(int meshIndex) const
{
  return elementUsage().meshNodes.list(meshIndex);
}

// The nodes whose instance set draws the mesh, in node order; each once however many entries use it.
std::span<const int> nvvkgltf::Scene::getMeshPlacingNodes(int meshIndex) const
{
  return elementUsage().meshPlacing.list(meshIndex);
}

// How many mesh primitives are assigned the material.
int nvvkgltf::Scene::getMaterialPrimitiveCount(int materialIndex) const
{
  const ElementUsage& usage = elementUsage();
  return materialIndex >= 0 && materialIndex < static_cast<int>(usage.materialPrimitives.size()) ?
             usage.materialPrimitives[materialIndex] :
             0;
}

// The nodes with node.camera == cameraIndex, in node order.
std::span<const int> nvvkgltf::Scene::getCameraNodes(int cameraIndex) const
{
  return elementUsage().cameraNodes.list(cameraIndex);
}

// The nodes with node.light == lightIndex, in node order.
std::span<const int> nvvkgltf::Scene::getLightNodes(int lightIndex) const
{
  return elementUsage().lightNodes.list(lightIndex);
}

// The nodes carrying a camera that the active scene reaches, in node order: the viewport icons draw them.
std::span<const int> nvvkgltf::Scene::getActiveCameraNodes() const
{
  return elementUsage().activeCameraNodes;
}

// The first node carrying the camera, or -1 when none does.
int nvvkgltf::Scene::getCameraNode(int cameraIndex) const
{
  const std::span<const int> nodes = getCameraNodes(cameraIndex);
  return nodes.empty() ? -1 : nodes.front();
}

// The first node carrying the light, or -1 when none does.
int nvvkgltf::Scene::getLightNode(int lightIndex) const
{
  const std::span<const int> nodes = getLightNodes(lightIndex);
  return nodes.empty() ? -1 : nodes.front();
}

// The lowest-numbered node that renders the light, or -1 when none does (a node of a scene that is not
// the active one carries the light without rendering it). Walks the render lights, so it is for acting
// on a click, not for drawing a frame.
int nvvkgltf::Scene::getRenderedLightNode(int lightIndex) const
{
  int node = -1;
  for(size_t i = 0; i < m_lights.size(); ++i)
  {
    if(m_lights[i].light == lightIndex && (node < 0 || m_lights[i].nodeID < node))
      node = m_lights[i].nodeID;
  }
  return node;
}

bool nvvkgltf::Scene::isNodeSelectable(int nodeIndex) const
{
  // A node is selectable exactly when it is its own nearest selectable ancestor, i.e. no node on the
  // path to the root opts out. Reuses the single upward pass below (invalid indices return -1 != node).
  return nodeIndex >= 0 && nearestSelectableAncestor(nodeIndex) == nodeIndex;
}

int nvvkgltf::Scene::nearestSelectableAncestor(int nodeIndex) const
{
  const int nodeCount = static_cast<int>(m_model.nodes.size());
  if(nodeIndex < 0 || nodeIndex >= nodeCount)
    return -1;

  // Fast path: if the asset never uses KHR_node_selectability, no node can opt out, so skip the walk.
  if(std::find(m_model.extensionsUsed.begin(), m_model.extensionsUsed.end(), KHR_NODE_SELECTABILITY_EXTENSION_NAME)
     == m_model.extensionsUsed.end())
    return nodeIndex;

  // Single upward pass (O(depth)): find the highest (closest to root) node that opts out of
  // selection. Everything at or below it is non-selectable, so the nearest selectable node is the
  // parent of that highest opt-out node (guaranteed selectable, since nothing above it blocks).
  // If no node on the path opts out, the node itself is selectable.
  int highestBlocker = -1;
  int current        = nodeIndex;
  while(current >= 0 && current < nodeCount)
  {
    if(!tinygltf::utils::getNodeSelectability(m_model.nodes[current]).selectable)
      highestBlocker = current;
    current = (current < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[current] : -1;
  }

  if(highestBlocker < 0)
    return nodeIndex;  // Nothing opts out -> the node itself is selectable.
  return (highestBlocker < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[highestBlocker] : -1;
}

bool nvvkgltf::Scene::isNodeHoverable(int nodeIndex) const
{
  return nodeIndex >= 0 && nearestHoverableAncestor(nodeIndex) == nodeIndex;
}

int nvvkgltf::Scene::nearestHoverableAncestor(int nodeIndex) const
{
  const int nodeCount = static_cast<int>(m_model.nodes.size());
  if(nodeIndex < 0 || nodeIndex >= nodeCount)
    return -1;

  // Fast path: if the asset never uses KHR_node_hoverability, no node can opt out, so skip the walk.
  if(std::find(m_model.extensionsUsed.begin(), m_model.extensionsUsed.end(), KHR_NODE_HOVERABILITY_EXTENSION_NAME)
     == m_model.extensionsUsed.end())
    return nodeIndex;

  // Same single upward pass as nearestSelectableAncestor - see its comment for the algorithm.
  int highestBlocker = -1;
  int current        = nodeIndex;
  while(current >= 0 && current < nodeCount)
  {
    if(!tinygltf::utils::getNodeHoverability(m_model.nodes[current]).hoverable)
      highestBlocker = current;
    current = (current < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[current] : -1;
  }

  if(highestBlocker < 0)
    return nodeIndex;
  return (highestBlocker < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[highestBlocker] : -1;
}

//--------------------------------------------------------------------------------------------------
std::string nvvkgltf::Scene::referencedFilePathOf(int nodeIndex) const
{
  if(nodeIndex < 0 || nodeIndex >= static_cast<int>(m_model.nodes.size()))
    return {};
  const tinygltf::Node& node = m_model.nodes[nodeIndex];

  // Instance node: resolve the file it links to.
  if(node.externalAsset >= 0 && node.externalAsset < static_cast<int>(m_model.externalAssets.size()))
  {
    const int fileIndex = m_model.externalAssets[node.externalAsset].file;
    if(fileIndex >= 0 && fileIndex < static_cast<int>(m_model.files.size()) && !m_model.files[fileIndex].uri.empty())
    {
      std::filesystem::path path = nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(m_model.files[fileIndex].uri));
      if(path.is_relative())
        path = m_filename.parent_path() / path;
      return nvutils::utf8FromPath(path.lexically_normal());
    }
  }

  // Merged-in node: its marker holds the index of the referenced asset it was placed from.
  if(hasExternalAssetMarker(node))
  {
    const int assetIndex = node.extras.Get(kExternalAssetContentKey).GetNumberAsInt();
    if(assetIndex >= 0 && assetIndex < static_cast<int>(m_referencedAssets.size()))
      return m_referencedAssets[assetIndex].sourceUri;
  }
  return {};
}

// Tag [firstNode,lastNode) read-only and record provenance. Returns the m_referencedAssets index.
//--------------------------------------------------------------------------------------------------
int nvvkgltf::Scene::recordReferencedAsset(int firstNode, int lastNode, int instanceNode, int externalAssetIndex, int fileIndex, const std::string& uri)
{
  const int       refIdx = static_cast<int>(m_referencedAssets.size());
  ReferencedAsset ref;
  ref.instanceNodeIndex  = instanceNode;
  ref.externalAssetIndex = externalAssetIndex;
  ref.fileIndex          = fileIndex;
  ref.sourceUri          = uri;
  ref.subtreeNodes.reserve(lastNode > firstNode ? static_cast<size_t>(lastNode - firstNode) : 0);
  for(int n = firstNode; n < lastNode; ++n)
  {
    ref.subtreeNodes.push_back(n);
    // Stamp the provenance marker into the node's extras (preserves any existing extras). This is
    // what isNodeReadOnly() reads, and it survives duplicate/delete renumbering intrinsically.
    setExternalAssetMarker(m_model.nodes[n], refIdx);
  }
  m_referencedAssets.push_back(std::move(ref));
  return refIdx;
}

//--------------------------------------------------------------------------------------------------
// glTF 2.1: add another glTF as a referenced external asset (read-only), instead of embedding it.
// Repeated references to the same file share geometry (placed by duplicating an existing instance).
//--------------------------------------------------------------------------------------------------
int nvvkgltf::Scene::referenceScene(const std::filesystem::path& filename)
{
  nvutils::ScopedTimer st(std::string(__FUNCTION__) + "\n");

  if(m_model.scenes.empty())
    m_model.scenes.emplace_back();

  std::error_code ec;
  const std::filesystem::path absTarget = std::filesystem::weakly_canonical(std::filesystem::absolute(filename, ec), ec);

  // If this file is already referenced and still has a live instance, place a shared copy by
  // duplicating that instance (shares meshes/materials/BLAS) rather than loading + merging again.
  int existingFileIndex = -1;
  for(int f = 0; f < static_cast<int>(m_model.files.size()); ++f)
  {
    const std::string& uri = m_model.files[f].uri;
    if(uri.empty())
      continue;
    const std::string     uriDecoded = tinygltf::utils::decodePathFromUri(uri);
    std::filesystem::path p          = nvutils::pathFromUtf8(uriDecoded);
    if(p.is_relative() && !m_filename.empty())
      p = m_filename.parent_path() / p;
    if(std::filesystem::weakly_canonical(std::filesystem::absolute(p, ec), ec) == absTarget)
    {
      existingFileIndex = f;
      break;
    }
  }
  if(existingFileIndex >= 0)
  {
    for(int n = 0; n < static_cast<int>(m_model.nodes.size()); ++n)
    {
      const int ea = m_model.nodes[n].externalAsset;
      if(ea >= 0 && ea < static_cast<int>(m_model.externalAssets.size()) && m_model.externalAssets[ea].file == existingFileIndex)
      {
        const int dup = editor().duplicateNode(n);  // shares geometry; copies read-only markers + link
        if(dup >= 0)
          LOGI("%sReferenced '%s' as a shared instance (node %d)\n", st.indent().c_str(),
               nvutils::utf8FromPath(filename.filename()).c_str(), dup);
        return dup;
      }
    }
    // File entry exists but no live instance remains: fall through and merge fresh (reusing the file).
  }

  // File entry: store a path relative to the scene's location when possible (portable), else absolute.
  std::string storedUri;
  {
    std::filesystem::path rel;
    if(!m_filename.empty())
      rel = std::filesystem::relative(absTarget, m_filename.parent_path(), ec);
    const std::string rawUri = (!rel.empty() && !ec) ? rel.generic_string() : absTarget.generic_string();
    // Percent-encode so tinygltf::URIDecode round-trips filesystem paths that contain `+` or `%`.
    storedUri = tinygltf::utils::encodePathAsUri(rawUri);
  }

  // Capture pre-mutation sizes so we can roll back all additions on any failure.
  const int origFilesSize            = static_cast<int>(m_model.files.size());
  const int origExternalAssetsSize   = static_cast<int>(m_model.externalAssets.size());
  const int origNodesSize            = static_cast<int>(m_model.nodes.size());
  auto&     sceneNodes               = m_model.scenes[m_currentScene >= 0 ? m_currentScene : 0].nodes;
  const int origSceneNodesSize       = static_cast<int>(sceneNodes.size());
  const int origImageSearchPathsSize = static_cast<int>(m_imageSearchPaths.size());

  auto rollback = [&]() {
    m_model.files.resize(origFilesSize);
    m_model.externalAssets.resize(origExternalAssetsSize);
    m_model.nodes.resize(origNodesSize);
    sceneNodes.resize(origSceneNodesSize);
    m_imageSearchPaths.resize(origImageSearchPathsSize);
  };

  int fileIndex = existingFileIndex;
  if(fileIndex < 0)
  {
    tinygltf::File file;
    file.uri      = storedUri;
    file.mimeType = nvutils::extensionMatches(filename, ".glb") ? "model/gltf-binary" : "model/gltf+json";
    fileIndex     = static_cast<int>(m_model.files.size());
    m_model.files.push_back(std::move(file));
  }

  const int externalAssetIndex = static_cast<int>(m_model.externalAssets.size());
  {
    tinygltf::ExternalAsset asset;
    asset.file = fileIndex;
    asset.name = filename.stem().string();
    m_model.externalAssets.push_back(std::move(asset));
  }

  // Create the instance node (editable transform node carrying the externalAsset link) as a root of
  // the current scene, then merge the child under it.
  const int instanceNode = static_cast<int>(m_model.nodes.size());
  {
    tinygltf::Node node;
    node.name          = filename.stem().string();
    node.translation   = {0.0, 0.0, 0.0};
    node.rotation      = {0.0, 0.0, 0.0, 1.0};
    node.scale         = {1.0, 1.0, 1.0};
    node.mesh          = -1;
    node.camera        = -1;
    node.skin          = -1;
    node.externalAsset = externalAssetIndex;
    m_model.nodes.push_back(std::move(node));
  }
  sceneNodes.push_back(instanceNode);

  // Load the file (and the files it references, guarding against cycles back to this scene), place
  // its content under the instance node read-only, and record its provenance.
  if(!placeExternalAsset(instanceNode))
  {
    LOGW("%sReference: failed to load '%s'\n", st.indent().c_str(), nvutils::utf8FromPath(filename).c_str());
    rollback();
    return -1;
  }

  resolveImageURIs();
  assignDefaultMaterial();
  parseScene();
  m_validSceneParsed = !m_model.nodes.empty();

  LOGI("%sReferenced '%s' (%zu nodes)\n", st.indent().c_str(), nvutils::utf8FromPath(filename.filename()).c_str(),
       m_model.nodes.size() - static_cast<size_t>(instanceNode) - 1);
  return instanceNode;
}

//--------------------------------------------------------------------------------------------------
// SCENE MANAGEMENT
//--------------------------------------------------------------------------------------------------

void nvvkgltf::Scene::setCurrentScene(int sceneID)
{
  assert(sceneID >= 0 && sceneID < static_cast<int>(m_model.scenes.size()) && "Invalid scene ID");
  m_currentScene = sceneID;
  parseScene();
}

//--------------------------------------------------------------------------------------------------
// SCENE PARSING (PRIVATE)
//--------------------------------------------------------------------------------------------------

// A primitive without a material uses the glTF default material, which is not material 0 (an authored
// one). When a model enters the scene, add that default (a default-constructed material) once, only if
// a primitive needs it, and point those primitives at it so every later lookup sees a valid index.
// Primitives created afterwards (editor, merge of an already-loaded model) always carry a material.
void nvvkgltf::Scene::assignDefaultMaterial()
{
  int defaultMaterial = -1;
  for(tinygltf::Mesh& mesh : m_model.meshes)
  {
    for(tinygltf::Primitive& primitive : mesh.primitives)
    {
      if(primitive.material >= 0)
        continue;
      if(defaultMaterial < 0)
      {
        defaultMaterial = static_cast<int>(m_model.materials.size());
        m_model.materials.emplace_back();
      }
      primitive.material = defaultMaterial;
    }
  }
  // There must be at least one material in the scene
  if(m_model.materials.empty())
    m_model.materials.emplace_back();
}

void nvvkgltf::Scene::parseScene()
{
  // Ensure there are nodes in the glTF model and the current scene ID is valid
  assert(m_model.nodes.size() > 0 && "No nodes in the glTF file");
  assert(m_currentScene >= 0 && m_currentScene < static_cast<int>(m_model.scenes.size()) && "Invalid scene ID");

  // Snapshot state before rebuild so we can diff afterward and set precise dirty flags:
  // clearParsedData() wipes pre-existing dirty flags -- the diff must detect everything.
  const std::vector<RenderNodeState> prevRN         = snapshotRenderNodes();
  const size_t                       prevMatCount   = m_model.materials.size();
  const size_t                       prevPrimCount  = m_renderPrimitives.size();
  const size_t                       prevLightCount = m_lights.size();

  m_validSceneParsed = false;

  // Clear previous scene data and initialize scene elements
  clearParsedData();
  setSceneElementsDefaultNames();
  // Strips and fans become triangle lists first: the tangents and the primitive keys below read lists.
  convertStripsAndFans(m_model);
  // Create tangents from model meshes so primitive keys are stable (no render nodes yet).
  createMissingTangentsForModel();

  // Build the list of unique RenderPrimitives in deterministic order (by mesh index, then primitive index).
  // CRITICAL: There is a direct correlation between BLAS and primitive index. BLAS are built once
  // using this order (m_blasAccel[renderPrimID]). The TLAS references BLAS by object.renderPrimID.
  // If primitive order ever changed without rebuilding BLAS, the TLAS would reference the wrong BLAS.
  // So we must never let primitive registration run only during traversal (visit order would vary).
  PrimitiveKeyMap primMap = buildPrimitiveKeyMap();


  // Collect all draw objects; RenderNode and RenderPrimitive
  // Also it will be used to compute the scene bounds for the camera
  for(auto& sceneNode : m_model.scenes[m_currentScene].nodes)
  {
    tinygltf::utils::traverseSceneGraph(
        m_model, sceneNode, glm::mat4(1), nullptr,
        [this](int nodeID, const glm::mat4& worldMat) { return handleLightTraversal(nodeID, worldMat); },
        [this, &primMap](int nodeID, const glm::mat4& worldMat) { return handleRenderNode(nodeID, worldMat, primMap); },
        // A placing node with an instance set has no mesh: it is reached here instead.
        m_instanceSets.empty() ? std::function<bool(int, const glm::mat4&)>() :
                                 [this, &primMap](int nodeID, const glm::mat4& worldMat) {
                                   if(m_model.nodes[nodeID].mesh < 0 && getInstanceSet(nodeID) != nullptr)
                                     createRenderNodesForNode(nodeID, worldMat, true, primMap);
                                   return false;
                                 });
  }

  // Parse various scene components
  parseVariants();
  parseInteractivityGraphs();
  animation().parseAnimations();

  // We are updating the scene to the first state, animation, skinning, morph, ..
  updateRenderNodesFull();

  // Marking GPU elements dirty is deferred until the end of parseScene so that we can diff against the rebuilt state and set precise dirty flags.
  markRebuiltRenderNodesDirty(prevRN, prevLightCount);
  for(size_t i = prevMatCount; i < m_model.materials.size(); i++)
    markMaterialDirty(static_cast<int>(i));
  if(m_renderPrimitives.size() != prevPrimCount)
    m_dirtyFlags.primitivesChanged = true;

  updateSkySunLight();
  m_validSceneParsed = !m_model.nodes.empty();
}


//--------------------------------------------------------------------------------------------------
// Dirty Tracking for GPU Updates
//--------------------------------------------------------------------------------------------------

void nvvkgltf::Scene::markMaterialDirty(int materialIndex)
{
  if(materialIndex >= 0 && materialIndex < static_cast<int>(m_model.materials.size()))
  {
    // Not emissiveDirty: SceneVk::syncFromScene rebuilds the emissive list only when the edit changed
    // what the material emits, which a base-colour drag on a scene of millions of emitters must not.
    m_dirtyFlags.materials.insert(materialIndex);
  }
}

void nvvkgltf::Scene::markLightDirty(int lightIndex)
{
  if(lightIndex >= 0 && lightIndex < static_cast<int>(m_model.lights.size()))
    m_dirtyFlags.lights.insert(lightIndex);
}

void nvvkgltf::Scene::markRenderNodeDirty(int renderNodeIndex, bool forVk, bool forRtx)
{
  if(renderNodeIndex >= 0 && renderNodeIndex < static_cast<int>(m_renderNodeRegistry.getRenderNodes().size()))
  {
    if(forVk)
      m_dirtyFlags.renderNodesVk.insert(renderNodeIndex);
    if(forRtx)
      m_dirtyFlags.renderNodesRtx.insert(renderNodeIndex);
  }
}

void nvvkgltf::Scene::markSamplerDirty(int samplerIndex)
{
  if(samplerIndex >= 0 && samplerIndex < static_cast<int>(m_model.samplers.size()))
    m_dirtyFlags.samplers.insert(samplerIndex);
}

void nvvkgltf::Scene::markNodeDirty(int nodeIndex)
{
  if(nodeIndex < 0 || nodeIndex >= static_cast<int>(m_model.nodes.size()))
    return;

  m_dirtyFlags.nodes.insert(nodeIndex);
  ++m_nodeTransformRevision;

  const tinygltf::Node& node   = m_model.nodes[nodeIndex];
  EXT_lights_ies_ref    iesRef = tinygltf::utils::getNodeIesLight(node);

  if(node.light >= 0)
    markLightDirty(node.light);

  // IES nodes with no valid KHR light index need the sentinel to trigger uploadLights.
  // This covers pure IES (node.light == -1) and hybrid nodes whose KHR index is out-of-range
  // (markLightDirty silently no-ops on invalid indices, so the sentinel is required there too).
  if(iesRef.light >= 0 && (node.light < 0 || node.light >= static_cast<int>(m_model.lights.size())))
    m_dirtyFlags.lights.insert(-1);

  // Keep RenderLight IES params in sync with the (possibly just-edited) tinygltf node.
  // m_lights is in traversal order, so find the entry for this node by nodeID.
  if(iesRef.light >= 0)
  {
    for(RenderLight& rl : m_lights)
    {
      if(rl.nodeID == nodeIndex)
      {
        rl.iesMultiplier = iesRef.multiplier;
        rl.iesColor      = iesRef.color;
        break;
      }
    }
  }
}

// We mark RenderNodes as dirty for RTX if their materials changes features that affect ray tracing, such as alpha mode or double-sidedness.
void nvvkgltf::Scene::markRenderNodeRtxDirtyForMaterials(const std::unordered_set<int>& materialIds)
{
  std::unordered_set<int> rtxNodes = getMaterialRenderNodes(materialIds);
  for(int rn : rtxNodes)
    m_dirtyFlags.renderNodesRtx.insert(rn);
}

// Set the default names for the scene elements if they are empty
void nvvkgltf::Scene::setSceneElementsDefaultNames()
{
  auto setDefaultName = [](auto& elements, const std::string& prefix) {
    for(size_t i = 0; i < elements.size(); ++i)
    {
      if(elements[i].name.empty())
      {
        elements[i].name = fmt::format("{}-{}", prefix, i);
      }
    }
  };

  setDefaultName(m_model.scenes, "Scene");
  setDefaultName(m_model.meshes, "Mesh");
  setDefaultName(m_model.materials, "Material");
  setDefaultName(m_model.nodes, "Node");
  setDefaultName(m_model.cameras, "Camera");
  setDefaultName(m_model.lights, "Light");
}


//--------------------------------------------------------------------------------------------------
// Update world matrices for dirty nodes and populate render-node dirty flags.
//
// Uses a parallel level-by-level walk that propagates dirty flags through the tree hierarchy
// and only computes matrix multiplications for nodes in dirty subtrees. Falls back to a serial
// filtered-root recursive walk when topological levels aren't built yet.
//
// Both paths insert affected render nodes into renderNodesVk/Rtx (preserving pre-existing
// flags from other sources), so callers never need a separate updateRenderNodeDirtyFromNodes().
//
void nvvkgltf::Scene::updateNodeWorldMatrices()
{
  const tinygltf::Scene& scene = m_model.scenes[m_currentScene];
  assert(scene.nodes.size() > 0 && "No nodes in the glTF file");

  if(m_dirtyFlags.nodes.empty())
    return;

  for(int nodeID : m_dirtyFlags.nodes)
    m_nodesLocalMatrices[nodeID] = tinygltf::utils::getNodeMatrix(m_model.nodes[nodeID]);

  // Use parallel level-by-level path when topological levels are available.
  // Falls back to serial recursive walk before first scene load.
  if(!m_topoLevels.nodeOrder.empty())
    updateWorldMatricesParallel();
  else
    updateWorldMatricesSerial();
}

//--------------------------------------------------------------------------------------------------
// Fold the nodes the GPU transform path moved on-device into the dirty set so the next
// updateNodeWorldMatrices() recomputes only those subtrees (restoring the CPU mirror the CPU sync path
// reads for render-node buffers / TLAS instances). Cheap: cost scales with what actually moved, not the
// whole scene. Returns true if any stale nodes were pending.
//
bool nvvkgltf::Scene::mergeGpuStaleNodesIntoDirty()
{
  if(m_gpuStaleNodes.empty())
    return false;

  m_dirtyFlags.nodes.insert(m_gpuStaleNodes.begin(), m_gpuStaleNodes.end());
  m_gpuStaleNodes.clear();
  return true;
}

//--------------------------------------------------------------------------------------------------
// Lightweight update for the GPU transform path: refreshes m_nodesLocalMatrices from TRS for dirty
// nodes and updates light world matrices. Skips the full world-matrix propagation and render-node
// dirty marking, which the GPU compute shader handles instead.
//
void nvvkgltf::Scene::updateLocalMatricesAndLights()
{
  if(m_dirtyFlags.nodes.empty())
    return;

  for(int nodeID : m_dirtyFlags.nodes)
    m_nodesLocalMatrices[nodeID] = tinygltf::utils::getNodeMatrix(m_model.nodes[nodeID]);

  for(auto& light : m_lights)
    light.worldMatrix = computeNodeWorldMatrix(light.nodeID);

  // Emissive area lights are consumed CPU-side (SceneVk::uploadEmissiveTriangles builds the emitter
  // list from render-node world matrices, just as the light buffer is built from light world matrices
  // above). This GPU-transform path leaves the render-node CPU mirror stale on purpose, so refresh
  // each emitter's world matrix here and flag a rebuild when one actually moved -- a transform changes
  // its world area, which is the emitter's selection weight. Emitters are few (like lights), so the
  // per-edit scan is cheap; non-emitters are skipped by the material test before any matrix work.
  std::vector<RenderNode>& renderNodes = m_renderNodeRegistry.getRenderNodes();
  for(RenderNode& rn : renderNodes)
  {
    if(!isEmissiveAreaLight(rn))
      continue;
    // A node drawn more than once (EXT_mesh_gpu_instancing, a placement's instance set) maps to
    // several render nodes whose worldMatrix embeds a local transform (node x local). computeNodeWorldMatrix() returns only the node
    // matrix, so applying it here would collapse all instances onto it and corrupt instanced
    // emitters. Skip them; their refresh falls back to the full CPU world-matrix path
    // (updateNodeWorldMatrices), which is instance-correct and also flags emissiveDirty.
    if(m_renderNodeRegistry.hasLocalMatrices() && !m_renderNodeRegistry.getLocalMatrices(rn.refNodeID).empty())
      continue;
    const glm::mat4 world = computeNodeWorldMatrix(rn.refNodeID);
    if(world != rn.worldMatrix)
    {
      rn.worldMatrix             = world;
      m_dirtyFlags.emissiveDirty = true;
    }
  }
}

// True if a render node is a constant emissive area light (its triangles are in the NEE emitter list
// built by SceneVk::uploadEmissiveTriangles). Shared by the transform-refresh paths so a moving
// emitter flags the emitter list for rebuild (its world area is the selection weight).
bool nvvkgltf::Scene::isEmissiveAreaLight(const RenderNode& rn) const
{
  if(rn.materialID < 0 || rn.materialID >= static_cast<int>(m_model.materials.size()))
    return false;
  const glm::vec3 radiance = tinygltf::utils::getConstantEmissiveRadiance(m_model.materials[rn.materialID]);
  return radiance.x > 0.0f || radiance.y > 0.0f || radiance.z > 0.0f;  // weights are non-negative
}

//--------------------------------------------------------------------------------------------------
// Compute a single node's world matrix on demand by walking the parent chain.
// O(depth) per call; used for gizmo positioning and light updates on the GPU transform path
// where the full propagation is skipped.
//
glm::mat4 nvvkgltf::Scene::computeNodeWorldMatrix(int nodeID) const
{
  if(nodeID < 0 || nodeID >= static_cast<int>(m_nodesLocalMatrices.size()))
    return glm::mat4(1.0f);

  std::vector<int> chain;
  for(int n = nodeID; n >= 0; n = m_nodeParents[n])
    chain.push_back(n);

  glm::mat4 world(1.0f);
  for(auto it = chain.rbegin(); it != chain.rend(); ++it)
    world = world * m_nodesLocalMatrices[*it];
  return world;
}

//--------------------------------------------------------------------------------------------------
// Serial path: filtered-root recursive walk. Best for small dirty sets (leaf moves, editor).
//
void nvvkgltf::Scene::updateWorldMatricesSerial()
{
  const size_t numNodes = m_model.nodes.size();

  // Convert unordered_set to flat bit vector for O(1) parent-chain lookups
  std::vector<bool> isDirty(numNodes, false);
  for(int nodeID : m_dirtyFlags.nodes)
    isDirty[nodeID] = true;

  // Filter to root dirty nodes (skip nodes whose ancestor is also dirty), because updating a parent
  // implicitly updates the whole subtree and we want to avoid redundant updates.
  std::vector<int> filteredDirtyNodes;
  filteredDirtyNodes.reserve(m_dirtyFlags.nodes.size());
  for(int nodeID : m_dirtyFlags.nodes)
  {
    bool hasParentInDirty = false;
    int  currentParent    = m_nodeParents[nodeID];
    while(currentParent >= 0)
    {
      if(isDirty[currentParent])
      {
        hasParentInDirty = true;
        break;
      }
      currentParent = m_nodeParents[currentParent];
    }

    if(!hasParentInDirty)
      filteredDirtyNodes.push_back(nodeID);
  }

  // Lambda for recursive world matrix update walk. Captures filteredDirtyNodes by reference and walks the entire subtree of each entry.
  std::function<void(int)> updateMatrix;
  updateMatrix = [&](int nodeID) {
    const tinygltf::Node& node = m_model.nodes[nodeID];
    // Root node has no parent matrix, so use identity. Otherwise, multiply parent's world matrix by local matrix.
    glm::mat4 parentMat = m_nodeParents[nodeID] >= 0 ? m_nodesWorldMatrices[m_nodeParents[nodeID]] : glm::mat4(1.0f);
    m_nodesWorldMatrices[nodeID] = parentMat * m_nodesLocalMatrices[nodeID];

    // A node drawn more than once has one local matrix per render node; otherwise its render
    // nodes take the node's world matrix directly. A node that draws nothing has an empty range.
    const std::span<const glm::mat4> locals = m_renderNodeRegistry.getLocalMatrices(nodeID);

    size_t idx = 0;
    for(int renderNodeID : m_renderNodeRegistry.getRenderNodesForNode(nodeID))
    {
      RenderNode& rn = m_renderNodeRegistry.getRenderNodes()[renderNodeID];
      rn.worldMatrix = idx < locals.size() ? m_nodesWorldMatrices[nodeID] * locals[idx] : m_nodesWorldMatrices[nodeID];
      m_dirtyFlags.renderNodesVk.insert(renderNodeID);
      m_dirtyFlags.renderNodesRtx.insert(renderNodeID);
      // An emitter moved -> its world area (the NEE selection weight) changed. The GPU-transform
      // path syncs only materials+lights, so latch a rebuild independently of the render-node sync.
      if(isEmissiveAreaLight(rn))
        m_dirtyFlags.emissiveDirty = true;
      idx++;
    }

    for(RenderLight& rl : m_lights)
      if(rl.nodeID == nodeID)
      {
        rl.worldMatrix = m_nodesWorldMatrices[nodeID];
        break;
      }

    for(int child : node.children)
      updateMatrix(child);
  };

  for(int nodeID : filteredDirtyNodes)
    updateMatrix(nodeID);
}

//--------------------------------------------------------------------------------------------------
// Parallel path: level-by-level with dirty-subtree propagation. Best for large dirty sets
// Processes all nodes but only does matrix math for dirty subtrees.
// This is the same algorithm as for GPU in compute shader.
//
// Serial processes : 0 → 1 → 3 → 4 → 2 → 5 → 6(depth - first, one at a time)
//
// Parallel processes :
// Level 0 : [0]            (1 node, serial)
// Level 1 : [ 1, 2 ]       (2 nodes in parallel)
// Level 2 : [ 3, 4, 5, 6 ] (4 nodes in parallel)
//
// topoOrder = [ 0, 1, 2, 3, 4, 5, 6 ]      (sorted by depth)
// levels    = [(0, 1), (1, 2), (3, 4)]     ((offset, count) per level)
//
void nvvkgltf::Scene::updateWorldMatricesParallel()
{
  const size_t numNodes       = m_model.nodes.size();
  const size_t numRenderNodes = m_renderNodeRegistry.getRenderNodes().size();

  // Using uint8_t instead of bool: std::vector<bool> packs 8 bits per byte, so concurrent
  // writes to different indices can race on the same byte. uint8_t gives one byte per element,
  // making concurrent writes to different indices safe without synchronization.
  std::vector<uint8_t> isDirty(numNodes, 0);
  for(int nodeID : m_dirtyFlags.nodes)
    isDirty[nodeID] = 1;

  std::vector<uint8_t> subtreeDirty(numNodes, 0);
  std::vector<uint8_t> rnDirtyBits(numRenderNodes, 0);

  for(const auto& [offset, count] : m_topoLevels.levels)
  {
    nvutils::parallel_batches(static_cast<uint64_t>(count), [&](uint64_t i) {
      int nodeID = m_topoLevels.nodeOrder[offset + i];
      int parent = m_nodeParents[nodeID];

      bool dirty           = isDirty[nodeID] || (parent >= 0 && subtreeDirty[parent]);
      subtreeDirty[nodeID] = dirty ? 1 : 0;

      if(!dirty)
        return;

      glm::mat4 parentMat          = parent >= 0 ? m_nodesWorldMatrices[parent] : glm::mat4(1.0f);
      m_nodesWorldMatrices[nodeID] = parentMat * m_nodesLocalMatrices[nodeID];

      // Same as the serial path: a local matrix per render node when drawn more than once.
      const std::span<const glm::mat4> locals = m_renderNodeRegistry.getLocalMatrices(nodeID);

      size_t idx = 0;
      for(int renderNodeID : m_renderNodeRegistry.getRenderNodesForNode(nodeID))
      {
        m_renderNodeRegistry.getRenderNodes()[renderNodeID].worldMatrix =
            idx < locals.size() ? m_nodesWorldMatrices[nodeID] * locals[idx] : m_nodesWorldMatrices[nodeID];
        rnDirtyBits[renderNodeID] = 1;
        idx++;
      }

      for(RenderLight& rl : m_lights)
        if(rl.nodeID == nodeID)
        {
          rl.worldMatrix = m_nodesWorldMatrices[nodeID];
          break;
        }
    });
  }

  // Convert dirty bits to dirty sets (preserving pre-existing flags).
  // The downstream syncFromScene/syncTopLevelAS decide bulk vs surgical upload
  // based on the dirty ratio
  for(size_t i = 0; i < numRenderNodes; ++i)
  {
    if(rnDirtyBits[i])
    {
      m_dirtyFlags.renderNodesVk.insert(static_cast<int>(i));
      m_dirtyFlags.renderNodesRtx.insert(static_cast<int>(i));
      // An emitter moved -> its world area (the NEE selection weight) changed. Latch a rebuild here
      // (serial post-pass, no data race) so the GPU-transform path rebuilds the emitter list too.
      if(isEmissiveAreaLight(m_renderNodeRegistry.getRenderNodes()[i]))
        m_dirtyFlags.emissiveDirty = true;
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Build topological levels for parallel world-matrix propagation in the scene graph.
// Uses BFS from scene root nodes: level 0 = roots, level 1 = their children, and so on.
// The resulting topoOrder is a flat ordering of nodes grouped by depth;
// levels records (offset, count) pairs marking each level's range in topoOrder.
//
// Example:
//   topoOrder = [0, 1, 2, 3, 4, 5, 6]         // sorted by increasing depth
//   levels    = [(0, 1), (1, 2), (3, 4)]      // (offset, count) per level
void nvvkgltf::Scene::buildTopologicalLevels()
{
  const tinygltf::Scene& scene    = m_model.scenes[m_currentScene];
  const size_t           numNodes = m_model.nodes.size();

  m_topoLevels.nodeOrder.clear();
  m_topoLevels.nodeOrder.reserve(numNodes);
  m_topoLevels.levels.clear();

  // Perform breadth-first search (BFS) from each scene root to determine node levels.
  // Multiple scene roots are possible; we must visit all to correctly assign topological levels.
  // Level 0: roots; Level 1: their children; Level 2: grandchildren; etc.
  std::vector<int> currentLevel;
  currentLevel.reserve(numNodes);
  for(int rootID : scene.nodes)
    currentLevel.push_back(rootID);

  // Process current level: add to topological levels, and generate next level.
  while(!currentLevel.empty())
  {
    int offset = static_cast<int>(m_topoLevels.nodeOrder.size());
    int count  = static_cast<int>(currentLevel.size());
    m_topoLevels.levels.push_back({offset, count});
    m_topoLevels.nodeOrder.insert(m_topoLevels.nodeOrder.end(), currentLevel.begin(), currentLevel.end());

    // Generate next level: all children of current level nodes.
    std::vector<int> nextLevel;
    for(int nodeID : currentLevel)
    {
      const tinygltf::Node& node = m_model.nodes[nodeID];
      for(int childID : node.children)
        nextLevel.push_back(childID);
    }
    currentLevel = std::move(nextLevel);
  }
}

//--------------------------------------------------------------------------------------------------
// Traverse scene roots computing local/world matrices, visibility, and parent links.
// Calls callback(nodeID, worldMatrix, visible) for every node in the scene graph.
void nvvkgltf::Scene::traverseSceneWithVisibility(const std::function<void(int nodeID, const glm::mat4& worldMatrix, bool visible)>& callback)
{
  const tinygltf::Scene& scene = m_model.scenes[m_currentScene];
  m_nodesLocalMatrices.resize(m_model.nodes.size(), glm::mat4(1.0f));
  m_nodesWorldMatrices.resize(m_model.nodes.size());
  m_nodeParents.resize(m_model.nodes.size());
  m_nodeParents.assign(m_model.nodes.size(), -1);

  std::function<void(int, const glm::mat4&, bool)> traverse;
  traverse = [&](int nodeID, const glm::mat4& parentMat, bool visible) {
    const tinygltf::Node& node   = m_model.nodes[nodeID];
    m_nodesLocalMatrices[nodeID] = tinygltf::utils::getNodeMatrix(node);
    const glm::mat4 worldMat     = parentMat * m_nodesLocalMatrices[nodeID];
    tinygltf::Node& tnode        = m_model.nodes[nodeID];

    if(visible)
    {
      visible = tinygltf::utils::getNodeVisibility(tnode).visible;
    }

    callback(nodeID, worldMat, visible);

    m_nodesWorldMatrices[nodeID] = worldMat;
    for(const auto& child : tnode.children)
    {
      m_nodeParents[child] = nodeID;
      traverse(child, worldMat, visible);
    }
  };

  for(int sceneNode : scene.nodes)
  {
    bool visible = tinygltf::utils::getNodeVisibility(m_model.nodes[sceneNode]).visible;
    traverse(sceneNode, glm::mat4(1), visible);
  }

  buildTopologicalLevels();
  ++m_sceneGraphRevision;  // GPU transform static buffers must match this graph + render-node registry
}

//--------------------------------------------------------------------------------------------------
// Update all the render nodes in the scene and collecting information about
// the node's parent,  and the render node indices for each node.
void nvvkgltf::Scene::updateRenderNodesFull()
{
  std::vector<nvvkgltf::RenderNode>& renderNodes = m_renderNodeRegistry.getRenderNodes();

  traverseSceneWithVisibility([&](int nodeID, const glm::mat4& worldMat, bool visible) {
    tinygltf::Node& tnode = m_model.nodes[nodeID];

    if(tnode.light > -1 || tinygltf::utils::getNodeIesLight(tnode).light > -1)
    {
      for(RenderLight& rl : m_lights)
        if(rl.nodeID == nodeID)
        {
          rl.worldMatrix = worldMat;
          break;
        }
    }

    const RenderNodeRegistry::RenderNodeRange rnIDs = m_renderNodeRegistry.getRenderNodesForNode(nodeID);
    if(!rnIDs.empty())
    {
      const tinygltf::Mesh*            mesh   = tnode.mesh > -1 ? &m_model.meshes[tnode.mesh] : nullptr;
      const std::span<const glm::mat4> locals = m_renderNodeRegistry.getLocalMatrices(nodeID);
      size_t                           idx    = 0;

      for(int rnID : rnIDs)
      {
        if(rnID >= 0 && static_cast<size_t>(rnID) < renderNodes.size())
        {
          renderNodes[rnID].worldMatrix = idx < locals.size() ? worldMat * locals[idx] : worldMat;

          renderNodes[rnID].visible = visible;
          // An instance-set render node keeps the material it was made with (primitive index -1).
          auto nodeAndPrim = m_renderNodeRegistry.getNodeAndPrim(rnID);
          if(mesh && nodeAndPrim && nodeAndPrim->first == nodeID && nodeAndPrim->second >= 0
             && static_cast<size_t>(nodeAndPrim->second) < mesh->primitives.size())
          {
            renderNodes[rnID].materialID = getMaterialVariantIndex(mesh->primitives[nodeAndPrim->second], m_currentVariant);
          }
          idx++;
        }
      }
    }
  });
}

//--------------------------------------------------------------------------------------------------
// Force rebuild of all render nodes (for debugging/validation). Forwards to rebuildRenderNodesAndLights().
//--------------------------------------------------------------------------------------------------
void nvvkgltf::Scene::rebuildRenderNodes()
{
  rebuildRenderNodesAndLights();
}

//--------------------------------------------------------------------------------------------------
// Rebuild the render primitives, render nodes and lights (e.g. after adding a light). Does not
// touch cameras, animations, variants. Use instead of parseScene() when only the node list or
// hierarchy changed.
//--------------------------------------------------------------------------------------------------
void nvvkgltf::Scene::rebuildRenderNodesAndLights()
{
  createRenderNodesAndLights(buildPrimitiveKeyMap());
}

//--------------------------------------------------------------------------------------------------
// Rebuild render nodes and lights against the render primitives already built, in one walk, and set
// dirty flags for what changed as parseScene() does. For an edit that changes which nodes draw but
// not the meshes, nor which nodes skin, morph or carry a camera: Make Editable of static placed
// content. Skipping the primitive key map and the rest of parseScene() is most of a re-parse.
//--------------------------------------------------------------------------------------------------
void nvvkgltf::Scene::rebuildRenderNodesKeepingPrimitives()
{
  assert(m_meshRenderPrimitives.size() == m_model.meshes.size() && "render primitives are stale: use parseScene()");
  const std::vector<RenderNodeState> prevRN         = snapshotRenderNodes();
  const size_t                       prevLightCount = m_lights.size();
  createRenderNodesAndLights({});  // every primitive is in the per-mesh tables: no key lookups
  markRebuiltRenderNodesDirty(prevRN, prevLightCount);
}

// Clear and recreate the render nodes and lights in one walk of the scene, which also refreshes the
// node world matrices, parents and topological levels.
void nvvkgltf::Scene::createRenderNodesAndLights(const PrimitiveKeyMap& primMap)
{
  m_renderNodeRegistry.clear();
  m_lights.clear();
  m_numTriangles = 0;

  // Render-node indices in the shaded-nodes cache are about to become stale (node count and
  // ordering may both change). Force a rebuild on the next getShadedNodes() call.
  m_shadedCacheValid = false;

  traverseSceneWithVisibility([&](int nodeID, const glm::mat4& worldMat, bool visible) {
    tinygltf::Node& tnode = m_model.nodes[nodeID];

    // A node can carry EXT_lights_ies with no KHR_lights_punctual light at all (per spec).
    // handleLightTraversal handles both cases; this predicate must stay in sync with it.
    if(tnode.light > -1 || tinygltf::utils::getNodeIesLight(tnode).light > -1)
    {
      handleLightTraversal(nodeID, worldMat);
    }

    if(tnode.mesh > -1 || getInstanceSet(nodeID) != nullptr)
    {
      createRenderNodesForNode(nodeID, worldMat, visible, primMap);
    }
  });

  updateSkySunLight();  // render-light indices may have moved
}

std::vector<nvvkgltf::Scene::RenderNodeState> nvvkgltf::Scene::snapshotRenderNodes() const
{
  const std::vector<RenderNode>& renderNodes = m_renderNodeRegistry.getRenderNodes();
  std::vector<RenderNodeState>   states;
  states.reserve(renderNodes.size());
  for(const RenderNode& rn : renderNodes)
    states.push_back({rn.worldMatrix, rn.materialID, rn.renderPrimID, rn.visible});
  return states;
}

// Compare the rebuilt render nodes and lights to their state before the rebuild and set precise
// dirty flags. Two-pass for render nodes: count first, then only populate hash sets if below
// kFullUpdateRatio changed.
void nvvkgltf::Scene::markRebuiltRenderNodesDirty(const std::vector<RenderNodeState>& prevRN, size_t prevLightCount)
{
  const auto& newRN = m_renderNodeRegistry.getRenderNodes();

  if(prevRN.size() != newRN.size())
  {
    m_dirtyFlags.allRenderNodesDirty = true;
    m_dirtyFlags.emissiveDirty       = true;  // render-node set changed -> emissive area lights may change
  }
  else if(!newRN.empty())
  {
    const size_t     fullUpdateThreshold = static_cast<size_t>(float(newRN.size()) * kFullUpdateRatio);
    std::vector<int> dirtyIndices;
    dirtyIndices.reserve(std::min(fullUpdateThreshold + 1, newRN.size()));

    for(size_t i = 0; i < newRN.size(); i++)
    {
      // A transform change alters a triangle's world area (its emitter selection weight), and a
      // material/primitive reassignment changes which triangles emit -- both change the emissive
      // list. Flag it independently of the render-node sync so the GPU-transform path (which skips
      // the render-node upload, using only eSyncMaterials | eSyncLights) still rebuilds it.
      if(newRN[i].worldMatrix != prevRN[i].worldMatrix || newRN[i].materialID != prevRN[i].materialID
         || newRN[i].renderPrimID != prevRN[i].renderPrimID)
        m_dirtyFlags.emissiveDirty = true;

      if(newRN[i].worldMatrix != prevRN[i].worldMatrix || newRN[i].materialID != prevRN[i].materialID
         || newRN[i].renderPrimID != prevRN[i].renderPrimID || newRN[i].visible != prevRN[i].visible)
      {
        dirtyIndices.push_back(static_cast<int>(i));
        if(dirtyIndices.size() > fullUpdateThreshold)
        {
          m_dirtyFlags.allRenderNodesDirty = true;
          break;
        }
      }
    }
    if(!m_dirtyFlags.allRenderNodesDirty)
    {
      for(int idx : dirtyIndices)
        markRenderNodeDirty(idx);
    }
  }

  if(m_lights.size() != prevLightCount)
  {
    for(size_t i = 0; i < m_lights.size(); i++)
      markLightDirty(static_cast<int>(i));
  }
}

//--------------------------------------------------------------------------------------------------
// The sun is resolved here, not per frame: the marker only moves on a user action (or a reload),
// and a search over millions of nodes, or even over the lights, has no business in the frame loop.
//--------------------------------------------------------------------------------------------------
void nvvkgltf::Scene::updateSkySunLight()
{
  m_skySunLight = gltf_environment_sky::findSkySunRenderLight(m_model, m_lights);
}

//--------------------------------------------------------------------------------------------------
// VARIANT MANAGEMENT
//--------------------------------------------------------------------------------------------------

void nvvkgltf::Scene::setCurrentVariant(int variant)
{
  m_currentVariant = variant;

  bool anyMaterialIdChanged = false;
  for(int nodeID = 0; nodeID < static_cast<int>(m_model.nodes.size()); nodeID++)
  {
    const RenderNodeRegistry::RenderNodeRange rnIds = m_renderNodeRegistry.getRenderNodesForNode(nodeID);
    if(rnIds.empty())
      continue;
    tinygltf::Node& tnode = m_model.nodes[nodeID];
    if(tnode.mesh > -1)
    {
      tinygltf::Mesh& mesh = m_model.meshes[tnode.mesh];
      for(int rnID : rnIds)
      {
        auto nodeAndPrim = m_renderNodeRegistry.getNodeAndPrim(rnID);
        int  primIdx =
            (nodeAndPrim && nodeAndPrim->second >= 0 && static_cast<size_t>(nodeAndPrim->second) < mesh.primitives.size()) ?
                 nodeAndPrim->second :
                 0;
        int beforeMatID = m_renderNodeRegistry.getRenderNodes()[rnID].materialID;
        int newMatId    = getMaterialVariantIndex(mesh.primitives[primIdx], m_currentVariant);
        if(beforeMatID != newMatId)
        {
          anyMaterialIdChanged = true;
          m_dirtyFlags.renderNodesVk.insert(rnID);
        }
        m_renderNodeRegistry.getRenderNodes()[rnID].materialID = newMatId;
      }
    }
  }
  if(anyMaterialIdChanged)
    ++m_sceneGraphRevision;  // GPU RenderNodeGpuMapping SSBO must pick up new material IDs
}


void nvvkgltf::Scene::clearParsedData()
{
  m_cameras.clear();
  m_lights.clear();
  m_skySunLight = -1;
  if(m_animation)
    m_animation->clear();
  m_renderNodeRegistry.clear();
  m_renderPrimitives.clear();
  m_renderPrimCenterObj.clear();
  m_variants.clear();
  m_interactivityGraphs.clear();
  m_interactivityInstances.clear();
  m_defaultInteractivityGraph = 0;
  m_nodeParents.clear();
  m_nodesLocalMatrices.clear();
  m_numTriangles = 0;
  m_sceneBounds  = {};
  // The thumbnail's new bytes live in the model and are not derived from the parse, so a re-parse (a structural
  // edit between a capture and the next frame top) must not forget that the GPU image still has to be reloaded.
  const bool thumbnailReplaced = m_dirtyFlags.thumbnailReplaced;
  m_dirtyFlags.clear();
  m_dirtyFlags.thumbnailReplaced = thumbnailReplaced;
  m_gpuStaleNodes.clear();  // node IDs are scene-relative; must not survive into a newly parsed model

  // Invalidate the shaded-nodes cache: m_dirtyFlags.clear() wiped the signals the reconcile
  // path would have seen, so we must force the next getShadedNodes() call to do a full rebuild.
  for(int i = 0; i < kPipelineTypeCount; ++i)
    m_shadedNodesCache[i].clear();
  m_materialBucketKey.clear();
  m_shadedCacheValid              = false;
  m_hasTransmissionCache          = false;
  m_shadedCacheSceneGraphRevision = 0;
  // Note: intentionally NOT resetting m_shadedNodesRevision -- it's a monotonic external handle
  // and callers (e.g. Rasterizer::updateSortedBlendNodes) rely on it strictly increasing to
  // detect rebuilds. The next reconcile will ++ it naturally.
}

void nvvkgltf::Scene::destroy()
{
  clearParsedData();
  m_filename.clear();
  m_validSceneParsed = false;
  m_model            = {};
  m_referencedAssets.clear();
  m_externalFileCount = 0;
  m_instanceSets.clear();
}


// Compute the object-space AABB centroid for a primitive from its POSITION accessor min/max.
// Returns (0,0,0) when POSITION is missing or has no min/max arrays -- same behavior the
// rasterizer's transparent-sort previously fell back to when parsing accessors inline.
glm::vec3 nvvkgltf::Scene::computePrimitiveCenterObj(const tinygltf::Primitive& primitive) const
{
  glm::vec3 minVal{0.f}, maxVal{0.f};
  tinygltf::utils::getPrimitivePositionBounds(m_model, primitive, minVal, maxVal);
  return 0.5f * (minVal + maxVal);
}

// The identity of a primitive's geometry: primitives with the same key share one RenderPrimitive,
// so one set of vertex buffers and one BLAS. By default it is the accessor indices.
//
// In a scene with external assets it is the data the accessors read instead: (buffer, byte offset,
// stride, count, format) per attribute and for the indices. Files that each declare their own
// accessors over the same range of one shared .bin (a library of parts) then share the geometry,
// as placements of one file do; the placer maps such a .bin onto one scene buffer
// (ExternalAssetPlacer::shareBuffers). Kept on accessor indices even then:
//  - skinned and morphed primitives: skinning and morphing write the RenderPrimitive's vertex
//    buffers for one node's pose, so primitives that merely read the same bytes must not be merged
//    (a node that deforms a shared primitive gets a copy, see assignDeformedRenderPrimitives);
//  - an accessor whose identity isn't a plain range (sparse, no bufferView, out of range): keyed by
//    its index, so it only matches itself.
// Scenes without external assets keep the index key, so their render primitives never change.
std::string nvvkgltf::Scene::primitiveKey(const tinygltf::Primitive& primitive) const
{
  const auto isSkinOrMorph = [&primitive] {
    if(!primitive.targets.empty())
      return true;
    for(const auto& [name, accessor] : primitive.attributes)
      if(name.starts_with("JOINTS_") || name.starts_with("WEIGHTS_"))
        return true;
    return false;
  };
  if(!hasExternalAssets() || isSkinOrMorph())
    return tinygltf::utils::generatePrimitiveKey(primitive);

  // Binary key; an index key starts with an attribute name or "indices", never with '#'.
  std::string key    = "#";
  const auto  append = [&key](const auto& value) { key.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
  const auto  appendAccessor = [this, &key, &append](int index) {
    const bool                valid    = index >= 0 && index < static_cast<int>(m_model.accessors.size());
    const tinygltf::Accessor* accessor = valid ? &m_model.accessors[index] : nullptr;
    const bool                hasView  = accessor != nullptr && !accessor->sparse.isSparse && accessor->bufferView >= 0
                         && accessor->bufferView < static_cast<int>(m_model.bufferViews.size());
    const tinygltf::BufferView* view = hasView ? &m_model.bufferViews[accessor->bufferView] : nullptr;
    if(view == nullptr || view->buffer < 0 || view->buffer >= static_cast<int>(m_model.buffers.size()))
    {
      key += 'a';
      append(index);
      return;
    }
    const int elementSize =
        tinygltf::GetComponentSizeInBytes(accessor->componentType) * tinygltf::GetNumComponentsInType(accessor->type);
    key += 'd';
    append(view->buffer);
    append(static_cast<uint64_t>(view->byteOffset + accessor->byteOffset));
    append(view->byteStride != 0 ? static_cast<int>(view->byteStride) : elementSize);
    append(static_cast<uint64_t>(accessor->count));
    append(accessor->componentType);
    append(accessor->type);
    append(accessor->normalized);
  };

  append(primitive.mode);
  for(const auto& [name, accessor] : primitive.attributes)
  {
    key += name;
    key += '=';
    appendAccessor(accessor);
  }
  key += "indices=";
  appendAccessor(primitive.indices);
  return key;
}

int nvvkgltf::Scene::getMeshRenderPrimitive(int mesh, size_t primitive) const
{
  if(mesh < 0 || mesh >= static_cast<int>(m_meshRenderPrimitives.size()) || primitive >= m_meshRenderPrimitives[mesh].size())
    return -1;
  return m_meshRenderPrimitives[mesh][primitive];
}

// Build the primitive key map and (re)populate m_renderPrimitives with unique primitives.
// Iterates meshes in deterministic order so indices match the BLAS build order. Also fills the
// parallel m_renderPrimCenterObj array so the rasterizer never has to re-parse POSITION
// accessor min/max for transparent depth sorting.
nvvkgltf::Scene::PrimitiveKeyMap nvvkgltf::Scene::buildPrimitiveKeyMap()
{
  m_renderPrimitives.clear();
  m_renderPrimCenterObj.clear();
  m_meshRenderPrimitives.assign(m_model.meshes.size(), {});
  PrimitiveKeyMap                 primMap;
  std::unordered_set<std::string> skipped;  // keys already reported as not renderable
  for(size_t i = 0; i < m_model.meshes.size(); ++i)
  {
    m_meshRenderPrimitives[i].assign(m_model.meshes[i].primitives.size(), -1);
    for(size_t j = 0; j < m_model.meshes[i].primitives.size(); ++j)
    {
      tinygltf::Primitive& primitive = m_model.meshes[i].primitives[j];
      const std::string    key       = primitiveKey(primitive);
      if(const auto found = primMap.find(key); found != primMap.end())
        m_meshRenderPrimitives[i][j] = found->second;
      if(primMap.contains(key) || skipped.contains(key))
        continue;
      // Not renderable: leave it out of the render primitives, so neither renderer sees it.
      // createRenderNodesForNode skips the primitives that have no entry here.
      if(const std::string error = primitiveGeometryError(m_model, primitive); !error.empty())
      {
        LOGW("glTF: skipping primitive %zu of mesh %zu (\"%s\"): %s\n", j, i, m_model.meshes[i].name.c_str(), error.c_str());
        skipped.insert(key);
        continue;
      }
      m_meshRenderPrimitives[i][j] = static_cast<int>(primMap.size());
      primMap.emplace(key, static_cast<int>(primMap.size()));
      nvvkgltf::RenderPrimitive renderPrim;
      renderPrim.pPrimitive  = &primitive;
      renderPrim.vertexCount = int(tinygltf::utils::getVertexCount(m_model, primitive));
      renderPrim.indexCount  = int(tinygltf::utils::getIndexCount(m_model, primitive));
      renderPrim.meshID      = static_cast<int>(i);
      m_renderPrimitives.push_back(renderPrim);
      m_renderPrimCenterObj.push_back(computePrimitiveCenterObj(primitive));
    }
  }
  assignDeformedRenderPrimitives();
  return primMap;
}

// Skinning and morphing write a RenderPrimitive's own vertex buffers, for one pose. Drawers of a
// primitive that would deform it into different poses each need a RenderPrimitive of their own (own
// vertex buffers and BLAS); drawers with the same pose share one. See deformedPoseKey for the pose
// of a (node, primitive). The per-mesh RenderPrimitive goes to its static drawers (and instance
// sets) or, if there are none, to the first deforming pose; each other pose gets a copy, appended
// after the per-mesh RenderPrimitives in node order, so the order stays deterministic. A primitive
// drawn in one pose only is never copied.
void nvvkgltf::Scene::assignDeformedRenderPrimitives()
{
  m_nodeRenderPrimitives.clear();

  std::unordered_set<int> animatedWeights;  // nodes a weights channel targets
  for(size_t a = 0; a < m_model.animations.size(); a++)
  {
    const std::vector<tinygltf::AnimationChannel>& channels = m_model.animations[a].channels;
    for(size_t c = 0; c < channels.size(); c++)
      if(channels[c].target_path == "weights")
        animatedWeights.insert(channels[c].target_node);
  }

  // The mesh each per-mesh RenderPrimitive was made from, before poses re-point meshID below.
  const size_t     numShared = m_renderPrimitives.size();
  std::vector<int> sharedMesh(numShared);
  for(size_t r = 0; r < numShared; r++)
    sharedMesh[r] = m_renderPrimitives[r].meshID;

  std::vector<bool> taken(numShared, false);
  for(size_t s = 0; s < m_instanceSets.size(); s++)
  {
    const std::vector<InstanceSet::Entry>& entries = m_instanceSets[s].entries;
    for(size_t e = 0; e < entries.size(); e++)
    {
      if(entries[e].mesh < 0 || entries[e].mesh >= static_cast<int>(m_meshRenderPrimitives.size()))
        continue;
      const std::vector<int>& shared = m_meshRenderPrimitives[entries[e].mesh];
      for(size_t p = 0; p < shared.size(); p++)
        if(shared[p] >= 0)
          taken[shared[p]] = true;
    }
  }
  for(int nodeID = 0; nodeID < static_cast<int>(m_model.nodes.size()); nodeID++)
  {
    const int mesh = m_model.nodes[nodeID].mesh;
    if(mesh < 0 || mesh >= static_cast<int>(m_meshRenderPrimitives.size()))
      continue;
    const std::vector<int>& shared = m_meshRenderPrimitives[mesh];
    for(size_t p = 0; p < shared.size(); p++)
      if(shared[p] >= 0 && deformedPoseKey(nodeID, p, sharedMesh[shared[p]], animatedWeights).empty())
        taken[shared[p]] = true;
  }

  std::map<std::pair<int, std::string>, int> poses;  // (per-mesh RenderPrimitive, pose) -> RenderPrimitive
  for(int nodeID = 0; nodeID < static_cast<int>(m_model.nodes.size()); nodeID++)
  {
    const int mesh = m_model.nodes[nodeID].mesh;
    if(mesh < 0 || mesh >= static_cast<int>(m_meshRenderPrimitives.size()))
      continue;
    const std::vector<int>& shared = m_meshRenderPrimitives[mesh];
    for(size_t p = 0; p < shared.size(); p++)
    {
      const int renderPrimID = shared[p];
      if(renderPrimID < 0)
        continue;
      std::string key = deformedPoseKey(nodeID, p, sharedMesh[renderPrimID], animatedWeights);
      if(key.empty())
        continue;
      const auto [pose, inserted] = poses.try_emplace({renderPrimID, std::move(key)}, renderPrimID);
      if(inserted && !taken[renderPrimID])
      {
        taken[renderPrimID]                     = true;
        m_renderPrimitives[renderPrimID].nodeID = nodeID;
        m_renderPrimitives[renderPrimID].meshID = mesh;  // its weights, if the node has none
      }
      else if(inserted)
      {
        pose->second                   = static_cast<int>(m_renderPrimitives.size());
        nvvkgltf::RenderPrimitive copy = m_renderPrimitives[renderPrimID];
        copy.nodeID                    = nodeID;
        copy.meshID                    = mesh;
        const glm::vec3 center         = m_renderPrimCenterObj[renderPrimID];
        m_renderPrimitives.push_back(copy);
        m_renderPrimCenterObj.push_back(center);
      }
      if(pose->second != renderPrimID)
      {
        std::vector<int>& own = m_nodeRenderPrimitives[nodeID];
        if(own.empty())
          own = shared;
        own[p] = pose->second;
      }
    }
  }
}

// The pose node `nodeID` draws primitive `primitive` of its mesh in, for a per-mesh RenderPrimitive
// made from mesh `sharedMesh`: empty when it matches the static pose, else a key shared by the
// drawers of one pose.
//  - static: the node neither skins nor morphs it, or only morphs it with the same default weights
//    as `sharedMesh` (no weights of its own, no weights channel);
//  - "mesh#N": morphed with the default weights of another mesh N reading the same accessors;
//  - a copy of a placed node (kPlacedSourceKey): its placements animate in lockstep and can't be
//    edited, so the copies of one source node share one pose, the first copy's;
//  - "node#N": any other node that skins it, or morphs it with weights of its own.
std::string nvvkgltf::Scene::deformedPoseKey(int nodeID, size_t primitive, int sharedMesh, const std::unordered_set<int>& animatedWeights) const
{
  const tinygltf::Node&      node  = m_model.nodes[nodeID];
  const tinygltf::Primitive& prim  = m_model.meshes[node.mesh].primitives[primitive];
  const bool                 morph = !prim.targets.empty();
  const bool skinned = node.skin >= 0 && node.skin < static_cast<int>(m_model.skins.size()) && prim.attributes.contains("JOINTS_0");
  const bool ownWeights =
      morph && (animatedWeights.contains(nodeID) || (!node.weights.empty() && node.weights != m_model.meshes[node.mesh].weights));
  if(!skinned && !ownWeights)
  {
    if(morph && m_model.meshes[node.mesh].weights != m_model.meshes[sharedMesh].weights)
      return fmt::format("mesh#{}", node.mesh);
    return {};
  }
  // Trusted only on read-only placed content: a marker in a loaded file's own extras must not
  // make unrelated nodes share a pose.
  if(hasExternalAssetMarker(node) && node.extras.Get(kPlacedSourceKey).IsString())
    return node.extras.Get(kPlacedSourceKey).Get<std::string>();
  return fmt::format("node#{}", nodeID);
}

const std::vector<double>& nvvkgltf::Scene::getMorphWeights(const nvvkgltf::RenderPrimitive& renderPrimitive) const
{
  if(renderPrimitive.nodeID >= 0 && renderPrimitive.nodeID < static_cast<int>(m_model.nodes.size())
     && !m_model.nodes[renderPrimitive.nodeID].weights.empty())
    return m_model.nodes[renderPrimitive.nodeID].weights;
  return m_model.meshes[renderPrimitive.meshID].weights;
}


// Function to extract eye, center, and up vectors from a view matrix
inline void extractCameraVectors(const glm::dmat4& viewMatrix, const glm::dvec3& sceneCenter, glm::dvec3& eye, glm::dvec3& center, glm::dvec3& up)
{
  eye                     = glm::dvec3(viewMatrix[3]);
  glm::dmat3 rotationPart = glm::dmat3(viewMatrix);
  glm::dvec3 forward      = -rotationPart * glm::dvec3(0.0, 0.0, 1.0);

  // Project sceneCenter onto the forward vector
  glm::dvec3 eyeToSceneCenter = sceneCenter - eye;
  double     projectionLength = std::abs(glm::dot(eyeToSceneCenter, forward));
  center                      = eye + projectionLength * forward;

  up = glm::dvec3(0.0, 1.0, 0.0);  // Assume the up vector is always (0, 1, 0)
}


//--------------------------------------------------------------------------------------------------
// CAMERA MANAGEMENT
//--------------------------------------------------------------------------------------------------


//----------------------------------------------------------------------------------
// Retrieve the list of render cameras in the scene.
// This function returns a vector of render cameras present in the scene. If the `force`
// parameter is set to true, it clears and regenerates the list of cameras.
//
// Parameters:
// - force: If true, forces the regeneration of the camera list.
const std::vector<nvvkgltf::RenderCamera>& nvvkgltf::Scene::getRenderCameras(bool rebuild)
{
  if(rebuild)
  {
    m_cameras.clear();
  }

  if(m_cameras.empty())
  {
    for(auto& sceneNode : m_model.scenes[m_currentScene].nodes)
    {
      tinygltf::utils::traverseSceneGraph(m_model, sceneNode, glm::mat4(1), [&](int nodeID, const glm::mat4& worldMatrix) {
        return handleCameraTraversal(nodeID, worldMatrix);
      });
    }
  }
  return m_cameras;
}


bool nvvkgltf::Scene::handleCameraTraversal(int nodeID, const glm::mat4& worldMatrix)
{
  // Skip cameras that belong to a referenced (read-only) external asset. They are part of the asset,
  // not the editable scene's viewport cameras, and must not participate in the camera round-trip
  // (otherwise they surface as the wrong "camera 0" and get duplicated on save/reload).
  if(isNodeReadOnly(nodeID))
    return false;

  tinygltf::Node& node = m_model.nodes[nodeID];

  tinygltf::Camera&      tcam = m_model.cameras[node.camera];
  nvvkgltf::RenderCamera camera;
  camera.cameraIndex = node.camera;
  if(tcam.type == "perspective")
  {
    camera.type  = nvvkgltf::RenderCamera::CameraType::ePerspective;
    camera.znear = tcam.perspective.znear;
    camera.zfar  = tcam.perspective.zfar;
    camera.yfov  = tcam.perspective.yfov;
  }
  else
  {
    camera.type  = nvvkgltf::RenderCamera::CameraType::eOrthographic;
    camera.znear = tcam.orthographic.znear;
    camera.zfar  = tcam.orthographic.zfar;
    camera.xmag  = tcam.orthographic.xmag;
    camera.ymag  = tcam.orthographic.ymag;
  }

  nvutils::Bbox bbox = getSceneBounds();

  // From the view matrix, we extract the eye, center, and up vectors
  extractCameraVectors(worldMatrix, bbox.center(), camera.eye, camera.center, camera.up);

  // If the node/camera has extras, we extract the eye, center, and up vectors from the extras
  auto& extras         = node.extras;
  bool  hasExplicitCtr = false;  // the file states the point of interest; otherwise it is inferred
  if(extras.IsObject())
  {
    tinygltf::utils::getArrayValue(extras, "camera::eye", camera.eye);
    hasExplicitCtr = extras.Has("camera::center");
    tinygltf::utils::getArrayValue(extras, "camera::center", camera.center);
    tinygltf::utils::getArrayValue(extras, "camera::up", camera.up);
  }

  // Validate zFar: take the shared default far when it is absent or not beyond zNear (e.g. glTF's
  // infinite perspective), or when it ends before the camera's stated point of interest, so the
  // camera would be looking at nothing. An inferred center (scene bounds projected on the view axis)
  // proves nothing: a camera framing a near object may clip distant geometry on purpose, so a valid
  // authored far is kept. This needs the eye, hence after the extraction above.
  const double eyeDistance = glm::length(camera.eye - camera.center);
  if(camera.zfar <= camera.znear || (hasExplicitCtr && camera.zfar < eyeDistance))
  {
    camera.zfar = std::max(camera.znear * 2.0, defaultFar(eyeDistance, bbox.radius()));
    LOGW("glTF: Camera zFar does not reach the scene; using the default far %g\n", camera.zfar);
  }

  m_cameras.push_back(camera);
  return false;
}

bool nvvkgltf::Scene::handleLightTraversal(int nodeID, const glm::mat4& worldMatrix)
{
  tinygltf::Node& node = m_model.nodes[nodeID];

  // Per spec, EXT_lights_ies defines a self-sufficient point light and does not compose with
  // KHR_lights_punctual. When both extensions coexist on a node, EXT_lights_ies wins and the
  // KHR attachment on this node is dropped (the shared KHR light entity in model.lights[] is
  // preserved; other nodes may still reference it). The three legal outcomes are:
  //   node.light >= 0 && iesRef.light <  0  -> KHR_lights_punctual
  //   iesRef.light >= 0                     -> EXT_lights_ies (KHR attachment on this node ignored)
  //   neither                               -> no light
  EXT_lights_ies_ref iesRef = tinygltf::utils::getNodeIesLight(node);
  if(node.light < 0 && iesRef.light < 0)
    return false;  // node carries neither extension

  // Reject an out-of-range KHR light index when there is no IES profile to fall back on.
  // (KHR+IES hybrid nodes with an invalid node.light are still valid: IES wins and
  // renderLight.light is set to -1 below, so the bad index is never used.)
  if(node.light >= 0 && iesRef.light < 0 && node.light >= static_cast<int>(m_model.lights.size()))
  {
    LOGW("Node %d references KHR_lights_punctual light[%d] which is out of range (%zu lights defined); skipping.\n",
         nodeID, node.light, m_model.lights.size());
    return false;
  }

  const bool bothOnNode = (node.light >= 0 && iesRef.light >= 0);
  if(bothOnNode)
  {
    const std::string& nodeName = node.name.empty() ? std::string("(unnamed)") : node.name;
    LOGW(
        "Node '%s' (index %d) carries both EXT_lights_ies and KHR_lights_punctual. "
        "Per spec, EXT_lights_ies is standalone; the KHR attachment on this node will be ignored.\n",
        nodeName.c_str(), nodeID);
  }

  nvvkgltf::RenderLight renderLight;
  renderLight.light         = bothOnNode ? -1 : node.light;
  renderLight.worldMatrix   = worldMatrix;
  renderLight.nodeID        = nodeID;
  renderLight.iesProfile    = iesRef.light;
  renderLight.iesMultiplier = iesRef.multiplier;
  renderLight.iesColor      = iesRef.color;

  // For KHR_lights_punctual lights, ensure required fields have defaults.
  if(node.light >= 0 && node.light < static_cast<int>(m_model.lights.size()))
  {
    tinygltf::Light& light = m_model.lights[node.light];
    if(light.color.empty())
      light.color = {1.0f, 1.0f, 1.0f};
    if(!light.extras.Has("radius"))
    {
      if(!light.extras.IsObject())
        light.extras = tinygltf::Value(tinygltf::Value::Object());
      tinygltf::Value::Object extras = light.extras.Get<tinygltf::Value::Object>();
      extras["radius"]               = tinygltf::Value(0.);
      light.extras                   = tinygltf::Value(extras);
    }
  }

  m_lights.push_back(renderLight);
  return false;  // Continue traversal
}


// Return the bounding volume of the scene
nvutils::Bbox nvvkgltf::Scene::getSceneBounds() const
{
  if(!m_sceneBounds.isEmpty())
    return m_sceneBounds;

  for(const nvvkgltf::RenderNode& rnode : m_renderNodeRegistry.getRenderNodes())
  {
    // A primitive without readable bounds contributes nothing; a placeholder box would pin the
    // scene bounds to its node origin.
    glm::vec3 minValues, maxValues;
    if(!tinygltf::utils::getPrimitivePositionBounds(m_model, *m_renderPrimitives[rnode.renderPrimID].pPrimitive, minValues, maxValues))
      continue;
    nvutils::Bbox bbox(minValues, maxValues);
    bbox = bbox.transform(rnode.worldMatrix);
    m_sceneBounds.insert(bbox);
  }

  if(m_sceneBounds.isEmpty())
  {
    LOGW("glTF: Scene has no geometry bounds, Setting to: [-1,-1,-1], [1,1,1]\n");
    m_sceneBounds.insert({-1.0f, -1.0f, -1.0f});
    m_sceneBounds.insert({1.0f, 1.0f, 1.0f});
  }
  else if(!m_sceneBounds.isVolume())
  {
    // A flat scene (a ground plane, a quad) or a single point is valid content, but a zero-extent axis
    // breaks the consumers: a tight camera fit seen edge-on has nothing to fit, and the infinite-plane
    // height slider spans extents().y. Give the flat axes a thin slab, centered on the content, so
    // the real extents are kept. A point has no size to scale from and gets the unit box around it.
    const glm::vec3 extents   = m_sceneBounds.max() - m_sceneBounds.min();
    const float     largest   = std::max({extents.x, extents.y, extents.z});
    const float     halfPad   = largest > 0.0f ? largest * 0.0005f : 1.0f;
    glm::vec3       paddedMin = m_sceneBounds.min();
    glm::vec3       paddedMax = m_sceneBounds.max();
    for(int axis = 0; axis < 3; ++axis)
    {
      if(extents[axis] <= 0.0f)
      {
        paddedMin[axis] -= halfPad;
        paddedMax[axis] += halfPad;
      }
    }
    m_sceneBounds = nvutils::Bbox(paddedMin, paddedMax);
  }

  return m_sceneBounds;
}

nvutils::Bbox nvvkgltf::Scene::nodeOwnDrawnBounds(int nodeID, const glm::mat4& toTarget) const
{
  nvutils::Bbox bounds;
  if(nodeID < 0 || nodeID >= static_cast<int>(m_model.nodes.size()))
    return bounds;
  const tinygltf::Node& node = m_model.nodes[nodeID];

  // A placing node whose referenced file is static draws the file's meshes straight from its instance set:
  // they are not nodes, so node.mesh is -1 and the model alone shows nothing here.
  if(const InstanceSet* set = getInstanceSet(nodeID))
  {
    for(const InstanceSet::Entry& entry : set->entries)
      if(entry.mesh >= 0 && entry.mesh < static_cast<int>(m_model.meshes.size()))
        for(const tinygltf::Primitive& primitive : m_model.meshes[entry.mesh].primitives)
        {
          glm::vec3 bmin, bmax;
          if(tinygltf::utils::getPrimitivePositionBounds(m_model, primitive, bmin, bmax))
            bounds.insert(nvutils::Bbox(bmin, bmax).transform(toTarget * entry.local));
        }
    return bounds;
  }

  if(node.mesh < 0 || node.mesh >= static_cast<int>(m_model.meshes.size()))
    return bounds;
  nvutils::Bbox meshBounds;
  for(const tinygltf::Primitive& primitive : m_model.meshes[node.mesh].primitives)
  {
    glm::vec3 bmin, bmax;
    if(tinygltf::utils::getPrimitivePositionBounds(m_model, primitive, bmin, bmax))
      meshBounds.insert(nvutils::Bbox(bmin, bmax));
  }
  if(meshBounds.isEmpty())
    return bounds;
  // EXT_mesh_gpu_instancing: one box per instance, as getRenderNodeBbox does (the list has one
  // matrix per render node, so each instance repeats per primitive: same boxes).
  const std::span<const glm::mat4> instances = m_renderNodeRegistry.getLocalMatrices(nodeID);
  if(!instances.empty())
  {
    for(size_t i = 0; i < instances.size(); i++)
      bounds.insert(meshBounds.transform(toTarget * instances[i]));
    return bounds;
  }
  // The registry holds the scene being drawn, so a node only another scene reaches has no render node and no
  // matrices there. Its instances are in the extension itself, which every scene's nodes carry.
  if(tinygltf::utils::hasElementName(node.extensions, EXT_MESH_GPU_INSTANCING_EXTENSION_NAME))
  {
    const tinygltf::Value& ext = tinygltf::utils::getElementValue(node.extensions, EXT_MESH_GPU_INSTANCING_EXTENSION_NAME);
    const std::vector<glm::mat4> placements = gpuInstancingMatrices(ext.Get("attributes"));
    if(!placements.empty())
    {
      for(size_t i = 0; i < placements.size(); i++)
        bounds.insert(meshBounds.transform(toTarget * placements[i]));
      return bounds;
    }
  }
  bounds.insert(meshBounds.transform(toTarget));
  return bounds;
}

nvutils::Bbox nvvkgltf::Scene::computeNodeSubtreeBounds(int nodeID) const
{
  nvutils::Bbox bounds;
  if(nodeID < 0 || nodeID >= static_cast<int>(m_model.nodes.size()))
    return bounds;

  // Iterative walk; each entry carries the transform from that node's mesh space to the root node's
  // pre-TRS frame. The root starts at identity, so its own TRS is deliberately left out.
  // A glTF node has at most one parent, so a node seen twice means a malformed cycle; the load path
  // does not validate unreachable nodes, and the Inspector can still select them.
  std::vector<std::pair<int, glm::mat4>> stack{{nodeID, glm::mat4(1.0f)}};
  std::vector<bool>                      visited(m_model.nodes.size(), false);
  while(!stack.empty())
  {
    const int       id     = stack.back().first;
    const glm::mat4 toRoot = stack.back().second;
    stack.pop_back();
    if(visited[id])
      continue;
    visited[id]                = true;
    const tinygltf::Node& node = m_model.nodes[id];

    const nvutils::Bbox own = nodeOwnDrawnBounds(id, toRoot);  // empty bounds would widen `bounds`, not leave it
    if(!own.isEmpty())
      bounds.insert(own);

    for(int child : node.children)
      if(child >= 0 && child < static_cast<int>(m_model.nodes.size()))
        stack.emplace_back(child, toRoot * tinygltf::utils::getNodeMatrix(m_model.nodes[child]));
  }
  return bounds;
}

void nvvkgltf::Scene::createRenderNodesForNode(int nodeID, const glm::mat4& worldMatrix, bool visible, const PrimitiveKeyMap& primMap)
{
  const tinygltf::Node& node = m_model.nodes[nodeID];
  // A node's render nodes form one contiguous range; a node reached twice (a malformed graph that
  // lists it under two parents, or twice as a root) is drawn once.
  if(!m_renderNodeRegistry.getRenderNodesForNode(nodeID).empty())
  {
    LOGW("Node %d is reached more than once in the scene graph; drawing it once\n", nodeID);
    return;
  }
  if(const InstanceSet* set = getInstanceSet(nodeID))
  {
    createInstanceSetRenderNodes(nodeID, *set, worldMatrix, visible, primMap);
    return;
  }
  if(node.mesh < 0)
    return;

  // EXT_mesh_gpu_instancing: the mesh is drawn once per instance; each render node keeps its
  // instance matrix as its local matrix in the registry.
  std::vector<glm::mat4> instances;
  if(tinygltf::utils::hasElementName(node.extensions, EXT_MESH_GPU_INSTANCING_EXTENSION_NAME))
  {
    const tinygltf::Value& ext = tinygltf::utils::getElementValue(node.extensions, EXT_MESH_GPU_INSTANCING_EXTENSION_NAME);
    instances = gpuInstancingMatrices(ext.Get("attributes"));
  }
  tinygltf::Mesh& mesh = m_model.meshes[node.mesh];
  for(size_t primIdx = 0; primIdx < mesh.primitives.size(); primIdx++)
  {
    tinygltf::Primitive& primitive = mesh.primitives[primIdx];
    const int            rprimID   = renderPrimitiveOf(nodeID, node.mesh, primIdx, primMap);
    if(rprimID < 0)
      continue;  // not renderable, reported by buildPrimitiveKeyMap
    int numTriangles = m_renderPrimitives[rprimID].indexCount / 3;

    nvvkgltf::RenderNode renderNode;
    renderNode.worldMatrix  = worldMatrix;
    renderNode.materialID   = getMaterialVariantIndex(primitive, m_currentVariant);
    renderNode.renderPrimID = rprimID;
    renderNode.refNodeID    = nodeID;
    renderNode.skinID       = node.skin;
    renderNode.visible      = visible;
    renderNode.castShadows  = tinygltf::utils::getNodeShadowCasting(node).castShadows;

    if(instances.empty())
    {
      m_renderNodeRegistry.addRenderNode(renderNode, nodeID, static_cast<int>(primIdx));
      m_numTriangles += numTriangles;
      continue;
    }
    for(const glm::mat4& instance : instances)
    {
      renderNode.worldMatrix = worldMatrix * instance;
      m_renderNodeRegistry.addRenderNode(renderNode, nodeID, static_cast<int>(primIdx), &instance);
    }
    m_numTriangles += static_cast<uint64_t>(numTriangles) * instances.size();
  }
}

// One render node per (entry, primitive) of a placing node's instance set, registered under the
// placing node with no primitive index of its own (-1): the node has no mesh, the primitive belongs
// to the entry's. Materials are the primitives' own: the variant list of a placed file is not merged
// into the scene, so its KHR_materials_variants mappings don't apply.
void nvvkgltf::Scene::createInstanceSetRenderNodes(int                    nodeID,
                                                   const InstanceSet&     set,
                                                   const glm::mat4&       worldMatrix,
                                                   bool                   visible,
                                                   const PrimitiveKeyMap& primMap)
{
  for(size_t e = 0; e < set.entries.size(); e++)
  {
    const InstanceSet::Entry& entry = set.entries[e];
    if(entry.mesh < 0 || entry.mesh >= static_cast<int>(m_model.meshes.size()))
      continue;
    const std::vector<tinygltf::Primitive>& primitives = m_model.meshes[entry.mesh].primitives;
    for(size_t p = 0; p < primitives.size(); p++)
    {
      const tinygltf::Primitive& primitive    = primitives[p];
      const int                  renderPrimID = renderPrimitiveOf(-1, entry.mesh, p, primMap);
      if(renderPrimID < 0)
        continue;
      nvvkgltf::RenderNode renderNode;
      renderNode.worldMatrix  = worldMatrix * entry.local;
      renderNode.materialID   = std::max(0, primitive.material);
      renderNode.renderPrimID = renderPrimID;
      renderNode.refNodeID    = nodeID;
      renderNode.visible      = visible;
      m_renderNodeRegistry.addInstanceSetRenderNode(renderNode, nodeID, static_cast<int>(e), static_cast<int>(p), entry.local);
      m_numTriangles += m_renderPrimitives[renderPrimID].indexCount / 3;
    }
  }
}

// The render primitive node `nodeID` (-1 for an instance-set entry) draws primitive `primitive` of
// mesh `mesh` with, or -1 if it is not renderable. Looked up in the tables buildPrimitiveKeyMap fills,
// rather than by key: making the key of every primitive of every placed entry was most of the cost
// of building render nodes.
int nvvkgltf::Scene::renderPrimitiveOf(int nodeID, int mesh, size_t primitive, const PrimitiveKeyMap& primMap) const
{
  if(const auto own = m_nodeRenderPrimitives.find(nodeID);
     own != m_nodeRenderPrimitives.end() && primitive < own->second.size())
    return own->second[primitive];
  if(mesh >= 0 && mesh < static_cast<int>(m_meshRenderPrimitives.size()) && primitive < m_meshRenderPrimitives[mesh].size())
    return m_meshRenderPrimitives[mesh][primitive];
  const auto found = primMap.find(primitiveKey(m_model.meshes[mesh].primitives[primitive]));
  return found != primMap.end() ? found->second : -1;
}

// Handles the creation of render nodes for a given primitive in the scene.
// Delegates to createRenderNodesForNode with default visible=true (updated later in updateRenderNodesFull).
bool nvvkgltf::Scene::handleRenderNode(int nodeID, glm::mat4 worldMatrix, const PrimitiveKeyMap& primMap)
{
  const tinygltf::Node& node = m_model.nodes[nodeID];
  if(node.mesh < 0)
    return true;
  createRenderNodesForNode(nodeID, worldMatrix, true, primMap);
  return false;  // Continue traversal
}

// EXT_mesh_gpu_instancing: the local matrix of each instance, T * R * S.
std::vector<glm::mat4> nvvkgltf::Scene::gpuInstancingMatrices(const tinygltf::Value& attributes) const
{
  std::vector<glm::vec3> tStorage, sStorage;
  std::vector<glm::quat> rStorage;
  const tinygltf::Model& model = m_model;
  std::span<const glm::vec3> translations = tinygltf::utils::getAttributeData3(model, attributes, "TRANSLATION", &tStorage);
  std::span<const glm::quat> rotations = tinygltf::utils::getAttributeData3(model, attributes, "ROTATION", &rStorage);
  std::span<const glm::vec3> scales    = tinygltf::utils::getAttributeData3(model, attributes, "SCALE", &sStorage);

  std::vector<glm::mat4> matrices(std::max({translations.size(), rotations.size(), scales.size()}));
  for(size_t i = 0; i < matrices.size(); i++)
  {
    glm::vec3 t = i < translations.size() ? translations[i] : glm::vec3(0.0f);
    glm::quat r = i < rotations.size() ? rotations[i] : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 s = i < scales.size() ? scales[i] : glm::vec3(1.0f);
    matrices[i] = glm::translate(glm::mat4(1.0f), t) * glm::mat4_cast(r) * glm::scale(glm::mat4(1.0f), s);
  }
  return matrices;
}

//--------------------------------------------------------------------------------------------------
// Instance sets (glTF 2.1 external assets with static content)
//--------------------------------------------------------------------------------------------------

int nvvkgltf::Scene::getInstanceSetIndex(const tinygltf::Node& node)
{
  static const std::string s_instanceSetKey(kInstanceSetKey);  // made once: see hasExternalAssetMarker
  if(!node.extras.IsObject())
    return -1;
  // One map search, not Has() then Get(): this runs for every node on each re-parse.
  const tinygltf::Value::Object&                extras = node.extras.Get<tinygltf::Value::Object>();
  const tinygltf::Value::Object::const_iterator it     = extras.find(s_instanceSetKey);
  return it != extras.end() ? it->second.GetNumberAsInt() : -1;
}

void nvvkgltf::Scene::setInstanceSetMarker(tinygltf::Node& node, int instanceSetIndex)
{
  tinygltf::Value::Object obj = node.extras.IsObject() ? node.extras.Get<tinygltf::Value::Object>() : tinygltf::Value::Object{};
  obj[kInstanceSetKey] = tinygltf::Value(instanceSetIndex);
  node.extras          = tinygltf::Value(std::move(obj));
}

void nvvkgltf::Scene::clearInstanceSetMarker(tinygltf::Node& node)
{
  if(!node.extras.IsObject() || !node.extras.Has(kInstanceSetKey))
    return;
  tinygltf::Value::Object obj = node.extras.Get<tinygltf::Value::Object>();
  obj.erase(kInstanceSetKey);
  node.extras = obj.empty() ? tinygltf::Value() : tinygltf::Value(std::move(obj));
}

const nvvkgltf::InstanceSet* nvvkgltf::Scene::getInstanceSet(int nodeIndex) const
{
  if(m_instanceSets.empty() || nodeIndex < 0 || nodeIndex >= static_cast<int>(m_model.nodes.size()))
    return nullptr;
  const int set = getInstanceSetIndex(m_model.nodes[nodeIndex]);
  return set >= 0 && set < static_cast<int>(m_instanceSets.size()) ? &m_instanceSets[set] : nullptr;
}

std::optional<std::pair<int, int>> nvvkgltf::Scene::getInstanceSetDraw(int renderNodeIndex) const
{
  return m_renderNodeRegistry.getInstanceSetDraw(renderNodeIndex);
}

int nvvkgltf::Scene::getInstanceSetRenderNode(int nodeIndex, int entry, int primitive) const
{
  return m_renderNodeRegistry.getInstanceSetRenderNodeID(nodeIndex, entry, primitive);
}

void nvvkgltf::Scene::materializeInstanceSets(tinygltf::Model& model, const std::unordered_set<int>& nodes) const
{
  const int nodeCount = static_cast<int>(model.nodes.size());  // only the nodes from before this call
  for(int n = 0; n < nodeCount; n++)
  {
    const int set = getInstanceSetIndex(model.nodes[n]);
    if(set < 0 || (!nodes.empty() && !nodes.contains(n)))
      continue;
    clearInstanceSetMarker(model.nodes[n]);
    if(set >= static_cast<int>(m_instanceSets.size()))
      continue;
    const InstanceSet& instanceSet = m_instanceSets[set];
    for(size_t e = 0; e < instanceSet.entries.size(); e++)
    {
      const InstanceSet::Entry& entry = instanceSet.entries[e];
      tinygltf::Node            node;
      if(instanceSet.sources && entry.source >= 0 && entry.source < static_cast<int>(instanceSet.sources->size()))
        node = (*instanceSet.sources)[entry.source];  // name, weights, extras as authored
      node.mesh = entry.mesh;
      if(entry.local != glm::mat4(1.0f))
        node.matrix.assign(glm::value_ptr(entry.local), glm::value_ptr(entry.local) + 16);
      model.nodes[n].children.push_back(static_cast<int>(model.nodes.size()));
      model.nodes.push_back(std::move(node));
    }
  }
}

//-------------------------------------------------------------------------------------------------
// Create missing tangents by iterating all meshes/primitives in the model. Used before building
// the unique-primitive list (when render nodes are empty) so primitive keys are stable across
// parseScene() runs (e.g. after duplicate node). Prevents BLAS/TLAS index mismatch.
// Primitives that share the same key (same geometry) get the same TANGENT accessor so they
// remain deduplicated in the unique-primitive list.
void nvvkgltf::Scene::createMissingTangentsForModel()
{
  std::unordered_map<std::string, std::vector<tinygltf::Primitive*>> keyToPrimitives;

  for(size_t i = 0; i < m_model.meshes.size(); ++i)
  {
    for(auto& primitive : m_model.meshes[i].primitives)
    {
      const int matId =
          (primitive.material >= 0 && primitive.material < static_cast<int>(m_model.materials.size())) ? primitive.material : 0;
      if(matId >= static_cast<int>(m_model.materials.size()))
        continue;
      if(m_model.materials[matId].normalTexture.index < 0)
        continue;
      if(primitive.attributes.find("TANGENT") != primitive.attributes.end())
        continue;
      if(!primitiveGeometryError(m_model, primitive).empty())
        continue;  // not renderable, so it needs no tangents (and its positions can't be read)

      // The render-primitive key: primitives drawn by one render primitive get one tangent accessor.
      keyToPrimitives[primitiveKey(primitive)].push_back(&primitive);
    }
  }

  for(auto& [key, primitives] : keyToPrimitives)
  {
    if(primitives.empty())
      continue;
    tinygltf::Primitive* first = primitives[0];
    tinygltf::utils::createTangentAttribute(m_model, *first);
    tinygltf::utils::simpleCreateTangents(m_model, *first);
    const int tangentAccessorIndex = first->attributes["TANGENT"];
    for(size_t i = 1; i < primitives.size(); ++i)
      primitives[i]->attributes["TANGENT"] = tangentAccessorIndex;
  }
}

//-------------------------------------------------------------------------------------------------
// Find which render nodes use the given material variant IDs
//
std::unordered_set<int> nvvkgltf::Scene::getMaterialRenderNodes(const std::unordered_set<int>& materialVariantNodeIDs) const
{
  std::unordered_set<int> renderNodes;
  const auto&             rnodes = m_renderNodeRegistry.getRenderNodes();
  for(size_t i = 0; i < rnodes.size(); i++)
  {
    if(materialVariantNodeIDs.contains(rnodes[i].materialID))
    {
      renderNodes.insert(int(i));
    }
  }
  return renderNodes;
}

//-------------------------------------------------------------------------------------------------
// Pack the three fields that decide which raster bucket a material's render nodes belong to
// (alphaMode==OPAQUE, doubleSided, KHR_materials_transmission factor > 0) into one byte. Kept
// minimal on purpose -- any material field NOT in this key can change every frame (e.g. base
// color, roughness, KHR_animation_pointer animating a transmission factor that stays > 0) and
// the shaded-nodes cache stays valid.
//
uint8_t nvvkgltf::Scene::computeMaterialBucketKey(const tinygltf::Material& mat)
{
  uint8_t key = 0;
  if(mat.alphaMode == "OPAQUE")
    key |= 0x1;
  if(mat.doubleSided)
    key |= 0x2;
  if(const auto* ext = tinygltf::utils::findExtension(mat.extensions, KHR_MATERIALS_TRANSMISSION_EXTENSION_NAME))
  {
    float transmissionFactor = 0.f;
    tinygltf::utils::getValue(*ext, "transmissionFactor", transmissionFactor);
    if(transmissionFactor > 0.f)
      key |= 0x4;
  }
  return key;
}

//-------------------------------------------------------------------------------------------------
// Lazily reconcile the per-bucket cache against the current dirty state. Called from the entry
// of getShadedNodes() and hasTransmissionMaterials().
//
// Invariants:
//  - The cache is valid when m_shadedCacheValid == true AND no bucket-affecting mutation has
//    happened since the last reconcile.
//  - m_materialBucketKey is parallel to m_model.materials and stores the key the cache was
//    built with. Dirty materials are re-keyed; only when the new key differs do we rebuild.
//  - m_dirtyFlags are NOT consumed here (SceneVk / SceneRTX still need them). This is a
//    read-only diff against the cached key columns.
//
void nvvkgltf::Scene::reconcileShadedNodesCache() const
{
  const size_t materialCount = m_model.materials.size();
  const auto&  renderNodes   = m_renderNodeRegistry.getRenderNodes();

  bool needsRebuild = !m_shadedCacheValid;

  // A structural reset (scene reload, primitive set rebuilt, or a bulk "everything dirty"
  // signal from the owning scene) forces a full rebuild.
  if(m_dirtyFlags.allRenderNodesDirty || m_dirtyFlags.primitivesChanged)
    needsRebuild = true;

  // A scene-graph revision bump captures *bucket-relevant* RenderNode edits: setCurrentVariant
  // flipping materialIDs, SceneEditor::setPrimitiveMaterial, and structural rebuilds. It does
  // NOT bump on animation world-matrix updates (line ~1073 inserts into renderNodesVk without
  // bumping the revision), so this signal lets us stay valid across an animated scene.
  if(m_sceneGraphRevision != m_shadedCacheSceneGraphRevision)
    needsRebuild = true;

  // Material count changed (editor added / removed materials): resize the key column and
  // force rebuild -- per-index keys may have shifted meaning.
  if(m_materialBucketKey.size() != materialCount)
  {
    m_materialBucketKey.assign(materialCount, 0);
    needsRebuild = true;
  }

  // Re-key dirty materials and detect whether any bucket actually flipped. Most material
  // edits (base color slider, KHR_animation_pointer animating a factor without crossing zero)
  // leave the key equal -- cache survives.
  if(m_shadedCacheValid && !needsRebuild)
  {
    for(int matIdx : m_dirtyFlags.materials)
    {
      if(matIdx < 0 || static_cast<size_t>(matIdx) >= materialCount)
        continue;
      const uint8_t newKey = computeMaterialBucketKey(m_model.materials[matIdx]);
      if(newKey != m_materialBucketKey[matIdx])
      {
        m_materialBucketKey[matIdx] = newKey;
        needsRebuild                = true;
      }
    }
  }

  if(!needsRebuild)
    return;

  // Full rebuild: re-key every material, repopulate the four lists, and refresh the
  // hasTransmissionMaterials() cache (equivalent to OR'ing bit2 across the key column).
  for(int i = 0; i < kPipelineTypeCount; ++i)
    m_shadedNodesCache[i].clear();

  m_materialBucketKey.assign(materialCount, 0);
  m_hasTransmissionCache = false;
  for(size_t i = 0; i < materialCount; ++i)
  {
    const uint8_t key      = computeMaterialBucketKey(m_model.materials[i]);
    m_materialBucketKey[i] = key;
    if(key & 0x4)
      m_hasTransmissionCache = true;
  }

  for(uint32_t i = 0; i < renderNodes.size(); ++i)
  {
    const int matID = renderNodes[i].materialID;
    if(matID < 0 || static_cast<size_t>(matID) >= materialCount)
      continue;
    const uint8_t key             = m_materialBucketKey[matID];
    const bool    isOpaque        = (key & 0x1) != 0;
    const bool    isDoubleSided   = (key & 0x2) != 0;
    const bool    hasTransmission = (key & 0x4) != 0;

    // Bucket classification matches the original getShadedNodes() switch exactly.
    if(isOpaque && !isDoubleSided && !hasTransmission)
      m_shadedNodesCache[eRasterSolid].push_back(i);
    if(isOpaque && isDoubleSided)
      m_shadedNodesCache[eRasterSolidDoubleSided].push_back(i);
    if(!isOpaque || hasTransmission)
      m_shadedNodesCache[eRasterBlend].push_back(i);
    m_shadedNodesCache[eRasterAll].push_back(i);
  }

  m_shadedCacheValid              = true;
  m_shadedCacheSceneGraphRevision = m_sceneGraphRevision;
  ++m_shadedNodesRevision;
}

//-------------------------------------------------------------------------------------------------
// Find which nodes are solid or translucent, helps for raster rendering. Backed by
// reconcileShadedNodesCache(); returns a reference valid until the next scene mutation.
//
const std::vector<uint32_t>& nvvkgltf::Scene::getShadedNodes(PipelineType type) const
{
  reconcileShadedNodesCache();
  return m_shadedNodesCache[type];
}

//-------------------------------------------------------------------------------------------------
// True when any material in the scene has a non-zero KHR_materials_transmission factor. Derived
// from the same bucket-key table built by reconcileShadedNodesCache(); O(1) after the first call
// of a frame (reconcile is lazy and no-op when nothing changed).
//
bool nvvkgltf::Scene::hasTransmissionMaterials() const
{
  reconcileShadedNodesCache();
  return m_hasTransmissionCache;
}


void nvvkgltf::applyRenderCameraToNode(tinygltf::Node& tnode, tinygltf::Camera& tcamera, const nvvkgltf::RenderCamera& camera)
{
  glm::quat q       = glm::quatLookAt(glm::normalize(camera.center - camera.eye), camera.up);
  tnode.translation = {camera.eye.x, camera.eye.y, camera.eye.z};
  tnode.rotation    = {q.x, q.y, q.z, q.w};
  tnode.scale       = {1.0, 1.0, 1.0};
  tnode.matrix      = {};  // Clear the matrix to avoid conflicts with translation/rotation/scale

  if(camera.type == nvvkgltf::RenderCamera::CameraType::eOrthographic)
  {
    tcamera.type               = "orthographic";
    tcamera.orthographic.znear = camera.znear;
    tcamera.orthographic.zfar  = camera.zfar;
    tcamera.orthographic.xmag  = camera.xmag;
    tcamera.orthographic.ymag  = camera.ymag;
  }
  else
  {
    tcamera.type              = "perspective";
    tcamera.perspective.znear = camera.znear;
    tcamera.perspective.zfar  = camera.zfar;
    tcamera.perspective.yfov  = camera.yfov;
  }

  // Preserve any existing extras (e.g. the external-asset read-only marker) and only update the
  // camera:: keys. Replacing the whole object would wipe provenance markers and un-tag merged
  // camera nodes, causing them to leak into saves and duplicate on reload.
  tinygltf::Value::Object extras =
      tnode.extras.IsObject() ? tnode.extras.Get<tinygltf::Value::Object>() : tinygltf::Value::Object{};
  extras["camera::eye"]    = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(camera.eye));
  extras["camera::center"] = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(camera.center));
  extras["camera::up"]     = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(camera.up));
  tnode.extras             = tinygltf::Value(extras);
}

//--------------------------------------------------------------------------------------------------
// The viewport view saved with the scene. It lives in the extras of the current scene (a free-form glTF
// field) under the same camera:: keys a camera node uses for its point of interest, plus the lens, which
// a camera node keeps in its glTF camera. It adds no node and no camera, and other viewers ignore it.
void nvvkgltf::Scene::setSavedView(const nvvkgltf::RenderCamera& view)
{
  if(m_currentScene < 0 || m_currentScene >= static_cast<int>(m_model.scenes.size()))
    return;

  tinygltf::Scene&        scene = m_model.scenes[m_currentScene];
  tinygltf::Value::Object extras =
      scene.extras.IsObject() ? scene.extras.Get<tinygltf::Value::Object>() : tinygltf::Value::Object{};

  extras["camera::eye"]    = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(view.eye));
  extras["camera::center"] = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(view.center));
  extras["camera::up"]     = tinygltf::utils::convertToTinygltfValue(3, glm::value_ptr(view.up));
  extras["camera::znear"]  = tinygltf::Value(view.znear);
  extras["camera::zfar"]   = tinygltf::Value(view.zfar);
  if(view.type == nvvkgltf::RenderCamera::CameraType::eOrthographic)
  {
    extras["camera::type"] = tinygltf::Value(std::string("orthographic"));
    extras["camera::xmag"] = tinygltf::Value(view.xmag);
    extras["camera::ymag"] = tinygltf::Value(view.ymag);
    extras.erase("camera::yfov");
  }
  else
  {
    extras["camera::type"] = tinygltf::Value(std::string("perspective"));
    extras["camera::yfov"] = tinygltf::Value(view.yfov);
    extras.erase("camera::xmag");
    extras.erase("camera::ymag");
  }
  scene.extras = tinygltf::Value(std::move(extras));
}

std::optional<nvvkgltf::RenderCamera> nvvkgltf::Scene::getSavedView() const
{
  if(m_currentScene < 0 || m_currentScene >= static_cast<int>(m_model.scenes.size()))
    return std::nullopt;
  const tinygltf::Value& extras = m_model.scenes[m_currentScene].extras;
  if(!extras.IsObject())
    return std::nullopt;

  // An incomplete or malformed entry is ignored: the first camera or a fit takes over.
  const char* const points[3] = {"camera::eye", "camera::center", "camera::up"};
  for(size_t i = 0; i < 3; i++)
  {
    if(!extras.Has(points[i]) || !extras.Get(points[i]).IsArray() || extras.Get(points[i]).ArrayLen() < 3)
      return std::nullopt;
  }
  nvvkgltf::RenderCamera view;
  tinygltf::utils::getArrayValue(extras, "camera::eye", view.eye);
  tinygltf::utils::getArrayValue(extras, "camera::center", view.center);
  tinygltf::utils::getArrayValue(extras, "camera::up", view.up);

  // The lens: the keys of the stored projection must be there, with usable values.
  const bool orthographic = extras.Has("camera::type") && extras.Get("camera::type").IsString()
                            && extras.Get("camera::type").Get<std::string>() == "orthographic";
  const char* const perspectiveKeys[3]  = {"camera::yfov", "camera::znear", "camera::zfar"};
  const char* const orthographicKeys[4] = {"camera::xmag", "camera::ymag", "camera::znear", "camera::zfar"};
  const size_t      keyCount            = orthographic ? 4 : 3;
  double            values[4]           = {};
  for(size_t i = 0; i < keyCount; i++)
  {
    const char* key = orthographic ? orthographicKeys[i] : perspectiveKeys[i];
    if(!extras.Has(key) || !extras.Get(key).IsNumber())
      return std::nullopt;
    values[i] = extras.Get(key).GetNumberAsDouble();
  }
  if(orthographic)
  {
    view.type  = nvvkgltf::RenderCamera::CameraType::eOrthographic;
    view.xmag  = values[0];
    view.ymag  = values[1];
    view.znear = values[2];
    view.zfar  = values[3];
    if(view.xmag <= 0.0 || view.ymag <= 0.0)
      return std::nullopt;
  }
  else
  {
    view.yfov  = values[0];
    view.znear = values[1];
    view.zfar  = values[2];
    if(view.yfov <= 0.0)
      return std::nullopt;
  }
  if(view.znear <= 0.0 || view.zfar <= view.znear)
    return std::nullopt;
  return view;
}

// Parse the variants of the materials
void nvvkgltf::Scene::parseVariants()
{
  if(m_model.extensions.find(KHR_MATERIALS_VARIANTS_EXTENSION_NAME) != m_model.extensions.end())
  {
    const auto& ext = m_model.extensions.find(KHR_MATERIALS_VARIANTS_EXTENSION_NAME)->second;
    if(ext.Has("variants"))
    {
      auto& variants = ext.Get("variants");
      for(size_t i = 0; i < variants.ArrayLen(); i++)
      {
        std::string name = variants.Get(int(i)).Get("name").Get<std::string>();
        m_variants.emplace_back(name);
      }
    }
  }
}

void nvvkgltf::Scene::parseInteractivityGraphs()
{
  m_interactivityGraphs = nvvkgltf::parseInteractivityGraphs(m_model);
  m_interactivityInstances.clear();
  m_interactivityInstances.reserve(m_interactivityGraphs.size());
  if(!m_interactivityPointerResolver)
    m_interactivityPointerResolver = std::make_unique<ScenePointerResolver>(*this);
  if(!m_interactivityAnimationResolver)
    m_interactivityAnimationResolver = std::make_unique<SceneAnimationResolver>(*this);
  for(const InteractivityGraph& graph : m_interactivityGraphs)
  {
    auto instance = std::make_unique<InteractivityGraphInstance>(graph);
    instance->setPointerResolver(m_interactivityPointerResolver.get());
    instance->setAnimationResolver(m_interactivityAnimationResolver.get());
    m_interactivityInstances.push_back(std::move(instance));
  }

  m_defaultInteractivityGraph = 0;
  auto it                     = m_model.extensions.find(KHR_INTERACTIVITY_EXTENSION_NAME);
  if(it != m_model.extensions.end() && it->second.Has("graph") && it->second.Get("graph").IsInt())
    m_defaultInteractivityGraph = it->second.Get("graph").GetNumberAsInt();
  if(m_defaultInteractivityGraph < 0 || m_defaultInteractivityGraph >= static_cast<int>(m_interactivityGraphs.size()))
    m_defaultInteractivityGraph = m_interactivityGraphs.empty() ? -1 : 0;
}

nvvkgltf::InteractivityGraphInstance* nvvkgltf::Scene::getInteractivityInstance(int graphIndex)
{
  if(graphIndex < 0 || graphIndex >= static_cast<int>(m_interactivityInstances.size()))
    return nullptr;
  return m_interactivityInstances[graphIndex].get();
}

bool nvvkgltf::Scene::tickInteractivityGraphs(float deltaSeconds)
{
  InteractivityGraphInstance* instance = getInteractivityInstance(m_defaultInteractivityGraph);
  if(!instance)
    return false;
  instance->tick(deltaSeconds);
  return true;
}

void nvvkgltf::Scene::notifyNodeSelected(int nodeIndex, const glm::vec3& selectionPoint, const glm::vec3& selectionRayOrigin)
{
  InteractivityGraphInstance* instance  = getInteractivityInstance(m_defaultInteractivityGraph);
  const int                   nodeCount = static_cast<int>(m_model.nodes.size());
  if(!instance || nodeIndex < 0 || nodeIndex >= nodeCount)
    return;

  const std::unordered_map<int, std::vector<int>>& handlers = instance->graph().selectHandlers();

  // One shared occurrence ref for the whole bubble walk (not one per ancestor) - so
  // event/stopPropagation, fired from a handler at any ancestor, can recognize "the rest of this
  // same bubble" and cancel it (spec 4492-4530).
  const InteractivityRef occurrenceRef = instance->allocateEventRef();

  // Spec (KHR_node_selectability README:104): "the event bubbles up the tree ... the
  // interactivity node is activated and the propagation continues" - every bound ancestor fires
  // (inclusive of nodeIndex itself), all the way to the root, not just the nearest one - unless
  // event/stopPropagation cancels the rest of the bubble partway through.
  for(int current = nodeIndex; current >= 0 && current < nodeCount;
      current     = (current < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[current] : -1)
  {
    std::unordered_map<std::string, InteractivityValue> values = {
        {"selectedNode", InteractivityRef{nodeIndex, "nodes"}},
        {"controllerIndex", int32_t(0)},  // Single-controller system (desktop mouse) - spec mandates 0.
        {"selectionPoint", selectionPoint},
        {"selectionRayOrigin", selectionRayOrigin},
    };
    instance->activateBoundHandlers(handlers, current, std::move(values), occurrenceRef);
    if(instance->isTransitivePropagationStopped(occurrenceRef))
      break;
  }
}

void nvvkgltf::Scene::notifyNodeHoverChanged(int previousNodeIndex, int newNodeIndex)
{
  InteractivityGraphInstance* instance = getInteractivityInstance(m_defaultInteractivityGraph);
  if(!instance || previousNodeIndex == newNodeIndex)
    return;

  const int nodeCount = static_cast<int>(m_model.nodes.size());

  // Find the lowest common ancestor of previousNodeIndex and newNodeIndex: both bubbling walks
  // below stop at (exclude) it, per spec's "until the currently processed glTF node's subtree
  // includes both the prior and the current hover targets" rule - a node whose subtree already
  // contained the hover before AND still does now must not refire (e.g. moving the hover between
  // two children of the same parent must not re-trigger the parent's own handler). If either side
  // is out of range (no previous/new target - first-ever hover, or hovering nothing), there's no
  // such node to reconcile against and both walks simply go all the way to the root.
  int stopAncestor = -1;
  if(previousNodeIndex >= 0 && previousNodeIndex < nodeCount && newNodeIndex >= 0 && newNodeIndex < nodeCount)
  {
    std::unordered_set<int> previousAncestors;
    for(int n = previousNodeIndex; n >= 0 && n < nodeCount;
        n     = (n < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[n] : -1)
      previousAncestors.insert(n);
    for(int n = newNodeIndex; n >= 0 && n < nodeCount; n = (n < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[n] : -1)
    {
      if(previousAncestors.count(n))
      {
        stopAncestor = n;
        break;
      }
    }
  }

  // "Leave before enter" - the spec doesn't order onHoverOut relative to onHoverIn for a single
  // transition, so this follows the DOM's mouseout-before-mouseover convention.
  if(previousNodeIndex >= 0 && previousNodeIndex < nodeCount)
  {
    const std::unordered_map<int, std::vector<int>>& hoverOutHandlers = instance->graph().hoverOutHandlers();
    const InteractivityRef                           occurrenceRef    = instance->allocateEventRef();
    for(int n = previousNodeIndex; n >= 0 && n != stopAncestor;
        n     = (n < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[n] : -1)
    {
      std::unordered_map<std::string, InteractivityValue> values = {
          {"hoveredNode", InteractivityRef{previousNodeIndex, "nodes"}},
          {"controllerIndex", int32_t(0)},
      };
      instance->activateBoundHandlers(hoverOutHandlers, n, std::move(values), occurrenceRef);
      if(instance->isTransitivePropagationStopped(occurrenceRef))
        break;
    }
  }
  if(newNodeIndex >= 0 && newNodeIndex < nodeCount)
  {
    const std::unordered_map<int, std::vector<int>>& hoverInHandlers = instance->graph().hoverInHandlers();
    const InteractivityRef                           occurrenceRef   = instance->allocateEventRef();
    for(int n = newNodeIndex; n >= 0 && n != stopAncestor;
        n     = (n < static_cast<int>(m_nodeParents.size())) ? m_nodeParents[n] : -1)
    {
      std::unordered_map<std::string, InteractivityValue> values = {
          {"hoveredNode", InteractivityRef{newNodeIndex, "nodes"}},
          {"controllerIndex", int32_t(0)},
      };
      instance->activateBoundHandlers(hoverInHandlers, n, std::move(values), occurrenceRef);
      if(instance->isTransitivePropagationStopped(occurrenceRef))
        break;
    }
  }
}

// Return the material index based on the variant, or the material set on the primitive
int nvvkgltf::Scene::getMaterialVariantIndex(const tinygltf::Primitive& primitive, int currentVariant)
{
  if(primitive.extensions.find(KHR_MATERIALS_VARIANTS_EXTENSION_NAME) != primitive.extensions.end())
  {
    const auto& ext     = primitive.extensions.find(KHR_MATERIALS_VARIANTS_EXTENSION_NAME)->second;
    auto&       mapping = ext.Get("mappings");
    for(auto& map : mapping.Get<tinygltf::Value::Array>())
    {
      auto& variants   = map.Get("variants");
      int   materialID = map.Get("material").Get<int>();
      for(auto& variant : variants.Get<tinygltf::Value::Array>())
      {
        int variantID = variant.Get<int>();
        if(variantID == currentVariant)
          return materialID;
      }
    }
  }

  return std::max(0, primitive.material);
}

//--------------------------------------------------------------------------------------------------
// Get the RenderNode index for a specific primitive within a node
// Returns -1 if not found
int nvvkgltf::Scene::getRenderNodeForPrimitive(int nodeIndex, int primitiveIndex) const
{
  return m_renderNodeRegistry.getRenderNodeID(nodeIndex, primitiveIndex);
}

//--------------------------------------------------------------------------------------------------
// Get the primitive index within its node for a given RenderNode
// Returns -1 if not found
nvvkgltf::Scene::RenderNodePart nvvkgltf::Scene::getRenderNodePart(int renderNodeIndex) const
{
  const std::vector<RenderNode>& renderNodes = getRenderNodes();
  if(renderNodeIndex < 0 || renderNodeIndex >= static_cast<int>(renderNodes.size()))
    return {};
  RenderNodePart part{renderNodes[renderNodeIndex].refNodeID, -1, getPrimitiveIndexForRenderNode(renderNodeIndex)};
  part.mesh = m_model.nodes[part.node].mesh;
  if(const std::optional<std::pair<int, int>> draw = getInstanceSetDraw(renderNodeIndex))
  {
    part.mesh      = getInstanceSet(part.node)->entries[draw->first].mesh;
    part.primitive = draw->second;
  }
  return part;
}

int nvvkgltf::Scene::getPrimitiveIndexForRenderNode(int renderNodeIndex) const
{
  auto nodeAndPrim = m_renderNodeRegistry.getNodeAndPrim(renderNodeIndex);
  if(!nodeAndPrim)
    return -1;
  return nodeAndPrim->second;
}

//--------------------------------------------------------------------------------------------------
// Expand a set of node indices to their associated render node IDs, optionally recursing into
// children. Calls callback(renderNodeID) for each render node found.
//
void nvvkgltf::Scene::expandNodesToRenderNodes(const std::unordered_set<int>&               nodeIndices,
                                               bool                                         includeDescendants,
                                               const std::function<void(int renderNodeID)>& callback) const
{
  std::function<void(int)> visitNode;
  visitNode = [&](int nodeIndex) {
    for(int rnodeId : m_renderNodeRegistry.getRenderNodesForNode(nodeIndex))
    {
      callback(rnodeId);
    }

    if(includeDescendants)
    {
      const tinygltf::Node& node = m_model.nodes[nodeIndex];
      for(int childIdx : node.children)
      {
        visitNode(childIdx);
      }
    }
  };

  for(int nodeIndex : nodeIndices)
  {
    visitNode(nodeIndex);
  }
}

//--------------------------------------------------------------------------------------------------
// Collect the render node indices for the given node indices
//
bool nvvkgltf::Scene::collectRenderNodeIndices(const std::unordered_set<int>& nodeIndices,
                                               std::unordered_set<int>&       outRenderNodeIndices,
                                               bool                           includeDescendants,
                                               float                          fullUpdateRatio) const
{
  if(nodeIndices.empty())
  {
    return true;
  }

  expandNodesToRenderNodes(nodeIndices, includeDescendants, [&](int rnodeId) { outRenderNodeIndices.insert(rnodeId); });

  if(fullUpdateRatio > float(outRenderNodeIndices.size()) / float(m_renderNodeRegistry.getRenderNodes().size()))
  {
    return false;
  }

  return true;
}

//--------------------------------------------------------------------------------------------------
//
bool nvvkgltf::Scene::dirtyNodesReachGeometry() const
{
  const DirtyFlags& df = m_dirtyFlags;
  if(df.allRenderNodesDirty || df.primitivesChanged || df.tlasVisibilityNeedsCpuSync || !df.renderNodesVk.empty()
     || !df.renderNodesRtx.empty())
    return true;

  // Depth-first over the dirty subtrees. Each node is visited once, so overlapping dirty subtrees (a
  // parent and its child both dirty) cost nothing extra and a malformed cycle cannot spin.
  const std::vector<tinygltf::Node>& nodes = m_model.nodes;
  std::vector<bool>                  visited(nodes.size(), false);
  std::vector<int>                   stack(df.nodes.begin(), df.nodes.end());
  while(!stack.empty())
  {
    const int nodeID = stack.back();
    stack.pop_back();
    if(nodeID < 0 || nodeID >= static_cast<int>(nodes.size()) || visited[nodeID])
      continue;
    visited[nodeID]            = true;
    const tinygltf::Node& node = nodes[nodeID];
    if(node.mesh >= 0)
      return true;
    stack.insert(stack.end(), node.children.begin(), node.children.end());
  }
  return false;
}

//--------------------------------------------------------------------------------------------------
// Populate renderNodesVk/Rtx from m_dirtyFlags.nodes (with optional descendant expansion).
// When dirty ratio is high, SceneVk/SceneRtx update methods do a full upload (heuristic there).
//
void nvvkgltf::Scene::updateRenderNodeDirtyFromNodes(bool includeDescendants)
{
  if(m_dirtyFlags.nodes.empty())
  {
    return;
  }

  m_dirtyFlags.renderNodesVk.clear();
  m_dirtyFlags.renderNodesRtx.clear();

  expandNodesToRenderNodes(m_dirtyFlags.nodes, includeDescendants, [&](int rnodeId) {
    m_dirtyFlags.renderNodesVk.insert(rnodeId);
    m_dirtyFlags.renderNodesRtx.insert(rnodeId);
  });
}

//--------------------------------------------------------------------------------------------------
// VALIDATION
//--------------------------------------------------------------------------------------------------

void nvvkgltf::Scene::ValidationResult::print() const
{
  if(valid)
  {
    LOGI("[OK] Validation passed\n");
  }
  else
  {
    LOGE("[FAIL] Validation failed\n");
  }

  for(const auto& err : errors)
  {
    LOGE("  ERROR: %s\n", err.c_str());
  }

  for(const auto& warn : warnings)
  {
    LOGW("  WARNING: %s\n", warn.c_str());
  }
}

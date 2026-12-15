/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use it except in compliance with the License.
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
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gltf_bounding_volumes.hpp"

#include <map>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nvutils/bounding_box.hpp>

#include "tinygltf_utils.hpp"

namespace nvvkgltf {

namespace {

constexpr float kMinExtent = 1e-6F;  // a flat or empty box is widened so the shape is valid and has volume

// The bounds of a shape in its own space, empty for a shape that is not a closed volume.
nvutils::Bbox shapeBounds(const tinygltf::Shape& shape)
{
  nvutils::Bbox bounds;
  if(shape.type == "box")
  {
    const glm::vec3 half(0.5F * number(shape.box.size, 0, 1.0F), 0.5F * number(shape.box.size, 1, 1.0F),
                         0.5F * number(shape.box.size, 2, 1.0F));
    bounds = nvutils::Bbox(-half, half);
  }
  else if(shape.type == "sphere")
  {
    const float r = static_cast<float>(shape.sphere.radius);
    bounds        = nvutils::Bbox(glm::vec3(-r), glm::vec3(r));
  }
  else if(shape.type == "cylinder" || shape.type == "capsule")
  {
    const bool  capsule = shape.type == "capsule";
    const float h       = static_cast<float>(capsule ? shape.capsule.height : shape.cylinder.height);
    const float rb      = static_cast<float>(capsule ? shape.capsule.radiusBottom : shape.cylinder.radiusBottom);
    const float rt      = static_cast<float>(capsule ? shape.capsule.radiusTop : shape.cylinder.radiusTop);
    const float r       = std::max(rb, rt);
    bounds              = nvutils::Bbox(glm::vec3(-r, -0.5F * h - (capsule ? rb : 0.0F), -r),
                                        glm::vec3(r, 0.5F * h + (capsule ? rt : 0.0F), r));
  }
  return bounds;
}

// The geometry the node draws, read from the model alone: its mesh, in the node's own space. What a live scene
// draws beyond that is BoundingVolumeSceneInfo::ownBounds.
nvutils::Bbox nodeMeshBounds(const tinygltf::Model& model, const tinygltf::Node& node)
{
  nvutils::Bbox bounds;
  if(node.mesh < 0 || node.mesh >= static_cast<int>(model.meshes.size()))
    return bounds;
  const std::vector<tinygltf::Primitive>& primitives = model.meshes[node.mesh].primitives;
  for(size_t p = 0; p < primitives.size(); ++p)
  {
    glm::vec3 bmin, bmax;
    if(tinygltf::utils::getPrimitivePositionBounds(model, primitives[p], bmin, bmax))
      bounds.insert(nvutils::Bbox(bmin, bmax));
  }
  return bounds;
}

class Builder
{
public:
  Builder(tinygltf::Model& m, const BoundingVolumeSceneInfo& scene)
      : m_model(m)
      , m_scene(scene)
      , m_state(m.nodes.size(), 0)
      , m_bounds(m.nodes.size())
  {
  }

  int volumesWritten() const { return m_written; }

  // Bounds of the subtree of `index` in its own space. A node reached twice returns its first result;
  // one reached through a cycle (malformed) contributes nothing.
  nvutils::Bbox visit(int index)
  {
    if(index < 0 || index >= static_cast<int>(m_model.nodes.size()) || m_state[index] == 1)
      return {};
    if(m_state[index] == 2)
      return m_bounds[index];
    m_state[index] = 1;

    nvutils::Bbox         box;
    const tinygltf::Node& node = m_model.nodes[index];
    // What the node draws itself: every mesh placed where the scene draws it, not only node.mesh.
    const nvutils::Bbox own = m_scene.ownBounds ? m_scene.ownBounds(index) : nodeMeshBounds(m_model, node);
    if(!own.isEmpty())
      box.insert(own);
    // A volume the node already has is content too: a generated parent must enclose it, which can be more than
    // the mesh (an authored volume is often loose).
    if(node.boundingVolume.shape >= 0 && node.boundingVolume.shape < static_cast<int>(m_model.shapes.size()))
    {
      nvutils::Bbox own = shapeBounds(m_model.shapes[node.boundingVolume.shape]);
      if(!own.isEmpty())
        box.insert(own.transform(boundingVolumeMatrix(node.boundingVolume)));
    }
    const std::vector<int> children = node.children;  // a copy: the loop below does not change nodes, but keep it safe
    for(size_t i = 0; i < children.size(); ++i)
    {
      const int     child    = children[i];
      nvutils::Bbox childBox = visit(child);
      if(childBox.isEmpty() || child < 0 || child >= static_cast<int>(m_model.nodes.size()))
        continue;
      box.insert(childBox.transform(tinygltf::utils::getNodeMatrix(m_model.nodes[child])));
    }

    // The box written below is never thinner than kMinExtent: the bounds a parent sees include that widening, which
    // a scale on the node can magnify.
    if(!box.isEmpty())
    {
      glm::vec3 lo = box.min(), hi = box.max();
      for(int axis = 0; axis < 3; ++axis)
      {
        if(hi[axis] - lo[axis] < kMinExtent)  // widen around the center, so the center stays where it was
        {
          const float center = 0.5F * (lo[axis] + hi[axis]);
          lo[axis]           = center - 0.5F * kMinExtent;
          hi[axis]           = center + 0.5F * kMinExtent;
          // Far from the origin kMinExtent is finer than the float spacing and the widening is lost: step to the
          // neighbouring floats, so the box keeps a thickness a parent can enclose.
          if(!(lo[axis] < hi[axis]))
          {
            lo[axis] = std::nextafter(lo[axis], -std::numeric_limits<float>::max());
            hi[axis] = std::nextafter(hi[axis], std::numeric_limits<float>::max());
          }
        }
      }
      box = nvutils::Bbox(lo, hi);
    }
    m_bounds[index] = box;
    m_state[index]  = 2;
    const bool skip = m_scene.skipWrite && m_scene.skipWrite(index);
    if(!box.isEmpty() && !skip && m_model.nodes[index].boundingVolume.shape < 0)
      write(index, box);
    return box;
  }

  void write(int index, const nvutils::Bbox& box)
  {
    const glm::vec3 size   = glm::max(box.max() - box.min(), glm::vec3(kMinExtent));
    const glm::vec3 center = 0.5F * (box.min() + box.max());

    const std::array<double, 3>                    key{size.x, size.y, size.z};
    std::map<std::array<double, 3>, int>::iterator it = m_boxShapes.find(key);
    if(it == m_boxShapes.end())
    {
      tinygltf::Shape shape;
      shape.type     = "box";
      shape.box.size = {size.x, size.y, size.z};
      m_model.shapes.push_back(std::move(shape));
      it = m_boxShapes.emplace(key, static_cast<int>(m_model.shapes.size()) - 1).first;
    }

    tinygltf::BoundingVolume& volume = m_model.nodes[index].boundingVolume;
    volume.shape                     = it->second;
    if(glm::dot(center, center) > 0.0F)
      volume.translation = {center.x, center.y, center.z};
    m_written++;
  }

private:
  tinygltf::Model&                     m_model;
  const BoundingVolumeSceneInfo&       m_scene;
  std::vector<int8_t>                  m_state;   // 0 = not visited, 1 = in progress, 2 = done
  std::vector<nvutils::Bbox>           m_bounds;  // per node: subtree content in the node's own space
  std::map<std::array<double, 3>, int> m_boxShapes;
  int                                  m_written = 0;
};

}  // namespace

glm::mat4 boundingVolumeMatrix(const tinygltf::BoundingVolume& volume)
{
  const glm::vec3 t(number(volume.translation, 0, 0.0F), number(volume.translation, 1, 0.0F), number(volume.translation, 2, 0.0F));
  // glTF stores x, y, z, w; glm::quat takes w first.
  glm::quat r(number(volume.rotation, 3, 1.0F), number(volume.rotation, 0, 0.0F), number(volume.rotation, 1, 0.0F),
              number(volume.rotation, 2, 0.0F));
  if(glm::dot(r, r) < 1e-12F)  // not a unit quaternion: no rotation
    r = glm::quat(1, 0, 0, 0);
  const glm::vec3 s(number(volume.scale, 0, 1.0F), number(volume.scale, 1, 1.0F), number(volume.scale, 2, 1.0F));
  return glm::translate(glm::mat4(1.0F), t) * glm::mat4_cast(glm::normalize(r)) * glm::scale(glm::mat4(1.0F), s);
}

BoundingVolumeState boundingVolumeStateFromBounds(const nvutils::Bbox& localBounds)
{
  BoundingVolumeState state;
  if(localBounds.isEmpty())
    return state;
  const glm::vec3 size   = glm::max(localBounds.max() - localBounds.min(), glm::vec3(kMinExtent));
  const glm::vec3 center = localBounds.center();
  state.present          = true;
  state.shape.type       = "box";
  state.shape.box.size   = {size.x, size.y, size.z};
  if(glm::dot(center, center) > 0.0F)
    state.volume.translation = {center.x, center.y, center.z};
  return state;
}

BoundingVolumeState getBoundingVolumeState(const tinygltf::Model& model, int nodeIndex)
{
  BoundingVolumeState state;
  if(nodeIndex < 0 || nodeIndex >= static_cast<int>(model.nodes.size()))
    return state;
  const tinygltf::BoundingVolume& volume = model.nodes[nodeIndex].boundingVolume;
  if(volume.shape < 0 || volume.shape >= static_cast<int>(model.shapes.size()))
    return state;
  state.present = true;
  state.volume  = volume;
  state.shape   = model.shapes[volume.shape];
  return state;
}

namespace {
// How many nodes of the model point at shape `shape`.
size_t shapeUserCount(const tinygltf::Model& model, int shape)
{
  size_t users = 0;
  for(size_t i = 0; i < model.nodes.size(); ++i)
    users += model.nodes[i].boundingVolume.shape == shape ? 1 : 0;
  return users;
}
}  // namespace

bool setBoundingVolumeState(tinygltf::Model& model, int nodeIndex, const BoundingVolumeState& state)
{
  if(nodeIndex < 0 || nodeIndex >= static_cast<int>(model.nodes.size()))
    return false;
  tinygltf::BoundingVolume& volume   = model.nodes[nodeIndex].boundingVolume;
  const int                 oldShape = volume.shape;
  const bool                oldOk    = oldShape >= 0 && oldShape < static_cast<int>(model.shapes.size());

  if(!state.present)
  {
    volume = {};
    // The shape was this node's own and the last entry: nothing needs it, and dropping it keeps a redo (which
    // appends it again) from piling up entries.
    if(oldOk && oldShape == static_cast<int>(model.shapes.size()) - 1 && shapeUserCount(model, oldShape) == 0)
      model.shapes.pop_back();
    return true;
  }

  // The state names a shape that is still in the model, with the content it had: put the node back on that
  // entry instead of making another copy of it. This is the undo case -- the state came from
  // getBoundingVolumeState, which records the index -- and it is what makes an undo restore the model exactly,
  // shapes array included, so indices held elsewhere (another command's, another node's) stay right.
  const int named = state.volume.shape;
  if(named >= 0 && named < static_cast<int>(model.shapes.size()) && model.shapes[named] == state.shape)
  {
    volume       = state.volume;
    volume.shape = named;
    // The copy this node had is now unused: drop it on the same terms as a removal does.
    if(oldOk && oldShape == static_cast<int>(model.shapes.size()) - 1 && shapeUserCount(model, oldShape) == 0)
      model.shapes.pop_back();
    return true;
  }

  int shape = oldOk ? oldShape : -1;
  if(shape >= 0 && shapeUserCount(model, shape) == 1)
  {
    model.shapes[shape] = state.shape;  // this node's own shape: rewrite it
  }
  else
  {
    model.shapes.push_back(state.shape);
    shape = static_cast<int>(model.shapes.size()) - 1;
  }
  volume       = state.volume;
  volume.shape = shape;
  return true;
}

int addBoundingVolumes(tinygltf::Model& model, const BoundingVolumeSceneInfo& scene)
{
  Builder builder(model, scene);
  for(size_t s = 0; s < model.scenes.size(); ++s)
    for(size_t i = 0; i < model.scenes[s].nodes.size(); ++i)
      builder.visit(model.scenes[s].nodes[i]);
  return builder.volumesWritten();
}

AddedBoundingVolumes addBoundingVolumesRecorded(tinygltf::Model& model, const BoundingVolumeSceneInfo& scene)
{
  AddedBoundingVolumes added;
  added.shapeCount = model.shapes.size();

  // Which nodes had a volume before: the pass writes one only where there was none, so these are the ones it
  // leaves alone and every other node carrying a volume afterwards is its work.
  std::vector<uint8_t> had(model.nodes.size(), 0);
  for(size_t i = 0; i < model.nodes.size(); ++i)
    had[i] = model.nodes[i].boundingVolume.shape >= 0 ? 1 : 0;

  addBoundingVolumes(model, scene);

  for(size_t i = 0; i < model.nodes.size() && i < had.size(); ++i)
    if(had[i] == 0 && model.nodes[i].boundingVolume.shape >= 0)
      added.volumes.push_back({static_cast<int>(i), model.nodes[i].boundingVolume});
  added.shapes.assign(model.shapes.begin() + static_cast<std::ptrdiff_t>(added.shapeCount), model.shapes.end());
  return added;
}

}  // namespace nvvkgltf

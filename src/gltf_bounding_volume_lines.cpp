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

#include "gltf_bounding_volume_lines.hpp"

#include <algorithm>
#include <cmath>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "gltf_bounding_volumes.hpp"
#include "tinygltf_utils.hpp"

namespace nvvkgltf {

namespace {

constexpr int kCircleSides = 32;

// Records one shape in white, at the origin of its own space, as a template. The volumes that use it place it with
// their matrix and tint it with their depth color. In this space Y is the axis of a capsule or cylinder, as the glTF
// shapes define it.
void recordShape(OverlayList& lines, const tinygltf::Shape& shape)
{
  constexpr uint32_t white = 0xFFFFFFFFu;
  const glm::vec3    ax(1.0F, 0.0F, 0.0F), ay(0.0F, 1.0F, 0.0F), az(0.0F, 0.0F, 1.0F);

  if(shape.type == "box")
  {
    const glm::vec3 half(0.5F * number(shape.box.size, 0, 1.0F), 0.5F * number(shape.box.size, 1, 1.0F),
                         0.5F * number(shape.box.size, 2, 1.0F));
    lines.addBox(glm::mat4(1.0F), half, white);
  }
  else if(shape.type == "sphere")
  {
    const float r = static_cast<float>(shape.sphere.radius);
    lines.addCircle(glm::vec3(0.0F), ax, ay, r, white, kCircleSides);
    lines.addCircle(glm::vec3(0.0F), ay, az, r, white, kCircleSides);
    lines.addCircle(glm::vec3(0.0F), az, ax, r, white, kCircleSides);
  }
  else if(shape.type == "cylinder" || shape.type == "capsule")
  {
    const bool      capsule = shape.type == "capsule";
    const float     h       = static_cast<float>(capsule ? shape.capsule.height : shape.cylinder.height);
    const float     rb      = static_cast<float>(capsule ? shape.capsule.radiusBottom : shape.cylinder.radiusBottom);
    const float     rt      = static_cast<float>(capsule ? shape.capsule.radiusTop : shape.cylinder.radiusTop);
    const glm::vec3 bottom(0.0F, -0.5F * h, 0.0F);
    const glm::vec3 top(0.0F, 0.5F * h, 0.0F);
    lines.addCircle(bottom, ax, az, rb, white, kCircleSides);
    lines.addCircle(top, ax, az, rt, white, kCircleSides);
    const glm::vec3 spokes[4] = {ax, -ax, az, -az};
    for(size_t i = 0; i < 4; ++i)
      lines.addSegment(bottom + spokes[i] * rb, top + spokes[i] * rt, white);
    if(capsule)  // the end caps: half circles in the two planes that contain the axis
    {
      lines.addArc({.center = bottom, .u = ax, .v = -ay, .radius = rb, .toTurns = 0.5F, .sidesPerTurn = kCircleSides}, white);
      lines.addArc({.center = bottom, .u = az, .v = -ay, .radius = rb, .toTurns = 0.5F, .sidesPerTurn = kCircleSides}, white);
      lines.addArc({.center = top, .u = ax, .v = ay, .radius = rt, .toTurns = 0.5F, .sidesPerTurn = kCircleSides}, white);
      lines.addArc({.center = top, .u = az, .v = ay, .radius = rt, .toTurns = 0.5F, .sidesPerTurn = kCircleSides}, white);
    }
  }
}

// A shape of the model and the volumes that use it: recorded as a template the first time a volume needs it, drawn
// once per volume.
struct ShapeBatch
{
  OverlayTemplate              tmpl;
  bool                         recorded = false;
  std::vector<OverlayInstance> instances;
};

struct Walk
{
  const tinygltf::Model&         model;
  OverlayList&                   lines;
  uint32_t                       maxSegments = 0;
  const std::unordered_set<int>* onlyNodes   = nullptr;
  uint64_t                       drawn       = 0;      // segments the volumes written so far draw
  bool                           truncated   = false;  // a volume was left out because of maxSegments
  std::vector<uint8_t>           visited;     // one flag per node: a node is drawn once, whatever paths lead to it
  std::vector<ShapeBatch>        batches;     // one per shape of the model
  std::vector<int>               shapeOrder;  // the shapes in the order a volume first used them
};

// A node waiting to be drawn, with what its parent passes down.
struct Pending
{
  int       node = -1;
  glm::mat4 parentWorld{1.0F};
  int       depth = 0;
};

// Draws the volumes under `root`, depth first. The walk is iterative and visits every node at most once, so a
// deep chain, a node reachable by several paths or a cycle in a malformed file all stay linear in the node count.
void visitTree(Walk& walk, int root)
{
  std::vector<Pending> stack;
  stack.push_back({root, glm::mat4(1.0F), 0});
  while(!stack.empty())
  {
    const Pending pending = stack.back();
    stack.pop_back();
    if(pending.node < 0 || pending.node >= static_cast<int>(walk.model.nodes.size())
       || walk.visited[static_cast<size_t>(pending.node)])
      continue;
    walk.visited[static_cast<size_t>(pending.node)] = 1;

    const tinygltf::Node& node       = walk.model.nodes[static_cast<size_t>(pending.node)];
    const glm::mat4       world      = pending.parentWorld * tinygltf::utils::getNodeMatrix(node);
    int                   childDepth = pending.depth;
    const int             shape      = node.boundingVolume.shape;
    // A shape the overlay does not draw (a plane, a mesh) neither takes from the budget nor deepens the hierarchy.
    if(shape >= 0 && shape < static_cast<int>(walk.model.shapes.size())
       && isDrawableBoundingShape(walk.model.shapes[static_cast<size_t>(shape)].type))
    {
      if(walk.onlyNodes == nullptr || walk.onlyNodes->contains(pending.node))
      {
        ShapeBatch& batch = walk.batches[static_cast<size_t>(shape)];
        if(!batch.recorded)
        {
          walk.lines.beginTemplate();
          recordShape(walk.lines, walk.model.shapes[static_cast<size_t>(shape)]);
          batch.tmpl     = walk.lines.endTemplate();
          batch.recorded = true;
        }
        if(walk.drawn + batch.tmpl.segmentCount > walk.maxSegments)
        {
          walk.truncated = true;
          return;
        }
        if(batch.instances.empty())
          walk.shapeOrder.push_back(shape);
        batch.instances.push_back({world * boundingVolumeMatrix(node.boundingVolume), boundingVolumeDepthColor(pending.depth)});
        walk.drawn += batch.tmpl.segmentCount;
      }
      childDepth = pending.depth + 1;
    }
    for(size_t i = node.children.size(); i-- > 0;)  // reversed, so the children come off the stack in order
      stack.push_back({node.children[i], world, childDepth});
  }
}

}  // namespace

bool isDrawableBoundingShape(const std::string& type)
{
  return type == "box" || type == "sphere" || type == "capsule" || type == "cylinder";
}

uint32_t boundingVolumeDepthColor(int depth)
{
  // The hue steps by a golden-angle fraction, so neighbouring depths differ, at fixed saturation and value.
  const float     hue = std::fmod(0.08F + 0.382F * float(depth), 1.0F);
  const float     s = 0.65F, v = 1.0F;
  const glm::vec3 rgb =
      glm::clamp(glm::abs(glm::fract(glm::vec3(hue) + glm::vec3(1.0F, 2.0F / 3.0F, 1.0F / 3.0F)) * 6.0F - 3.0F) - 1.0F, 0.0F, 1.0F);
  const glm::vec3 c = v * glm::mix(glm::vec3(1.0F), rgb, s);
  const auto      b = [](float x) { return static_cast<uint32_t>(std::lround(glm::clamp(x, 0.0F, 1.0F) * 255.0F)); };
  return b(c.x) | (b(c.y) << 8) | (b(c.z) << 16) | (242u << 24);
}

void buildBoundingVolumeLines(OverlayList&                   out,
                              const tinygltf::Model&         model,
                              int                            sceneIndex,
                              uint32_t                       maxSegments,
                              const std::unordered_set<int>* onlyNodes,
                              bool*                          truncated)
{
  if(truncated != nullptr)
    *truncated = false;
  if(sceneIndex < 0 || sceneIndex >= static_cast<int>(model.scenes.size()) || model.shapes.empty())
    return;
  Walk walk{model, out, maxSegments, onlyNodes};
  walk.visited.assign(model.nodes.size(), 0);
  walk.batches.resize(model.shapes.size());
  const std::vector<int>& roots = model.scenes[static_cast<size_t>(sceneIndex)].nodes;
  for(size_t i = 0; i < roots.size() && !walk.truncated; ++i)
    visitTree(walk, roots[i]);
  for(size_t i = 0; i < walk.shapeOrder.size(); ++i)  // one command per shape, the outermost volumes' shape first
  {
    const ShapeBatch& batch = walk.batches[static_cast<size_t>(walk.shapeOrder[i])];
    out.addInstances(batch.tmpl, batch.instances);
  }
  if(truncated != nullptr)
    *truncated = walk.truncated;
}

}  // namespace nvvkgltf

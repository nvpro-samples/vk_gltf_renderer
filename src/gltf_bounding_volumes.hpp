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

#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <tinygltf/tiny_gltf.h>

#include <nvutils/bounding_box.hpp>

namespace nvvkgltf {

// glTF 2.1 node.boundingVolume, written for a model that has none: a box on every node of the model's
// scenes whose subtree holds geometry. The box is the node's content bounds in the node's own space
// (the space its mesh lives in, before the node's TRS), as a shape with the volume's translation at the
// box center, so it encloses the node and, by construction, the volumes of its children.
//
// Nodes that already carry a volume are left as authored, and their subtrees are still visited. Bounds
// come from the POSITION accessor min/max (bind pose: skinning and morph targets are not evaluated), so
// a skinned or animated node gets a bind-pose volume that animation may leave. Boxes of equal size
// share one entry of model.shapes.
//
// Returns the number of volumes written. It adds shapes, so a model it has run over is saved as a glTF 2.1
// file. Tools > Create Bounding Volumes runs it over the live scene, through addBoundingVolumesRecorded().

// What the model alone cannot tell the pass about a node. Both are optional; left out, the pass reads the model
// only, which is right for a model that is not a live scene.
struct BoundingVolumeSceneInfo
{
  // The geometry the node draws itself, children excluded, as bounds in the node's own space; empty bounds when
  // it draws none. Without it the pass takes node.mesh, and so misses what only a live scene knows: the same
  // mesh once per EXT_mesh_gpu_instancing instance, and the meshes a glTF 2.1 placing node draws from its
  // instance set, which are not nodes at all. Scene::nodeOwnDrawnBounds answers both.
  std::function<nvutils::Bbox(int nodeIndex)> ownBounds;
  // True for a node the pass must leave as it is. A node merged in from a referenced external asset is one: it
  // is read-only, and a save re-externalizes it away, so a volume written there could not be edited and would
  // not survive. Its content still counts towards the volumes of its ancestors, which are editable, so the
  // placing node is boxed around it (Scene::isNodeReadOnly).
  std::function<bool(int nodeIndex)> skipWrite;
};

int addBoundingVolumes(tinygltf::Model& model, const BoundingVolumeSceneInfo& scene = {});

// What a run of addBoundingVolumes() wrote, as values. The pass only adds -- it leaves authored volumes and the
// shapes already in the model alone, and appends its own -- so this record is also the recipe to take it back
// out: clear the volume of every node it names and drop the shapes it appended.
struct AddedBoundingVolumes
{
  size_t                                                shapeCount = 0;  // model.shapes.size() before the pass
  std::vector<tinygltf::Shape>                          shapes;          // what the pass appended, in order
  std::vector<std::pair<int, tinygltf::BoundingVolume>> volumes;         // node index -> the volume it was given

  [[nodiscard]] bool empty() const { return volumes.empty(); }
};

// addBoundingVolumes() on a model that is kept, such as the live scene's, with a record of what it wrote so the
// undo stack can take it back out (CreateBoundingVolumesCommand).
AddedBoundingVolumes addBoundingVolumesRecorded(tinygltf::Model& model, const BoundingVolumeSceneInfo& scene = {});

// What a node's bounding volume is, shape included, as one value: the unit the Inspector edits and the
// undo stack saves. `present` false means the node has no volume.
struct BoundingVolumeState
{
  bool present = false;
  tinygltf::BoundingVolume volume;  // `volume.shape` is only meaningful inside the model; setBoundingVolumeState sets it
  tinygltf::Shape shape;
};

// The volume of node `nodeIndex` with a copy of its shape; not present for a node without one (or a bad index).
BoundingVolumeState getBoundingVolumeState(const tinygltf::Model& model, int nodeIndex);

// Makes node `nodeIndex` have exactly `state`: its volume, and its shape's content. A shape is shared between
// nodes, so the node's shape is rewritten in place only when no other node uses it; otherwise a copy is
// appended and the node points to that, which leaves the other nodes as they were. Removing a volume drops its
// shape when that shape is the last one and no other node uses it. Returns false for a bad node index.
//
// `state.volume.shape` is honored when that entry is still in the model with the content `state.shape`: the node
// goes back on it and its own copy is dropped if it was the last entry. That is the undo of an edit, and it is
// what lets an undo restore the shapes array itself -- not an equivalent one -- so that an index another command
// or another node holds still means what it meant.
bool setBoundingVolumeState(tinygltf::Model& model, int nodeIndex, const BoundingVolumeState& state);

// Element `i` of an optional glTF number array (a volume's translation, rotation or scale, a shape's size), or
// `fallback` when the array is shorter.
inline float number(const std::vector<double>& v, size_t i, float fallback)
{
  return v.size() > i ? static_cast<float>(v[i]) : fallback;
}

// The matrix of a volume's own placement (translation, rotation, scale; each optional) inside its node. A
// rotation that is not a unit quaternion (the schema requires one) counts as no rotation.
glm::mat4 boundingVolumeMatrix(const tinygltf::BoundingVolume& volume);

// A box volume around `localBounds`, the content bounds in the node's own space: the shape's size is the
// extent (widened where flat) and the volume's translation the center. Not present for empty bounds.
BoundingVolumeState boundingVolumeStateFromBounds(const nvutils::Bbox& localBounds);

}  // namespace nvvkgltf

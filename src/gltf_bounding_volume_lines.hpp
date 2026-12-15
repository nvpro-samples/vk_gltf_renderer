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
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include <glm/glm.hpp>
#include <tinygltf/tiny_gltf.h>

#include "gizmo_overlay_list.hpp"

namespace nvvkgltf {

// Adds the wireframe of every bounding volume (glTF 2.1 node.boundingVolume) of a scene to `out`, in the list's
// current style. A shape is stored once, as a template, and drawn once per volume that uses it, placed by the
// volume's world matrix and tinted by its depth color, so a scene with thousands of volumes costs the list, and the
// overlay's copy of it, a matrix per volume and a few shapes. Nothing here depends on Vulkan or ImGui; the overlay
// draws the list.
//
// A volume is a shape (box, sphere, capsule, cylinder) with its own optional translation, rotation and
// scale, placed in the space of the node that carries it. Volumes nest through the node hierarchy; a
// volume's color is its depth in that bounding volume hierarchy (the number of volumes above it), so the
// outermost ones are depth 0. Planes and shapes that are not closed volumes are skipped.
//
// The volumes written draw at most `maxSegments` segments in all (a box draws fewer than a sphere or a capsule), so
// a huge hierarchy stays bounded by what the GPU has to draw, whatever it costs to store; `truncated`, when given,
// tells whether that limit cut the list. With `onlyNodes` set, only the volumes of those nodes are written; the
// others still count for the depth of the ones below them.
void buildBoundingVolumeLines(OverlayList&                   out,
                              const tinygltf::Model&         model,
                              int                            sceneIndex,
                              uint32_t                       maxSegments = 1u << 20,
                              const std::unordered_set<int>* onlyNodes   = nullptr,
                              bool*                          truncated   = nullptr);

// Whether the overlay draws shapes of this type (the closed volumes: box, sphere, capsule, cylinder).
bool isDrawableBoundingShape(const std::string& type);

// The color of a volume at `depth` in the hierarchy, packed like OverlayList colors.
uint32_t boundingVolumeDepthColor(int depth);

}  // namespace nvvkgltf

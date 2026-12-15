/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "gizmo_overlay_list.hpp"

namespace nvvkgltf {
class Scene;
}

//--------------------------------------------------------------------------------------------------
// NodeIcons: the glyphs of the lights and cameras of the scene, as a layer of the overlay.
//
// A light or a camera has no geometry, so nothing in the render shows where it is or which way it points. Each is
// drawn as a small wireframe by the overlay (gizmo_overlay_vk.hpp), so it is vector-sharp at any resolution and
// stays out of the render and its captures. The selected one is always drawn, highlighted; the others are drawn
// when asked. A click on a glyph picks its node.
//
// The glyphs are anchored in the overlay: sized in pixels, placed around the node, and kept at that size by the GPU
// as the camera moves. So the list below changes only when a light, a camera or the selection does, and the
// application finds that out cheaply: it gathers what the glyphs are made of each frame, a few numbers per
// glyph, and rebuilds the list only when they differ from the last time.
//
// A point light is a disc inside a ring, a spot light a disc with its real cone, a directional light a disc with
// rays and an arrow, a camera its frustum with an "up" triangle.
//--------------------------------------------------------------------------------------------------
class NodeIcons
{
public:
  enum class LightKind : uint8_t
  {
    eNone,
    ePoint,
    eSpot,
    eDirectional,
    eOther,  // a type the glyphs do not know: the disc alone
  };
  enum class CameraKind : uint8_t
  {
    eNone,
    ePerspective,
    eOrthographic,
  };

  // Everything one glyph is built from, so that two equal lists of sources give equal glyphs. The builder reads
  // nothing else.
  struct Source
  {
    int       node     = -1;
    bool      selected = false;
    glm::vec3 position = glm::vec3(0.0F);  // of the node, in the world
    glm::mat3 axes = glm::mat3(1.0F);  // x, y and z of the node in the world, unit length; lights and cameras look down -z
    LightKind  light      = LightKind::eNone;
    glm::vec3  lightColor = glm::vec3(1.0F);  // linear RGB
    float      coneAngle  = 0.0F;             // spot: the outer cone angle, in radians
    CameraKind camera     = CameraKind::eNone;
    float      yfov       = 0.0F;  // perspective: vertical field of view, in radians
    float      aspect     = 0.0F;  // perspective: width over height, 0 when the camera does not say
    float      orthoRatio = 1.0F;  // orthographic: width over height of its section

    bool operator==(const Source&) const = default;
  };

  // What to show: the scene whose lights and cameras to draw, and the selection. A null scene shows nothing.
  struct Request
  {
    const nvvkgltf::Scene* scene        = nullptr;
    int                    selectedNode = -1;     // glTF node whose light and camera are always drawn, highlighted
    bool                   showAll      = false;  // also draw every other light and camera
  };

  // The sources of the glyphs to show, the selected one last so that it ends up on top. A scene can hold thousands of
  // lights, so only a fixed number of lights and of cameras is read.
  static std::vector<Source> gather(const Request& request);

  // Rebuilds `list` from `sources` unless they are the ones it was last built from; true when it did. The list is
  // this object's, nobody else adds to it.
  bool update(OverlayList& list, std::span<const Source> sources);
  bool update(OverlayList& list, const Request& request) { return update(list, gather(request)); }

  // Pixels from a glyph's edge within which a click picks it.
  static constexpr float kPickDistance = 6.0F;

  // The node whose glyph is under `point` (pixels of the viewport `view` is for), or -1. Tests the glyphs the
  // overlay draws, placed as the GPU places them, so what can be clicked is what is seen. A glyph is hit on its lines
  // or its disc, within kPickDistance, so it does not take clicks from the geometry around it. `list` is the one
  // update() built.
  int pick(const OverlayList& list, const OverlayView& view, const glm::vec2& point) const;

private:
  struct Glyph
  {
    int      node      = -1;
    uint32_t firstDraw = 0;  // its drawn segments, in the list's numbering
    uint32_t drawCount = 0;
  };

  std::vector<Source> m_sources;  // what the list was built from
  std::vector<Glyph>  m_glyphs;   // in the list's order, so the selected one is last
};

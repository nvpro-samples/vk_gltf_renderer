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

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "shaders/gizmo_overlay_shaderio.h.slang"

//-----------------------------------------------------------------------------
// OverlayList - what a visual wants drawn over the viewport, as world-space segments
//-----------------------------------------------------------------------------
// The shape of an ImGui draw list, in 3D: a vertex array plus a list of commands. A command is a run of
// segments that share one style and one anchor, the way an ImDrawCmd is a run of primitives that share one
// header; setting the style and anchor that are already current continues the run instead of starting another.
//
// Nothing here depends on Vulkan. The owner of a list rebuilds it when its source changes and the overlay
// (gizmo_overlay_vk.hpp) draws it, projecting and widening every segment on the GPU, so a camera move costs the
// CPU nothing.
//-----------------------------------------------------------------------------

// How a run of segments is drawn: the header of a command.
struct OverlayStyle
{
  float    width       = 1.5F;  // the line, in pixels
  float    haloWidth   = 0.0F;  // pixels added on each side of the line, drawn under it in haloColor; 0 draws none
  uint32_t haloColor   = 0xB0000000u;  // packed 8-bit RGBA, R in the low byte
  float    hiddenAlpha = 1.0F;   // alpha factor where scene geometry is in front: 1 shows, 0 hides, between is x-ray
  bool     roundCaps   = false;  // half discs at the ends of every segment (a point is always a disc)

  bool operator==(const OverlayStyle&) const = default;
};

// What the positions of a run of segments are relative to. All sizes are in pixels of the 100% display scale, which
// the overlay multiplies by the display's actual scale (OverlayVk::pixelScale).
enum class OverlayPlacement : uint32_t
{
  eWorld  = shaderio::overlay::kPlaceWorld,   // world space; the line width is the only size in pixels
  eScreen = shaderio::overlay::kPlaceScreen,  // pixels right and down of where the anchor lands on the screen
  eScaled = shaderio::overlay::kPlaceScaled,  // pixels at the anchor's distance, along the anchor's axes: the shape
                                              // keeps its size on the screen and its orientation in the world
};

struct OverlayAnchor
{
  OverlayPlacement placement = OverlayPlacement::eWorld;
  glm::vec3        position  = glm::vec3(0.0F);  // eScreen, eScaled: the world position everything is placed around
  glm::mat3        axes      = glm::mat3(1.0F);  // eScaled: the world direction of the x, y and z of the positions

  bool operator==(const OverlayAnchor&) const = default;

  static OverlayAnchor world() { return {}; }
  static OverlayAnchor screen(const glm::vec3& position)
  {
    return {OverlayPlacement::eScreen, position, glm::mat3(1.0F)};
  }
  static OverlayAnchor scaled(const glm::vec3& position, const glm::mat3& axes)
  {
    return {OverlayPlacement::eScaled, position, axes};
  }
};

// A run of drawn segments with one style and one anchor. Segments are numbered as they are drawn: a plain command
// draws the segmentCount segments of the list that start at firstSegment; an instanced one (instanceCount > 0) draws
// the segmentCount segments of a template once per instance. A list without templates numbers them as it stores them.
struct OverlayCommand
{
  OverlayStyle  style;
  OverlayAnchor anchor;
  uint32_t      firstDraw     = 0;  // the number of its first drawn segment; the commands are sorted by it
  uint32_t      firstSegment  = 0;  // where its segments start in the list's vertices, counted in segments
  uint32_t      segmentCount  = 0;  // per copy
  uint32_t      firstInstance = 0;
  uint32_t      instanceCount = 0;  // 0: a plain command

  uint32_t drawCount() const { return instanceCount != 0 ? segmentCount * instanceCount : segmentCount; }
};

// Segments stored once to be drawn many times, each time placed by an instance's matrix and tinted by its color: a
// few shapes shown many times (the bounding volumes of a scene) cost the memory, the copy and the build of the few.
// The segments of a template are stored in the list but not drawn until addInstances.
struct OverlayTemplate
{
  uint32_t firstSegment = 0;
  uint32_t segmentCount = 0;
};

struct OverlayInstance
{
  glm::mat4 world{1.0F};          // an affine matrix: the template's segments go through it, then through the anchor
  uint32_t  color = 0xFFFFFFFFu;  // multiplies, per channel, the colors of the template's vertices
};

inline constexpr int kOverlayDefaultSides = 32;  // segments of a full circle

// An arc of `radius` around `center`, in the plane of the axes `u` and `v`, from `fromTurns` to `toTurns` of a full
// turn: 0 points along u, 0.25 along v. At least two segments, `sidesPerTurn` for a whole turn. The axes need not be
// unit vectors: those of a world matrix make the arc follow the matrix's scale.
struct OverlayArc
{
  glm::vec3 center{0.0F};
  glm::vec3 u{1.0F, 0.0F, 0.0F};
  glm::vec3 v{0.0F, 1.0F, 0.0F};
  float     radius       = 1.0F;
  float     fromTurns    = 0.0F;
  float     toTurns      = 1.0F;
  int       sidesPerTurn = kOverlayDefaultSides;
};

// A shaft from `from` to `to` and four wings at the tip: `headLength` back along the shaft and `headWidth` out along
// each of `sideA` and `sideB`, which should be unit vectors across the shaft, at right angles to each other.
struct OverlayArrow
{
  glm::vec3 from{0.0F};
  glm::vec3 to{0.0F, 0.0F, -1.0F};
  glm::vec3 sideA{1.0F, 0.0F, 0.0F};
  glm::vec3 sideB{0.0F, 1.0F, 0.0F};
  float     headLength = 0.2F;
  float     headWidth  = 0.1F;
};

class OverlayList
{
public:
  using Vertex = shaderio::overlay::Vertex;

  // Empties the list, back to the default style and anchor; the memory stays for the next build.
  void clear()
  {
    m_vertices.clear();
    m_commands.clear();
    m_instances.clear();
    m_drawCount         = 0;
    m_recordingTemplate = false;
    m_style             = {};
    m_anchor            = {};
    m_revision          = nextRevision();
  }

  // The style and the anchor of the segments added from now on.
  void                 setStyle(const OverlayStyle& style) { m_style = style; }
  const OverlayStyle&  style() const { return m_style; }
  void                 setAnchor(const OverlayAnchor& anchor) { m_anchor = anchor; }
  const OverlayAnchor& anchor() const { return m_anchor; }

  void addSegment(const glm::vec3& a, const glm::vec3& b, uint32_t color) { addSegment(a, color, b, color); }
  void addSegment(const glm::vec3& a, uint32_t colorA, const glm::vec3& b, uint32_t colorB)
  {
    const Vertex pair[2] = {{a, colorA}, {b, colorB}};
    append(pair, 1);
  }
  // A point is a segment of no length: a disc as wide as the line.
  void addPoint(const glm::vec3& position, uint32_t color) { addSegment(position, position, color); }
  // Pairs of vertices, one pair per segment; a last unpaired vertex is dropped.
  void addSegments(std::span<const Vertex> vertexPairs) { append(vertexPairs.data(), vertexPairs.size() / 2); }

  // Shapes, built from segments of one color in the current style.

  void addArc(const OverlayArc& arc, uint32_t color);
  // A full turn of an arc, closed.
  void addCircle(const glm::vec3& center, const glm::vec3& u, const glm::vec3& v, float radius, uint32_t color, int sides = kOverlayDefaultSides);
  // Segments between consecutive points; `closed` adds the one from the last point back to the first.
  void addPolyline(std::span<const glm::vec3> points, uint32_t color, bool closed = false);
  // The 12 edges of the box of half extents `halfSize` around the origin of `world`, placed by it.
  void addBox(const glm::mat4& world, const glm::vec3& halfSize, uint32_t color);
  // Nothing is added when the arrow's `from` and `to` coincide.
  void addArrow(const OverlayArrow& arrow, uint32_t color);

  // Templates: between beginTemplate and endTemplate the add* calls above store segments without drawing them (the
  // style and anchor do not apply). addInstances then draws the template once per instance, in the current style and
  // anchor, as one command. It adds nothing when the template or the instances are empty, or when the list would
  // draw more segments than a 32-bit number counts.
  void            beginTemplate();
  OverlayTemplate endTemplate();
  void            addInstances(const OverlayTemplate& tmpl, std::span<const OverlayInstance> instances);

  using Instance = shaderio::overlay::Instance;

  std::span<const Vertex>         vertices() const { return m_vertices; }
  std::span<const Instance>       instances() const { return m_instances; }
  std::span<const OverlayCommand> commands() const { return m_commands; }
  uint32_t segmentCount() const { return static_cast<uint32_t>(m_vertices.size() / 2); }  // stored
  uint32_t drawCount() const { return m_drawCount; }     // drawn: a template counts once per instance
  bool     empty() const { return m_commands.empty(); }  // nothing to draw

  // The command that drawn segment `draw` belongs to; the list must not be empty and `draw` must be below drawCount().
  const OverlayCommand& commandOf(uint32_t draw) const;

  // Drawn segment `draw` as the command places it: for an instanced command the template's segment as its instance
  // moved and tinted it, which is what the vertex shader computes. The ends and colors are those of the vertices.
  struct DrawnSegment
  {
    const OverlayCommand* command = nullptr;
    glm::vec3             a{0.0F};
    glm::vec3             b{0.0F};
    uint32_t              colorA = 0;
    uint32_t              colorB = 0;
  };
  DrawnSegment drawnSegment(uint32_t draw) const;

  // Changes with every edit of the list, so whoever keeps a copy can tell it is stale. The numbers come from one
  // counter shared by all lists: a list that takes the place of another never repeats a revision a copy holds.
  uint64_t revision() const { return m_revision; }

private:
  static uint64_t nextRevision();
  void            append(const Vertex* pairs, size_t segments);

  std::vector<Vertex>         m_vertices{};
  std::vector<Instance>       m_instances{};
  std::vector<OverlayCommand> m_commands{};
  OverlayStyle                m_style{};
  OverlayAnchor               m_anchor{};
  uint32_t                    m_drawCount         = 0;
  bool                        m_recordingTemplate = false;
  uint32_t                    m_templateStart     = 0;               // the segment a template being recorded starts at
  uint64_t                    m_revision          = nextRevision();  // a copy that was never made is at 0
};

//-----------------------------------------------------------------------------
// What fits in a layer
//-----------------------------------------------------------------------------
// A layer's buffer holds so many segments, commands and instances, and draws so many segments (a template drawn many
// times counts once in the stored segments and once per instance in the drawn ones). A list that exceeds a limit is
// cut: whole commands in order, then the last one is cut to what still fits, a plain command to its first segments and
// an instanced one to its first instances; nothing after it is drawn.

struct OverlayLimits
{
  size_t segments  = 0;  // stored
  size_t draws     = 0;  // drawn
  size_t commands  = 0;
  size_t instances = 0;
};

struct OverlayFit
{
  uint32_t storedSegments = 0;  // of the list's vertices to copy
  uint32_t commandCount   = 0;  // of the list's commands to keep
  uint32_t instanceCount  = 0;  // of the list's instances to copy
  uint32_t drawCount      = 0;  // segments drawn
  uint32_t lastKept       = 0;  // of the last command kept: its segments if plain, its instances if instanced
};

OverlayFit fitOverlayList(const OverlayList& list, const OverlayLimits& limits);

//-----------------------------------------------------------------------------
// Placement on the CPU
//-----------------------------------------------------------------------------
// The vertex shader places every segment on the screen; this is the same placement for the code that has to know
// where a segment lands (picking), so that what can be clicked is what is seen.

// The camera and target an overlay is drawn for.
struct OverlayView
{
  glm::mat4 viewProj{1.0F};
  glm::vec2 viewportSize{1.0F};    // the target, in pixels
  float     pixelScale    = 1.0F;  // target pixels per pixel of the sizes in styles and anchored positions
  float     worldPerPixel = 0.0F;  // world size of a pixel at clip w = 1, from the projection

  static OverlayView make(const glm::mat4& view, const glm::mat4& proj, const glm::vec2& viewportSize, float pixelScale);
};

// Where the segment a-b of `command` lands: its two ends in target pixels, cut at the near plane as the vertex
// shader cuts it. False when nothing of it is drawn.
bool placeOverlaySegment(const OverlayCommand& command,
                         const glm::vec3&      a,
                         const glm::vec3&      b,
                         const OverlayView&    view,
                         glm::vec2&            pixelA,
                         glm::vec2&            pixelB);

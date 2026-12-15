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

#include "gizmo_overlay_list.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <functional>
#include <iterator>

#include <glm/gtc/constants.hpp>

void OverlayList::addArc(const OverlayArc& arc, uint32_t color)
{
  const float turns = arc.toTurns - arc.fromTurns;
  const int   steps = std::max(2, static_cast<int>(std::lround(float(arc.sidesPerTurn) * std::abs(turns))));
  glm::vec3   previous(0.0F);
  for(int i = 0; i <= steps; ++i)
  {
    const float     angle = glm::two_pi<float>() * (arc.fromTurns + turns * float(i) / float(steps));
    const glm::vec3 p     = arc.center + (arc.u * std::cos(angle) + arc.v * std::sin(angle)) * arc.radius;
    if(i > 0)
      addSegment(previous, p, color);
    previous = p;
  }
}

void OverlayList::addCircle(const glm::vec3& center, const glm::vec3& u, const glm::vec3& v, float radius, uint32_t color, int sides)
{
  addArc({.center = center, .u = u, .v = v, .radius = radius, .sidesPerTurn = sides}, color);
}

void OverlayList::addPolyline(std::span<const glm::vec3> points, uint32_t color, bool closed)
{
  for(size_t i = 1; i < points.size(); ++i)
    addSegment(points[i - 1], points[i], color);
  if(closed && points.size() > 2)  // two points are already a line: closing it would draw it twice
    addSegment(points.back(), points.front(), color);
}

void OverlayList::addBox(const glm::mat4& world, const glm::vec3& halfSize, uint32_t color)
{
  glm::vec3 corner[8];
  for(int i = 0; i < 8; ++i)
  {
    corner[i] = glm::vec3(world
                          * glm::vec4((i & 1) ? halfSize.x : -halfSize.x, (i & 2) ? halfSize.y : -halfSize.y,
                                      (i & 4) ? halfSize.z : -halfSize.z, 1.0F));
  }
  for(int i = 0; i < 8; ++i)  // each edge once: from its corner without the axis bit to the one with it
  {
    for(int bit = 1; bit <= 4; bit <<= 1)
    {
      if(!(i & bit))
        addSegment(corner[i], corner[i | bit], color);
    }
  }
}

void OverlayList::addArrow(const OverlayArrow& arrow, uint32_t color)
{
  const glm::vec3 shaft = arrow.to - arrow.from;
  if(glm::dot(shaft, shaft) < 1e-20F)  // no direction: nothing to point along
    return;
  addSegment(arrow.from, arrow.to, color);
  const glm::vec3 base  = arrow.to - glm::normalize(shaft) * arrow.headLength;
  const glm::vec3 wingA = arrow.sideA * arrow.headWidth;
  const glm::vec3 wingB = arrow.sideB * arrow.headWidth;
  addSegment(arrow.to, base + wingA, color);
  addSegment(arrow.to, base - wingA, color);
  addSegment(arrow.to, base + wingB, color);
  addSegment(arrow.to, base - wingB, color);
}

uint64_t OverlayList::nextRevision()
{
  static std::atomic<uint64_t> counter{0};
  return ++counter;
}

void OverlayList::append(const Vertex* pairs, size_t segments)
{
  // The list counts its segments in 32 bits: what does not fit is dropped, as addInstances does
  if(segments == 0 || segments > UINT32_MAX - std::max(segmentCount(), m_drawCount))
    return;

  // A span of this list's own vertices is copied first: growing the vector moves what it points at
  const std::less<const Vertex*> before;
  std::vector<Vertex>            copy;
  if(!m_vertices.empty() && !before(pairs, m_vertices.data()) && before(pairs, m_vertices.data() + m_vertices.size()))
  {
    copy.assign(pairs, pairs + segments * 2);
    pairs = copy.data();
  }

  if(!m_recordingTemplate)
  {
    // A run continues while the style and the anchor stay and no template was stored in between
    const OverlayCommand* last = m_commands.empty() ? nullptr : &m_commands.back();
    if(last == nullptr || last->instanceCount != 0 || last->style != m_style || last->anchor != m_anchor
       || last->firstSegment + last->segmentCount != segmentCount())
      m_commands.push_back({m_style, m_anchor, m_drawCount, segmentCount(), 0, 0, 0});
    m_commands.back().segmentCount += static_cast<uint32_t>(segments);
    m_drawCount += static_cast<uint32_t>(segments);
  }
  m_vertices.insert(m_vertices.end(), pairs, pairs + segments * 2);
  m_revision = nextRevision();
}

void OverlayList::beginTemplate()
{
  assert(!m_recordingTemplate && "templates do not nest");
  m_recordingTemplate = true;
  m_templateStart     = segmentCount();
}

OverlayTemplate OverlayList::endTemplate()
{
  assert(m_recordingTemplate);
  m_recordingTemplate = false;
  return {m_templateStart, segmentCount() - m_templateStart};
}

void OverlayList::addInstances(const OverlayTemplate& tmpl, std::span<const OverlayInstance> instances)
{
  assert(!m_recordingTemplate && "a template is drawn after it is complete");
  if(tmpl.segmentCount == 0 || instances.empty() || uint64_t(tmpl.firstSegment) + tmpl.segmentCount > segmentCount())
    return;  // nothing to draw, or a template that is not in this list
  const uint64_t draws = uint64_t(tmpl.segmentCount) * instances.size();
  if(uint64_t(m_drawCount) + draws > UINT32_MAX || uint64_t(m_instances.size()) + instances.size() > UINT32_MAX)
    return;

  m_commands.push_back({m_style, m_anchor, m_drawCount, tmpl.firstSegment, tmpl.segmentCount,
                        static_cast<uint32_t>(m_instances.size()), static_cast<uint32_t>(instances.size())});
  m_drawCount += static_cast<uint32_t>(draws);
  for(size_t i = 0; i < instances.size(); ++i)  // the three rows of the affine matrix
  {
    const glm::mat4& m = instances[i].world;
    m_instances.push_back({glm::vec4(m[0][0], m[1][0], m[2][0], m[3][0]), glm::vec4(m[0][1], m[1][1], m[2][1], m[3][1]),
                           glm::vec4(m[0][2], m[1][2], m[2][2], m[3][2]), instances[i].color, 0, 0, 0});
  }
  m_revision = nextRevision();
}

const OverlayCommand& OverlayList::commandOf(uint32_t draw) const
{
  // The last command that starts at or before the segment: the commands are sorted by their first drawn segment
  const std::vector<OverlayCommand>::const_iterator next =
      std::upper_bound(m_commands.begin(), m_commands.end(), draw,
                       [](uint32_t d, const OverlayCommand& command) { return d < command.firstDraw; });
  return *std::prev(next);
}

// Multiplies two packed colors per channel, as the vertex shader multiplies the unpacked ones.
static uint32_t tintColor(uint32_t color, uint32_t tint)
{
  uint32_t result = 0;
  for(int shift = 0; shift < 32; shift += 8)
    result |= (((color >> shift) & 0xFFu) * ((tint >> shift) & 0xFFu) + 127u) / 255u << shift;
  return result;
}

OverlayList::DrawnSegment OverlayList::drawnSegment(uint32_t draw) const
{
  const OverlayCommand& command = commandOf(draw);
  uint32_t              local   = draw - command.firstDraw;
  uint32_t              copy    = 0;
  if(command.instanceCount != 0)
  {
    copy = local / command.segmentCount;
    local -= copy * command.segmentCount;
  }
  const Vertex& v0 = m_vertices[2 * size_t(command.firstSegment + local)];
  const Vertex& v1 = m_vertices[2 * size_t(command.firstSegment + local) + 1];

  DrawnSegment out{&command, v0.position, v1.position, v0.color, v1.color};
  if(command.instanceCount != 0)
  {
    const Instance& in    = m_instances[command.firstInstance + copy];
    const auto      place = [&in](const glm::vec3& p) {
      const glm::vec4 p4(p, 1.0F);
      return glm::vec3(glm::dot(in.row0, p4), glm::dot(in.row1, p4), glm::dot(in.row2, p4));
    };
    out.a      = place(out.a);
    out.b      = place(out.b);
    out.colorA = tintColor(out.colorA, in.color);
    out.colorB = tintColor(out.colorB, in.color);
  }
  return out;
}

OverlayFit fitOverlayList(const OverlayList& list, const OverlayLimits& limits)
{
  OverlayFit                            fit;
  const std::span<const OverlayCommand> commands = list.commands();
  // The vertices are copied whole, up to the limit, so a command fits only if the segments it reads are among them.
  fit.storedSegments = static_cast<uint32_t>(std::min<size_t>(list.segmentCount(), limits.segments));
  for(size_t i = 0; i < commands.size() && i < limits.commands; ++i)
  {
    const OverlayCommand& c        = commands[i];
    const size_t          drawRoom = limits.draws - fit.drawCount;
    const size_t          stored   = c.firstSegment < fit.storedSegments ? fit.storedSegments - c.firstSegment : 0;
    uint32_t              kept     = 0;  // segments of a plain command, instances of an instanced one
    if(c.instanceCount == 0)
      kept = static_cast<uint32_t>(std::min<size_t>({c.segmentCount, drawRoom, stored}));
    else if(c.segmentCount <= stored)
      kept = static_cast<uint32_t>(
          std::min<size_t>({c.instanceCount, drawRoom / c.segmentCount, limits.instances - fit.instanceCount}));
    if(kept == 0)
      break;
    ++fit.commandCount;
    fit.lastKept = kept;
    if(c.instanceCount == 0)
      fit.drawCount += kept;
    else
    {
      fit.drawCount += kept * c.segmentCount;
      fit.instanceCount += kept;
    }
    if(kept < (c.instanceCount == 0 ? c.segmentCount : c.instanceCount))
      break;  // cut inside this command: nothing after it fits
  }
  return fit;
}

OverlayView OverlayView::make(const glm::mat4& view, const glm::mat4& proj, const glm::vec2& viewportSize, float pixelScale)
{
  OverlayView result;
  result.viewProj      = proj * view;
  result.viewportSize  = viewportSize;
  result.pixelScale    = pixelScale;
  result.worldPerPixel = 2.0F / (std::max(std::abs(proj[1][1]), 1e-12F) * viewportSize.y);
  return result;
}

// Mirrors placeSegment and the near-plane cut of the vertex shader in gizmo_overlay.slang.
bool placeOverlaySegment(const OverlayCommand& command,
                         const glm::vec3&      a,
                         const glm::vec3&      b,
                         const OverlayView&    view,
                         glm::vec2&            pixelA,
                         glm::vec2&            pixelB)
{
  glm::vec4            clipA, clipB;
  const OverlayAnchor& anchor = command.anchor;
  if(anchor.placement == OverlayPlacement::eWorld)
  {
    clipA = view.viewProj * glm::vec4(a, 1.0F);
    clipB = view.viewProj * glm::vec4(b, 1.0F);
  }
  else
  {
    const glm::vec4 anchorClip = view.viewProj * glm::vec4(anchor.position, 1.0F);
    if(anchorClip.z < 0.0F || anchorClip.w <= 0.0F)
      return false;
    if(anchor.placement == OverlayPlacement::eScreen)
    {
      const glm::vec2 center = (glm::vec2(anchorClip) / anchorClip.w * 0.5F + 0.5F) * view.viewportSize;
      const auto      clipAt = [&view, &anchorClip, &center](const glm::vec3& offset) {
        const glm::vec2 pixel = center + glm::vec2(offset) * view.pixelScale;
        return glm::vec4((pixel / view.viewportSize * 2.0F - 1.0F) * anchorClip.w, anchorClip.z, anchorClip.w);
      };
      clipA = clipAt(a);
      clipB = clipAt(b);
    }
    else
    {
      const float k = view.worldPerPixel * anchorClip.w * view.pixelScale;
      clipA         = view.viewProj * glm::vec4(anchor.position + anchor.axes * a * k, 1.0F);
      clipB         = view.viewProj * glm::vec4(anchor.position + anchor.axes * b * k, 1.0F);
    }
  }

  if(clipA.z < 0.0F && clipB.z < 0.0F)
    return false;
  if(clipA.z < 0.0F)
    clipA = glm::mix(clipA, clipB, clipA.z / (clipA.z - clipB.z));
  else if(clipB.z < 0.0F)
    clipB = glm::mix(clipB, clipA, clipB.z / (clipB.z - clipA.z));

  const auto toPixels = [&view](const glm::vec4& clip) {
    return (glm::vec2(clip) / clip.w * 0.5F + 0.5F) * view.viewportSize;
  };
  pixelA = toPixels(clipA);
  pixelB = toPixels(clipB);
  return true;
}

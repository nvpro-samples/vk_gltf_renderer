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

// OverlayList: the commands it builds from style changes, the revision that tells a GPU copy it is stale, and the
// shapes it builds from segments.

#include <array>
#include <cmath>
#include <map>
#include <vector>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include "gizmo_overlay_list.hpp"

namespace {

const glm::vec3 kA(0.0F, 0.0F, 0.0F);
const glm::vec3 kB(1.0F, 0.0F, 0.0F);
const glm::vec3 kC(1.0F, 1.0F, 0.0F);

OverlayStyle thick()
{
  OverlayStyle s;
  s.width = 4.0F;
  return s;
}

}  // namespace

TEST(OverlayList, StartsEmpty)
{
  OverlayList list;
  EXPECT_TRUE(list.empty());
  EXPECT_EQ(list.segmentCount(), 0u);
  EXPECT_TRUE(list.commands().empty());
}

TEST(OverlayList, SegmentsOfOneStyleShareACommand)
{
  OverlayList list;
  list.addSegment(kA, kB, 0xFF0000FFu);
  list.addSegment(kB, kC, 0xFF00FF00u);
  list.setStyle(list.style());  // the style it already has: the run goes on
  list.addSegment(kC, kA, 0xFFFF0000u);

  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].firstSegment, 0u);
  EXPECT_EQ(list.commands()[0].segmentCount, 3u);
  EXPECT_EQ(list.segmentCount(), 3u);
  EXPECT_EQ(list.vertices().size(), 6u);
}

TEST(OverlayList, AStyleChangeStartsACommandAtTheRightSegment)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.addSegment(kB, kC, 1u);
  list.setStyle(thick());
  list.addSegment(kC, kA, 2u);

  ASSERT_EQ(list.commands().size(), 2u);
  EXPECT_EQ(list.commands()[0].segmentCount, 2u);
  EXPECT_EQ(list.commands()[1].firstSegment, 2u);
  EXPECT_EQ(list.commands()[1].segmentCount, 1u);
  EXPECT_EQ(list.commands()[1].style.width, 4.0F);
  EXPECT_EQ(list.vertices()[4].color, 2u);  // the third segment starts at the fifth vertex
}

TEST(OverlayList, ChangingTheStyleWithoutAddingMakesNoCommand)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.setStyle(thick());
  list.setStyle(OverlayStyle{});  // back to the first style before anything was added with the other
  list.addSegment(kB, kC, 1u);

  ASSERT_EQ(list.commands().size(), 1u);  // the run with the first style simply continues
  EXPECT_EQ(list.commands()[0].segmentCount, 2u);
}

TEST(OverlayList, ReturningToAnEarlierStyleStartsANewCommand)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.setStyle(thick());
  list.addSegment(kB, kC, 1u);
  list.setStyle(OverlayStyle{});
  list.addSegment(kC, kA, 1u);

  // Draw order is the order of the commands, so a run is never moved next to an earlier one
  ASSERT_EQ(list.commands().size(), 3u);
  EXPECT_EQ(list.commands()[2].firstSegment, 2u);
}

TEST(OverlayList, APointIsASegmentOfNoLength)
{
  OverlayList list;
  list.addPoint(kB, 7u);

  ASSERT_EQ(list.vertices().size(), 2u);
  EXPECT_EQ(list.vertices()[0].position, kB);
  EXPECT_EQ(list.vertices()[1].position, kB);
  EXPECT_EQ(list.vertices()[0].color, 7u);
  EXPECT_EQ(list.vertices()[1].color, 7u);
}

TEST(OverlayList, EndsMayHaveTheirOwnColor)
{
  OverlayList list;
  list.addSegment(kA, 1u, kB, 2u);

  EXPECT_EQ(list.vertices()[0].color, 1u);
  EXPECT_EQ(list.vertices()[1].color, 2u);
}

TEST(OverlayList, BulkAddKeepsWholePairsOnly)
{
  const OverlayList::Vertex pairs[5] = {{kA, 1u}, {kB, 1u}, {kB, 2u}, {kC, 2u}, {kC, 3u}};  // the last one has no mate
  OverlayList               list;
  list.addSegments(pairs);

  EXPECT_EQ(list.segmentCount(), 2u);
  EXPECT_EQ(list.vertices().size(), 4u);
  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].segmentCount, 2u);

  const uint64_t before = list.revision();
  list.addSegments({});  // nothing to add changes nothing
  EXPECT_EQ(list.revision(), before);
}

TEST(OverlayList, EveryEditChangesTheRevision)
{
  OverlayList list;
  uint64_t    last = list.revision();
  EXPECT_NE(last, 0u);  // a copy that was never made is at 0, so a new list is never taken for one

  list.addSegment(kA, kB, 1u);
  EXPECT_GT(list.revision(), last);
  last = list.revision();

  list.addPoint(kC, 1u);
  EXPECT_GT(list.revision(), last);
  last = list.revision();

  list.clear();
  EXPECT_GT(list.revision(), last);
}

TEST(OverlayList, ClearEmptiesTheListAndResetsTheStyle)
{
  OverlayList list;
  list.setStyle(thick());
  list.addSegment(kA, kB, 1u);
  list.clear();

  EXPECT_TRUE(list.empty());
  EXPECT_TRUE(list.commands().empty());
  EXPECT_EQ(list.style(), OverlayStyle{});

  list.addSegment(kA, kB, 1u);  // a rebuilt list starts from the default style, not the last build's
  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].firstSegment, 0u);
  EXPECT_EQ(list.commands()[0].style, OverlayStyle{});
}

//--------------------------------------------------------------------------------------------------
// Shapes
//--------------------------------------------------------------------------------------------------

namespace {

// The ends of segment `i`
glm::vec3 startOf(const OverlayList& list, size_t i)
{
  return list.vertices()[2 * i].position;
}
glm::vec3 endOf(const OverlayList& list, size_t i)
{
  return list.vertices()[2 * i + 1].position;
}

}  // namespace

TEST(OverlayListShapes, ACircleClosesAndStaysOnItsRadiusInItsPlane)
{
  const glm::vec3 center(1.0F, 2.0F, 3.0F);
  const glm::vec3 u(1.0F, 0.0F, 0.0F), v(0.0F, 0.0F, 1.0F);
  OverlayList     list;
  list.addCircle(center, u, v, 2.0F, 5u, 16);

  ASSERT_EQ(list.segmentCount(), 16u);
  EXPECT_NEAR(glm::distance(startOf(list, 0), center + u * 2.0F), 0.0F, 1e-5F);  // it starts along u
  for(size_t i = 0; i < list.segmentCount(); ++i)
  {
    EXPECT_NEAR(glm::distance(startOf(list, i), center), 2.0F, 1e-5F);
    EXPECT_NEAR(startOf(list, i).y, center.y, 1e-6F);  // the plane of u and v
    if(i + 1 < list.segmentCount())
      EXPECT_EQ(endOf(list, i), startOf(list, i + 1));  // a continuous line
  }
  EXPECT_NEAR(glm::distance(endOf(list, 15), startOf(list, 0)), 0.0F, 1e-5F);  // closed
  EXPECT_EQ(list.vertices()[7].color, 5u);
}

TEST(OverlayListShapes, AnArcRunsBetweenItsTurns)
{
  OverlayList list;
  list.addArc({.toTurns = 0.5F}, 1u);  // half a turn, of the unit circle in x and y

  ASSERT_EQ(list.segmentCount(), 16u);
  EXPECT_NEAR(glm::distance(startOf(list, 0), glm::vec3(1, 0, 0)), 0.0F, 1e-5F);
  EXPECT_NEAR(glm::distance(endOf(list, 15), glm::vec3(-1, 0, 0)), 0.0F, 1e-5F);
  EXPECT_GT(startOf(list, 4).y, 0.0F);  // toward v first: the arc runs counter-clockwise from u

  OverlayList tiny;
  tiny.addArc({.toTurns = 0.001F}, 1u);
  EXPECT_EQ(tiny.segmentCount(), 2u);  // never fewer than two, so it still bends

  OverlayList backwards;
  backwards.addArc({.fromTurns = 0.5F, .toTurns = 0.0F}, 1u);
  EXPECT_EQ(backwards.segmentCount(), 16u);
  EXPECT_NEAR(glm::distance(startOf(backwards, 0), glm::vec3(-1, 0, 0)), 0.0F, 1e-5F);
}

TEST(OverlayListShapes, TheAxesOfAnArcScaleIt)
{
  OverlayList list;  // the axes of a world matrix that is scaled by 3
  list.addCircle(glm::vec3(0.0F), glm::vec3(3, 0, 0), glm::vec3(0, 3, 0), 1.0F, 1u, 8);
  for(size_t i = 0; i < list.segmentCount(); ++i)
    EXPECT_NEAR(glm::length(startOf(list, i)), 3.0F, 1e-5F);
}

TEST(OverlayListShapes, APolylineIsOpenOrClosed)
{
  const std::vector<glm::vec3> points = {kA, kB, kC, glm::vec3(0.0F, 1.0F, 0.0F)};
  OverlayList                  open;
  open.addPolyline(points, 1u);
  EXPECT_EQ(open.segmentCount(), 3u);

  OverlayList closed;
  closed.addPolyline(points, 1u, true);
  ASSERT_EQ(closed.segmentCount(), 4u);
  EXPECT_EQ(endOf(closed, 3), kA);  // back to the first point

  OverlayList two;  // a closed pair of points is still one line
  two.addPolyline(std::span<const glm::vec3>(points).first(2), 1u, true);
  EXPECT_EQ(two.segmentCount(), 1u);

  OverlayList one;
  one.addPolyline(std::span<const glm::vec3>(points).first(1), 1u, true);
  EXPECT_TRUE(one.empty());
}

TEST(OverlayListShapes, ABoxHasTwelveEdgesBetweenEightCorners)
{
  const glm::vec3 half(1.0F, 2.0F, 3.0F);
  OverlayList     list;
  list.addBox(glm::mat4(1.0F), half, 1u);

  ASSERT_EQ(list.segmentCount(), 12u);
  std::map<std::array<float, 3>, int> valence;  // edges at each corner
  int                                 byLength[3] = {0, 0, 0};
  for(size_t i = 0; i < 12; ++i)
  {
    const glm::vec3 a = startOf(list, i), b = endOf(list, i);
    EXPECT_EQ(std::abs(a.x), half.x);
    EXPECT_EQ(std::abs(a.y), half.y);
    EXPECT_EQ(std::abs(a.z), half.z);
    ++valence[{a.x, a.y, a.z}];
    ++valence[{b.x, b.y, b.z}];
    const glm::vec3 d = glm::abs(b - a);  // an edge runs along one axis
    ++byLength[d.x > 0.0F ? 0 : (d.y > 0.0F ? 1 : 2)];
    EXPECT_EQ((d.x > 0.0F) + (d.y > 0.0F) + (d.z > 0.0F), 1);
  }
  EXPECT_EQ(valence.size(), 8u);
  for(const auto& corner : valence)
    EXPECT_EQ(corner.second, 3);
  EXPECT_EQ(byLength[0], 4);
  EXPECT_EQ(byLength[1], 4);
  EXPECT_EQ(byLength[2], 4);
}

TEST(OverlayListShapes, ABoxFollowsItsMatrix)
{
  const glm::mat4 world = glm::translate(glm::mat4(1.0F), glm::vec3(10.0F, 0.0F, 0.0F))
                          * glm::rotate(glm::mat4(1.0F), glm::half_pi<float>(), glm::vec3(0.0F, 1.0F, 0.0F));
  OverlayList list;
  list.addBox(world, glm::vec3(1.0F, 2.0F, 3.0F), 1u);

  glm::vec3 sum(0.0F);
  for(const OverlayList::Vertex& v : list.vertices())
    sum += v.position;
  EXPECT_NEAR(glm::distance(sum / float(list.vertices().size()), glm::vec3(10.0F, 0.0F, 0.0F)), 0.0F, 1e-4F);

  // The corner (+x, +y, +z) of the box goes where the matrix puts it: a quarter turn about Y sends +x to -z and +z to +x.
  const glm::vec3 placed = glm::vec3(world * glm::vec4(1.0F, 2.0F, 3.0F, 1.0F));
  bool            found  = false;
  for(const OverlayList::Vertex& v : list.vertices())
    found = found || glm::distance(v.position, placed) < 1e-4F;
  EXPECT_TRUE(found);
}

TEST(OverlayListShapes, AnArrowHasAShaftAndFourWingsAtItsTip)
{
  const glm::vec3 from(0.0F), to(0.0F, 0.0F, -10.0F);
  const glm::vec3 right(1.0F, 0.0F, 0.0F), up(0.0F, 1.0F, 0.0F);
  OverlayList     list;
  list.addArrow({.from = from, .to = to, .sideA = right, .sideB = up, .headLength = 2.0F, .headWidth = 0.5F}, 1u);

  ASSERT_EQ(list.segmentCount(), 5u);
  EXPECT_EQ(startOf(list, 0), from);
  EXPECT_EQ(endOf(list, 0), to);
  for(size_t i = 1; i < 5; ++i)
    EXPECT_EQ(startOf(list, i), to);  // every wing starts at the tip
  EXPECT_NEAR(glm::distance(endOf(list, 1), glm::vec3(0.5F, 0.0F, -8.0F)), 0.0F, 1e-5F);  // back 2, out 0.5 along +side A
  EXPECT_NEAR(glm::distance(endOf(list, 2), glm::vec3(-0.5F, 0.0F, -8.0F)), 0.0F, 1e-5F);
  EXPECT_NEAR(glm::distance(endOf(list, 3), glm::vec3(0.0F, 0.5F, -8.0F)), 0.0F, 1e-5F);  // and along side B
  EXPECT_NEAR(glm::distance(endOf(list, 4), glm::vec3(0.0F, -0.5F, -8.0F)), 0.0F, 1e-5F);

  OverlayList none;
  none.addArrow({.from = to, .to = to, .sideA = right, .sideB = up, .headLength = 2.0F, .headWidth = 0.5F}, 1u);
  EXPECT_TRUE(none.empty());  // no direction, no arrow
}

TEST(OverlayListShapes, ShapesJoinTheRunOfTheCurrentStyle)
{
  OverlayList list;
  list.setStyle(thick());
  list.addBox(glm::mat4(1.0F), glm::vec3(1.0F), 1u);
  list.addCircle(kA, glm::vec3(1, 0, 0), glm::vec3(0, 1, 0), 1.0F, 2u, 8);
  list.addArrow({.from = kA, .to = kB, .sideA = glm::vec3(0, 1, 0), .sideB = glm::vec3(0, 0, 1)}, 3u);

  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].style.width, 4.0F);
  EXPECT_EQ(list.commands()[0].segmentCount, 12u + 8u + 5u);
}

//--------------------------------------------------------------------------------------------------
// Anchors and their placement on the CPU
//--------------------------------------------------------------------------------------------------

TEST(OverlayListAnchors, AnAnchorChangeStartsACommandAndEqualAnchorsMerge)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.setAnchor(OverlayAnchor::screen(glm::vec3(0, 0, -5)));
  list.addSegment(kA, kB, 1u);
  list.setAnchor(OverlayAnchor::screen(glm::vec3(0, 0, -5)));  // the anchor it already has: the run goes on
  list.addSegment(kB, kC, 1u);
  list.setAnchor(OverlayAnchor::scaled(glm::vec3(0, 0, -5), glm::mat3(1.0F)));  // same place, other placement
  list.addSegment(kB, kC, 1u);

  ASSERT_EQ(list.commands().size(), 3u);
  EXPECT_EQ(list.commands()[0].anchor.placement, OverlayPlacement::eWorld);
  EXPECT_EQ(list.commands()[1].anchor.placement, OverlayPlacement::eScreen);
  EXPECT_EQ(list.commands()[1].segmentCount, 2u);
  EXPECT_EQ(list.commands()[2].anchor.placement, OverlayPlacement::eScaled);
  EXPECT_EQ(list.commands()[2].firstSegment, 3u);
}

TEST(OverlayListAnchors, ClearBringsBackTheWorldAnchor)
{
  OverlayList list;
  list.setAnchor(OverlayAnchor::screen(glm::vec3(1, 2, 3)));
  list.clear();
  list.addSegment(kA, kB, 1u);
  EXPECT_EQ(list.commands()[0].anchor, OverlayAnchor::world());
}

TEST(OverlayListAnchors, CommandOfFindsTheCommandOfEachSegment)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);  // 0
  list.addSegment(kA, kB, 1u);  // 1
  list.setStyle(thick());
  list.addSegment(kA, kB, 1u);  // 2
  list.setAnchor(OverlayAnchor::screen(kC));
  list.addSegment(kA, kB, 1u);  // 3
  list.addSegment(kA, kB, 1u);  // 4

  EXPECT_EQ(list.commandOf(0).firstSegment, 0u);
  EXPECT_EQ(list.commandOf(1).firstSegment, 0u);
  EXPECT_EQ(list.commandOf(2).firstSegment, 2u);
  EXPECT_EQ(list.commandOf(3).firstSegment, 3u);
  EXPECT_EQ(list.commandOf(4).firstSegment, 3u);
  EXPECT_EQ(list.commandOf(4).anchor.placement, OverlayPlacement::eScreen);
}

// Templates and instances

namespace {

// A template of two segments, along x from the origin
OverlayTemplate recordTwoSegments(OverlayList& list)
{
  list.beginTemplate();
  list.addSegment(kA, kB, 0xFFFFFFFFu);
  list.addSegment(kB, glm::vec3(2.0F, 0.0F, 0.0F), 0xFFFFFFFFu);
  return list.endTemplate();
}

}  // namespace

TEST(OverlayListTemplates, SegmentsOfATemplateAreStoredNotDrawn)
{
  OverlayList           list;
  const OverlayTemplate tmpl = recordTwoSegments(list);
  EXPECT_EQ(tmpl.firstSegment, 0u);
  EXPECT_EQ(tmpl.segmentCount, 2u);
  EXPECT_EQ(list.segmentCount(), 2u);
  EXPECT_EQ(list.drawCount(), 0u);
  EXPECT_TRUE(list.empty());  // nothing to draw yet
  EXPECT_TRUE(list.commands().empty());
}

TEST(OverlayListTemplates, AddInstancesDrawsTheTemplateOncePerInstance)
{
  OverlayList                          list;
  const OverlayTemplate                tmpl      = recordTwoSegments(list);
  const std::array<OverlayInstance, 3> instances = {};
  const uint64_t                       before    = list.revision();
  list.addInstances(tmpl, instances);

  EXPECT_NE(list.revision(), before);
  EXPECT_FALSE(list.empty());
  EXPECT_EQ(list.segmentCount(), 2u);  // stored once
  EXPECT_EQ(list.drawCount(), 6u);
  EXPECT_EQ(list.instances().size(), 3u);
  ASSERT_EQ(list.commands().size(), 1u);
  const OverlayCommand& command = list.commands()[0];
  EXPECT_EQ(command.firstDraw, 0u);
  EXPECT_EQ(command.firstSegment, 0u);
  EXPECT_EQ(command.segmentCount, 2u);
  EXPECT_EQ(command.firstInstance, 0u);
  EXPECT_EQ(command.instanceCount, 3u);
  EXPECT_EQ(command.drawCount(), 6u);
}

TEST(OverlayListTemplates, InstancesTakeTheCurrentStyleAndAnchor)
{
  OverlayList           list;
  const OverlayTemplate tmpl = recordTwoSegments(list);
  list.setStyle(thick());
  list.setAnchor(OverlayAnchor::screen(kC));
  const std::array<OverlayInstance, 2> instances = {};
  list.addInstances(tmpl, instances);
  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].style, thick());
  EXPECT_EQ(list.commands()[0].anchor, OverlayAnchor::screen(kC));
}

TEST(OverlayListTemplates, AnEmptyTemplateOrNoInstancesAddNothing)
{
  OverlayList list;
  list.beginTemplate();
  const OverlayTemplate                nothing = list.endTemplate();
  const std::array<OverlayInstance, 2> two     = {};
  list.addInstances(nothing, two);
  EXPECT_TRUE(list.commands().empty());

  const OverlayTemplate tmpl = recordTwoSegments(list);
  list.addInstances(tmpl, std::span<const OverlayInstance>{});
  EXPECT_TRUE(list.commands().empty());
  EXPECT_EQ(list.drawCount(), 0u);
}

// Plain and instanced commands share one numbering of what is drawn, and a template stored between two runs of
// segments keeps the second from continuing the first.
TEST(OverlayListTemplates, DrawNumbersRunAcrossPlainAndInstancedCommands)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);                           // draw 0
  list.addSegment(kA, kB, 1u);                           // draw 1
  const OverlayTemplate tmpl = recordTwoSegments(list);  // stored as segments 2 and 3
  list.addSegment(kB, kC, 2u);  // draw 2, stored as segment 4: not contiguous with the first run
  const std::array<OverlayInstance, 2> instances = {};
  list.addInstances(tmpl, instances);  // draws 3 to 6

  ASSERT_EQ(list.commands().size(), 3u);
  EXPECT_EQ(list.commands()[1].firstDraw, 2u);
  EXPECT_EQ(list.commands()[1].firstSegment, 4u);
  EXPECT_EQ(list.commands()[2].firstDraw, 3u);
  EXPECT_EQ(list.commands()[2].firstSegment, 2u);
  EXPECT_EQ(list.drawCount(), 7u);

  EXPECT_EQ(list.commandOf(1).firstDraw, 0u);
  EXPECT_EQ(list.commandOf(2).firstDraw, 2u);
  EXPECT_EQ(list.commandOf(3).firstDraw, 3u);
  EXPECT_EQ(list.commandOf(6).firstDraw, 3u);

  // Draw 2 is the plain segment stored after the template
  EXPECT_EQ(list.drawnSegment(2).b, kC);
  EXPECT_EQ(list.drawnSegment(2).colorA, 2u);
}

TEST(OverlayListTemplates, DrawnSegmentPlacesAndTintsEachInstance)
{
  OverlayList           list;
  const OverlayTemplate tmpl = recordTwoSegments(list);
  const OverlayInstance moved{glm::translate(glm::mat4(1.0F), glm::vec3(5.0F, 1.0F, 0.0F)), 0xFFFFFFFFu};
  // Scaled by 3, turned a quarter around z (x goes to y), moved to z = 4; tinted to half red and no blue
  const glm::mat4 world = glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.0F, 4.0F))
                          * glm::rotate(glm::mat4(1.0F), glm::half_pi<float>(), glm::vec3(0.0F, 0.0F, 1.0F))
                          * glm::scale(glm::mat4(1.0F), glm::vec3(3.0F));
  const OverlayInstance                turned{world, 0xFF00FF80u};  // R 128, G 255, B 0, A 255
  const std::array<OverlayInstance, 2> instances = {moved, turned};
  list.addInstances(tmpl, instances);

  // Instance 0, second segment: (1,0,0) to (2,0,0) moved
  const OverlayList::DrawnSegment first = list.drawnSegment(1);
  EXPECT_NEAR(first.a.x, 6.0F, 1e-6F);
  EXPECT_NEAR(first.a.y, 1.0F, 1e-6F);
  EXPECT_NEAR(first.b.x, 7.0F, 1e-6F);
  EXPECT_EQ(first.colorA, 0xFFFFFFFFu);

  // Instance 1, first segment (draw 2): (0,0,0) to (1,0,0) becomes (0,0,4) to (0,3,4)
  const OverlayList::DrawnSegment second = list.drawnSegment(2);
  EXPECT_NEAR(second.a.x, 0.0F, 1e-5F);
  EXPECT_NEAR(second.a.z, 4.0F, 1e-5F);
  EXPECT_NEAR(second.b.x, 0.0F, 1e-5F);
  EXPECT_NEAR(second.b.y, 3.0F, 1e-5F);
  EXPECT_NEAR(second.b.z, 4.0F, 1e-5F);
  EXPECT_EQ(second.colorA, 0xFF00FF80u);  // white times the tint is the tint
  EXPECT_EQ(second.colorB, 0xFF00FF80u);
}

TEST(OverlayListTemplates, TintMultipliesPerChannel)
{
  OverlayList list;
  list.beginTemplate();
  list.addSegment(kA, kB, 0x80FFFF80u);  // R 128, G 255, B 255, A 128
  const OverlayTemplate tmpl = list.endTemplate();
  const std::array<OverlayInstance, 1> instances = {OverlayInstance{glm::mat4(1.0F), 0xFF808000u}};  // R 0, G 128, B 128, A 255
  list.addInstances(tmpl, instances);
  EXPECT_EQ(list.drawnSegment(0).colorA, 0x80808000u);  // R 0, G 128, B 128, A 128
}

TEST(OverlayListTemplates, ClearForgetsTemplatesAndInstances)
{
  OverlayList                          list;
  const OverlayTemplate                tmpl      = recordTwoSegments(list);
  const std::array<OverlayInstance, 2> instances = {};
  list.addInstances(tmpl, instances);
  list.clear();
  EXPECT_TRUE(list.empty());
  EXPECT_EQ(list.segmentCount(), 0u);
  EXPECT_EQ(list.drawCount(), 0u);
  EXPECT_TRUE(list.instances().empty());
  list.addSegment(kA, kB, 1u);
  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].firstDraw, 0u);
}

// What fits in a layer

namespace {

constexpr OverlayLimits kRoomForAll{.segments = 1000, .draws = 1000, .commands = 100, .instances = 100};

OverlayTemplate recordSegments(OverlayList& list, int count)
{
  list.beginTemplate();
  for(int i = 0; i < count; ++i)
    list.addSegment(kA, kB, 0xFFFFFFFFu);
  return list.endTemplate();
}

}  // namespace

TEST(OverlayListFit, KeepsEverythingThatFits)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.addSegment(kA, kB, 1u);
  const OverlayTemplate                tmpl      = recordSegments(list, 3);
  const std::array<OverlayInstance, 4> instances = {};
  list.addInstances(tmpl, instances);

  const OverlayFit fit = fitOverlayList(list, kRoomForAll);
  EXPECT_EQ(fit.storedSegments, 5u);
  EXPECT_EQ(fit.commandCount, 2u);
  EXPECT_EQ(fit.instanceCount, 4u);
  EXPECT_EQ(fit.drawCount, 2u + 12u);
  EXPECT_EQ(fit.lastKept, 4u);
}

TEST(OverlayListFit, CutsAPlainCommandToTheDrawsThatRemain)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.addSegment(kA, kB, 1u);
  list.addSegment(kA, kB, 1u);
  list.setStyle(thick());
  for(int i = 0; i < 4; ++i)
    list.addSegment(kA, kB, 1u);

  OverlayLimits limits = kRoomForAll;
  limits.draws         = 5;
  const OverlayFit fit = fitOverlayList(list, limits);
  EXPECT_EQ(fit.commandCount, 2u);
  EXPECT_EQ(fit.lastKept, 2u);  // two of the four segments of the second command
  EXPECT_EQ(fit.drawCount, 5u);
}

TEST(OverlayListFit, CutsAnInstancedCommandToWholeCopiesAndDropsWhatFollows)
{
  OverlayList                           list;
  const OverlayTemplate                 tmpl      = recordSegments(list, 3);
  const std::array<OverlayInstance, 10> instances = {};
  list.addInstances(tmpl, instances);
  list.setStyle(thick());
  list.addSegment(kA, kB, 1u);  // a command after the cut one

  OverlayLimits limits = kRoomForAll;
  limits.draws         = 10;  // three copies of three segments, and one segment too few for a fourth copy
  const OverlayFit fit = fitOverlayList(list, limits);
  EXPECT_EQ(fit.commandCount, 1u);
  EXPECT_EQ(fit.lastKept, 3u);
  EXPECT_EQ(fit.instanceCount, 3u);
  EXPECT_EQ(fit.drawCount, 9u);
}

TEST(OverlayListFit, StopsAtTheInstanceLimit)
{
  OverlayList                           list;
  const OverlayTemplate                 tmpl      = recordSegments(list, 1);
  const std::array<OverlayInstance, 10> instances = {};
  list.addInstances(tmpl, instances);

  OverlayLimits limits = kRoomForAll;
  limits.instances     = 4;
  const OverlayFit fit = fitOverlayList(list, limits);
  EXPECT_EQ(fit.lastKept, 4u);
  EXPECT_EQ(fit.instanceCount, 4u);
  EXPECT_EQ(fit.drawCount, 4u);
}

TEST(OverlayListFit, DropsAnInstancedCommandWhoseTemplateIsNotAmongTheStoredSegments)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  const OverlayTemplate                tmpl      = recordSegments(list, 3);  // stored as segments 1 to 3
  const std::array<OverlayInstance, 2> instances = {};
  list.addInstances(tmpl, instances);

  OverlayLimits limits = kRoomForAll;
  limits.segments      = 3;  // the template's last segment is beyond
  const OverlayFit fit = fitOverlayList(list, limits);
  EXPECT_EQ(fit.storedSegments, 3u);
  EXPECT_EQ(fit.commandCount, 1u);  // only the plain segment
  EXPECT_EQ(fit.instanceCount, 0u);
  EXPECT_EQ(fit.drawCount, 1u);
}

TEST(OverlayListFit, StopsAtTheCommandLimit)
{
  OverlayList list;
  for(int i = 0; i < 5; ++i)  // five commands: the width differs from one to the next
  {
    OverlayStyle style;
    style.width = 1.0F + float(i);
    list.setStyle(style);
    list.addSegment(kA, kB, 1u);
  }
  OverlayLimits limits = kRoomForAll;
  limits.commands      = 3;
  const OverlayFit fit = fitOverlayList(list, limits);
  EXPECT_EQ(fit.commandCount, 3u);
  EXPECT_EQ(fit.drawCount, 3u);
}

TEST(OverlayListFit, AnEmptyListFitsAsNothing)
{
  const OverlayFit fit = fitOverlayList(OverlayList{}, kRoomForAll);
  EXPECT_EQ(fit.commandCount, 0u);
  EXPECT_EQ(fit.drawCount, 0u);
}

namespace {

// A 800x600 target looking down -z from the origin, with the Vulkan projection the application uses (y down).
OverlayView testView(float pixelScale = 1.0F)
{
  glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(60.0F), 800.0F / 600.0F, 0.1F, 100.0F);
  proj[1][1] *= -1.0F;
  return OverlayView::make(glm::mat4(1.0F), proj, glm::vec2(800.0F, 600.0F), pixelScale);
}

OverlayCommand commandOf(const OverlayAnchor& anchor)
{
  OverlayCommand command;
  command.anchor = anchor;
  return command;
}

}  // namespace

TEST(OverlayPlacement, AWorldSegmentLandsWhereItProjects)
{
  glm::vec2 a, b;
  ASSERT_TRUE(placeOverlaySegment(commandOf({}), glm::vec3(0, 0, -10), glm::vec3(0, 0, -20), testView(), a, b));
  EXPECT_NEAR(glm::distance(a, glm::vec2(400, 300)), 0.0F, 1e-3F);
  EXPECT_NEAR(glm::distance(b, glm::vec2(400, 300)), 0.0F, 1e-3F);
}

TEST(OverlayPlacement, AScreenAnchorOffsetsInPixelsAndTheDisplayScaleMultipliesThem)
{
  const OverlayCommand command = commandOf(OverlayAnchor::screen(glm::vec3(0, 0, -30)));
  glm::vec2            a, b;
  ASSERT_TRUE(placeOverlaySegment(command, glm::vec3(0), glm::vec3(10, 5, 0), testView(), a, b));
  EXPECT_NEAR(glm::distance(a, glm::vec2(400, 300)), 0.0F, 1e-3F);
  EXPECT_NEAR(glm::distance(b, glm::vec2(410, 305)), 0.0F, 1e-3F);  // right and down

  ASSERT_TRUE(placeOverlaySegment(command, glm::vec3(0), glm::vec3(10, 5, 0), testView(2.0F), a, b));
  EXPECT_NEAR(glm::distance(b, glm::vec2(420, 310)), 0.0F, 1e-3F);
}

TEST(OverlayPlacement, AScaledAnchorCoversTheSamePixelsAtAnyDistance)
{
  for(float distance : {5.0F, 50.0F})
  {
    SCOPED_TRACE(distance);
    const OverlayCommand command = commandOf(OverlayAnchor::scaled(glm::vec3(0, 0, -distance), glm::mat3(1.0F)));
    glm::vec2            a, b;
    ASSERT_TRUE(placeOverlaySegment(command, glm::vec3(0), glm::vec3(10, 0, 0), testView(), a, b));
    EXPECT_NEAR(glm::distance(a, b), 10.0F, 1e-2F);
    ASSERT_TRUE(placeOverlaySegment(command, glm::vec3(0), glm::vec3(10, 0, 0), testView(1.5F), a, b));
    EXPECT_NEAR(glm::distance(a, b), 15.0F, 1e-2F);
  }
}

TEST(OverlayPlacement, AScaledAnchorKeepsItsOrientationInTheWorld)
{
  // Axes turned a quarter around y: the shape's x points along the world's -z, away from the camera, so it shrinks
  // into the perspective instead of extending sideways.
  const glm::mat3      turned(glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), glm::vec3(1, 0, 0));
  const OverlayCommand command = commandOf(OverlayAnchor::scaled(glm::vec3(0, 0, -10), turned));
  glm::vec2            a, b;
  ASSERT_TRUE(placeOverlaySegment(command, glm::vec3(0), glm::vec3(10, 0, 0), testView(), a, b));
  EXPECT_NEAR(glm::distance(a, b), 0.0F, 1e-2F);  // straight away from the eye: a point on the screen
}

TEST(OverlayPlacement, AnAnchorNotInFrontOfTheCameraDrawsNothing)
{
  glm::vec2 a, b;
  EXPECT_FALSE(placeOverlaySegment(commandOf(OverlayAnchor::screen(glm::vec3(0, 0, 5))), glm::vec3(0),
                                   glm::vec3(1, 0, 0), testView(), a, b));
  EXPECT_FALSE(placeOverlaySegment(commandOf(OverlayAnchor::scaled(glm::vec3(0, 0, 5), glm::mat3(1.0F))), glm::vec3(0),
                                   glm::vec3(1, 0, 0), testView(), a, b));
}

TEST(OverlayPlacement, AWorldSegmentIsCutAtTheNearPlane)
{
  glm::vec2 a, b;
  // From well in front of the camera to behind it: the part behind is cut, what remains ends at the near plane
  ASSERT_TRUE(placeOverlaySegment(commandOf({}), glm::vec3(0, 0, -10), glm::vec3(0, 0, 10), testView(), a, b));
  EXPECT_NEAR(glm::distance(b, glm::vec2(400, 300)), 0.0F, 1e-3F);
  EXPECT_FALSE(placeOverlaySegment(commandOf({}), glm::vec3(0, 0, 1), glm::vec3(0, 0, 10), testView(), a, b));
}

TEST(OverlayPlacement, ASegmentOffTheViewAxisIsCutWhereItCrossesTheNearPlane)
{
  // The plane is 0.1 in front of the eye: the cut end is the point of the segment that lies in it, not a point
  // on the view axis (hundreds of pixels away)
  const OverlayView view = testView();
  glm::vec2         a, b;
  ASSERT_TRUE(placeOverlaySegment(commandOf({}), glm::vec3(0.05F, 0.03F, -10.0F), glm::vec3(0.05F, 0.03F, 10.0F), view, a, b));
  const glm::vec4 clip     = view.viewProj * glm::vec4(0.05F, 0.03F, -0.1F, 1.0F);
  const glm::vec2 expected = (glm::vec2(clip) / clip.w * 0.5F + 0.5F) * view.viewportSize;
  EXPECT_NEAR(glm::distance(b, expected), 0.0F, 0.05F);
  EXPECT_GT(glm::distance(b, glm::vec2(400, 300)), 100.0F);
}

//--------------------------------------------------------------------------------------------------
// Guards
//--------------------------------------------------------------------------------------------------

TEST(OverlayListGuards, ASpanOfTheListItselfCanBeAddedBack)
{
  OverlayList list;
  list.addSegment(kA, kB, 1u);
  list.addSegment(kB, kC, 2u);
  for(int i = 0; i < 6; ++i)  // doubles the list, so the vector moves each time it grows
    list.addSegments(list.vertices());

  ASSERT_EQ(list.segmentCount(), 2u * 64u);
  for(size_t i = 0; i < list.segmentCount(); ++i)
  {
    EXPECT_EQ(startOf(list, i), i % 2 == 0 ? kA : kB);
    EXPECT_EQ(endOf(list, i), i % 2 == 0 ? kB : kC);
  }
}

TEST(OverlayListGuards, EachListAndEachEditHasARevisionOfItsOwn)
{
  OverlayList a, b;
  EXPECT_NE(a.revision(), 0u);  // a copy that was never made is at 0
  EXPECT_NE(a.revision(), b.revision());

  const uint64_t before = a.revision();
  a.addSegment(kA, kB, 1u);
  EXPECT_NE(a.revision(), before);

  const uint64_t edited = a.revision();
  a                     = OverlayList();  // another list in its place never repeats a revision a copy holds
  EXPECT_NE(a.revision(), before);
  EXPECT_NE(a.revision(), edited);
}

TEST(OverlayListGuards, ATemplateThatIsNotInTheListDrawsNothing)
{
  OverlayList list;
  list.beginTemplate();
  list.addSegment(kA, kB, 1u);
  const OverlayTemplate tmpl = list.endTemplate();

  OverlayList           other;  // fewer segments than the template reaches
  const OverlayInstance one{};
  other.addInstances(tmpl, std::span<const OverlayInstance>(&one, 1));
  EXPECT_TRUE(other.empty());
  EXPECT_EQ(other.drawCount(), 0u);
}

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

// Shader interface for the overlay: world-space line segments and points drawn over the viewport.
// Shared between C++ and gizmo_overlay.slang

#pragma once

#ifdef __cplusplus
#include <glm/glm.hpp>
#include "nvshaders/slang_types.h"
namespace shaderio::overlay {
#endif

// One end of a line segment: a position and a packed 8-bit RGBA color (R in the low byte). Consecutive pairs of
// vertices are the segments of a list; a pair with equal positions is a point. What the position means depends on
// the placement of the command the segment belongs to.
struct Vertex
{
  float3 position;
  uint   color;
};

// How a command places its vertices (Command::placement)
static const uint kPlaceWorld  = 0u;  // positions are world space
static const uint kPlaceScreen = 1u;  // positions are pixel offsets (x right, y down) from the anchor's place on the screen
static const uint kPlaceScaled = 2u;  // positions are pixels at the anchor's distance, along the anchor's axes: the shape
                                      // keeps its size on the screen and its orientation in the world

// What the draw does with the segments of a command (Command::flags)
static const uint kFlagRoundCaps = 1u;  // segment ends are half discs (a point is always a disc)

// What the draw does (PushConstants::flags)
static const uint kPassHalo = 1u;  // draw the halos (the line's width plus haloWidth on each side, in haloColor), not the lines

// One copy of a template: where it goes, as the three rows of an affine matrix, and a color that multiplies the
// template's.
struct Instance
{
  float4 row0;
  float4 row1;
  float4 row2;
  uint   color;  // packed like Vertex::color
  uint   pad0;
  uint   pad1;
  uint   pad2;
};

// A run of drawn segments with one style and one placement: what the vertex shader looks up for a segment.
//
// The drawn segments are numbered in the order of the commands. A plain command draws segmentCount segments,
// starting at firstSegment in the vertex buffer. An instanced one (instanceCount > 0) draws the same segmentCount
// segments once per instance, each placed by its Instance before the anchor places the result: a template, drawn
// many times, stored once.
struct Command
{
  float3 anchor;  // placement screen / scaled: the world position the vertices are placed around
  uint   placement;
  float3 axisX;  // placement scaled: the anchor's axes in the world, which the vertex x, y, z follow
  float  width;  // the line's width, in pixels
  float3 axisY;
  float  haloWidth;  // pixels added on each side of the line in the halo pass
  float3 axisZ;
  float  hiddenAlpha;  // alpha factor where the scene depth is in front (0 hides the segment there)
  uint   haloColor;    // packed like Vertex::color
  uint   flags;
  uint   firstDraw;     // number of the command's first drawn segment; the commands are sorted by it
  uint   firstSegment;  // in the vertex buffer
  uint   segmentCount;  // per copy
  uint   firstInstance;
  uint   instanceCount;  // 0: a plain command
  uint   pad0;
};

struct PushConstants
{
  float4x4   viewProj;
  float2     viewportSize;
  float2     depthBufferSize;
  float      pixelScale;     // target pixels per pixel of a command's sizes: the display's scale (100% is 1)
  float      worldPerPixel;  // world size of a pixel at clip w = 1, which the scaled placement multiplies by w
  uint       flags;
  uint       commandCount;
  Vertex*    vertices;   // the segments of the layer, templates included
  Command*   commands;   // its commands, by first drawn segment
  Instance*  instances;  // the copies of its templates
};

#ifdef __cplusplus
static_assert(sizeof(Vertex) == 16 && sizeof(Instance) == 64 && sizeof(Command) == 96, "the buffers are read through these layouts");
static_assert(sizeof(PushConstants) <= 128, "push constants are limited to 128 bytes");
}  // namespace shaderio::overlay
#endif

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

//=============================================================================
// Overlay: line segments and points, placed, projected and widened on the GPU.
//
// One instance is one drawn segment, a screen-space quad of four vertices (a triangle strip) that the vertex shader
// builds from the two ends it reads by device address. The segment belongs to a command, found from its index,
// which says which stored segment it is (a command can draw a template once per copy), how its ends are placed (in
// the world, around a point of the screen, or around a point of the world at a constant size on the screen), how
// wide the line is and what its halo looks like. The fragment shader takes
// the distance to the segment in pixels, which gives the width, the anti-aliased edge, the round caps and the halo.
// Segments behind scene geometry stay visible at a fraction of their alpha (x-ray), so a volume that
// encloses geometry can be read from outside.
//
// Drawn twice: the halos of every command, then the lines, so that a halo never covers a line.
// The placement is repeated on the CPU, in gizmo_overlay_list.cpp (placeOverlaySegment), for picking.
//
// Output is premultiplied alpha.
//=============================================================================

#include "gizmo_overlay_shaderio.h.slang"

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D<float> sceneDepth;
[[vk::binding(1, 0)]]
SamplerState depthSampler;

struct OverlayVertexOutput
{
  float4                 position : SV_Position;
  nointerpolation float4 segment : TEXCOORD0;  // the ends in pixels: xy and zw
  nointerpolation float4 zw : TEXCOORD1;       // NDC depth at the ends, then clip w at the ends
  nointerpolation float4 color0 : TEXCOORD2;
  nointerpolation float4 color1 : TEXCOORD3;
  nointerpolation uint   command : TEXCOORD4;  // index of the segment's command
};

float4 unpackColor(uint c)
{
  return float4(float(c & 0xFFu), float((c >> 8) & 0xFFu), float((c >> 16) & 0xFFu), float(c >> 24)) / 255.0;
}

float2 toPixels(float4 clip)
{
  return (clip.xy / clip.w * 0.5 + 0.5) * pc.viewportSize;
}

// The last command that starts at or before the drawn segment `draw`: the commands are sorted by their first one.
uint findCommand(uint draw)
{
  uint low  = 0u;
  uint high = pc.commandCount;  // the answer is in [low, high)
  while(high - low > 1u)
  {
    uint mid = (low + high) / 2u;
    if(pc.commands[mid].firstDraw <= draw)
      low = mid;
    else
      high = mid;
  }
  return low;
}

float3 transformPoint(Instance i, float3 p)
{
  float4 p4 = float4(p, 1.0);
  return float3(dot(i.row0, p4), dot(i.row1, p4), dot(i.row2, p4));
}

// The clip-space ends of a segment as its command places them. False when there is nothing to draw: the anchor is
// not in front of the camera.
bool placeSegment(Command c, float3 a, float3 b, out float4 clipA, out float4 clipB)
{
  clipA = float4(0.0);
  clipB = float4(0.0);
  if(c.placement == kPlaceWorld)
  {
    clipA = mul(float4(a, 1.0), pc.viewProj);
    clipB = mul(float4(b, 1.0), pc.viewProj);
    return true;
  }

  float4 anchor = mul(float4(c.anchor, 1.0), pc.viewProj);
  if(anchor.z < 0.0 || anchor.w <= 0.0)
    return false;

  if(c.placement == kPlaceScreen)
  {
    // Offsets in pixels from where the anchor lands, at the anchor's depth
    float2 center = (anchor.xy / anchor.w * 0.5 + 0.5) * pc.viewportSize;
    float2 pa     = center + a.xy * pc.pixelScale;
    float2 pb     = center + b.xy * pc.pixelScale;
    clipA         = float4((pa / pc.viewportSize * 2.0 - 1.0) * anchor.w, anchor.z, anchor.w);
    clipB         = float4((pb / pc.viewportSize * 2.0 - 1.0) * anchor.w, anchor.z, anchor.w);
    return true;
  }

  // Scaled: the offsets are pixels at the anchor's distance, so the shape covers the same pixels wherever it is
  float k = pc.worldPerPixel * anchor.w * pc.pixelScale;
  clipA   = mul(float4(c.anchor + (c.axisX * a.x + c.axisY * a.y + c.axisZ * a.z) * k, 1.0), pc.viewProj);
  clipB   = mul(float4(c.anchor + (c.axisX * b.x + c.axisY * b.y + c.axisZ * b.z) * k, 1.0), pc.viewProj);
  return true;
}

// Half the width of what is drawn, in pixels: the line, or the line and its halo.
float halfWidth(Command c, bool halo)
{
  return 0.5 * c.width * pc.pixelScale + (halo ? c.haloWidth * pc.pixelScale : 0.0);
}

[shader("vertex")]
OverlayVertexOutput vertmain(uint vertexId: SV_VertexID, uint segmentId: SV_InstanceID)
{
  OverlayVertexOutput o = (OverlayVertexOutput)0;
  o.position            = float4(0.0, 0.0, 0.0, 0.0);  // outside the clip volume: the quad is dropped

  uint    commandId = findCommand(segmentId);
  Command command   = pc.commands[commandId];
  bool    halo      = (pc.flags & kPassHalo) != 0u;
  if(halo && (command.haloWidth <= 0.0 || (command.haloColor >> 24) == 0u))
    return o;  // this command has no halo

  // Which stored segment this is, and which copy of the template when the command has copies
  uint local = segmentId - command.firstDraw;
  uint copy  = 0u;
  if(command.instanceCount != 0u)
  {
    copy = local / command.segmentCount;
    local -= copy * command.segmentCount;
  }
  uint segment = command.firstSegment + local;

  Vertex v0     = pc.vertices[2 * segment];
  Vertex v1     = pc.vertices[2 * segment + 1];
  float3 p0     = v0.position;
  float3 p1     = v1.position;
  float4 color0 = unpackColor(v0.color);
  float4 color1 = unpackColor(v1.color);
  if(command.instanceCount != 0u)
  {
    Instance instance = pc.instances[command.firstInstance + copy];
    p0                = transformPoint(instance, p0);
    p1                = transformPoint(instance, p1);
    float4 tint       = unpackColor(instance.color);
    color0 *= tint;
    color1 *= tint;
  }

  float4 clip0, clip1;
  if(!placeSegment(command, p0, p1, clip0, clip1))
    return o;

  // Cut the segment at the near plane (clip z = 0); both ends behind it leave nothing to draw.
  if(clip0.z < 0.0 && clip1.z < 0.0)
    return o;
  if(clip0.z < 0.0)
  {
    float t = clip0.z / (clip0.z - clip1.z);
    clip0   = lerp(clip0, clip1, t);
    color0  = lerp(color0, color1, t);
  }
  else if(clip1.z < 0.0)
  {
    float t = clip1.z / (clip1.z - clip0.z);
    clip1   = lerp(clip1, clip0, t);
    color1  = lerp(color1, color0, t);
  }

  float2 s0 = toPixels(clip0);
  float2 s1 = toPixels(clip1);

  float2 d       = s1 - s0;
  float  len     = length(d);
  bool   isPoint = len < 1e-3;
  float2 dir     = isPoint ? float2(1.0, 0.0) : d / len;
  float2 nrm     = float2(-dir.y, dir.x);
  bool   rounded = isPoint || (command.flags & kFlagRoundCaps) != 0u;

  // The shape drawn is a capsule (or a rectangle) of this radius around the segment, plus a pixel to anti-alias.
  float across = halfWidth(command, halo) + 1.0;
  float beyond = rounded ? across : 1.0;

  bool   atEnd = (vertexId >> 1) != 0u;
  float  side  = ((vertexId & 1u) != 0u) ? 1.0 : -1.0;
  float2 pixel = (atEnd ? s1 + dir * beyond : s0 - dir * beyond) + nrm * (side * across);

  // The corners carry the depth of their end, which the rasterizer then interpolates across the quad.
  float2 ndc = pixel / pc.viewportSize * 2.0 - 1.0;
  o.position = float4(ndc, atEnd ? clip1.z / clip1.w : clip0.z / clip0.w, 1.0);
  o.segment  = float4(s0, s1);
  o.zw       = float4(clip0.z / clip0.w, clip1.z / clip1.w, clip0.w, clip1.w);
  o.color0   = color0;
  o.color1   = color1;
  o.command  = commandId;
  return o;
}

[shader("fragment")]
float4 fragmain(OverlayVertexOutput input) : SV_Target0
{
  Command command = pc.commands[input.command];
  float2  p       = input.position.xy;
  float2  s0      = input.segment.xy;
  float2  s1      = input.segment.zw;

  float2 d       = s1 - s0;
  float  len     = length(d);
  bool   isPoint = len < 1e-3;
  float2 dir     = isPoint ? float2(1.0, 0.0) : d / len;
  bool   rounded = isPoint || (command.flags & kFlagRoundCaps) != 0u;
  bool   halo    = (pc.flags & kPassHalo) != 0u;
  float  radius  = halfWidth(command, halo);

  // Signed distance in pixels from the edge of the capsule (round caps) or the rectangle (flat caps)
  float2 q      = p - 0.5 * (s0 + s1);
  float  along  = abs(dot(q, dir)) - 0.5 * len;
  float  across = abs(dot(q, float2(-dir.y, dir.x)));
  float  dist   = rounded ? length(float2(max(along, 0.0), across)) - radius : max(along, across - radius);
  float  alpha  = saturate(0.5 - dist);  // the anti-aliased edge: coverage over one pixel

  // Where this pixel is along the segment: in the plane of the screen, then in the world (perspective-correct)
  float t = isPoint ? 0.0 : saturate(dot(p - s0, dir) / len);
  float u = t * input.zw.z / ((1.0 - t) * input.zw.w + t * input.zw.z);

  float4 color = halo ? unpackColor(command.haloColor) : lerp(input.color0, input.color1, u);
  alpha *= color.a;

  float2 depthUV = p / pc.viewportSize * (pc.depthBufferSize / pc.viewportSize);
  float  depth   = lerp(input.zw.x, input.zw.y, t);
  if(depth > sceneDepth.SampleLevel(depthSampler, depthUV, 0))
    alpha *= command.hiddenAlpha;
  if(alpha <= 0.0)
    discard;
  return float4(color.rgb * alpha, alpha);
}

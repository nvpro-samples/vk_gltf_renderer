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

//--------------------------------------------------------------------------------------------------
// The glyphs of the lights and cameras, as a layer of the overlay.
//
// Every glyph is drawn around the node, in pixels of the 100% display scale, by anchored commands: the parts that
// face the viewer (the disc, the rings, the rays) are anchored on the screen, the parts that follow the node's
// orientation (the cone, the arrow, the frustum) are anchored in the world at a size that follows the camera. The GPU
// keeps both at the same number of pixels from any distance, so nothing here depends on the camera.
//
//   gather()   reads what the glyphs are made of from the scene: one Source per glyph.
//   build()    one Source into segments, one function per glyph: point, spot and directional light, camera.
//   update()   rebuilds the list when the sources changed. pick() tests the segments the overlay draws.
//
// The lights come from the scene's render lights, the active scene's lights with their world matrices
// already kept up to date; the cameras from the scene's usage index, those the active scene reaches. Both
// lists can be huge, so each is read only up to kMaxIconsPerKind entries per frame.
//--------------------------------------------------------------------------------------------------

#include "gizmo_node_icons.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <glm/gtc/constants.hpp>

#include "gltf_environment_sky.hpp"  // gltf_environment_sky::nodeLightIndex
#include "gltf_scene.hpp"

namespace {

// Glyph sizes in pixels at 100% display scale
constexpr float kDiscRadius   = 7.0F;   // the disc every light glyph is built around
constexpr float kRingRadius   = 13.0F;  // point light: the ring around the disc
constexpr float kRayInner     = 10.0F;  // directional light: rays start here...
constexpr float kRayOuter     = 15.0F;  // ...and end here
constexpr float kArrowLength  = 70.0F;  // directional light: the arrow along the light's direction
constexpr float kConeLength   = 60.0F;  // spot light: the cone's length
constexpr float kCameraLength = 60.0F;  // camera: the frustum's depth

constexpr int kRayCount    = 8;
constexpr int kCircleSides = 24;
constexpr int kConeEdges   = 4;  // spot cone: edges drawn from the apex to the base circle

constexpr float kMaxHalfAngle  = 1.2F;          // radians; keeps a very wide cone or field of view a drawable size
constexpr float kMinHalfAngle  = 0.01F;         // ...and a zero one from collapsing the glyph to dots
constexpr float kDefaultAspect = 16.0F / 9.0F;  // glTF leaves a perspective camera's aspect ratio optional

constexpr size_t kMaxIconsPerKind = 256;  // lights, and cameras, considered per frame

constexpr uint32_t rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a)
{
  return r | (g << 8) | (b << 16) | (a << 24);
}

// How a glyph is drawn: the selected one stands out, the others stay quiet. `line` is the style of its lines, with the
// dark outline under them that lets them read on any background.
struct Look
{
  OverlayStyle line;
  uint32_t     color = 0;
};
Look lookOf(bool selected)
{
  return selected ? Look{{.width = 1.5F, .haloWidth = 1.0F, .haloColor = rgba(0, 0, 0, 150)}, rgba(255, 160, 40, 255)} :
                    Look{{.width = 1.25F, .haloWidth = 0.875F, .haloColor = rgba(0, 0, 0, 130)}, rgba(225, 225, 225, 210)};
}

const glm::vec3 kOrigin(0.0F);
const glm::vec3 kX(1.0F, 0.0F, 0.0F);
const glm::vec3 kY(0.0F, 1.0F, 0.0F);
const glm::vec3 kForward(0.0F, 0.0F, -1.0F);  // glTF lights and cameras look down -z

// The glyphs' anchors: around where the node lands on the screen, and around the node with its own axes.
OverlayAnchor faceViewer(const NodeIcons::Source& source)
{
  return OverlayAnchor::screen(source.position);
}
OverlayAnchor followNode(const NodeIcons::Source& source)
{
  return OverlayAnchor::scaled(source.position, source.axes);
}

// The disc every light glyph is built around: filled with the light's color, inside a ring.
void addDisc(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  const auto  byte   = [](float x) { return static_cast<uint32_t>(std::lround(glm::clamp(x, 0.0F, 1.0F) * 255.0F)); };
  const float radius = kDiscRadius - 2.0F;  // a little inside the ring that outlines it
  list.setAnchor(faceViewer(source));
  list.setStyle({.width = 2.0F * radius, .haloWidth = 0.0F, .roundCaps = true});
  list.addPoint(kOrigin, rgba(byte(source.lightColor.x), byte(source.lightColor.y), byte(source.lightColor.z), 255));
  list.setStyle(look.line);
  list.addCircle(kOrigin, kX, kY, kDiscRadius, look.color, kCircleSides);
}

// Spot light: a cone from the light, opening by the light's real outer cone angle.
void addSpotCone(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  const float     radius = kConeLength * std::tan(std::clamp(source.coneAngle, kMinHalfAngle, kMaxHalfAngle));
  const glm::vec3 base   = kForward * kConeLength;
  list.setAnchor(followNode(source));
  list.addCircle(base, kX, kY, radius, look.color, kCircleSides);
  for(int i = 0; i < kConeEdges; ++i)
  {
    const float angle = glm::two_pi<float>() * float(i) / float(kConeEdges);
    list.addSegment(kOrigin, base + (kX * std::cos(angle) + kY * std::sin(angle)) * radius, look.color);
  }
}

// Directional light: rays around the disc, and an arrow along the direction the light travels.
void addDirectionalRays(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  list.setAnchor(faceViewer(source));
  for(int i = 0; i < kRayCount; ++i)
  {
    const float     angle = glm::two_pi<float>() * float(i) / float(kRayCount);
    const glm::vec3 dir   = kX * std::cos(angle) + kY * std::sin(angle);
    list.addSegment(dir * kRayInner, dir * kRayOuter, look.color);
  }
}
void addDirectionalArrow(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  list.setAnchor(followNode(source));
  list.addArrow({.from       = kForward * kRayOuter,
                 .to         = kForward * kArrowLength,
                 .sideA      = kX,
                 .sideB      = kY,
                 .headLength = 0.2F * kArrowLength,
                 .headWidth  = 0.1F * kArrowLength},
                look.color);
}

void addLight(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  addDisc(list, source, look);
  switch(source.light)
  {
    case NodeIcons::LightKind::ePoint:
      list.addCircle(kOrigin, kX, kY, kRingRadius, look.color, kCircleSides);
      break;
    case NodeIcons::LightKind::eSpot:
      addSpotCone(list, source, look);
      break;
    case NodeIcons::LightKind::eDirectional:
      addDirectionalRays(list, source, look);
      addDirectionalArrow(list, source, look);
      break;
    default:
      break;
  }
}

// Camera: the frustum the camera sees, closed by a rectangle, with a triangle above it for "up". A
// perspective camera widens from its position by its field of view; an orthographic one keeps its
// section, shown at a fixed size since its real size has no screen meaning.
void addCamera(OverlayList& list, const NodeIcons::Source& source, const Look& look)
{
  const float depth     = kCameraLength;
  float       nearHalfW = 0.0F, nearHalfH = 0.0F, farHalfW = 0.0F, farHalfH = 0.0F;
  const bool  isOrtho = source.camera == NodeIcons::CameraKind::eOrthographic;
  if(isOrtho)
  {
    farHalfH  = 0.3F * depth;
    farHalfW  = farHalfH * source.orthoRatio;
    nearHalfW = farHalfW;
    nearHalfH = farHalfH;
  }
  else
  {
    farHalfH = depth * std::tan(std::clamp(0.5F * source.yfov, kMinHalfAngle, kMaxHalfAngle));
    farHalfW = farHalfH * (source.aspect > 0.0F ? source.aspect : kDefaultAspect);
  }

  const auto      corner         = [](float distance, float x, float y) { return glm::vec3(x, y, -distance); };
  const glm::vec3 nearCorners[4] = {corner(0, -nearHalfW, -nearHalfH), corner(0, nearHalfW, -nearHalfH),
                                    corner(0, nearHalfW, nearHalfH), corner(0, -nearHalfW, nearHalfH)};
  const glm::vec3 farCorners[4]  = {corner(depth, -farHalfW, -farHalfH), corner(depth, farHalfW, -farHalfH),
                                    corner(depth, farHalfW, farHalfH), corner(depth, -farHalfW, farHalfH)};

  list.setAnchor(followNode(source));
  list.setStyle(look.line);
  if(isOrtho)  // a perspective camera's near rectangle is a point: its edges just meet there
    list.addPolyline(nearCorners, look.color, true);
  list.addPolyline(farCorners, look.color, true);
  for(int i = 0; i < 4; ++i)
    list.addSegment(nearCorners[i], farCorners[i], look.color);

  // The "up" triangle, above the far rectangle's top edge.
  const glm::vec3 apex = corner(depth, 0.0F, 1.5F * farHalfH);
  list.addSegment(corner(depth, -0.4F * farHalfW, farHalfH), apex, look.color);
  list.addSegment(corner(depth, 0.4F * farHalfW, farHalfH), apex, look.color);
}

// The segment a-b's distance from `p`, in pixels.
float distanceToSegment(const glm::vec2& p, const glm::vec2& a, const glm::vec2& b)
{
  const glm::vec2 ab = b - a;
  const float     t  = std::clamp(glm::dot(p - a, ab) / std::max(glm::dot(ab, ab), 1e-6F), 0.0F, 1.0F);
  return glm::distance(p, a + ab * t);
}

NodeIcons::LightKind lightKindOf(const std::string& type)
{
  if(type == "point")
    return NodeIcons::LightKind::ePoint;
  if(type == "spot")
    return NodeIcons::LightKind::eSpot;
  if(type == "directional")
    return NodeIcons::LightKind::eDirectional;
  return NodeIcons::LightKind::eOther;
}

// A node with the light and the camera it carries, each -1 when it carries none or the index is out of range, and the
// matrix that places it.
struct IconNode
{
  int       node     = -1;
  bool      selected = false;
  int       light    = -1;
  int       camera   = -1;
  glm::mat4 world{1.0F};
};

IconNode findIconNode(const tinygltf::Model& model, int node)
{
  IconNode icon{.node = node};
  if(node < 0 || node >= static_cast<int>(model.nodes.size()))
    return icon;
  const tinygltf::Node& gltfNode = model.nodes[static_cast<size_t>(node)];
  const int             light    = gltf_environment_sky::nodeLightIndex(gltfNode);
  if(light >= 0 && light < static_cast<int>(model.lights.size()))
    icon.light = light;
  if(gltfNode.camera >= 0 && gltfNode.camera < static_cast<int>(model.cameras.size()))
    icon.camera = gltfNode.camera;
  return icon;
}

float lightChannel(const tinygltf::Light& light, size_t i)
{
  return light.color.size() > i ? std::clamp(static_cast<float>(light.color[i]), 0.0F, 1.0F) : 1.0F;
}

void readLight(NodeIcons::Source& source, const tinygltf::Light& light)
{
  source.light      = lightKindOf(light.type);
  source.lightColor = {lightChannel(light, 0), lightChannel(light, 1), lightChannel(light, 2)};
  if(source.light == NodeIcons::LightKind::eSpot)
    source.coneAngle = static_cast<float>(light.spot.outerConeAngle);
}

void readCamera(NodeIcons::Source& source, const tinygltf::Camera& camera)
{
  if(camera.type == "orthographic")
  {
    source.camera     = NodeIcons::CameraKind::eOrthographic;
    const float ratio = camera.orthographic.ymag != 0.0 ?
                            static_cast<float>(std::abs(camera.orthographic.xmag / camera.orthographic.ymag)) :
                            0.0F;
    source.orthoRatio = ratio > 1e-3F ? ratio : 1.0F;  // a flat section would draw as dots
  }
  else
  {
    source.camera = NodeIcons::CameraKind::ePerspective;
    source.yfov   = static_cast<float>(camera.perspective.yfov);
    source.aspect = static_cast<float>(camera.perspective.aspectRatio);
  }
}

// Whether the three axes of a matrix have a length, so that they can orient a glyph. False for NaN as well.
bool hasAxes(const glm::mat4& world)
{
  for(int i = 0; i < 3; ++i)
  {
    const glm::vec3 axis(world[i]);
    if(!(glm::dot(axis, axis) >= 1e-12F))
      return false;
  }
  return true;
}

// Adds the source of a node's glyph. A glyph that points along the node's axes (the cone, the arrow, the frustum)
// needs them: without, it is left out. The disc of a point light faces the viewer whatever the matrix, so it is kept.
void appendSource(std::vector<NodeIcons::Source>& sources, const tinygltf::Model& model, const IconNode& icon)
{
  NodeIcons::Source source;
  source.node     = icon.node;
  source.selected = icon.selected;
  source.position = glm::vec3(icon.world[3]);
  if(icon.light >= 0)
    readLight(source, model.lights[static_cast<size_t>(icon.light)]);
  if(icon.camera >= 0)
    readCamera(source, model.cameras[static_cast<size_t>(icon.camera)]);

  if(hasAxes(icon.world))
    source.axes = glm::mat3(glm::normalize(glm::vec3(icon.world[0])), glm::normalize(glm::vec3(icon.world[1])),
                            glm::normalize(glm::vec3(icon.world[2])));
  else if(source.camera != NodeIcons::CameraKind::eNone || source.light == NodeIcons::LightKind::eSpot
          || source.light == NodeIcons::LightKind::eDirectional)
    return;
  sources.push_back(source);
}

}  // namespace

std::vector<NodeIcons::Source> NodeIcons::gather(const Request& request)
{
  std::vector<Source> sources;
  if(request.scene == nullptr)
    return sources;
  const nvvkgltf::Scene& scene = *request.scene;
  const tinygltf::Model& model = scene.getModel();

  if(request.showAll)
  {
    const std::vector<nvvkgltf::RenderLight>& lights     = scene.getRenderLights();
    const size_t                              lightCount = std::min(lights.size(), kMaxIconsPerKind);
    for(size_t i = 0; i < lightCount; ++i)
    {
      const nvvkgltf::RenderLight& light = lights[i];
      if(light.nodeID != request.selectedNode && light.light >= 0 && light.light < static_cast<int>(model.lights.size()))
        appendSource(sources, model, {.node = light.nodeID, .light = light.light, .world = light.worldMatrix});
    }
    const std::span<const int> cameraNodes = scene.getActiveCameraNodes();
    const size_t               cameraCount = std::min(cameraNodes.size(), kMaxIconsPerKind);
    for(size_t i = 0; i < cameraCount; ++i)
    {
      IconNode icon = findIconNode(model, cameraNodes[i]);
      if(icon.node == request.selectedNode || icon.camera < 0)
        continue;
      icon.light = -1;  // a light on the same node comes with the render lights
      icon.world = scene.computeNodeWorldMatrix(icon.node);
      appendSource(sources, model, icon);
    }
  }

  IconNode selected = findIconNode(model, request.selectedNode);
  if(selected.light >= 0 || selected.camera >= 0)
  {
    selected.selected = true;
    selected.world    = scene.computeNodeWorldMatrix(selected.node);
    appendSource(sources, model, selected);
  }
  return sources;
}

bool NodeIcons::update(OverlayList& list, std::span<const Source> sources)
{
  if(std::equal(sources.begin(), sources.end(), m_sources.begin(), m_sources.end()))
    return false;

  m_sources.assign(sources.begin(), sources.end());
  m_glyphs.clear();
  list.clear();
  for(size_t i = 0; i < m_sources.size(); ++i)
  {
    const Source&  source = m_sources[i];
    const Look     look   = lookOf(source.selected);
    const uint32_t first  = list.drawCount();
    if(source.light != LightKind::eNone)
      addLight(list, source, look);
    if(source.camera != CameraKind::eNone)
      addCamera(list, source, look);
    m_glyphs.push_back({source.node, first, list.drawCount() - first});
  }
  return true;
}

int NodeIcons::pick(const OverlayList& list, const OverlayView& view, const glm::vec2& point) const
{
  int   picked  = -1;
  float nearest = kPickDistance * view.pixelScale;
  for(size_t i = 0; i < m_glyphs.size(); ++i)
  {
    const Glyph& glyph = m_glyphs[i];
    for(uint32_t draw = glyph.firstDraw; draw < glyph.firstDraw + glyph.drawCount; ++draw)
    {
      const OverlayList::DrawnSegment segment = list.drawnSegment(draw);
      glm::vec2                       a, b;
      if(!placeOverlaySegment(*segment.command, segment.a, segment.b, view, a, b))
        continue;
      // From the edge of what is drawn, so a point inside the disc is at distance 0. The selected glyph comes
      // last, so on a tie it wins.
      const float distance = std::max(0.0F, distanceToSegment(point, a, b) - 0.5F * segment.command->style.width * view.pixelScale);
      if(distance <= nearest)
      {
        nearest = distance;
        picked  = glyph.node;
      }
    }
  }
  return picked;
}

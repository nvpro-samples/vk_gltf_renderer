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

// NodeIcons: the glyphs of lights and cameras as an overlay layer: what is gathered from a scene, when the list is
// rebuilt, and picking the glyph under a point.

#include <filesystem>
#include <fstream>
#include <string>

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include "gizmo_node_icons.hpp"
#include "gltf_scene.hpp"

namespace {

using Source = NodeIcons::Source;

Source pointLight(int node, const glm::vec3& position, bool selected = false)
{
  Source s;
  s.node     = node;
  s.selected = selected;
  s.position = position;
  s.light    = NodeIcons::LightKind::ePoint;
  return s;
}

Source camera(int node, const glm::vec3& position)
{
  Source s;
  s.node     = node;
  s.position = position;
  s.camera   = NodeIcons::CameraKind::ePerspective;
  s.yfov     = 0.8F;
  return s;
}

// An 800x600 target looking down -z from the origin, with the projection the application uses (y down).
OverlayView testView(float pixelScale = 1.0F)
{
  glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(60.0F), 800.0F / 600.0F, 0.1F, 100.0F);
  proj[1][1] *= -1.0F;
  return OverlayView::make(glm::mat4(1.0F), proj, glm::vec2(800.0F, 600.0F), pixelScale);
}

const glm::vec2 kCenter(400.0F, 300.0F);  // where a node on the view axis lands

int pickAt(const std::vector<Source>& sources, const glm::vec2& point, float pixelScale = 1.0F)
{
  NodeIcons   icons;
  OverlayList list;
  icons.update(list, sources);
  return icons.pick(list, testView(pixelScale), point);
}

}  // namespace

TEST(NodeIcons, TheListIsRebuiltOnlyWhenTheSourcesChange)
{
  NodeIcons           icons;
  OverlayList         list;
  std::vector<Source> sources = {pointLight(1, glm::vec3(0, 0, -10))};

  EXPECT_TRUE(icons.update(list, sources));
  const uint64_t built = list.revision();
  EXPECT_FALSE(list.empty());

  EXPECT_FALSE(icons.update(list, sources));  // the same sources: the list, and so its GPU copies, stay
  EXPECT_EQ(list.revision(), built);

  sources[0].lightColor = glm::vec3(1.0F, 0.5F, 0.0F);
  EXPECT_TRUE(icons.update(list, sources));
  EXPECT_NE(list.revision(), built);

  sources.push_back(camera(2, glm::vec3(1, 0, -10)));
  EXPECT_TRUE(icons.update(list, sources));

  EXPECT_TRUE(icons.update(list, std::vector<Source>{}));  // nothing to show any more
  EXPECT_TRUE(list.empty());
}

TEST(NodeIcons, TheGlyphsFaceTheViewerOrFollowTheNode)
{
  NodeIcons   icons;
  OverlayList list;
  Source      spot = pointLight(1, glm::vec3(0, 0, -10));
  spot.light       = NodeIcons::LightKind::eSpot;
  spot.coneAngle   = 0.5F;
  icons.update(list, std::vector<Source>{spot});

  size_t screen = 0, scaled = 0;
  for(const OverlayCommand& command : list.commands())
  {
    EXPECT_EQ(command.anchor.position, spot.position);  // every part is around the node
    screen += command.anchor.placement == OverlayPlacement::eScreen;
    scaled += command.anchor.placement == OverlayPlacement::eScaled;
  }
  EXPECT_GT(screen, 0u);  // the disc and its outline
  EXPECT_GT(scaled, 0u);  // the cone
}

TEST(NodeIcons, NoGlyphDrawsAPointByMistake)
{
  // Only the disc of a light is a point; a zero-length segment anywhere else would draw as a dot
  for(const Source& source : {camera(1, glm::vec3(0, 0, -10)),
                              [] {
                                Source s     = camera(2, glm::vec3(0, 0, -10));
                                s.camera     = NodeIcons::CameraKind::eOrthographic;
                                s.orthoRatio = 1.5F;
                                return s;
                              }(),
                              [] {
                                Source s = camera(3, glm::vec3(0, 0, -10));
                                s.yfov   = 0.0F;  // a camera that says nothing about its field of view
                                return s;
                              }()})
  {
    NodeIcons   icons;
    OverlayList list;
    icons.update(list, std::vector<Source>{source});
    ASSERT_FALSE(list.empty());
    const auto v = list.vertices();
    for(size_t i = 0; i + 1 < v.size(); i += 2)
      EXPECT_GT(glm::distance(v[i].position, v[i + 1].position), 1e-3F) << "segment " << i / 2;
  }
}

TEST(NodeIcons, PickingFindsTheGlyphUnderThePoint)
{
  const std::vector<Source> sources = {pointLight(7, glm::vec3(0, 0, -10))};
  EXPECT_EQ(pickAt(sources, kCenter), 7);                            // on the disc
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(7.0F, 0.0F)), 7);    // on the circle around it
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(0.0F, -17.0F)), 7);  // near the outer ring (13) of a point light
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(25.0F, 0.0F)), -1);  // beyond it
  EXPECT_EQ(pickAt(sources, glm::vec2(700.0F, 100.0F)), -1);
}

TEST(NodeIcons, ThePickingSizeDoesNotDependOnTheDistance)
{
  for(float distance : {5.0F, 50.0F, 90.0F})
  {
    SCOPED_TRACE(distance);
    const std::vector<Source> sources = {pointLight(7, glm::vec3(0, 0, -distance))};
    EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(13.0F, 0.0F)), 7);
    EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(25.0F, 0.0F)), -1);
  }
}

TEST(NodeIcons, TheDisplayScaleGrowsTheGlyphAndItsPicking)
{
  const std::vector<Source> sources = {pointLight(7, glm::vec3(0, 0, -10))};
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(30.0F, 0.0F), 1.0F), -1);
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(30.0F, 0.0F), 2.0F), 7);  // the ring of a point light, 26 px out
}

TEST(NodeIcons, AGlyphBehindTheCameraIsNotPicked)
{
  EXPECT_EQ(pickAt({pointLight(7, glm::vec3(0, 0, 10))}, kCenter), -1);
}

TEST(NodeIcons, TheSelectedGlyphWinsATie)
{
  // Two lights at the same place: the selected one is last in the list, so it takes the click
  const std::vector<Source> sources = {pointLight(1, glm::vec3(0, 0, -10)), pointLight(2, glm::vec3(0, 0, -10), true)};
  EXPECT_EQ(pickAt(sources, kCenter), 2);
}

TEST(NodeIcons, ACameraIsPickedOnItsFrustum)
{
  const std::vector<Source> sources = {camera(4, glm::vec3(0, 0, -10))};
  // The top edge of the far rectangle: 60 px deep and 60 * tan(0.4) = 25 px up in the frustum's own size, which
  // perspective shortens to 22.7 px on the screen, where the far end is further from the eye
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(0.0F, -22.7F)), 4);
  EXPECT_EQ(pickAt(sources, kCenter + glm::vec2(0.0F, 60.0F)), -1);
}

//--------------------------------------------------------------------------------------------------
// What is gathered from a scene
//--------------------------------------------------------------------------------------------------

class NodeIconsSceneTest : public ::testing::Test
{
protected:
  // Three lights, a camera and a mesh node, in one scene
  void SetUp() override
  {
    // A directory per test: tests that run at the same time must not write the same file
    const std::filesystem::path dir =
        std::filesystem::path(::testing::TempDir())
        / (std::string("node_icons_") + ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::create_directories(dir);
    m_path = dir / "icons.gltf";
    std::ofstream(m_path) << R"({
      "asset": {"version": "2.0"},
      "scene": 0,
      "scenes": [{"nodes": [0, 1, 2, 3]}],
      "extensionsUsed": ["KHR_lights_punctual"],
      "extensions": {"KHR_lights_punctual": {"lights": [
        {"type": "point", "color": [1.0, 0.5, 0.25]},
        {"type": "spot", "spot": {"outerConeAngle": 0.5}},
        {"type": "directional"}]}},
      "cameras": [{"type": "perspective", "perspective": {"yfov": 0.8, "znear": 0.1, "aspectRatio": 1.5}}],
      "nodes": [
        {"translation": [0, 0, -10], "extensions": {"KHR_lights_punctual": {"light": 0}}},
        {"translation": [1, 0, -10], "extensions": {"KHR_lights_punctual": {"light": 1}}},
        {"translation": [2, 0, -10], "extensions": {"KHR_lights_punctual": {"light": 2}}},
        {"translation": [3, 4, 5], "camera": 0}
      ]
    })";
    ASSERT_TRUE(m_scene.load(m_path));
  }

  nvvkgltf::Scene       m_scene;
  std::filesystem::path m_path;
};

TEST_F(NodeIconsSceneTest, NothingIsGatheredWithoutASceneOrASelectionOrShowAll)
{
  EXPECT_TRUE(NodeIcons::gather({}).empty());
  EXPECT_TRUE(NodeIcons::gather({.scene = &m_scene}).empty());
}

TEST_F(NodeIconsSceneTest, TheSelectedNodeIsGatheredAlone)
{
  const std::vector<Source> sources = NodeIcons::gather({.scene = &m_scene, .selectedNode = 1});
  ASSERT_EQ(sources.size(), 1u);
  EXPECT_EQ(sources[0].node, 1);
  EXPECT_TRUE(sources[0].selected);
  EXPECT_EQ(sources[0].light, NodeIcons::LightKind::eSpot);
  EXPECT_FLOAT_EQ(sources[0].coneAngle, 0.5F);
  EXPECT_EQ(sources[0].position, glm::vec3(1, 0, -10));
}

TEST_F(NodeIconsSceneTest, ShowAllGathersEveryLightAndCameraWithTheSelectedOneLast)
{
  const std::vector<Source> sources = NodeIcons::gather({.scene = &m_scene, .selectedNode = 0, .showAll = true});
  ASSERT_EQ(sources.size(), 4u);  // three lights and the camera, the selected one once
  EXPECT_EQ(sources.back().node, 0);
  EXPECT_TRUE(sources.back().selected);
  EXPECT_EQ(sources.back().light, NodeIcons::LightKind::ePoint);
  EXPECT_EQ(sources.back().lightColor, glm::vec3(1.0F, 0.5F, 0.25F));

  int cameras = 0;
  for(const Source& s : sources)
  {
    if(s.camera == NodeIcons::CameraKind::ePerspective)
    {
      ++cameras;
      EXPECT_EQ(s.node, 3);
      EXPECT_FLOAT_EQ(s.yfov, 0.8F);
      EXPECT_FLOAT_EQ(s.aspect, 1.5F);
      EXPECT_EQ(s.position, glm::vec3(3, 4, 5));
    }
  }
  EXPECT_EQ(cameras, 1);
}

TEST_F(NodeIconsSceneTest, ANodeWithoutAxesKeepsOnlyTheGlyphsThatDoNotNeedThem)
{
  // A point and a spot light at zero scale: nothing to orient a cone by, but a disc faces the viewer
  const std::filesystem::path path = m_path.parent_path() / "no_axes.gltf";
  std::ofstream(path) << R"({
    "asset": {"version": "2.0"},
    "scene": 0,
    "scenes": [{"nodes": [0, 1]}],
    "extensionsUsed": ["KHR_lights_punctual"],
    "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point"}, {"type": "spot", "spot": {"outerConeAngle": 0.5}}]}},
    "nodes": [
      {"translation": [1, 2, 3], "scale": [0, 0, 0], "extensions": {"KHR_lights_punctual": {"light": 0}}},
      {"scale": [0, 0, 0], "extensions": {"KHR_lights_punctual": {"light": 1}}}
    ]
  })";
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(path));

  const std::vector<Source> point = NodeIcons::gather({.scene = &scene, .selectedNode = 0});
  ASSERT_EQ(point.size(), 1u);
  EXPECT_EQ(point[0].light, NodeIcons::LightKind::ePoint);
  EXPECT_EQ(point[0].position, glm::vec3(1, 2, 3));
  EXPECT_EQ(point[0].axes, glm::mat3(1.0F));
  EXPECT_TRUE(NodeIcons::gather({.scene = &scene, .selectedNode = 1}).empty());
}

TEST_F(NodeIconsSceneTest, EditingALightChangesItsSource)
{
  const std::vector<Source> before = NodeIcons::gather({.scene = &m_scene, .selectedNode = 0});
  EXPECT_EQ(before, NodeIcons::gather({.scene = &m_scene, .selectedNode = 0}));  // gathering again changes nothing

  m_scene.getModel().lights[0].color = {0.0, 1.0, 0.0};  // what the inspector does, with no revision to bump
  const std::vector<Source> after    = NodeIcons::gather({.scene = &m_scene, .selectedNode = 0});
  EXPECT_NE(before, after);
  EXPECT_EQ(after[0].lightColor, glm::vec3(0.0F, 1.0F, 0.0F));
}

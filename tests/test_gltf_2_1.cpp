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

// glTF 2.1 conformance against the fixtures that tests/gltf_2_1/generate_fixtures.py writes into the
// build tree (see tests/CMakeLists.txt).
// Each test names the GitLab issue it covers; docs/gltf_2_1.md tracks overall status.

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <fmt/format.h>

#include <gtest/gtest.h>

#include "asset_thumbnail.hpp"
#include "gltf_bounding_volume_lines.hpp"
#include "gltf_bounding_volumes.hpp"
#include "gltf_image_loader.hpp"
#include "gltf_scene.hpp"
#include "gltf_scene_loading.hpp"
#include "gltf_scene_animation.hpp"
#include "gltf_scene_editor.hpp"
#include "gltf_version.hpp"
#include "undo_redo.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "tinygltf_utils.hpp"

namespace {

const std::filesystem::path kFixtures = GLTF_2_1_FIXTURES_DIR;

TEST(ImageSearch, MissingCandidatesDoNotLog)
{
  size_t                             messages = 0;
  nvutils::Logger&                   logger   = nvutils::Logger::getInstance();
  const nvutils::Logger::LogObserver observer =
      logger.addLogObserver([&messages](nvutils::Logger::LogLevel, const std::string&) { ++messages; });
  const std::filesystem::path found = nvvkgltf::detail::findImageFile("missing-texture.ktx2", {kFixtures / "absent"});
  logger.removeLogObserver(observer);
  EXPECT_TRUE(found.empty());
  EXPECT_EQ(messages, 0u);
}

// A per-test scratch folder, removed on teardown.
class Gltf21Test : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if(!std::filesystem::exists(kFixtures / ".generated"))
      GTEST_SKIP() << "glTF 2.1 fixtures not generated (needs Python 3 at configure time): " << kFixtures.string();
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    m_tempDir                       = std::filesystem::temp_directory_path() / "gltf_2_1_tests"
                / (std::string(info->test_suite_name()) + "_" + info->name());
    std::filesystem::remove_all(m_tempDir);
    std::filesystem::create_directories(m_tempDir);
  }
  void TearDown() override
  {
    if(!m_tempDir.empty())
      std::filesystem::remove_all(m_tempDir);
  }

  std::filesystem::path m_tempDir{};
};

TEST_F(Gltf21Test, ImageSearchDeduplicatesFoldersAndPreservesFallbacks)
{
  std::filesystem::create_directories(m_tempDir / "meshes");
  for(const char* name : {"a.gltf", "b.gltf"})
    std::ofstream(m_tempDir / "meshes" / name) << R"({"asset":{"version":"2.0"},
      "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{}],
      "images":[{"uri":"missing.ktx2"},{"uri":"fallback.ktx2"}]})";
  std::ofstream(m_tempDir / "meshes" / "fallback.png") << "path resolution only";
  std::ofstream(m_tempDir / "owner.gltf") << R"({"asset":{"version":"2.1"},
    "scene":0,"scenes":[{"nodes":[0,1]}],"nodes":[{"externalAsset":0},{"externalAsset":1}],
    "files":[{"uri":"meshes/a.gltf","mimeType":"model/gltf+json"},
             {"uri":"meshes/b.gltf","mimeType":"model/gltf+json"}],
    "externalAssets":[{"file":0},{"file":1}]})";
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "owner.gltf"));
  EXPECT_EQ(scene.getImageSearchPaths().size(), 2u);
  size_t missing = 0, fallback = 0;
  for(size_t i = 0; i < scene.getModel().images.size(); i++)
  {
    const tinygltf::Image& image = scene.getModel().images[i];
    if(image.uri.ends_with("missing.ktx2"))
      ++missing;
    if(image.uri.ends_with("fallback.png"))
      ++fallback;
  }
  EXPECT_EQ(missing, 2u);
  EXPECT_EQ(fallback, 2u);
}

// Plain tinygltf load, without the Scene's external-asset resolution: what is actually on disk.
tinygltf::Model readRaw(const std::filesystem::path& file)
{
  tinygltf::TinyGLTF loader;
  tinygltf::Model    model;
  std::string        err, warn;
  const std::string  fileUtf8 = nvutils::utf8FromPath(file);
  const bool         ok       = file.extension() == ".glb" ? loader.LoadBinaryFromFile(&model, &err, &warn, fileUtf8) :
                                                             loader.LoadASCIIFromFile(&model, &err, &warn, fileUtf8);
  EXPECT_TRUE(ok) << fileUtf8 << ": " << err;
  return model;
}

int countExternalAssetNodes(const tinygltf::Model& model)
{
  int count = 0;
  for(size_t i = 0; i < model.nodes.size(); i++)
    count += model.nodes[i].externalAsset >= 0 ? 1 : 0;
  return count;
}

//--------------------------------------------------------------------------------------------------
// Core properties (#26, #32, #36, #37, #38)
//--------------------------------------------------------------------------------------------------

// Every 2.1 core property in core_properties.gltf, checked on a loaded model.
void expectCoreProperties(const tinygltf::Model& model)
{
  EXPECT_EQ(model.asset.version, "2.1");

  // #38 thumbnail: an image referenced only by asset.thumbnail.
  ASSERT_GE(model.asset.thumbnail, 0);
  ASSERT_LT(model.asset.thumbnail, static_cast<int>(model.images.size()));

  // #36 shapes: one of each type, in order.
  ASSERT_EQ(model.shapes.size(), 8u);
  EXPECT_EQ(model.shapes[0].type, "box");
  EXPECT_EQ(model.shapes[0].box.size, (std::vector<double>{2.0, 2.0, 1.0}));
  EXPECT_EQ(model.shapes[1].type, "sphere");
  EXPECT_DOUBLE_EQ(model.shapes[1].sphere.radius, 0.75);
  EXPECT_EQ(model.shapes[2].type, "capsule");
  EXPECT_DOUBLE_EQ(model.shapes[2].capsule.radiusBottom, 0.5);
  EXPECT_EQ(model.shapes[3].type, "cylinder");
  EXPECT_EQ(model.shapes[4].type, "plane");
  EXPECT_DOUBLE_EQ(model.shapes[4].plane.sizeX, 4.0);
  EXPECT_EQ(model.shapes[5].type, "convexMesh");
  EXPECT_EQ(model.shapes[5].name, "hull");
  EXPECT_EQ(model.shapes[5].convexMesh.mesh, 0);
  EXPECT_EQ(model.shapes[6].type, "mesh");
  EXPECT_EQ(model.shapes[6].mesh.mesh, 0);
  EXPECT_EQ(model.shapes[7].type, "plane");
  EXPECT_LT(model.shapes[7].plane.sizeX, 0.0);  // no size: infinite
  EXPECT_LT(model.shapes[7].plane.sizeZ, 0.0);

  // #37 bounding volumes, on the two-level hierarchy. Scene::load adds no camera
  // node when the file has none.
  ASSERT_GE(model.nodes.size(), 2u);
  EXPECT_EQ(model.nodes[0].boundingVolume.shape, 0);
  EXPECT_EQ(model.nodes[0].boundingVolume.translation, (std::vector<double>{0.5, 0.0, 0.0}));
  EXPECT_EQ(model.nodes[1].boundingVolume.shape, 1);
  ASSERT_EQ(model.meshes.size(), 1u);
  ASSERT_EQ(model.materials.size(), 1u);
  ASSERT_EQ(model.scenes.size(), 1u);

  // uniqueIds (Khronos PR 2717): the map keeps every UID and its pointer.
  ASSERT_EQ(model.uniqueIds.size(), 2u);
  EXPECT_EQ(model.uniqueIds[0].first, "rootNode");
  EXPECT_EQ(model.uniqueIds[0].second.pointer, "/nodes/0");
  EXPECT_EQ(model.uniqueIds[1].first, "quadMaterial");
  EXPECT_EQ(model.uniqueIds[1].second.pointer, "/materials/0");
}

TEST_F(Gltf21Test, CoreProperties_Load)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  expectCoreProperties(scene.getModel());
}

// Load -> save -> reload keeps every 2.1 core property, in both container formats.
TEST_F(Gltf21Test, CoreProperties_RoundTrip)
{
  for(const char* name : {"core_properties.gltf", "core_properties.glb"})
  {
    SCOPED_TRACE(name);
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
    const std::filesystem::path saved = m_tempDir / name;
    ASSERT_TRUE(scene.save(saved));
    expectCoreProperties(readRaw(saved));
  }
}

//--------------------------------------------------------------------------------------------------
// node.visible (Khronos MR 19)
//--------------------------------------------------------------------------------------------------

// Whether the render node drawn for glTF node `nodeIndex` is visible.
bool drawnVisible(const nvvkgltf::Scene& scene, int nodeIndex)
{
  for(const nvvkgltf::RenderNode& rn : scene.getRenderNodes())
    if(rn.refNodeID == nodeIndex)
      return rn.visible;
  ADD_FAILURE() << "node " << nodeIndex << " has no render node";
  return true;
}

// The core property loads, hides the node's render node, and survives a save as glTF 2.1.
TEST_F(Gltf21Test, NodeVisible_CoreRoundTrip)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "node_visibility/core.gltf"));
  EXPECT_TRUE(scene.getModel().nodes[0].visible);
  EXPECT_FALSE(scene.getModel().nodes[1].visible);
  EXPECT_TRUE(drawnVisible(scene, 0));
  EXPECT_FALSE(drawnVisible(scene, 1));

  const std::filesystem::path saved = m_tempDir / "core.gltf";
  ASSERT_TRUE(scene.save(saved));
  const tinygltf::Model raw = readRaw(saved);
  EXPECT_EQ(raw.asset.version, "2.1");
  EXPECT_TRUE(raw.nodes[0].visible);
  EXPECT_FALSE(raw.nodes[1].visible);
}

// A 2.0 file with KHR_node_visibility becomes the core property: no extension in memory, and the
// save is 2.1 with `visible` and no extension.
TEST_F(Gltf21Test, NodeVisible_LegacyExtensionIsPromoted)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "node_visibility/legacy.gltf"));
  const tinygltf::Model& model = scene.getModel();
  EXPECT_FALSE(model.nodes[1].visible);
  EXPECT_FALSE(model.nodes[1].extensions.contains(KHR_NODE_VISIBILITY_EXTENSION_NAME));
  EXPECT_EQ(std::count(model.extensionsUsed.begin(), model.extensionsUsed.end(), KHR_NODE_VISIBILITY_EXTENSION_NAME), 0);
  EXPECT_FALSE(drawnVisible(scene, 1));

  const std::filesystem::path saved = m_tempDir / "legacy.gltf";
  ASSERT_TRUE(scene.save(saved));
  const tinygltf::Model raw = readRaw(saved);
  EXPECT_EQ(raw.asset.version, "2.1");
  EXPECT_FALSE(raw.nodes[1].visible);
  EXPECT_FALSE(raw.nodes[1].extensions.contains(KHR_NODE_VISIBILITY_EXTENSION_NAME));
  EXPECT_EQ(std::count(raw.extensionsUsed.begin(), raw.extensionsUsed.end(), KHR_NODE_VISIBILITY_EXTENSION_NAME), 0);
}

// A save that would change the version reports it instead of writing, so the UI can ask first; the
// same save without the question writes the file.
TEST_F(Gltf21Test, Save_ReportsAVersionChangeBeforeWriting)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "node_visibility/legacy.gltf"));
  const std::filesystem::path saved = m_tempDir / "ask.gltf";

  nvvkgltf::SaveVersionChange change;
  EXPECT_FALSE(scene.save(saved, false, &change));
  EXPECT_EQ(change.from, "2.0");
  EXPECT_EQ(change.to, "2.1");
  EXPECT_EQ(change.feature, "node.visible");
  EXPECT_FALSE(std::filesystem::exists(saved));

  EXPECT_TRUE(scene.save(saved));
  EXPECT_TRUE(std::filesystem::exists(saved));
}

// PROVISIONAL(Khronos MR 19): with both present the extension wins, so a 2.0 reader shows the same
// thing: extension true + core false is shown, extension false + core true is hidden.
TEST_F(Gltf21Test, NodeVisible_ExtensionOverridesCore)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "node_visibility/override.gltf"));
  EXPECT_FALSE(scene.getModel().nodes[0].visible);
  EXPECT_TRUE(scene.getModel().nodes[1].visible);
  EXPECT_FALSE(drawnVisible(scene, 0));
  EXPECT_TRUE(drawnVisible(scene, 1));
}

// The `visible` animation path (STEP, keys at 0/1/2 = shown/hidden/shown) reaches the render node.
TEST_F(Gltf21Test, NodeVisible_AnimationPath)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "node_visibility/animated.gltf"));
  ASSERT_EQ(scene.animation().getNumAnimations(), 1);
  for(const auto& [time, expected] : {std::pair{0.5f, true}, std::pair{1.5f, false}, std::pair{0.5f, true}})
  {
    scene.animation().getAnimationInfo(0).currentTime = time;
    ASSERT_TRUE(scene.animation().updateAnimation(0));
    EXPECT_EQ(scene.getModel().nodes[1].visible, expected) << "t=" << time;
    EXPECT_EQ(drawnVisible(scene, 1), expected) << "t=" << time;
  }
}

//--------------------------------------------------------------------------------------------------
// External assets (#33)
//--------------------------------------------------------------------------------------------------

// root.gltf: parts/part.gltf instanced three times, plus parts/nested.gltf -> parts/leaf/leaf.gltf.
constexpr size_t kRootRenderNodes      = 4;  // three part quads + one leaf quad
constexpr size_t kRootRenderPrimitives = 2;  // part geometry is shared by its three instances

TEST_F(Gltf21Test, ExternalAssets_InstancesShareGeometry)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "external/root.gltf"));
  ASSERT_TRUE(scene.valid());
  EXPECT_TRUE(scene.hasExternalAssets());

  // The nested reference resolved relative to parts/, not to the root: the leaf quad is there.
  EXPECT_EQ(scene.getRenderNodes().size(), kRootRenderNodes);
  // One RenderPrimitive (one BLAS) per unique geometry, however many instances.
  EXPECT_EQ(scene.getRenderPrimitives().size(), kRootRenderPrimitives);

  // The four instance nodes stay editable. The part is static, so its three placements draw it as
  // instance sets, without nodes; nested.gltf places a file itself, so it is copied as read-only nodes.
  const tinygltf::Model& model = scene.getModel();
  for(int i = 0; i < 4; ++i)
  {
    EXPECT_TRUE(scene.isExternalAssetInstance(i)) << "node " << i;
    EXPECT_FALSE(scene.isNodeReadOnly(i)) << "node " << i;
    EXPECT_EQ(scene.getInstanceSet(i) != nullptr, i < 3) << "node " << i;
    const std::vector<int>& children = model.nodes[i].children;
    EXPECT_EQ(children.empty(), i < 3) << "node " << i;
    for(size_t c = 0; c < children.size(); c++)
      EXPECT_TRUE(scene.isNodeReadOnly(children[c])) << "child " << children[c] << " of node " << i;
  }
}

// Default save re-externalizes: the written file holds the references, not the merged content.
TEST_F(Gltf21Test, ExternalAssets_SaveKeepsReferences)
{
  // Save next to the referenced files: saving elsewhere does not relocate them (docs/external_assets.md).
  std::filesystem::copy(kFixtures / "external", m_tempDir, std::filesystem::copy_options::recursive);
  const std::filesystem::path saved = m_tempDir / "root_saved.gltf";
  {
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(m_tempDir / "root.gltf"));
    ASSERT_TRUE(scene.save(saved));
  }

  const tinygltf::Model raw = readRaw(saved);
  EXPECT_EQ(raw.files.size(), 2u);
  EXPECT_EQ(raw.externalAssets.size(), 2u);
  EXPECT_EQ(countExternalAssetNodes(raw), 4);
  EXPECT_TRUE(raw.meshes.empty());
  for(size_t i = 0; i < raw.nodes.size(); i++)
    EXPECT_FALSE(raw.nodes[i].extras.Has(nvvkgltf::Scene::kExternalAssetContentKey)) << raw.nodes[i].name;

  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  EXPECT_EQ(reloaded.getRenderNodes().size(), kRootRenderNodes);
  EXPECT_EQ(reloaded.getRenderPrimitives().size(), kRootRenderPrimitives);
}

// Self-contained save flattens: no references left, same content.
TEST_F(Gltf21Test, ExternalAssets_SaveFlattened)
{
  const std::filesystem::path saved = m_tempDir / "root_flat.gltf";
  {
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(kFixtures / "external/root.gltf"));
    ASSERT_TRUE(scene.save(saved, /*selfContained=*/true));
  }

  const tinygltf::Model raw = readRaw(saved);
  EXPECT_TRUE(raw.externalAssets.empty());
  EXPECT_EQ(countExternalAssetNodes(raw), 0);

  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  EXPECT_FALSE(reloaded.hasExternalAssets());
  EXPECT_EQ(reloaded.getRenderNodes().size(), kRootRenderNodes);
}

// cycle_a.gltf <-> cycle_b.gltf: the back-edge is skipped, loading terminates, both quads remain.
TEST_F(Gltf21Test, ExternalAssets_CycleIsSkipped)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "external/cycle_a.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 2u);
}

// The image each texture of shared_images/root.gltf reads, by texture name (MSFT_texture_dds
// "b_dds" through its extension source).
std::map<std::string, int> textureImages(const tinygltf::Model& model)
{
  std::map<std::string, int> images;
  for(const tinygltf::Texture& texture : model.textures)
    images[texture.name] = tinygltf::utils::getTextureImageIndex(texture);
  return images;
}

// Files reading the same image file share one scene image; a data: image and another file with the
// same relative name do not.
void expectSharedImages(const tinygltf::Model& model)
{
  EXPECT_EQ(model.images.size(), 3u);
  ASSERT_EQ(model.textures.size(), 5u);
  const std::map<std::string, int> images = textureImages(model);
  for(const char* name : {"a_tex", "b_tex", "b_dds", "b_data", "c_tex"})
    ASSERT_TRUE(images.contains(name)) << name;  // at() below must not miss
  ASSERT_GE(images.at("a_tex"), 0);
  EXPECT_EQ(images.at("b_tex"), images.at("a_tex"));
  EXPECT_EQ(images.at("b_dds"), images.at("a_tex"));
  EXPECT_NE(images.at("b_data"), images.at("a_tex"));
  EXPECT_NE(images.at("c_tex"), images.at("a_tex"));
  EXPECT_NE(images.at("c_tex"), images.at("b_data"));
  ASSERT_GE(images.at("b_data"), 0);
  EXPECT_EQ(model.images[images.at("b_data")].uri.find("colormap"), std::string::npos);
}

TEST_F(Gltf21Test, ExternalAssets_FilesShareImages)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "external/shared_images/root.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 3u);
  expectSharedImages(scene.getModel());
}

// Both save forms keep the sharing: re-externalized, the files bring their images again on reload;
// flattened, the shared image is written once (and the two colormap.png files stay apart).
TEST_F(Gltf21Test, ExternalAssets_SharedImagesRoundTrip)
{
  std::filesystem::copy(kFixtures / "external/shared_images", m_tempDir, std::filesystem::copy_options::recursive);
  const std::filesystem::path saved = m_tempDir / "root_saved.gltf";
  const std::filesystem::path flat  = m_tempDir / "flat" / "root_flat.gltf";
  std::filesystem::create_directories(flat.parent_path());
  {
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(m_tempDir / "root.gltf"));
    ASSERT_TRUE(scene.save(saved));
    ASSERT_TRUE(scene.save(flat, /*selfContained=*/true));
  }

  EXPECT_TRUE(readRaw(saved).images.empty());
  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  expectSharedImages(reloaded.getModel());

  const tinygltf::Model raw = readRaw(flat);
  expectSharedImages(raw);
  for(const tinygltf::Image& image : raw.images)
    if(!image.uri.empty() && image.uri.rfind("data:", 0) != 0)
      EXPECT_TRUE(
          std::filesystem::exists(flat.parent_path() / nvutils::pathFromUtf8(tinygltf::utils::decodePathFromUri(image.uri))))
          << image.uri;
  nvvkgltf::Scene flatReloaded;
  ASSERT_TRUE(flatReloaded.load(flat));
  expectSharedImages(flatReloaded.getModel());
}

//--------------------------------------------------------------------------------------------------
// How placed content is drawn: fixtures in placement/, see generate_fixtures.py
//--------------------------------------------------------------------------------------------------

// What each render node draws, as "material@x,y,z" (world translation, rounded), sorted: a
// placement-independent picture of the scene to compare loads and saves with.
std::vector<std::string> drawn(const nvvkgltf::Scene& scene)
{
  const tinygltf::Model&   model = scene.getModel();
  std::vector<std::string> result;
  for(const nvvkgltf::RenderNode& rn : scene.getRenderNodes())
  {
    const glm::vec3   t        = glm::vec3(rn.worldMatrix[3]);
    const std::string material = rn.materialID >= 0 ? model.materials[rn.materialID].name : std::string("<default>");
    result.push_back(fmt::format("{}@{:.2f},{:.2f},{:.2f}", material, t.x, t.y, t.z));
  }
  std::sort(result.begin(), result.end());
  return result;
}

const std::vector<std::string> kStaticDrawn = {
    "local_material@0.00,3.00,5.00",                                // shelf_0's local child
    "piece_paint@0.00,0.50,0.00",    "piece_paint@2.00,0.50,0.00",  // placement . piece root offset
    "piece_paint@4.00,0.50,0.00",    "piece_trim@0.00,0.50,0.00",     "piece_trim@2.00,0.50,0.00",
    "piece_trim@4.00,0.50,0.00",     "shelf_material@0.00,1.00,5.00", "shelf_material@0.00,2.00,5.00",
    "shelf_material@4.00,2.00,5.00", "shelf_material@4.00,4.00,5.00",  // shelf_1 is scaled by 2
};

// static.gltf: static placed trees are instance sets, one entry per mesh node of the tree, with no
// node per placed node. The placing nodes and the local child stay editable.
TEST_F(Gltf21Test, Placement_StaticTreesAreInstanceSets)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/static.gltf"));
  EXPECT_EQ(drawn(scene), kStaticDrawn);
  EXPECT_EQ(scene.getRenderPrimitives().size(), 5u);  // piece paint and trim, shelf, box, local quad

  const tinygltf::Model& model = scene.getModel();
  for(int placing = 0; placing < 5; ++placing)
  {
    const nvvkgltf::InstanceSet* set = scene.getInstanceSet(placing);
    ASSERT_NE(set, nullptr) << model.nodes[placing].name;
    EXPECT_EQ(set->entries.size(), placing < 3 ? 1u : 2u) << model.nodes[placing].name;
    EXPECT_FALSE(scene.isNodeReadOnly(placing));
    EXPECT_TRUE(scene.isMeshReadOnly(set->entries[0].mesh));  // placed content, though no node draws it
  }
  EXPECT_EQ(model.nodes[3].children, std::vector<int>{5});
  EXPECT_TRUE(model.nodes[4].children.empty());
  EXPECT_FALSE(scene.isNodeReadOnly(5));

  int setRenderNodes = 0;
  for(size_t rn = 0; rn < scene.getRenderNodes().size(); rn++)
    setRenderNodes += scene.getInstanceSetDraw(static_cast<int>(rn)) ? 1 : 0;
  EXPECT_EQ(setRenderNodes, 10);  // everything but the local child
}

// camera_prop.gltf: a camera inside a placed file is ignored, so a prop with a stray one adds no camera
// node per placement and is still static content.
TEST_F(Gltf21Test, Placement_PlacedFileCamerasAreIgnored)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/camera_prop.gltf"));
  const tinygltf::Model& model = scene.getModel();
  // The scene has no camera of its own, and the stray one of the placed file is not an active camera.
  EXPECT_TRUE(scene.getActiveCameraNodes().empty());
  for(int placing = 0; placing < 3; ++placing)
    EXPECT_NE(scene.getInstanceSet(placing), nullptr) << model.nodes[placing].name;
}

// Each entry primitive of an instance set has its own render node, found both ways, so the Scene
// Browser can list placed content under its placing node and a viewport pick can select it.
TEST_F(Gltf21Test, Placement_InstanceSetDrawsMapToRenderNodes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/static.gltf"));
  const tinygltf::Model& model = scene.getModel();
  for(int placing = 0; placing < 5; ++placing)
  {
    const nvvkgltf::InstanceSet* set = scene.getInstanceSet(placing);
    ASSERT_NE(set, nullptr);
    for(int e = 0; e < static_cast<int>(set->entries.size()); ++e)
    {
      const int primitives = static_cast<int>(model.meshes[set->entries[e].mesh].primitives.size());
      for(int p = 0; p < primitives; ++p)
      {
        const int rn = scene.getInstanceSetRenderNode(placing, e, p);
        ASSERT_GE(rn, 0) << model.nodes[placing].name << " entry " << e << " primitive " << p;
        EXPECT_EQ(scene.getRenderNodes()[rn].refNodeID, placing);
        EXPECT_EQ(scene.getInstanceSetDraw(rn), std::make_optional(std::make_pair(e, p)));
      }
      EXPECT_EQ(scene.getInstanceSetRenderNode(placing, e, primitives), -1);
    }
  }
  EXPECT_EQ(scene.getInstanceSetRenderNode(5, 0, 0), -1);  // the local child has no instance set
  EXPECT_FALSE(scene.getInstanceSetDraw(scene.getRenderNodeForPrimitive(5, 0)));
}

// Make Editable turns every placement of the file into nodes of the scene, drawn as before and no
// longer read-only. Placements of other files keep their instance sets.
TEST_F(Gltf21Test, Placement_MakeEditableMaterializesInstanceSets)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/static.gltf"));
  ASSERT_TRUE(scene.editor().makeExternalAssetEditable(0));
  EXPECT_EQ(drawn(scene), kStaticDrawn);

  const tinygltf::Model& model = scene.getModel();
  for(int placing = 0; placing < 3; ++placing)
  {
    EXPECT_EQ(scene.getInstanceSet(placing), nullptr);
    ASSERT_EQ(model.nodes[placing].children.size(), 1u);
    const int child = model.nodes[placing].children[0];
    EXPECT_FALSE(scene.isNodeReadOnly(child));
    EXPECT_FALSE(scene.isMeshReadOnly(model.nodes[child].mesh));
  }
  EXPECT_NE(scene.getInstanceSet(3), nullptr);
  EXPECT_NE(scene.getInstanceSet(4), nullptr);

  // Static content keeps its render primitives, so Make Editable rebuilds only the render nodes:
  // they must be what a full re-parse makes.
  const std::vector<nvvkgltf::RenderNode> rebuilt    = scene.getRenderNodes();
  const size_t                            primitives = scene.getRenderPrimitives().size();
  scene.setCurrentScene(scene.getCurrentScene());
  EXPECT_EQ(scene.getRenderPrimitives().size(), primitives);
  ASSERT_EQ(scene.getRenderNodes().size(), rebuilt.size());
  for(size_t rn = 0; rn < rebuilt.size(); ++rn)
  {
    const nvvkgltf::RenderNode& parsed = scene.getRenderNodes()[rn];
    EXPECT_EQ(parsed.refNodeID, rebuilt[rn].refNodeID) << rn;
    EXPECT_EQ(parsed.renderPrimID, rebuilt[rn].renderPrimID) << rn;
    EXPECT_EQ(parsed.materialID, rebuilt[rn].materialID) << rn;
    EXPECT_EQ(parsed.worldMatrix, rebuilt[rn].worldMatrix) << rn;
    EXPECT_EQ(parsed.visible, rebuilt[rn].visible) << rn;
  }
}

// Default save writes the placing nodes and only the scene's own mesh; self-contained save writes
// the instance sets as plain nodes. Both reload to the same picture.
TEST_F(Gltf21Test, Placement_SaveRoundTrips)
{
  std::filesystem::copy(kFixtures / "placement", m_tempDir, std::filesystem::copy_options::recursive);
  const std::filesystem::path saved = m_tempDir / "static_saved.gltf";
  const std::filesystem::path flat  = m_tempDir / "static_flat.gltf";
  {
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(m_tempDir / "static.gltf"));
    ASSERT_TRUE(scene.save(saved));
    ASSERT_TRUE(scene.save(flat, /*selfContained=*/true));
  }

  const tinygltf::Model raw = readRaw(saved);
  ASSERT_EQ(raw.meshes.size(), 1u);
  EXPECT_EQ(raw.meshes[0].name, "local");
  EXPECT_EQ(countExternalAssetNodes(raw), 5);
  const tinygltf::Model rawFlat = readRaw(flat);
  EXPECT_EQ(countExternalAssetNodes(rawFlat), 0);
  for(const tinygltf::Model* model : {&raw, &rawFlat})
    for(const tinygltf::Node& node : model->nodes)
      EXPECT_FALSE(node.extras.Has(nvvkgltf::Scene::kInstanceSetKey)) << node.name;

  for(const std::filesystem::path& file : {saved, flat})
  {
    nvvkgltf::Scene reloaded;
    ASSERT_TRUE(reloaded.load(file));
    EXPECT_EQ(drawn(reloaded), kStaticDrawn) << file.filename().string();
  }

  // The flattened nodes keep what the shelf file authored on them: name and extras, once per placement.
  int boxes = 0;
  for(size_t n = 0; n < rawFlat.nodes.size(); n++)
  {
    const tinygltf::Node& node = rawFlat.nodes[n];
    if(node.name != "box")
      continue;
    ASSERT_TRUE(node.extras.Has("sku")) << n;
    EXPECT_EQ(node.extras.Get("sku").Get<std::string>(), "box-1");
    boxes++;
  }
  EXPECT_EQ(boxes, 2);
}

// Compact Scene keeps the meshes only instance sets draw, and their entries follow the renumbering.
TEST_F(Gltf21Test, Placement_CompactKeepsInstanceSets)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/static.gltf"));
  const size_t meshes = scene.getModel().meshes.size();
  // The placed files' buffers make it compact (into one buffer) though nothing is orphaned.
  ASSERT_TRUE(scene.compactModel());
  scene.setCurrentScene(scene.getCurrentScene());  // rebuild render nodes, as the app does after compaction
  EXPECT_EQ(scene.getModel().meshes.size(), meshes);
  EXPECT_EQ(drawn(scene), kStaticDrawn);
}

// pointer.gltf: the default save drops the placed content but keeps the scene's own
// KHR_animation_pointer channel, still pointing at its node.
TEST_F(Gltf21Test, Placement_SaveKeepsPointerChannels)
{
  std::filesystem::copy(kFixtures / "placement", m_tempDir, std::filesystem::copy_options::recursive);
  const std::filesystem::path saved = m_tempDir / "pointer_saved.gltf";
  {
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(m_tempDir / "pointer.gltf"));
    ASSERT_TRUE(scene.save(saved));
  }
  const tinygltf::Model raw = readRaw(saved);
  ASSERT_EQ(raw.animations.size(), 1u);
  ASSERT_EQ(raw.animations[0].channels.size(), 1u);
  const tinygltf::AnimationChannel& channel = raw.animations[0].channels[0];
  EXPECT_EQ(channel.target_path, "pointer");
  ASSERT_TRUE(channel.target_extensions.contains("KHR_animation_pointer"));
  const std::string pointer = channel.target_extensions.at("KHR_animation_pointer").Get("pointer").Get<std::string>();
  ASSERT_EQ(pointer.rfind("/nodes/", 0), 0u) << pointer;
  const int node = tinygltf::utils::parsePointerIndexAndRest(pointer, 7).first;
  ASSERT_GE(node, 0);
  ASSERT_LT(node, static_cast<int>(raw.nodes.size()));
  EXPECT_EQ(raw.nodes[node].name, "own");
}

// shared_kit.gltf: two files place the same kit; it is loaded once for the scene, so its geometry
// is two RenderPrimitives (BLAS) for the eight drawn primitives, not one set per placing file.
TEST_F(Gltf21Test, Placement_KitSharedAcrossFiles)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/shared_kit.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 8u);
  EXPECT_EQ(scene.getRenderPrimitives().size(), 2u);
  EXPECT_EQ(scene.getModel().meshes.size(), 1u);
}

// The usage index behind the Inspector and the Elements list, on nested placements (a kit placed by
// two placed districts): who draws the kit's mesh, what is read-only, and what a click hits. Unlocking
// one district leaves the kit's mesh and materials read-only: the other district still places them.
TEST_F(Gltf21Test, Placement_ElementUsageOfNestedPlacements)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/shared_kit.gltf"));
  const tinygltf::Model& model = scene.getModel();
  ASSERT_EQ(model.meshes.size(), 1u);
  ASSERT_EQ(model.materials.size(), 2u);

  EXPECT_TRUE(scene.getMeshNodes(0).empty());          // drawn by instance sets only
  EXPECT_EQ(scene.getMeshPlacingNodes(0).size(), 4u);  // two placements in each district
  for(int placing : scene.getMeshPlacingNodes(0))
    EXPECT_TRUE(scene.isNodeReadOnly(placing));  // copied with its district
  EXPECT_TRUE(scene.isMeshReadOnly(0));
  for(int material = 0; material < 2; ++material)
  {
    EXPECT_TRUE(scene.isMaterialReadOnly(material));
    EXPECT_EQ(scene.getMaterialPrimitiveCount(material), 1);
  }
  EXPECT_FALSE(scene.isMeshReadOnly(1));  // out of range
  EXPECT_EQ(scene.getMaterialPrimitiveCount(-1), 0);

  // A render node of a placement resolves to its placing node and the entry's mesh and primitive.
  for(int rn = 0; rn < static_cast<int>(scene.getRenderNodes().size()); ++rn)
  {
    const nvvkgltf::Scene::RenderNodePart part = scene.getRenderNodePart(rn);
    EXPECT_EQ(part.node, scene.getRenderNodes()[rn].refNodeID);
    EXPECT_EQ(part.mesh, 0);
    EXPECT_EQ(model.meshes[0].primitives[part.primitive].material, scene.getRenderNodes()[rn].materialID);
  }
  EXPECT_EQ(scene.getRenderNodePart(-1).node, -1);

  ASSERT_TRUE(scene.editor().makeExternalAssetEditable(0));  // district_a
  EXPECT_EQ(scene.getMeshNodes(0).size(), 2u);               // district_a's placements are nodes now
  EXPECT_EQ(scene.getMeshPlacingNodes(0).size(), 2u);        // district_b's are still instance sets
  EXPECT_TRUE(scene.isMeshReadOnly(0));
  EXPECT_TRUE(scene.isMaterialReadOnly(0));
}

// placement/library: files that each declare their own accessors over one parts.bin, the layout of a
// glTF 2.0 library. The .bin is held once; the parts both districts read in the same format are one
// RenderPrimitive each, though their accessors differ. The morphed flag and the skinned rigs keep one
// per file: morphing and skinning write the RenderPrimitive's vertices.
TEST_F(Gltf21Test, Placement_LibraryFilesShareGeometry)
{
  std::filesystem::copy(kFixtures / "placement/library", m_tempDir, std::filesystem::copy_options::recursive);
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "library.gltf"));
  const tinygltf::Model& model = scene.getModel();
  EXPECT_EQ(std::count_if(model.buffers.begin(), model.buffers.end(),
                          [](const tinygltf::Buffer& b) { return b.uri.find("parts") != std::string::npos; }),
            1);

  ASSERT_EQ(scene.getRenderNodes().size(), 12u);
  EXPECT_EQ(scene.getRenderPrimitives().size(), 6u);
  std::map<std::string, std::set<int>> primitivesByMaterial;
  for(const nvvkgltf::RenderNode& rn : scene.getRenderNodes())
    primitivesByMaterial[model.materials[rn.materialID].name].insert(rn.renderPrimID);
  EXPECT_EQ(primitivesByMaterial["part_material"].size(), 2u);   // big and small, from both districts
  EXPECT_EQ(primitivesByMaterial["flag_material"].size(), 2u);   // morphed: one per district
  ASSERT_EQ(primitivesByMaterial["rig_a_material"].size(), 1u);  // skinned: one per file
  EXPECT_NE(primitivesByMaterial["rig_a_material"], primitivesByMaterial["rig_b_material"]);

  // The per-mesh table agrees: both "part" meshes resolve to the same two render primitives.
  std::vector<std::vector<int>> parts;
  for(int mesh = 0; mesh < static_cast<int>(model.meshes.size()); mesh++)
    if(model.meshes[mesh].name == "part")
      parts.push_back({scene.getMeshRenderPrimitive(mesh, 0), scene.getMeshRenderPrimitive(mesh, 1)});
  ASSERT_EQ(parts.size(), 2u);
  EXPECT_EQ(parts[0], parts[1]);

  // Saved back to placements, the file reloads to the same picture.
  const std::vector<std::string> before = drawn(scene);
  const std::filesystem::path    saved  = m_tempDir / "library_saved.gltf";
  ASSERT_TRUE(scene.save(saved));
  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  EXPECT_EQ(drawn(reloaded), before);
  EXPECT_EQ(reloaded.getRenderPrimitives().size(), 6u);
}

// placement/library/aliased.gltf: no external asset, so primitives keep their accessor identity even
// when two read the same bytes: rendering of plain glTF files never changes.
TEST_F(Gltf21Test, Placement_NoExternalAssetsKeepAccessorIdentity)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/library/aliased.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 2u);
  EXPECT_EQ(scene.getRenderPrimitives().size(), 2u);
}

// The y of every walker body drawn (animated from 0 to 2) at `time` seconds of the walk, sorted.
std::vector<float> walkerHeights(nvvkgltf::Scene& scene, float time)
{
  nvvkgltf::AnimationInfo& info = scene.animation().getAnimationInfo(0);
  info.currentTime              = time;
  EXPECT_TRUE(scene.animation().updateAnimation(0));
  scene.updateNodeWorldMatrices();
  std::vector<float> heights;
  for(const nvvkgltf::RenderNode& rn : scene.getRenderNodes())
    if(scene.getModel().meshes[scene.getRenderPrimitive(rn.renderPrimID).meshID].name == "walker_body")
      heights.push_back(rn.worldMatrix[3].y);
  std::sort(heights.begin(), heights.end());
  return heights;
}

// animated.gltf: animated content is copied as nodes, not drawn as an instance set; each placement
// has a channel of its own, from the one animation the file brings.
TEST_F(Gltf21Test, Placement_AnimatedContentIsNodes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/animated.gltf"));
  ASSERT_EQ(scene.animation().getNumAnimations(), 1);
  const tinygltf::Model& model = scene.getModel();
  ASSERT_EQ(model.animations.size(), 1u);
  EXPECT_EQ(model.animations[0].channels.size(), 2u);
  for(int placing = 0; placing < 2; ++placing)
  {
    EXPECT_EQ(scene.getInstanceSet(placing), nullptr);
    EXPECT_EQ(model.nodes[placing].children.size(), 1u);
  }
  EXPECT_EQ(walkerHeights(scene, 0.25f), std::vector<float>(2, 0.5f));
  EXPECT_EQ(walkerHeights(scene, 0.75f), std::vector<float>(2, 1.5f));
}

// Where each render node draws its vertices, as "node@x,y,z" (world-space centre, rounded), sorted.
// Skinned and morphed vertices are the CPU path's, so every node shows the pose it actually draws.
std::vector<std::string> drawnCentres(nvvkgltf::Scene& scene)
{
  nvvkgltf::AnimationSystem& anim  = scene.animation();
  const tinygltf::Model&     model = scene.getModel();
  scene.updateNodeWorldMatrices();
  anim.computeMorphTargets();
  anim.computeSkinning();

  const auto deformed = [&anim](int renderPrimID) -> const std::vector<glm::vec3>* {
    const std::vector<nvvkgltf::SkinTask>& tasks = anim.getSkinTasks();
    for(size_t i = 0; i < tasks.size(); i++)
      if(tasks[i].renderPrimID == renderPrimID)
        return &anim.getSkinningResult(i).positions;
    const std::vector<uint32_t>& morphs = anim.getMorphPrimitives();
    for(size_t i = 0; i < morphs.size(); i++)
      if(static_cast<int>(morphs[i]) == renderPrimID)
        return &anim.getMorphResult(i).blendedPositions;
    return nullptr;
  };

  std::vector<std::string> result;
  for(const nvvkgltf::RenderNode& rn : scene.getRenderNodes())
  {
    std::vector<glm::vec3>        storage;
    const std::vector<glm::vec3>* positions = deformed(rn.renderPrimID);
    std::span<const glm::vec3>    local =
        positions != nullptr ?
               std::span<const glm::vec3>(*positions) :
               tinygltf::utils::getAttributeData3(model, *scene.getRenderPrimitive(rn.renderPrimID).pPrimitive, "POSITION", &storage);
    glm::vec3 centre(0.0f);
    for(const glm::vec3& p : local)
      centre += glm::vec3(rn.worldMatrix * glm::vec4(p, 1.0f));
    centre /= std::max<size_t>(local.size(), 1);
    result.push_back(fmt::format("{}@{:.2f},{:.2f},{:.2f}", model.nodes[rn.refNodeID].name, centre.x, centre.y, centre.z));
  }
  std::sort(result.begin(), result.end());
  return result;
}

// deform/two_skins.gltf: one skinned mesh drawn by two nodes with skins of their own, and by an
// unskinned node. Each skinned node draws its own skin's pose; the unskinned one the bind pose.
TEST_F(Gltf21Test, Deform_EachSkinDrawsItsOwnPose)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "deform/two_skins.gltf"));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 3u);
  EXPECT_EQ(scene.animation().getSkinTasks().size(), 2u);
  EXPECT_EQ(drawnCentres(scene),
            (std::vector<std::string>{"body_a@0.00,1.00,0.00", "body_b@4.00,3.00,0.00", "still@8.00,0.00,0.00"}));
}

// deform/two_weights.gltf: one morphed mesh drawn by three nodes. A node's weights override the
// mesh's, and a weights channel animates the node it targets, not the other nodes drawing the mesh.
TEST_F(Gltf21Test, Deform_EachNodeDrawsItsOwnMorphWeights)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "deform/two_weights.gltf"));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 3u);
  EXPECT_EQ(drawnCentres(scene), (std::vector<std::string>{"half@4.00,0.50,0.00", "raised@2.00,1.00,0.00", "rest@0.00,0.00,0.00"}));

  scene.animation().getAnimationInfo(0).currentTime = 0.5f;
  EXPECT_TRUE(scene.animation().updateAnimation(0));
  EXPECT_EQ(drawnCentres(scene), (std::vector<std::string>{"half@4.00,0.50,0.00", "raised@2.00,0.50,0.00", "rest@0.00,0.00,0.00"}));
}

// deform/mesh_weights.gltf: three meshes over one morphed primitive. Each draws its own mesh's
// default weights, and a mesh without weights (all 0) still animates when a channel gives its node some.
TEST_F(Gltf21Test, Deform_EachMeshDrawsItsOwnDefaultWeights)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "deform/mesh_weights.gltf"));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 3u);
  EXPECT_EQ(drawnCentres(scene),
            (std::vector<std::string>{"one@2.00,1.00,0.00", "unweighted@4.00,0.00,0.00", "zero@0.00,0.00,0.00"}));

  scene.animation().getAnimationInfo(0).currentTime = 0.5f;
  EXPECT_TRUE(scene.animation().updateAnimation(0));
  EXPECT_EQ(drawnCentres(scene),
            (std::vector<std::string>{"one@2.00,1.00,0.00", "unweighted@4.00,0.50,0.00", "zero@0.00,0.00,0.00"}));
}

// deform/two_targets.gltf: two meshes over the same base accessors with different morph targets
// are different geometry, so they don't share a render primitive.
TEST_F(Gltf21Test, Deform_DifferentTargetsAreDifferentGeometry)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "deform/two_targets.gltf"));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 2u);
  EXPECT_EQ(drawnCentres(scene), (std::vector<std::string>{"up_1@0.00,1.00,0.00", "up_2@2.00,2.00,0.00"}));
}

// placement/skinned.gltf: a skinned file placed twice. Read-only placements of one file animate in
// lockstep, so they share the file's skinned render primitive and its skinning, each drawn at its
// own placement. Once editable, each copy can take its own pose: moving one joint moves only its quad.
TEST_F(Gltf21Test, Placement_SkinnedFilePlacedTwice)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/skinned.gltf"));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 1u);
  EXPECT_EQ(scene.animation().getSkinTasks().size(), 1u);
  EXPECT_EQ(drawnCentres(scene), (std::vector<std::string>{"rig_body@0.00,1.00,0.00", "rig_body@4.00,1.00,0.00"}));

  ASSERT_TRUE(scene.editor().makeExternalAssetEditable(0));
  EXPECT_EQ(scene.getRenderPrimitives().size(), 2u);
  EXPECT_EQ(scene.animation().getSkinTasks().size(), 2u);
  tinygltf::Model& model = scene.getModel();
  int              joint = -1;
  for(int i = 0; i < static_cast<int>(model.nodes.size()); i++)
    if(model.nodes[i].name == "rig_joint" && scene.getNodesWorldMatrices()[i][3].x > 2.0f)
      joint = i;
  ASSERT_GE(joint, 0);
  model.nodes[joint].translation = {0.0, 3.0, 0.0};
  scene.markNodeDirty(joint);
  EXPECT_EQ(drawnCentres(scene), (std::vector<std::string>{"rig_body@0.00,1.00,0.00", "rig_body@4.00,3.00,0.00"}));
}

// runtime_rules.gltf: a missing file, a file placing itself and a too-deep chain are skipped; the
// load succeeds with what can be placed: the self-placing file's quad once, the 16 files of the
// chain the renderer nests, and the valid piece.
TEST_F(Gltf21Test, Placement_RuntimeRulesSkipAndContinue)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/runtime_rules.gltf"));
  EXPECT_TRUE(scene.valid());
  EXPECT_EQ(scene.getRenderNodes().size(), 1u + 16u + 2u);
}

// sibling_chain.gltf: 8 files nested through sibling folders, each placing the next with a "../../"
// URI. The joined paths are normalized, so the chain's `../` never grows past MAX_PATH: all load.
TEST_F(Gltf21Test, Placement_SiblingChainPathsStayNormalized)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "placement/sibling_chain.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 8u);
}

// climb/d00/.../d19/assembly.gltf: one level of placement, from a scene stored 20 folders deep,
// through a URI with 21 "../". Joined unnormalized it passes MAX_PATH; normalized, the leaf loads.
TEST_F(Gltf21Test, Placement_LongClimbingUriStaysNormalized)
{
  std::filesystem::path path = kFixtures / "placement/climb";
  for(int level = 0; level < 20; level++)
    path /= fmt::format("d{:02d}", level);
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(path / "assembly.gltf"));
  EXPECT_EQ(scene.getRenderNodes().size(), 1u);
}

//--------------------------------------------------------------------------------------------------
// Versions (#26): what loads, and what a save declares
//--------------------------------------------------------------------------------------------------

// Asset version string syntax, from the spec's examples.
TEST(GltfVersion, ParseFollowsSpecSyntax)
{
  for(const char* valid : {"0.0", "0.12", "2.0", "2.1", "12.34", "999999999.999999999"})
    EXPECT_TRUE(nvvkgltf::parseGltfVersion(valid).has_value()) << valid;
  for(const char* invalid : {"", "2", "+1.0", "2.0.1", "2.00", "01.1", "2.", ".1", "2.a", "1000000000.0"})
    EXPECT_FALSE(nvvkgltf::parseGltfVersion(invalid).has_value()) << invalid;

  // Components compare as numbers: "2.1" < "2.10".
  EXPECT_LT(*nvvkgltf::parseGltfVersion("2.1"), *nvvkgltf::parseGltfVersion("2.10"));
  EXPECT_LT(*nvvkgltf::parseGltfVersion("2.10"), *nvvkgltf::parseGltfVersion("3.0"));
}

// Each 2.1 feature is detected on an otherwise valid 2.0 model, and 2.0 content is not.
TEST(GltfVersion, DetectsEachGltf21Feature)
{
  // One triangle: POSITION, plus attributes the cases below rename or retype.
  auto makeModel = []() {
    tinygltf::Model model;
    model.accessors.resize(3);
    for(tinygltf::Accessor& accessor : model.accessors)
    {
      accessor.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
      accessor.count         = 3;
    }
    tinygltf::Primitive primitive;
    primitive.attributes = {{"POSITION", 0}, {"TEXCOORD_0", 1}, {"COLOR_0", 2}};
    model.meshes.emplace_back().primitives.push_back(primitive);
    model.nodes.emplace_back().mesh = 0;
    return model;
  };
  auto attributes = [](tinygltf::Model& model) -> std::map<std::string, int>& {
    return model.meshes[0].primitives[0].attributes;
  };

  EXPECT_EQ(nvvkgltf::findGltf21Feature(makeModel()), "");
  EXPECT_EQ(nvvkgltf::gltfVersionForSave(makeModel()), "2.0");

  struct Case
  {
    const char*                           name;
    std::function<void(tinygltf::Model&)> apply;
  };
  const Case cases[] = {
      {"uniqueIds", [](tinygltf::Model& m) { m.uniqueIds.push_back({"node", tinygltf::UniqueId{}}); }},
      {"shape", [](tinygltf::Model& m) { m.shapes.emplace_back().type = "sphere"; }},
      {"thumbnail", [](tinygltf::Model& m) { m.asset.thumbnail = 0; }},
      {"float16 accessor", [](tinygltf::Model& m) { m.accessors[1].componentType = TINYGLTF_COMPONENT_TYPE_HALF_FLOAT; }},
      {"int32 attribute", [](tinygltf::Model& m) { m.accessors[2].componentType = TINYGLTF_COMPONENT_TYPE_INT; }},
      {"TEXCOORD_1 without TEXCOORD_0",
       [&attributes](tinygltf::Model& m) {
         attributes(m).erase("TEXCOORD_0");
         attributes(m)["TEXCOORD_1"] = 1;
       }},
      {"COLOR_2 without COLOR_1", [&attributes](tinygltf::Model& m) { attributes(m)["COLOR_2"] = 2; }},
  };
  for(const Case& c : cases)
  {
    tinygltf::Model model = makeModel();
    c.apply(model);
    EXPECT_NE(nvvkgltf::findGltf21Feature(model), "") << c.name;
    EXPECT_EQ(nvvkgltf::gltfVersionForSave(model), "2.1") << c.name;
  }

  // uint32 is valid 2.0 for indices, and only discouraged for attributes; sets 0..n-1 have no gap.
  tinygltf::Model model                        = makeModel();
  model.accessors.emplace_back().componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
  model.meshes[0].primitives[0].indices        = 3;
  model.accessors[2].componentType             = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
  attributes(model)["TEXCOORD_1"]              = 1;
  EXPECT_EQ(nvvkgltf::findGltf21Feature(model), "");
}

// Newer minor versions load; another major version, a too-new minVersion, a minVersion above version,
// or a malformed version do not.
TEST_F(Gltf21Test, Version_LoadPolicy)
{
  for(const char* name : {"plain_2_1.gltf", "min_version_2_1.gltf", "future_minor.gltf"})
  {
    nvvkgltf::Scene scene;
    EXPECT_TRUE(scene.load(kFixtures / "version" / name)) << name;
  }
  for(const char* name : {"future_major.gltf", "min_version_too_new.gltf", "min_version_above_version.gltf", "invalid_version.gltf"})
  {
    nvvkgltf::Scene scene;
    EXPECT_FALSE(scene.load(kFixtures / "version" / name)) << name;
  }
}

// A save declares "2.1" only when the content needs it (or minVersion asks for it), else "2.0".
TEST_F(Gltf21Test, Version_SavePolicy)
{
  struct Case
  {
    std::filesystem::path fixture;
    const char*           version;
    const char*           minVersion;
  };
  const Case cases[] = {
      {"version/plain_2_1.gltf", "2.0", ""},           // 2.1 file without 2.1 content
      {"version/min_version_2_1.gltf", "2.1", "2.1"},  // the author asked for 2.1
      {"version/future_minor.gltf", "2.0", ""},        // its unknown content is gone, don't claim 2.7
      {"core_properties.gltf", "2.1", ""},             // uses 2.1 features
  };
  for(const Case& c : cases)
  {
    SCOPED_TRACE(c.fixture.string());
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(kFixtures / c.fixture));
    const std::filesystem::path saved = m_tempDir / c.fixture.filename();
    ASSERT_TRUE(scene.save(saved));
    const tinygltf::Model raw = readRaw(saved);
    EXPECT_EQ(raw.asset.version, c.version);
    EXPECT_EQ(raw.asset.minVersion, c.minVersion);
  }

  // Editing a 2.0-only scene into using a 2.1 feature upgrades the saved version.
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "version/plain_2_1.gltf"));
  scene.getModel().nodes[0].visible = false;
  ASSERT_TRUE(scene.save(m_tempDir / "edited.gltf"));
  EXPECT_EQ(readRaw(m_tempDir / "edited.gltf").asset.version, "2.1");
}

//--------------------------------------------------------------------------------------------------
// Bounding volumes (#37)
//--------------------------------------------------------------------------------------------------

// Two nodes carrying a mesh whose POSITION spans x -1..1, y 0..2, z 0: the second is a child of the first, moved
// 10 along X. Only the accessor min/max matter to the bounds, so the model holds no buffer.
tinygltf::Model makeTwoNodeModel()
{
  tinygltf::Model    model;
  tinygltf::Accessor accessor;
  accessor.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
  accessor.type          = TINYGLTF_TYPE_VEC3;
  accessor.count         = 3;
  accessor.minValues     = {-1.0, 0.0, 0.0};
  accessor.maxValues     = {1.0, 2.0, 0.0};
  model.accessors.push_back(accessor);
  tinygltf::Primitive primitive;
  primitive.attributes["POSITION"] = 0;
  tinygltf::Mesh mesh;
  mesh.primitives.push_back(primitive);
  model.meshes.push_back(mesh);
  tinygltf::Node parent, child;
  parent.mesh       = 0;
  parent.children   = {1};
  child.mesh        = 0;
  child.translation = {10.0, 0.0, 0.0};
  model.nodes       = {parent, child};
  tinygltf::Scene scene;
  scene.nodes = {0};
  model.scenes.push_back(scene);
  return model;
}

// The bounds of a node's mesh in the node's own space -- what addBoundingVolumes() reads by itself.
nvutils::Bbox nodeMeshBounds(const tinygltf::Model& model, int node)
{
  nvutils::Bbox bounds;
  if(node < 0 || node >= static_cast<int>(model.nodes.size()))
    return bounds;
  const int mesh = model.nodes[node].mesh;
  if(mesh < 0 || mesh >= static_cast<int>(model.meshes.size()))
    return bounds;
  for(const tinygltf::Primitive& primitive : model.meshes[mesh].primitives)
  {
    glm::vec3 bmin, bmax;
    if(tinygltf::utils::getPrimitivePositionBounds(model, primitive, bmin, bmax))
      bounds.insert(nvutils::Bbox(bmin, bmax));
  }
  return bounds;
}

// Stands in for Scene::nodeOwnDrawnBounds without a live scene: node `instanced` draws its mesh once per matrix
// in `placements` (EXT_mesh_gpu_instancing), every other node draws its own mesh once. `model` and `placements`
// must outlive the returned value, which holds them by reference.
nvvkgltf::BoundingVolumeSceneInfo sceneDrawingInstances(const tinygltf::Model& model, int instanced, const std::vector<glm::mat4>& placements)
{
  nvvkgltf::BoundingVolumeSceneInfo info;
  info.ownBounds = [&model, instanced, &placements](int node) {
    nvutils::Bbox mesh = nodeMeshBounds(model, node);
    if(node != instanced || mesh.isEmpty())
      return mesh;
    nvutils::Bbox placed;
    for(size_t i = 0; i < placements.size(); ++i)
      placed.insert(mesh.transform(placements[i]));
    return placed;
  };
  return info;
}

// A scene whose nodes 0 and 1 are authored and share shape 0, under a parent (node 2) with no volume for the
// tool to fill in. Written to `file`, which must live as long as the load.
void writeSharedAuthoredShapeScene(const std::filesystem::path& file)
{
  std::ofstream(file) << R"gltf({"asset":{"version":"2.1"},"scene":0,"scenes":[{"nodes":[2]}],
"nodes":[{"name":"a","mesh":0,"boundingVolume":{"shape":0}},
         {"name":"b","mesh":0,"translation":[10,0,0],"boundingVolume":{"shape":0}},
         {"name":"root","children":[0,1]}],
"shapes":[{"type":"box","box":{"size":[2,2,2]}}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
"buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]})gltf";
}

// What the tool passes: everything the live scene knows and the model does not.
nvvkgltf::BoundingVolumeSceneInfo sceneInfoOf(const nvvkgltf::Scene& scene)
{
  nvvkgltf::BoundingVolumeSceneInfo info;
  info.ownBounds = [&scene](int node) { return scene.nodeOwnDrawnBounds(node); };
  info.skipWrite = [&scene](int node) { return scene.isNodeReadOnly(node); };
  return info;
}

// A volume per node with geometry, each enclosing its node's content in the node's own space (the parent's also
// its child), and boxes of equal size shared.
TEST_F(Gltf21Test, BoundingVolumes_AddedBoxesEncloseSubtrees)
{
  tinygltf::Model model = makeTwoNodeModel();
  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model), 2);
  ASSERT_EQ(model.shapes.size(), 2u);

  const tinygltf::BoundingVolume& child = model.nodes[1].boundingVolume;
  ASSERT_GE(child.shape, 0);
  EXPECT_EQ(model.shapes[child.shape].type, "box");
  EXPECT_NEAR(model.shapes[child.shape].box.size[0], 2.0, 1e-6);
  EXPECT_NEAR(model.shapes[child.shape].box.size[1], 2.0, 1e-6);
  EXPECT_EQ(child.translation, (std::vector<double>{0.0, 1.0, 0.0}));

  // The parent spans its own mesh (x -1..1) and the child's (x 9..11): size 12, centered at x 5.
  const tinygltf::BoundingVolume& parent = model.nodes[0].boundingVolume;
  ASSERT_GE(parent.shape, 0);
  EXPECT_NEAR(model.shapes[parent.shape].box.size[0], 12.0, 1e-6);
  EXPECT_EQ(parent.translation, (std::vector<double>{5.0, 1.0, 0.0}));

  // Run again: nothing is added to nodes that carry a volume.
  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model), 0);
  EXPECT_EQ(model.shapes.size(), 2u);
}

// The segments buildBoundingVolumeLines makes a new list draw, as a pair of vertices each: a shape drawn for several
// volumes is expanded into the segments of every volume, placed and tinted by it.
static std::vector<OverlayList::Vertex> boundsLines(const tinygltf::Model&         model,
                                                    int                            sceneIndex,
                                                    uint32_t                       maxSegments = 1u << 20,
                                                    const std::unordered_set<int>* onlyNodes   = nullptr,
                                                    bool*                          truncated   = nullptr,
                                                    OverlayList*                   listOut     = nullptr)
{
  OverlayList  local;
  OverlayList& list = listOut != nullptr ? *listOut : local;
  nvvkgltf::buildBoundingVolumeLines(list, model, sceneIndex, maxSegments, onlyNodes, truncated);
  std::vector<OverlayList::Vertex> vertices;
  for(uint32_t draw = 0; draw < list.drawCount(); ++draw)
  {
    const OverlayList::DrawnSegment segment = list.drawnSegment(draw);
    vertices.push_back({segment.a, segment.colorA});
    vertices.push_back({segment.b, segment.colorB});
  }
  return vertices;
}

// The wireframe of a nested pair: 12 edges per box, and a different color at each depth of the hierarchy.
TEST_F(Gltf21Test, BoundingVolumes_LinesColoredByDepth)
{
  tinygltf::Model model = makeTwoNodeModel();
  nvvkgltf::addBoundingVolumes(model);
  const std::vector<OverlayList::Vertex> lines = boundsLines(model, 0);
  ASSERT_EQ(lines.size(), 2u * 12u * 2u);
  EXPECT_EQ(lines.front().color, nvvkgltf::boundingVolumeDepthColor(0));
  EXPECT_EQ(lines.back().color, nvvkgltf::boundingVolumeDepthColor(1));
  EXPECT_NE(nvvkgltf::boundingVolumeDepthColor(0), nvvkgltf::boundingVolumeDepthColor(1));
}

// The overlay visits each node once: a deep chain is not cut by a depth limit, and a graph where every level shares
// the next level's children (invalid glTF, but a file can hold it) or one with a cycle stays linear.
TEST_F(Gltf21Test, BoundingVolumes_LinesStayBoundedOnDeepSharedAndCyclicGraphs)
{
  tinygltf::Shape box;
  box.type     = "box";
  box.box.size = {1.0, 1.0, 1.0};

  // A chain of 2000 nodes with a volume on the last one.
  tinygltf::Model chain;
  chain.shapes.push_back(box);
  chain.nodes.resize(2000);
  for(size_t i = 0; i + 1 < chain.nodes.size(); ++i)
    chain.nodes[i].children = {static_cast<int>(i + 1)};
  chain.nodes.back().boundingVolume.shape = 0;
  chain.scenes.push_back({});
  chain.scenes[0].nodes = {0};
  EXPECT_EQ(boundsLines(chain, 0).size(), 24u);

  // 60 levels of two nodes, each level's nodes both children of both nodes above: 2^60 paths, 120 nodes.
  tinygltf::Model diamond;
  diamond.shapes.push_back(box);
  diamond.nodes.resize(120);
  for(size_t i = 0; i + 2 < diamond.nodes.size(); ++i)
    diamond.nodes[i].children = {static_cast<int>((i / 2) * 2 + 2), static_cast<int>((i / 2) * 2 + 3)};
  diamond.nodes[118].boundingVolume.shape = 0;
  diamond.nodes[119].boundingVolume.shape = 0;
  diamond.scenes.push_back({});
  diamond.scenes[0].nodes = {0};
  EXPECT_EQ(boundsLines(diamond, 0).size(), 2u * 24u);

  // A node that is its own child.
  tinygltf::Model cycle;
  cycle.shapes.push_back(box);
  cycle.nodes.resize(1);
  cycle.nodes[0].children             = {0};
  cycle.nodes[0].boundingVolume.shape = 0;
  cycle.scenes.push_back({});
  cycle.scenes[0].nodes = {0};
  EXPECT_EQ(boundsLines(cycle, 0).size(), 24u);
}

// The limit on what the volumes draw is reported, not silent.
TEST_F(Gltf21Test, BoundingVolumes_LinesReportTruncation)
{
  tinygltf::Model model;
  tinygltf::Shape box;
  box.type     = "box";
  box.box.size = {1.0, 1.0, 1.0};
  model.shapes.push_back(box);
  model.nodes.resize(5);
  model.scenes.push_back({});
  for(size_t i = 0; i < model.nodes.size(); ++i)
  {
    model.nodes[i].boundingVolume.shape = 0;
    model.scenes[0].nodes.push_back(static_cast<int>(i));
  }
  bool truncated = false;
  EXPECT_EQ(boundsLines(model, 0, 3 * 12, nullptr, &truncated).size(), 3u * 24u);  // a box draws 12 segments
  EXPECT_TRUE(truncated);
  EXPECT_EQ(boundsLines(model, 0, 5 * 12, nullptr, &truncated).size(), 5u * 24u);
  EXPECT_FALSE(truncated);
}

// The volumes of one shape share it: the shape is stored once and drawn once per volume, in one command.
TEST_F(Gltf21Test, BoundingVolumes_SharedShapeIsStoredOnce)
{
  tinygltf::Model model;
  tinygltf::Shape box;
  box.type     = "box";
  box.box.size = {2.0, 2.0, 2.0};
  model.shapes.push_back(box);
  model.nodes.resize(3);
  model.scenes.push_back({});
  for(size_t i = 0; i < model.nodes.size(); ++i)
  {
    model.nodes[i].boundingVolume.shape = 0;
    model.nodes[i].translation          = {10.0 * double(i), 0.0, 0.0};
    model.scenes[0].nodes.push_back(static_cast<int>(i));
  }

  OverlayList                            list;
  const std::vector<OverlayList::Vertex> lines = boundsLines(model, 0, 1u << 20, nullptr, nullptr, &list);
  EXPECT_EQ(list.segmentCount(), 12u);  // stored once
  EXPECT_EQ(list.drawCount(), 3u * 12u);
  ASSERT_EQ(list.commands().size(), 1u);
  EXPECT_EQ(list.commands()[0].instanceCount, 3u);
  ASSERT_EQ(lines.size(), 3u * 24u);

  // Each copy is the box around its own node: the x extent of copy k is 10k +- 1
  for(size_t copy = 0; copy < 3; ++copy)
  {
    float lo = 1e9F, hi = -1e9F;
    for(size_t i = 0; i < 24; ++i)
    {
      lo = std::min(lo, lines[copy * 24 + i].position.x);
      hi = std::max(hi, lines[copy * 24 + i].position.x);
    }
    EXPECT_FLOAT_EQ(lo, 10.0F * float(copy) - 1.0F);
    EXPECT_FLOAT_EQ(hi, 10.0F * float(copy) + 1.0F);
  }
}

// What a volume draws is counted per segment: the capsule draws the most; a plane is not drawn and takes nothing from
// the budget; the truncation flag is not left over from an earlier call.
TEST_F(Gltf21Test, BoundingVolumes_LinesBudgetAndUnsupportedShapes)
{
  tinygltf::Model model;
  tinygltf::Shape capsule, plane, box;
  capsule.type                 = "capsule";
  capsule.capsule.height       = 2.0;
  capsule.capsule.radiusBottom = capsule.capsule.radiusTop = 0.5;
  plane.type                                               = "plane";
  box.type                                                 = "box";
  box.box.size                                             = {1.0, 1.0, 1.0};
  model.shapes                                             = {capsule, plane, box};
  model.nodes.resize(2);
  model.nodes[0].boundingVolume.shape = 0;
  model.scenes.push_back({});
  model.scenes[0].nodes        = {0};
  const size_t capsuleSegments = 2 * 32 + 4 + 4 * 16;  // two circles, four side lines, four half circles
  EXPECT_EQ(boundsLines(model, 0).size(), 2 * capsuleSegments);
  bool truncated = false;
  EXPECT_TRUE(boundsLines(model, 0, uint32_t(capsuleSegments) - 1, nullptr, &truncated).empty());  // does not fit
  EXPECT_TRUE(truncated);

  // A plane root with a box child and room for one box: the box is drawn, the plane is skipped.
  model.nodes[0].boundingVolume.shape = 1;
  model.nodes[0].children             = {1};
  model.nodes[1].boundingVolume.shape = 2;
  truncated                           = true;  // stale: the call resets it
  EXPECT_EQ(boundsLines(model, 0, 12, nullptr, &truncated).size(), 24u);
  EXPECT_FALSE(truncated);
  truncated = true;
  EXPECT_TRUE(boundsLines(model, 99, 12, nullptr, &truncated).empty());
  EXPECT_FALSE(truncated);
}

// A flat child is widened to a box that is not flat; a parent generated around it encloses that widened box, which
// the child's scale can magnify.
TEST_F(Gltf21Test, BoundingVolumes_GeneratedParentEnclosesWidenedFlatChild)
{
  tinygltf::Model model = makeTwoNodeModel();  // the child's mesh is flat in z
  model.nodes[1].scale  = {1.0, 1.0, 1000.0};
  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model), 2);
  const tinygltf::BoundingVolume& parent = model.nodes[0].boundingVolume;
  ASSERT_GE(parent.shape, 0);
  EXPECT_GE(model.shapes[parent.shape].box.size[2], 0.999e-3);
}

// Far from the origin the minimum thickness is finer than the float spacing: a flat box steps to the neighbouring
// floats instead of staying flat, so a parent still encloses a thickness the child's scale can magnify.
TEST_F(Gltf21Test, BoundingVolumes_FlatBoundsFarFromTheOriginStillWiden)
{
  tinygltf::Model model               = makeTwoNodeModel();  // the child's mesh is flat in z
  model.nodes[0].mesh                 = -1;                  // the parent has only the child's box
  model.nodes[1].scale                = {1.0, 1.0, 1000.0};
  const std::vector<glm::mat4> placed = {glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.0F, 100.0F))};
  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model, sceneDrawingInstances(model, 1, placed)), 2);
  const tinygltf::BoundingVolume& parent = model.nodes[0].boundingVolume;
  ASSERT_GE(parent.shape, 0);
  EXPECT_GE(model.shapes[parent.shape].box.size[2], 0.999e-3);
}

// A node drawn once per instance (EXT_mesh_gpu_instancing) gets a box around all of its instances, and so do its parents.
TEST_F(Gltf21Test, BoundingVolumes_GeneratedBoxCoversInstances)
{
  tinygltf::Model model = makeTwoNodeModel();
  model.nodes[0].children.clear();  // one node, its mesh spans x -1..1
  const std::vector<glm::mat4> instances = {glm::mat4(1.0F), glm::translate(glm::mat4(1.0F), glm::vec3(100.0F, 0.0F, 0.0F))};
  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model, sceneDrawingInstances(model, 0, instances)), 1);
  const tinygltf::BoundingVolume& volume = model.nodes[0].boundingVolume;
  ASSERT_GE(volume.shape, 0);
  EXPECT_NEAR(model.shapes[volume.shape].box.size[0], 102.0, 1e-5);  // x -1..101
  EXPECT_NEAR(volume.translation[0], 50.0, 1e-5);
}

// A generated parent encloses what its children carry: the mesh and an authored volume, which can be larger.
TEST_F(Gltf21Test, BoundingVolumes_GeneratedParentEnclosesAuthoredChildVolume)
{
  tinygltf::Model model = makeTwoNodeModel();
  tinygltf::Shape big;
  big.type     = "box";
  big.box.size = {100.0, 100.0, 100.0};
  model.shapes.push_back(big);
  model.nodes[1].boundingVolume.shape = 0;  // the child is 10 along X, its volume spans x -40..60 in the parent

  EXPECT_EQ(nvvkgltf::addBoundingVolumes(model), 1);  // only the parent had none
  const tinygltf::BoundingVolume& parent = model.nodes[0].boundingVolume;
  ASSERT_GE(parent.shape, 0);
  EXPECT_NEAR(model.shapes[parent.shape].box.size[0], 100.0, 1e-5);
  EXPECT_NEAR(parent.translation[0], 10.0, 1e-5);
}

// A shape is shared between nodes: editing a node's volume rewrites its shape in place only when the node is its
// only user, and otherwise gives the node a copy, so the other nodes keep what they had.
TEST_F(Gltf21Test, BoundingVolumes_EditKeepsSharedShapesForOtherNodes)
{
  tinygltf::Model model = makeTwoNodeModel();
  tinygltf::Shape box;
  box.type     = "box";
  box.box.size = {1.0, 2.0, 3.0};
  model.shapes.push_back(box);
  model.nodes[0].boundingVolume.shape = 0;
  model.nodes[1].boundingVolume.shape = 0;  // shared

  nvvkgltf::BoundingVolumeState state = nvvkgltf::getBoundingVolumeState(model, 0);
  ASSERT_TRUE(state.present);
  state.shape.type          = "sphere";
  state.shape.sphere.radius = 4.0;
  ASSERT_TRUE(nvvkgltf::setBoundingVolumeState(model, 0, state));
  ASSERT_EQ(model.shapes.size(), 2u);
  EXPECT_EQ(model.shapes[model.nodes[0].boundingVolume.shape].type, "sphere");
  EXPECT_EQ(model.nodes[1].boundingVolume.shape, 0);
  EXPECT_EQ(model.shapes[0].type, "box");  // the other node still has its box

  // Now node 0's shape is its own: a further edit rewrites it in place.
  state.shape.sphere.radius = 5.0;
  nvvkgltf::setBoundingVolumeState(model, 0, state);
  EXPECT_EQ(model.shapes.size(), 2u);
  EXPECT_DOUBLE_EQ(model.shapes[model.nodes[0].boundingVolume.shape].sphere.radius, 5.0);

  // Removing the volume of node 0 drops its shape (the last one, unused); node 1's is kept.
  nvvkgltf::setBoundingVolumeState(model, 0, {});
  EXPECT_LT(model.nodes[0].boundingVolume.shape, 0);
  EXPECT_EQ(model.shapes.size(), 1u);
  nvvkgltf::setBoundingVolumeState(model, 1, {});
  EXPECT_TRUE(model.shapes.empty());  // now the last shape and nobody's: dropped too
}

// The undo command restores both the volume and its shape, and redo applies them again.
TEST_F(Gltf21Test, BoundingVolumes_CommandUndoRedo)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  const nvvkgltf::BoundingVolumeState before = nvvkgltf::getBoundingVolumeState(scene.getModel(), 0);
  ASSERT_TRUE(before.present);
  nvvkgltf::BoundingVolumeState after = before;
  after.shape.type                    = "sphere";
  after.shape.sphere.radius           = 7.0;
  after.volume.translation            = {1.0, 2.0, 3.0};

  SetBoundingVolumeCommand command(scene, 0, before, after);
  command.execute();
  nvvkgltf::BoundingVolumeState now = nvvkgltf::getBoundingVolumeState(scene.getModel(), 0);
  EXPECT_EQ(now.shape.type, "sphere");
  EXPECT_EQ(now.volume.translation, (std::vector<double>{1.0, 2.0, 3.0}));

  command.undo();
  now = nvvkgltf::getBoundingVolumeState(scene.getModel(), 0);
  EXPECT_EQ(now.shape.type, before.shape.type);
  EXPECT_EQ(now.volume.translation, before.volume.translation);

  command.execute();  // redo
  EXPECT_EQ(nvvkgltf::getBoundingVolumeState(scene.getModel(), 0).shape.type, "sphere");

  // A removal is undone too.
  SetBoundingVolumeCommand removal(scene, 1, nvvkgltf::getBoundingVolumeState(scene.getModel(), 1), {});
  const std::string        shapeType = nvvkgltf::getBoundingVolumeState(scene.getModel(), 1).shape.type;
  removal.execute();
  EXPECT_FALSE(nvvkgltf::getBoundingVolumeState(scene.getModel(), 1).present);
  removal.undo();
  EXPECT_EQ(nvvkgltf::getBoundingVolumeState(scene.getModel(), 1).shape.type, shapeType);
}

// A box fitted to bounds: the center goes into the translation, the extent into the size.
TEST_F(Gltf21Test, BoundingVolumes_StateFromBounds)
{
  const nvvkgltf::BoundingVolumeState state = nvvkgltf::boundingVolumeStateFromBounds(nvutils::Bbox({-1, 0, 2}, {3, 2, 2}));
  ASSERT_TRUE(state.present);
  EXPECT_EQ(state.shape.type, "box");
  EXPECT_NEAR(state.shape.box.size[0], 4.0, 1e-6);
  EXPECT_GT(state.shape.box.size[2], 0.0);  // a flat box is widened, so the shape has volume
  EXPECT_EQ(state.volume.translation, (std::vector<double>{1.0, 1.0, 2.0}));
  EXPECT_FALSE(nvvkgltf::boundingVolumeStateFromBounds(nvutils::Bbox()).present);
}

// Merging a file that has volumes appends its shapes and moves the nodes' shape indices with them, instead of
// leaving them pointing into the base scene's shapes.
TEST_F(Gltf21Test, BoundingVolumes_MergeKeepsShapeReferences)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  const int baseShapes = static_cast<int>(scene.getModel().shapes.size());
  const int baseNodes  = static_cast<int>(scene.getModel().nodes.size());
  ASSERT_GT(baseShapes, 1);
  ASSERT_GE(scene.mergeScene(kFixtures / "core_properties.gltf"), 0);

  const tinygltf::Model& model = scene.getModel();
  ASSERT_EQ(static_cast<int>(model.shapes.size()), 2 * baseShapes);
  EXPECT_EQ(model.nodes[baseNodes + 0].boundingVolume.shape, baseShapes + 0);
  EXPECT_EQ(model.nodes[baseNodes + 1].boundingVolume.shape, baseShapes + 1);
  EXPECT_EQ(model.shapes[baseShapes].type, model.shapes[0].type);
}

// Tools > Create Bounding Volumes writes the volumes into the live model, and what it wrote is saved: the file
// is a glTF 2.1 file. Undoing it leaves the model exactly as it was, and redoing it writes the same thing again.
TEST_F(Gltf21Test, BoundingVolumes_ToolWritesIntoTheModelAndUndoes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "component_types/feature_id_uint32.gltf"));
  ASSERT_TRUE(scene.getModel().shapes.empty());

  nvvkgltf::AddedBoundingVolumes added = nvvkgltf::addBoundingVolumesRecorded(scene.getModel());
  ASSERT_FALSE(added.empty());
  EXPECT_EQ(added.shapeCount, 0u);
  EXPECT_EQ(added.shapes.size(), scene.getModel().shapes.size());

  bool onAMesh = false;
  for(size_t i = 0; i < scene.getModel().nodes.size(); ++i)
    onAMesh = onAMesh || (scene.getModel().nodes[i].mesh >= 0 && scene.getModel().nodes[i].boundingVolume.shape >= 0);
  EXPECT_TRUE(onAMesh);

  // Saved, the volumes are in the file and make it a 2.1 file.
  const std::filesystem::path saved = m_tempDir / "with_volumes.gltf";
  ASSERT_TRUE(scene.save(saved));
  const tinygltf::Model written = readRaw(saved);
  EXPECT_EQ(written.asset.version, "2.1");
  EXPECT_FALSE(written.shapes.empty());

  // Undo puts the model back; redo writes the same volumes and shapes again.
  const tinygltf::Model afterTool = scene.getModel();
  UndoStack             undoStack;
  undoStack.pushExecuted(std::make_unique<CreateBoundingVolumesCommand>(scene, added));
  ASSERT_TRUE(undoStack.undo());
  EXPECT_TRUE(scene.getModel().shapes.empty());
  for(size_t i = 0; i < scene.getModel().nodes.size(); ++i)
    EXPECT_EQ(scene.getModel().nodes[i].boundingVolume.shape, -1);
  ASSERT_TRUE(undoStack.redo());
  EXPECT_EQ(scene.getModel().shapes, afterTool.shapes);
  for(size_t i = 0; i < scene.getModel().nodes.size(); ++i)
    EXPECT_EQ(scene.getModel().nodes[i].boundingVolume, afterTool.nodes[i].boundingVolume);
}

// A live scene draws more than its model shows. A static referenced file becomes an instance set, whose meshes
// are not nodes at all, and a file copied as nodes marks them read-only. The tool boxes the editable placing
// nodes around that content and writes nothing into the nodes a referenced asset owns.
TEST_F(Gltf21Test, BoundingVolumes_ToolCoversReferencedAssetsAndSkipsReadOnlyNodes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "external/root.gltf"));
  ASSERT_TRUE(scene.getModel().shapes.empty());
  const tinygltf::Model before = scene.getModel();

  ASSERT_FALSE(nvvkgltf::addBoundingVolumesRecorded(scene.getModel(), sceneInfoOf(scene)).empty());
  const tinygltf::Model& model = scene.getModel();

  // Nodes 0..2 place a static file: it is drawn from their instance sets, so the model shows no geometry there.
  for(int placing = 0; placing < 3; ++placing)
  {
    ASSERT_NE(scene.getInstanceSet(placing), nullptr) << "node " << placing;
    const tinygltf::BoundingVolume& volume = model.nodes[placing].boundingVolume;
    ASSERT_GE(volume.shape, 0) << "placing node " << placing;
    ASSERT_EQ(model.shapes[volume.shape].type, "box");
    EXPECT_GT(model.shapes[volume.shape].box.size[0], 1e-3) << "placing node " << placing;  // not an empty box widened
  }
  // Node 3 places a file copied as read-only nodes: it is editable and gets a box around them.
  EXPECT_GE(model.nodes[3].boundingVolume.shape, 0);
  for(size_t i = 0; i < model.nodes.size(); ++i)
    if(scene.isNodeReadOnly(static_cast<int>(i)))
      EXPECT_EQ(model.nodes[i].boundingVolume.shape, -1) << "read-only node " << i;

  // Without what the scene knows, the same model looks empty at the instance-set nodes: the gap this closes.
  tinygltf::Model bare = before;
  nvvkgltf::addBoundingVolumes(bare);
  for(int placing = 0; placing < 3; ++placing)
    EXPECT_EQ(bare.nodes[placing].boundingVolume.shape, -1) << "placing node " << placing;
}

// The scene being drawn is only one of the model's, and render nodes exist for that one alone. A node another
// scene reaches has no instance matrices in the registry, so they must come from the extension itself: the pass
// writes volumes for every scene, and a box that missed them would be saved.
TEST_F(Gltf21Test, BoundingVolumes_ToolCoversInstancesOfAnInactiveScene)
{
  // Two scenes, one mesh spanning x 0..1. Scene 0 draws node 0; scene 1, which is not the one drawn, has node 1
  // with two instances of the same mesh, at x 0 and x 100.
  const std::filesystem::path file = m_tempDir / "two_scenes_instanced.gltf";
  std::ofstream(file) << R"gltf({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],"scene":0,
"scenes":[{"nodes":[0]},{"nodes":[1]}],
"nodes":[{"name":"drawn","mesh":0},
         {"name":"otherScene","mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":1}}}}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
             {"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],
"buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAADIQgAAAAAAAAAA"}]})gltf";

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(file));
  ASSERT_EQ(scene.getModel().scenes.size(), 2u);
  ASSERT_TRUE(scene.getRenderNodeLocalMatrices(1).empty());  // node 1 is not in the scene being drawn

  nvutils::Bbox own = scene.nodeOwnDrawnBounds(1);
  ASSERT_FALSE(own.isEmpty());
  EXPECT_NEAR(own.max().x - own.min().x, 101.0F, 1e-3F);  // x 0..1 at both instances: 0..101, not the bare mesh

  ASSERT_FALSE(nvvkgltf::addBoundingVolumesRecorded(scene.getModel(), sceneInfoOf(scene)).empty());
  const tinygltf::BoundingVolume& volume = scene.getModel().nodes[1].boundingVolume;
  ASSERT_GE(volume.shape, 0);
  EXPECT_NEAR(scene.getModel().shapes[volume.shape].box.size[0], 101.0, 1e-3);
}

// Editing a node whose shape is shared appends a copy and points the node at it. Undoing that must put the node
// back on the shape it had and drop the copy, leaving the shapes array as it was -- otherwise the copy sits above
// the ones the tool appended, and undoing the tool pulls it out from under the node.
TEST_F(Gltf21Test, BoundingVolumes_ToolUndoKeepsAnEditedAuthoredShape)
{
  const std::filesystem::path file = m_tempDir / "shared_authored_shape.gltf";
  writeSharedAuthoredShapeScene(file);

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(file));
  tinygltf::Model&                    model    = scene.getModel();
  const nvvkgltf::BoundingVolumeState authored = nvvkgltf::getBoundingVolumeState(model, 0);
  ASSERT_TRUE(authored.present);
  const int sharedShape = model.nodes[0].boundingVolume.shape;
  ASSERT_EQ(model.nodes[1].boundingVolume.shape, sharedShape);

  UndoStack                            undoStack;
  const nvvkgltf::AddedBoundingVolumes added = nvvkgltf::addBoundingVolumesRecorded(model, sceneInfoOf(scene));
  ASSERT_FALSE(added.empty());
  undoStack.pushExecuted(std::make_unique<CreateBoundingVolumesCommand>(scene, added));

  const std::vector<tinygltf::Shape> afterTool = model.shapes;

  nvvkgltf::BoundingVolumeState edited = authored;
  edited.shape.type                    = "sphere";
  edited.shape.sphere.radius           = 3.0;
  undoStack.executeCommand(std::make_unique<SetBoundingVolumeCommand>(scene, 0, authored, edited));
  ASSERT_GT(model.nodes[0].boundingVolume.shape, sharedShape);  // the copy, above the tool's shapes

  ASSERT_TRUE(undoStack.undo());  // the edit: node 0 goes back on the shared shape and the copy is dropped
  EXPECT_EQ(model.nodes[0].boundingVolume.shape, sharedShape);
  EXPECT_EQ(model.shapes, afterTool);

  ASSERT_TRUE(undoStack.undo());  // the tool

  const nvvkgltf::BoundingVolumeState now = nvvkgltf::getBoundingVolumeState(model, 0);
  EXPECT_TRUE(now.present) << "node 0 points at shape " << model.nodes[0].boundingVolume.shape << " of " << model.shapes.size();
  EXPECT_EQ(now.shape.type, authored.shape.type);
  for(size_t i = 0; i < added.volumes.size(); ++i)
    EXPECT_EQ(model.nodes[added.volumes[i].first].boundingVolume.shape, -1) << "node " << added.volumes[i].first;

  // Redo puts the tool's volumes back, each on a shape that exists.
  ASSERT_TRUE(undoStack.redo());
  for(size_t i = 0; i < added.volumes.size(); ++i)
  {
    const int shape = model.nodes[added.volumes[i].first].boundingVolume.shape;
    EXPECT_GE(shape, 0) << "node " << added.volumes[i].first;
    EXPECT_LT(shape, static_cast<int>(model.shapes.size())) << "node " << added.volumes[i].first;
  }
  EXPECT_TRUE(nvvkgltf::getBoundingVolumeState(model, 0).present);
}

// Three commands that each touch the shapes array, undone and redone in full: the tool, an edit of a shape it
// generated (EditShapeCommand holds an index), and an edit of a shared authored volume (which appends a copy).
// Redo must land every edit on the shape its node actually uses, which holds only while undo restores indices.
TEST_F(Gltf21Test, BoundingVolumes_ToolSurvivesUndoAndRedoOfLaterShapeEdits)
{
  const std::filesystem::path file = m_tempDir / "shared_authored_shape_edits.gltf";
  writeSharedAuthoredShapeScene(file);

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(file));
  tinygltf::Model&                    model    = scene.getModel();
  const nvvkgltf::BoundingVolumeState authored = nvvkgltf::getBoundingVolumeState(model, 0);
  ASSERT_TRUE(authored.present);

  UndoStack                            undoStack;
  const nvvkgltf::AddedBoundingVolumes added = nvvkgltf::addBoundingVolumesRecorded(model, sceneInfoOf(scene));
  ASSERT_EQ(added.volumes.size(), 1u);  // the parent
  undoStack.pushExecuted(std::make_unique<CreateBoundingVolumesCommand>(scene, added));
  const int generatedNode  = added.volumes[0].first;
  const int generatedShape = model.nodes[generatedNode].boundingVolume.shape;
  ASSERT_GE(generatedShape, 0);

  // 2. Edit the generated shape, as the Shapes tab does: in place, for every volume that uses it.
  tinygltf::Shape widened = model.shapes[generatedShape];
  ASSERT_EQ(widened.type, "box");
  widened.box.size = {42.0, 42.0, 42.0};
  undoStack.executeCommand(std::make_unique<EditShapeCommand>(scene, generatedShape, model.shapes[generatedShape], widened));

  // 3. Edit node 0's volume, whose shape node 1 shares: a copy is appended above the generated one.
  nvvkgltf::BoundingVolumeState edited = authored;
  edited.shape.type                    = "sphere";
  edited.shape.sphere.radius           = 3.0;
  undoStack.executeCommand(std::make_unique<SetBoundingVolumeCommand>(scene, 0, authored, edited));

  for(int i = 0; i < 3; ++i)
    ASSERT_TRUE(undoStack.undo()) << "undo " << i;
  for(int i = 0; i < 3; ++i)
    ASSERT_TRUE(undoStack.redo()) << "redo " << i;

  // The generated volume carries the widened shape, not an untouched copy of what the pass wrote.
  const nvvkgltf::BoundingVolumeState generated = nvvkgltf::getBoundingVolumeState(model, generatedNode);
  ASSERT_TRUE(generated.present);
  EXPECT_EQ(generated.shape.box.size, widened.box.size);
  // And node 0 has its edit, while node 1 keeps the shape they shared.
  EXPECT_EQ(nvvkgltf::getBoundingVolumeState(model, 0).shape.type, "sphere");
  EXPECT_EQ(nvvkgltf::getBoundingVolumeState(model, 1).shape.type, authored.shape.type);
}

// The pass leaves an authored volume alone: the tool only fills in what has none, so running it twice writes
// nothing the second time.
TEST_F(Gltf21Test, BoundingVolumes_ToolKeepsAuthoredVolumes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  const tinygltf::Model before   = scene.getModel();
  const size_t          authored = before.shapes.size();
  ASSERT_GT(authored, 0u);

  const nvvkgltf::AddedBoundingVolumes first = nvvkgltf::addBoundingVolumesRecorded(scene.getModel());
  EXPECT_EQ(first.shapeCount, authored);
  for(size_t i = 0; i < before.nodes.size(); ++i)
    if(before.nodes[i].boundingVolume.shape >= 0)
      EXPECT_EQ(scene.getModel().nodes[i].boundingVolume, before.nodes[i].boundingVolume);

  const nvvkgltf::AddedBoundingVolumes second = nvvkgltf::addBoundingVolumesRecorded(scene.getModel());
  EXPECT_TRUE(second.empty());
  EXPECT_TRUE(second.shapes.empty());
}

//--------------------------------------------------------------------------------------------------
// Shapes (the top-level `shapes` array)
//--------------------------------------------------------------------------------------------------

// The mesh shapes name a mesh: a merge moves the meshes of the imported file, so it moves the shapes' mesh index too.
TEST_F(Gltf21Test, Shapes_MergeRebasesMeshShapes)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  const int baseShapes = static_cast<int>(scene.getModel().shapes.size());
  const int baseMeshes = static_cast<int>(scene.getModel().meshes.size());
  ASSERT_GE(scene.mergeScene(kFixtures / "core_properties.gltf"), 0);

  const tinygltf::Model& model = scene.getModel();
  ASSERT_EQ(static_cast<int>(model.shapes.size()), 2 * baseShapes);
  EXPECT_EQ(model.shapes[5].convexMesh.mesh, 0);  // the first file's are as they were
  EXPECT_EQ(model.shapes[baseShapes + 5].convexMesh.mesh, baseMeshes);
  EXPECT_EQ(model.shapes[baseShapes + 6].mesh.mesh, baseMeshes);
  EXPECT_EQ(model.shapes[baseShapes + 7], model.shapes[7]);  // a shape without a mesh is copied as it is

  // The merged scene saved, read back and loaded again keeps the rebased indices, in both containers.
  for(const char* name : {"merged.gltf", "merged.glb"})
  {
    SCOPED_TRACE(name);
    ASSERT_TRUE(scene.save(m_tempDir / name));
    const tinygltf::Model saved = readRaw(m_tempDir / name);
    ASSERT_EQ(saved.shapes.size(), model.shapes.size());
    EXPECT_EQ(saved.shapes[baseShapes + 6].mesh.mesh, baseMeshes);

    nvvkgltf::Scene reloaded;
    ASSERT_TRUE(reloaded.load(m_tempDir / name));
    ASSERT_EQ(reloaded.getModel().shapes.size(), model.shapes.size());
    EXPECT_EQ(reloaded.getModel().shapes[baseShapes + 6].mesh.mesh, baseMeshes);
  }
}

// Compact Scene keeps the mesh a glTF 2.1 shape names, though no node draws it, and the shape's index follows
// the renumbering. Nothing else reaches that mesh, so without this it is collected as an orphan and the shape
// is left pointing at another mesh or past the end of the array.
TEST_F(Gltf21Test, Shapes_CompactKeepsTheMeshAShapeNames)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  tinygltf::Model& model = scene.getModel();
  ASSERT_FALSE(model.meshes.empty());

  // Two meshes nothing draws, both copies of mesh 0 so they share its accessors: an orphan that compaction
  // must drop, then the one a shape names. The orphan sits first, so keeping the shape's mesh is not enough --
  // the index has to move down with it, which is the remap half of the fix.
  const size_t meshesBefore = model.meshes.size();
  model.meshes.push_back(model.meshes[0]);
  model.meshes.back().name = "nothing_uses_me";
  model.meshes.push_back(model.meshes[0]);
  model.meshes.back().name  = "only_a_shape_uses_me";
  const size_t primitives   = model.meshes.back().primitives.size();
  const int    shapeMeshIdx = static_cast<int>(model.meshes.size()) - 1;

  tinygltf::Shape shape;
  shape.type            = "convexMesh";
  shape.convexMesh.mesh = shapeMeshIdx;
  model.shapes.push_back(shape);
  const size_t shapeIdx = model.shapes.size() - 1;

  ASSERT_TRUE(scene.compactModel());
  scene.setCurrentScene(scene.getCurrentScene());  // rebuild render nodes, as the app does after compaction

  const tinygltf::Model& after = scene.getModel();
  EXPECT_EQ(after.meshes.size(), meshesBefore + 1);  // the orphan went, the shape's mesh stayed
  ASSERT_EQ(after.shapes.size(), shapeIdx + 1);
  const int mesh = after.shapes[shapeIdx].convexMesh.mesh;
  ASSERT_GE(mesh, 0);
  ASSERT_LT(mesh, static_cast<int>(after.meshes.size()));
  EXPECT_LT(mesh, shapeMeshIdx) << "the orphan before it was dropped, so the index has to have moved";
  EXPECT_EQ(after.meshes[static_cast<size_t>(mesh)].name, "only_a_shape_uses_me");
  EXPECT_EQ(after.meshes[static_cast<size_t>(mesh)].primitives.size(), primitives);
}

// A node's bounding volume holds no shape of its own: `node.boundingVolume.shape` is a zero-based index into the
// document's top-level `shapes` array. Adding a volume appends the entry it names; removing it takes that entry away.
TEST_F(Gltf21Test, Shapes_BoundingVolumeNamesATopLevelShape)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  tinygltf::Model& model = scene.getModel();

  model.nodes.emplace_back();  // a node with no volume yet
  const int    node   = static_cast<int>(model.nodes.size()) - 1;
  const size_t shapes = model.shapes.size();
  ASSERT_LT(model.nodes[node].boundingVolume.shape, 0);

  nvvkgltf::BoundingVolumeState state;
  state.present        = true;
  state.shape.type     = "box";
  state.shape.box.size = {2.0, 3.0, 4.0};
  ASSERT_TRUE(nvvkgltf::setBoundingVolumeState(model, node, state));
  ASSERT_EQ(model.shapes.size(), shapes + 1);
  EXPECT_EQ(model.nodes[node].boundingVolume.shape, static_cast<int>(shapes));  // shapes[shapes] is the new one
  EXPECT_EQ(model.shapes[shapes], state.shape);

  ASSERT_TRUE(nvvkgltf::setBoundingVolumeState(model, node, {}));
  EXPECT_EQ(model.shapes.size(), shapes);
  EXPECT_LT(model.nodes[node].boundingVolume.shape, 0);
}

// Editing a shape of the `shapes` array is undoable, and changes it for every node that shares it.
TEST_F(Gltf21Test, Shapes_CommandUndoRedo)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  ASSERT_FALSE(scene.getModel().shapes.empty());

  const tinygltf::Shape before = scene.getModel().shapes[0];
  tinygltf::Shape       after  = before;
  after.type                   = "sphere";
  after.sphere.radius          = 3.5;

  EditShapeCommand command(scene, 0, before, after);
  command.execute();
  EXPECT_EQ(scene.getModel().shapes[0].type, "sphere");
  EXPECT_DOUBLE_EQ(scene.getModel().shapes[0].sphere.radius, 3.5);

  command.undo();
  EXPECT_EQ(scene.getModel().shapes[0], before);

  command.execute();  // redo
  EXPECT_EQ(scene.getModel().shapes[0], after);

  // A bad index changes nothing instead of writing past the array.
  EditShapeCommand outOfRange(scene, int(scene.getModel().shapes.size()), before, after);
  const size_t     count = scene.getModel().shapes.size();
  outOfRange.execute();
  EXPECT_EQ(scene.getModel().shapes.size(), count);
}

// Saved shapes are the shapes loaded, whatever the type: parameters, names and the absence of a size survive a save,
// a reload through the scene loader and a second save, in both containers.
TEST_F(Gltf21Test, Shapes_EveryTypeRoundTripsUnchanged)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  const std::vector<tinygltf::Shape> loaded = scene.getModel().shapes;
  ASSERT_FALSE(loaded.empty());

  for(const char* name : {"shapes.gltf", "shapes.glb"})
  {
    SCOPED_TRACE(name);
    ASSERT_TRUE(scene.save(m_tempDir / name));
    const tinygltf::Model saved = readRaw(m_tempDir / name);
    ASSERT_EQ(saved.shapes.size(), loaded.size());
    for(size_t i = 0; i < saved.shapes.size(); ++i)
      EXPECT_EQ(saved.shapes[i], loaded[i]) << "shape " << i << " (" << saved.shapes[i].type << ")";

    // What we wrote loads back as the shapes we started from, and saving that again writes them unchanged.
    nvvkgltf::Scene reloaded;
    ASSERT_TRUE(reloaded.load(m_tempDir / name));
    ASSERT_EQ(reloaded.getModel().shapes.size(), loaded.size());
    for(size_t i = 0; i < loaded.size(); ++i)
      EXPECT_EQ(reloaded.getModel().shapes[i], loaded[i]) << "reloaded shape " << i << " (" << loaded[i].type << ")";

    const std::string again = std::string("again_") + name;
    ASSERT_TRUE(reloaded.save(m_tempDir / again));
    const tinygltf::Model twice = readRaw(m_tempDir / again);
    ASSERT_EQ(twice.shapes.size(), loaded.size());
    for(size_t i = 0; i < twice.shapes.size(); ++i)
      EXPECT_EQ(twice.shapes[i], loaded[i]) << "shape " << i << " after two saves (" << loaded[i].type << ")";
  }
}

// A save copies the images it cannot find next to the file and leaves the scene pointing where it put them: a
// second save finds them even when the files of the first folder are gone.
TEST_F(Gltf21Test, Save_KeepsImagesResolvableForTheNextSave)
{
  const std::filesystem::path src = m_tempDir / "src";
  const std::filesystem::path dst = m_tempDir / "dst";
  std::filesystem::create_directories(src);
  std::filesystem::create_directories(dst);
  const float positions[9] = {0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F};
  std::ofstream(src / "geometry.bin", std::ios::binary).write(reinterpret_cast<const char*>(positions), sizeof(positions));
  std::ofstream(src / "tex.png", std::ios::binary) << "not a real image";
  std::ofstream(src / "scene.gltf") << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
    "nodes":[{"mesh":0}],
    "buffers":[{"uri":"geometry.bin","byteLength":36}],
    "bufferViews":[{"buffer":0,"byteLength":36}],
    "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
    "images":[{"uri":"tex.png"}],"textures":[{"source":0}],
    "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}]})";

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(src / "scene.gltf"));
  ASSERT_TRUE(scene.save(dst / "first.gltf"));
  ASSERT_TRUE(std::filesystem::exists(dst / "images" / "tex.png"));

  std::filesystem::remove(src / "tex.png");  // the image of the first folder is gone
  ASSERT_TRUE(scene.save(dst / "second.gltf"));
  const tinygltf::Model second = readRaw(dst / "second.gltf");
  ASSERT_EQ(second.images.size(), 1u);
  EXPECT_EQ(second.images[0].uri, "images/tex.png");
}

//--------------------------------------------------------------------------------------------------
// Component types (#29, #30): never crash, never read garbage
//--------------------------------------------------------------------------------------------------

// Positions or indices we cannot read: the file loads, the primitive is left out of the render
// primitives (so neither renderer uploads or traces it). These used to reach the GPU as a null
// vertex buffer and lose the device.
TEST_F(Gltf21Test, ComponentTypes_UnreadableGeometryIsSkipped)
{
  for(const char* name : {"position_int32.gltf", "position_float16.gltf", "indices_int32.gltf", "indices_uint64.gltf", "indices_vec3.gltf"})
  {
    SCOPED_TRACE(name);
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(kFixtures / "component_types" / name));
    EXPECT_TRUE(scene.getRenderPrimitives().empty());
    EXPECT_TRUE(scene.getRenderNodes().empty());
  }
}

// Types we read or convert, and attributes we ignore or treat as absent, still render the quad.
// float16 / int64 / uint64 accessors parse at all only with the tinygltf fork from nv/all-fixes
// a76edf3 or later.
TEST_F(Gltf21Test, ComponentTypes_SupportedOrIgnoredRender)
{
  for(const char* name : {"position_float64.gltf", "feature_id_uint32.gltf", "feature_id_int32.gltf",
                          "custom_uint64.gltf", "normal_float16.gltf", "texcoord_float16.gltf", "texcoord_int64.gltf",
                          "color_int32.gltf", "unindexed_normal_map.gltf"})
  {
    SCOPED_TRACE(name);
    nvvkgltf::Scene scene;
    ASSERT_TRUE(scene.load(kFixtures / "component_types" / name));
    EXPECT_EQ(scene.getRenderPrimitives().size(), 1u);
    EXPECT_EQ(scene.getRenderNodes().size(), 1u);
  }
}

// Not 2.1-specific: a non-indexed primitive with a normal map gets generated tangents (this used
// to index accessors[-1]).
TEST_F(Gltf21Test, ComponentTypes_TangentsForUnindexedPrimitive)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "component_types/unindexed_normal_map.gltf"));
  const tinygltf::Primitive& primitive = scene.getModel().meshes[0].primitives[0];
  ASSERT_TRUE(primitive.attributes.contains("TANGENT"));
  std::vector<glm::vec4> storage;
  std::span<const glm::vec4> tangents = tinygltf::utils::getAttributeData3(scene.getModel(), primitive, "TANGENT", &storage);
  ASSERT_EQ(tangents.size(), 6u);
  for(const glm::vec4& t : tangents)
    EXPECT_NEAR(glm::length(glm::vec3(t)), 1.0f, 1e-3f);  // generated, not left at zero
}

//--------------------------------------------------------------------------------------------------
// OpenEXR image textures (a loader extension in neither glTF 2.0 nor 2.1): exr_textures/
//--------------------------------------------------------------------------------------------------

// PROVISIONAL(OpenEXR textures): a scene with .exr images loads (a missing one included: the renderer
// shows its fallback), and the files decode to the float formats the renderer samples. Scene::load
// leaves image bytes to SceneVk, so the decode here reads the files the way SceneVk::loadImage does.
TEST_F(Gltf21Test, ExrTextures_LoadAndDecode)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "exr_textures/exr_textures.gltf"));
  const tinygltf::Model& model = scene.getModel();
  ASSERT_EQ(model.images.size(), 4u);
  ASSERT_EQ(model.textures.size(), 4u);

  const VkFormat expected[3] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16_SFLOAT};
  for(size_t i = 0; i < 3; ++i)
  {
    SCOPED_TRACE(model.images[i].uri);
    const std::string bytes = nvutils::loadFile(kFixtures / "exr_textures" / model.images[i].uri);
    ASSERT_FALSE(bytes.empty());
    nvvkgltf::LoadedImageData decoded;
    ASSERT_TRUE(nvvkgltf::loadFromMemory(decoded, bytes.data(), bytes.size(), /*srgb*/ i == 0));
    EXPECT_EQ(decoded.format, expected[i]);
    EXPECT_EQ(decoded.size.width, 32u);
    EXPECT_EQ(decoded.size.height, 32u);
  }
  EXPECT_FALSE(std::filesystem::exists(kFixtures / "exr_textures" / model.images[3].uri));
}

//--------------------------------------------------------------------------------------------------
// Promoted extensions on save (Khronos MR 19): WebP and quantization
//--------------------------------------------------------------------------------------------------

TEST(GltfVersion, SaveAs21WritesCoreWebpAndDropsQuantization)
{
  tinygltf::Model model;
  model.images.resize(2);
  model.textures.resize(3);
  // Texture 0: WebP only. Texture 1: WebP with a fallback source. Texture 2: no WebP.
  tinygltf::Value::Object webp0;
  webp0["source"]                                               = tinygltf::Value(0);
  model.textures[0].extensions[EXT_TEXTURE_WEBP_EXTENSION_NAME] = tinygltf::Value(webp0);
  tinygltf::Value::Object webp1;
  webp1["source"]                                               = tinygltf::Value(1);
  model.textures[1].extensions[EXT_TEXTURE_WEBP_EXTENSION_NAME] = tinygltf::Value(webp1);
  model.textures[1].source                                      = 0;
  model.extensionsUsed     = {EXT_TEXTURE_WEBP_EXTENSION_NAME, "KHR_mesh_quantization"};
  model.extensionsRequired = {"KHR_mesh_quantization"};

  tinygltf::utils::demotePromotedExtensions(model);

  EXPECT_EQ(model.textures[0].source, 0);
  EXPECT_TRUE(model.textures[0].extensions.empty());
  EXPECT_EQ(model.images[0].mimeType, "image/webp");
  // The fallback source is not overwritten, so the extension stays.
  EXPECT_EQ(model.textures[1].source, 0);
  EXPECT_TRUE(model.textures[1].extensions.contains(EXT_TEXTURE_WEBP_EXTENSION_NAME));
  EXPECT_TRUE(model.extensionsRequired.empty());
  EXPECT_EQ(std::count(model.extensionsUsed.begin(), model.extensionsUsed.end(), "KHR_mesh_quantization"), 0);
}

TEST(GltfVersion, EmissiveStrengthIsCoreAndRoundTripsThroughTinygltf)
{
  tinygltf::Model model;
  model.asset.version = "2.1";
  model.materials.resize(2);
  tinygltf::Value::Object ext;
  ext["emissiveStrength"]                                                       = tinygltf::Value(5.0);
  model.materials[0].extensions[KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME] = tinygltf::Value(ext);
  model.extensionsUsed = {KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME};

  // Load side: the extension becomes the core property and goes away.
  tinygltf::utils::promoteEmissiveStrength(model);
  EXPECT_DOUBLE_EQ(model.materials[0].emissiveStrength, 5.0);
  EXPECT_DOUBLE_EQ(model.materials[1].emissiveStrength, 1.0);
  EXPECT_TRUE(model.materials[0].extensions.empty());
  EXPECT_TRUE(model.extensionsUsed.empty());

  // The fork writes and reads core emissiveStrength (and nothing for the default).
  tinygltf::TinyGLTF writer;
  std::stringstream  stream;
  ASSERT_TRUE(writer.WriteGltfSceneToStream(&model, stream, false, false));
  tinygltf::Model reloaded;
  std::string     err, warn;
  ASSERT_TRUE(writer.LoadASCIIFromString(&reloaded, &err, &warn, stream.str().c_str(),
                                         static_cast<unsigned>(stream.str().size()), ""))
      << err;
  ASSERT_EQ(reloaded.materials.size(), 2u);
  EXPECT_DOUBLE_EQ(reloaded.materials[0].emissiveStrength, 5.0);
  EXPECT_DOUBLE_EQ(reloaded.materials[1].emissiveStrength, 1.0);

  // A non-default strength makes the file 2.1; the default does not.
  EXPECT_EQ(nvvkgltf::findGltf21Feature(reloaded), "material.emissiveStrength");
  reloaded.materials[0].emissiveStrength = 1.0;
  EXPECT_TRUE(nvvkgltf::findGltf21Feature(reloaded).empty());
}

// uniqueIds is passed through as it is: the entries keep their file order (not sorted) through a
// load and write. A repeated UID is read twice, but the writer replaces a repeated key.
TEST(GltfVersion, UniqueIdsKeepFileOrder)
{
  const std::string json =
      R"({"asset":{"version":"2.1"},"uniqueIds":{"zeta":{"pointer":"/nodes/0"},"alpha":{"pointer":"/nodes/1"},"mu":{"pointer":"/nodes/2"}}})";
  tinygltf::TinyGLTF loader;
  tinygltf::Model    model;
  std::string        err, warn;
  ASSERT_TRUE(loader.LoadASCIIFromString(&model, &err, &warn, json.c_str(), static_cast<unsigned>(json.size()), "")) << err;
  ASSERT_EQ(model.uniqueIds.size(), 3u);
  EXPECT_EQ(model.uniqueIds[0].first, "zeta");
  EXPECT_EQ(model.uniqueIds[1].first, "alpha");
  EXPECT_EQ(model.uniqueIds[2].first, "mu");
  EXPECT_EQ(model.uniqueIds[2].second.pointer, "/nodes/2");

  std::stringstream stream;
  ASSERT_TRUE(loader.WriteGltfSceneToStream(&model, stream, false, false));
  tinygltf::Model reloaded;
  ASSERT_TRUE(loader.LoadASCIIFromString(&reloaded, &err, &warn, stream.str().c_str(),
                                         static_cast<unsigned>(stream.str().size()), ""))
      << err;
  EXPECT_EQ(reloaded.uniqueIds, model.uniqueIds);
}

TEST(GltfVersion, CoreWebpReferenceIsGltf21ButTheExtensionIsNot)
{
  tinygltf::Model model;
  model.images.resize(2);
  model.images[0].mimeType = "image/webp";
  model.textures.resize(1);

  // WebP only through EXT_texture_webp: still 2.0 (the texture's own source is the fallback).
  tinygltf::Value::Object webp;
  webp["source"]                                                = tinygltf::Value(0);
  model.textures[0].extensions[EXT_TEXTURE_WEBP_EXTENSION_NAME] = tinygltf::Value(webp);
  model.textures[0].source                                      = 1;
  EXPECT_TRUE(nvvkgltf::findGltf21Feature(model).empty());

  // WebP through texture.source: core 2.1, which is what a 2.1 save of the extension writes.
  model.textures[0].source = 0;
  model.textures[0].extensions.clear();
  EXPECT_EQ(nvvkgltf::findGltf21Feature(model), "texture.source WebP image");
}

TEST(GltfVersion, EmissiveStrengthPointerIsRewrittenToTheCoreProperty)
{
  EXPECT_EQ(tinygltf::utils::canonicalPointerPath("/materials/3/extensions/KHR_materials_emissive_strength/emissiveStrength"),
            "/materials/3/emissiveStrength");
  EXPECT_EQ(tinygltf::utils::canonicalPointerPath("/materials/3/emissiveStrength"), "/materials/3/emissiveStrength");

  tinygltf::Model model;
  model.animations.resize(1);
  tinygltf::AnimationChannel& channel = model.animations[0].channels.emplace_back();
  tinygltf::Value::Object     pointer;
  pointer["pointer"] = tinygltf::Value(std::string("/materials/0/extensions/KHR_materials_emissive_strength/emissiveStrength"));
  channel.target_path                                = "pointer";
  channel.target_extensions["KHR_animation_pointer"] = tinygltf::Value(pointer);

  tinygltf::utils::promoteAnimationPointers(model);

  std::string stored;
  tinygltf::utils::getValue(channel.target_extensions["KHR_animation_pointer"], "pointer", stored);
  EXPECT_EQ(stored, "/materials/0/emissiveStrength");
}

//--------------------------------------------------------------------------------------------------
// Embedded files and aliases, and GLB version 3
//--------------------------------------------------------------------------------------------------

// The bytes of the one file the owner stores itself: a WebP header, base64 in a buffer.
const std::vector<unsigned char> kEmbeddedWebp = {'R', 'I', 'F', 'F', 'a', 'b', 'c', 'd',
                                                  'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};

// An owner that places child.gltf and aliases the child's texture name "tex.webp" (a file that does not
// exist on disk) to a WebP stored in the owner's own buffer.
void writeEmbeddedAliasScene(const std::filesystem::path& dir)
{
  const auto write = [&](const char* name, const std::string& text) {
    std::ofstream(dir / name, std::ios::binary) << text;
  };
  write("child.gltf", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"child"}],
    "images":[{"uri":"tex.webp"}],"textures":[{"source":0}],
    "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]})");
  write("owner.gltf", R"({"asset":{"version":"2.1"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"place","externalAsset":0}],
    "buffers":[{"byteLength":16,"uri":"data:application/octet-stream;base64,UklGRmFiY2RXRUJQVlA4IA=="}],
    "bufferViews":[{"buffer":0,"byteLength":16}],
    "files":[{"uri":"child.gltf","mimeType":"model/gltf+json","aliases":[{"alias":"tex.webp","file":1}]},
             {"bufferView":0,"mimeType":"image/webp"}],
    "externalAssets":[{"file":0}]})");
}

// The index of the image holding the embedded WebP, or -1.
int findEmbeddedImage(const tinygltf::Model& model)
{
  for(size_t i = 0; i < model.images.size(); i++)
    if(model.images[i].image == kEmbeddedWebp)
      return static_cast<int>(i);
  return -1;
}

// The aliased image takes the owner's bytes and not a file of that name; and it survives saving as a
// .glb (version 2 and 3), as a .gltf, and flattened, which writes it as a data: URI of the right type.
TEST_F(Gltf21Test, EmbeddedAlias_RoundTrips)
{
  writeEmbeddedAliasScene(m_tempDir);

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "owner.gltf"));
  const int image = findEmbeddedImage(scene.getModel());
  ASSERT_GE(image, 0) << "the aliased image did not get the embedded bytes";
  EXPECT_TRUE(scene.getModel().images[image].uri.empty());

  // Saved next to the child, the references stay: the owner keeps its files[] and the bytes.
  for(const int version : {2, 3})
  {
    const std::filesystem::path saved = m_tempDir / fmt::format("owner_v{}.glb", version);
    scene.setSaveGlbVersion(version);
    ASSERT_TRUE(scene.save(saved)) << version;
    const tinygltf::Model raw = readRaw(saved);
    EXPECT_EQ(raw.files.size(), 2u) << version;
    EXPECT_GE(raw.files[1].bufferView, 0) << version;

    nvvkgltf::Scene reloaded;
    ASSERT_TRUE(reloaded.load(saved)) << version;
    EXPECT_GE(findEmbeddedImage(reloaded.getModel()), 0) << version;
  }
  scene.setSaveGlbVersion(0);

  const std::filesystem::path saved = m_tempDir / "owner_saved.gltf";
  ASSERT_TRUE(scene.save(saved));
  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  EXPECT_GE(findEmbeddedImage(reloaded.getModel()), 0);

  // Flattened, the image is written as a data: URI whose media type names the bytes, and reads back.
  const std::filesystem::path flat = m_tempDir / "flat" / "owner_flat.gltf";
  std::filesystem::create_directories(flat.parent_path());
  ASSERT_TRUE(scene.save(flat, /*selfContained=*/true));
  std::ifstream     flatFile(flat, std::ios::binary);
  const std::string flatText((std::istreambuf_iterator<char>(flatFile)), std::istreambuf_iterator<char>());
  EXPECT_NE(flatText.find("data:image/webp;base64,UklGRmFiY2RXRUJQVlA4IA=="), std::string::npos)
      << "the image is not written as a data:image/webp URI";
  nvvkgltf::Scene flatReloaded;
  ASSERT_TRUE(flatReloaded.load(flat));
  EXPECT_GE(findEmbeddedImage(flatReloaded.getModel()), 0);
}

// The alias target can also be a data: URI, including one of a WebP image.
TEST_F(Gltf21Test, EmbeddedAlias_DataUriWebpTarget)
{
  writeEmbeddedAliasScene(m_tempDir);
  std::ifstream     in(m_tempDir / "owner.gltf", std::ios::binary);
  std::string       text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string stored = R"({"bufferView":0,"mimeType":"image/webp"})";
  ASSERT_NE(text.find(stored), std::string::npos);
  text.replace(text.find(stored), stored.size(), R"({"uri":"data:image/webp;base64,UklGRmFiY2RXRUJQVlA4IA==","mimeType":"image/webp"})");
  in.close();
  std::ofstream(m_tempDir / "owner.gltf", std::ios::binary) << text;

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "owner.gltf"));
  EXPECT_GE(findEmbeddedImage(scene.getModel()), 0);
}

// An alias that names unreadable embedded bytes fails the child's load; it does not fall back to a file of
// that name on disk.
TEST_F(Gltf21Test, EmbeddedAlias_UnreadableTargetFailsTheChild)
{
  writeEmbeddedAliasScene(m_tempDir);
  {
    std::ifstream     in(m_tempDir / "owner.gltf", std::ios::binary);
    std::string       text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string good = R"({"bufferView":0,"mimeType":"image/webp"})";
    ASSERT_NE(text.find(good), std::string::npos);
    text.replace(text.find(good), good.size(), R"({"bufferView":99,"mimeType":"image/webp"})");
    std::ofstream(m_tempDir / "owner.gltf", std::ios::binary) << text;
  }
  std::ofstream(m_tempDir / "tex.webp", std::ios::binary) << "an unrelated file of the same name";

  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "owner.gltf"));
  EXPECT_TRUE(scene.getModel().images.empty()) << "the child loaded although its alias target is unreadable";
}

//--------------------------------------------------------------------------------------------------
// asset.thumbnail (#38): capture, undo, save, reload
//--------------------------------------------------------------------------------------------------

// The encoded bytes of image `index`: in a buffer view (GLB) or kept by the loader (a data: URI).
std::vector<unsigned char> imageBytes(const tinygltf::Model& model, int index)
{
  const tinygltf::Image& image = model.images[index];
  if(image.bufferView < 0)
    return image.image;
  const tinygltf::BufferView& view = model.bufferViews[image.bufferView];
  const auto&                 data = model.buffers[view.buffer].data;
  return {data.begin() + view.byteOffset, data.begin() + view.byteOffset + view.byteLength};
}

// A 64x32 gradient with alpha 0 everywhere, like a viewport whose rays all missed.
std::vector<uint8_t> gradient64x32()
{
  std::vector<uint8_t> rgba(64 * 32 * 4, 0);
  for(int y = 0; y < 32; y++)
    for(int x = 0; x < 64; x++)
    {
      uint8_t* p = &rgba[(y * 64 + x) * 4];
      p[0]       = uint8_t(x * 4);
      p[1]       = uint8_t(y * 8);
      p[2]       = 128;
    }
  return rgba;
}

// Scaled to the longer side, never enlarged, opaque, and decodable by the renderer's own image loader.
TEST(Thumbnail, Encode_ScalesAndDecodes)
{
  const std::vector<uint8_t> rgba = gradient64x32();
  struct Case
  {
    nvvkgltf::ThumbnailFormat format;
    uint32_t                  maxSide;
    VkExtent2D                expected;
    const char*               mime;
  };
  for(const Case& c : {Case{nvvkgltf::ThumbnailFormat::ePng, 16, {16, 8}, "image/png"},
                       Case{nvvkgltf::ThumbnailFormat::eWebp, 16, {16, 8}, "image/webp"},
                       Case{nvvkgltf::ThumbnailFormat::ePng, 512, {64, 32}, "image/png"}})  // not enlarged
  {
    nvvkgltf::EncodedImage encoded;
    ASSERT_TRUE(nvvkgltf::encodeThumbnail(rgba.data(), 64, 32, c.maxSide, c.format, encoded));
    EXPECT_EQ(encoded.mimeType, c.mime);

    nvvkgltf::LoadedImageData decoded;
    ASSERT_TRUE(nvvkgltf::loadFromMemory(decoded, encoded.bytes.data(), encoded.bytes.size(), true));
    EXPECT_EQ(decoded.size.width, c.expected.width);
    EXPECT_EQ(decoded.size.height, c.expected.height);
    ASSERT_FALSE(decoded.mipData.empty());
    EXPECT_EQ(static_cast<uint8_t>(decoded.mipData[0][3]), 255) << "the alpha of a viewport must not make the preview see-through";
  }

  nvvkgltf::EncodedImage none;
  EXPECT_FALSE(nvvkgltf::encodeThumbnail(nullptr, 64, 32, 16, nvvkgltf::ThumbnailFormat::ePng, none));
  EXPECT_TRUE(none.bytes.empty());
}

// Compact Scene keeps the image asset.thumbnail names, though no texture uses it, and the index follows the
// renumbering: the captured image is one nothing else references, so without this it is dropped as an orphan.
TEST_F(Gltf21Test, Thumbnail_CompactKeepsTheCapturedImage)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  tinygltf::Model& model = scene.getModel();

  // An orphan image first, then the capture: the thumbnail's index has to move down past what compaction drops.
  tinygltf::Image orphan;
  orphan.name = "nothing_uses_me";
  scene.editor().insertImageAt(0, orphan);
  const std::vector<uint8_t> rgba = gradient64x32();
  nvvkgltf::EncodedImage     encoded;
  ASSERT_TRUE(nvvkgltf::encodeThumbnail(rgba.data(), 64, 32, 32, nvvkgltf::ThumbnailFormat::ePng, encoded));
  tinygltf::Image image;
  image.name     = "captured";
  image.mimeType = encoded.mimeType;
  image.image    = encoded.bytes;
  image.as_is    = true;
  (void)scene.editor().setThumbnail(std::move(image));
  const int before = model.asset.thumbnail;

  ASSERT_TRUE(scene.compactModel());

  const tinygltf::Model& after = scene.getModel();
  ASSERT_GE(after.asset.thumbnail, 0);
  ASSERT_LT(after.asset.thumbnail, static_cast<int>(after.images.size()));
  EXPECT_EQ(after.images[after.asset.thumbnail].name, "captured");
  EXPECT_LT(after.asset.thumbnail, before) << "the orphan before it was dropped, so the index has to have moved";
}

// Deleting an image renumbers asset.thumbnail with the rest, and undo puts it back: removing an image in front of
// the captured one moves it down by one.
TEST_F(Gltf21Test, Thumbnail_FollowsImageRemoval)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  tinygltf::Model& model = scene.getModel();
  ASSERT_GE(model.asset.thumbnail, 0);

  tinygltf::Image image;
  image.name = "captured";
  (void)scene.editor().setThumbnail(std::move(image));
  const int captured = model.asset.thumbnail;

  tinygltf::Image front;
  front.name = "front";
  scene.editor().insertImageAt(0, front);
  EXPECT_EQ(model.asset.thumbnail, captured + 1);

  scene.editor().removeImageAt(0);
  EXPECT_EQ(model.asset.thumbnail, captured);
  EXPECT_EQ(model.images[model.asset.thumbnail].name, "captured");

  scene.editor().insertImageAt(0, front);
  EXPECT_EQ(model.asset.thumbnail, captured + 1);
  EXPECT_EQ(model.images[model.asset.thumbnail].name, "captured");
}

// A re-capture overwrites the previous thumbnail's image, so the file never holds two; undo and redo swap the
// bytes back and forth. When a texture uses the old thumbnail's image it has to stay, so the capture is appended.
TEST_F(Gltf21Test, Thumbnail_RecaptureReplacesInPlace)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
  tinygltf::Model& model      = scene.getModel();
  const size_t     imageCount = model.images.size();
  const int        original   = model.asset.thumbnail;
  ASSERT_GE(original, 0);
  ASSERT_EQ(scene.editor().countTextureRefsToImage(original), 0);

  const auto capture = [&](const char* name) {
    tinygltf::Image image;
    image.name  = name;
    image.image = {1, 2, 3};
    image.as_is = true;
    return image;
  };

  const auto          first = scene.editor().setThumbnail(capture("first"));
  SetThumbnailCommand firstCommand(scene, first);
  const auto          second = scene.editor().setThumbnail(capture("second"));
  SetThumbnailCommand secondCommand(scene, second);
  EXPECT_EQ(model.images.size(), imageCount) << "two captures must not leave two images";
  EXPECT_EQ(model.asset.thumbnail, original);
  EXPECT_EQ(model.images[original].name, "second");

  secondCommand.undo();
  EXPECT_EQ(model.images[original].name, "first");
  secondCommand.execute();
  EXPECT_EQ(model.images[original].name, "second");
  secondCommand.undo();
  firstCommand.undo();
  EXPECT_EQ(model.images.size(), imageCount);
  EXPECT_NE(model.images[original].name, "first");

  // A texture without a valid source falls back to image 0's GPU view, so image 0 is never replaced in place.
  {
    model.images.insert(model.images.begin(), tinygltf::Image{});  // (not via the editor: just puts the thumbnail at 0)
    model.asset.thumbnail                = 0;
    model.textures.emplace_back().source = -1;
    const auto fallback                  = scene.editor().setThumbnail(capture("fallback"));
    EXPECT_FALSE(fallback.replaced.has_value()) << "image 0 backs the texture that has no source";
    model.textures.pop_back();
    SetThumbnailCommand(scene, fallback).undo();
    model.images.erase(model.images.begin());
    model.asset.thumbnail = original;
    ASSERT_EQ(model.images.size(), imageCount);
  }

  // A texture that uses the image keeps it: the capture is appended instead.
  model.textures.emplace_back().source = original;
  const auto kept                      = scene.editor().setThumbnail(capture("kept"));
  EXPECT_EQ(kept.previous, original);
  EXPECT_FALSE(kept.replaced.has_value());
  EXPECT_EQ(model.images.size(), imageCount + 1);
  EXPECT_EQ(model.asset.thumbnail, static_cast<int>(imageCount));
}

// A captured thumbnail replaces the one in the file, undo brings it back, and a save writes a valid
// asset.thumbnail in both containers.
TEST_F(Gltf21Test, Thumbnail_CaptureUndoSave)
{
  const std::vector<uint8_t> rgba = gradient64x32();
  for(const auto format : {nvvkgltf::ThumbnailFormat::ePng, nvvkgltf::ThumbnailFormat::eWebp})
    for(const char* name : {"captured.gltf", "captured.glb"})
    {
      SCOPED_TRACE(name);
      nvvkgltf::Scene scene;
      ASSERT_TRUE(scene.load(kFixtures / "core_properties.gltf"));
      tinygltf::Model& model      = scene.getModel();
      const size_t     imageCount = model.images.size();
      const int        original   = model.asset.thumbnail;
      ASSERT_GE(original, 0);

      nvvkgltf::EncodedImage encoded;
      ASSERT_TRUE(nvvkgltf::encodeThumbnail(rgba.data(), 64, 32, 32, format, encoded));
      tinygltf::Image image;
      image.name                       = "thumbnail";
      image.mimeType                   = encoded.mimeType;
      image.image                      = encoded.bytes;
      image.as_is                      = true;
      const std::string   originalName = model.images[original].name;
      const auto          edit         = scene.editor().setThumbnail(std::move(image));
      SetThumbnailCommand command(scene, edit);
      EXPECT_EQ(edit.previous, original);
      EXPECT_EQ(model.images.size(), imageCount) << "the previous thumbnail's image is replaced, not kept";
      EXPECT_EQ(model.asset.thumbnail, original);
      EXPECT_EQ(model.images[original].name, "thumbnail");

      // Undo, redo
      command.undo();
      EXPECT_EQ(model.asset.thumbnail, original);
      EXPECT_EQ(model.images.size(), imageCount);
      EXPECT_EQ(model.images[original].name, originalName);
      command.execute();
      EXPECT_EQ(model.asset.thumbnail, original);
      EXPECT_EQ(model.images[original].name, "thumbnail");

      const std::filesystem::path saved = m_tempDir / name;
      ASSERT_TRUE(scene.save(saved));

      nvvkgltf::Scene reloaded;
      ASSERT_TRUE(reloaded.load(saved));
      const tinygltf::Model& out = reloaded.getModel();
      EXPECT_EQ(out.asset.version, "2.1");
      ASSERT_GE(out.asset.thumbnail, 0);
      ASSERT_LT(out.asset.thumbnail, static_cast<int>(out.images.size()));
      const std::vector<unsigned char> bytes = imageBytes(out, out.asset.thumbnail);
      nvvkgltf::LoadedImageData        decoded;
      ASSERT_TRUE(nvvkgltf::loadFromMemory(decoded, bytes.data(), bytes.size(), true));
      EXPECT_EQ(decoded.size.width, 32u);
      EXPECT_EQ(decoded.size.height, 16u);
    }
}

// An unsupported version is refused, not written as version 2.
TEST_F(Gltf21Test, GlbVersion_UnsupportedIsRefused)
{
  writeEmbeddedAliasScene(m_tempDir);
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(m_tempDir / "owner.gltf"));
  scene.setSaveGlbVersion(1);
  EXPECT_FALSE(scene.save(m_tempDir / "v1.glb"));
  EXPECT_FALSE(std::filesystem::exists(m_tempDir / "v1.glb"));
}

}  // namespace

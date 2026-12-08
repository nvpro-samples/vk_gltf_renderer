/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include "gltf_scene.hpp"
#include "tinygltf_utils.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>

// glTF primitive modes: the renderers draw triangle lists. Strips and fans are rewritten as lists on
// load, keeping the winding the spec defines; points and lines are left out.

namespace {

// One mesh per mode, all over the same five vertices and the same indices 0..4.
std::filesystem::path writeModesScene(const std::filesystem::path& dir)
{
  const std::array<float, 15>   positions = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 2, 0};
  const std::array<uint16_t, 6> indices   = {0, 1, 2, 3, 4, 0};  // the last entry pads to 4 bytes
  {
    std::ofstream bin(dir / "modes.bin", std::ios::binary);
    bin.write(reinterpret_cast<const char*>(positions.data()), sizeof(positions));
    bin.write(reinterpret_cast<const char*>(indices.data()), sizeof(indices));
  }
  const std::filesystem::path path = dir / "modes.gltf";
  std::ofstream(path) << R"({
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
  "nodes": [{"mesh": 0}, {"mesh": 1}, {"mesh": 2}, {"mesh": 3}, {"mesh": 4}],
  "meshes": [
    {"name": "points",    "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 0}]},
    {"name": "lines",     "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 1}]},
    {"name": "triangles", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]},
    {"name": "strip",     "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 5}]},
    {"name": "fan",       "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 6}]}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 5, "type": "VEC3", "min": [0, 0, 0], "max": [1, 2, 0]},
    {"bufferView": 1, "componentType": 5123, "count": 5, "type": "SCALAR"}
  ],
  "bufferViews": [{"buffer": 0, "byteLength": 60}, {"buffer": 0, "byteOffset": 60, "byteLength": 10}],
  "buffers": [{"byteLength": 72, "uri": "modes.bin"}]
})";
  return path;
}

std::vector<uint32_t> indicesOf(const tinygltf::Model& model, const tinygltf::Primitive& primitive)
{
  std::vector<uint32_t> storage;
  const std::span<const uint32_t> data = tinygltf::utils::getAccessorData(model, model.accessors[primitive.indices], &storage);
  return {data.begin(), data.end()};
}

class PrimitiveModesTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    // One directory per test, so tests running in parallel never share files.
    m_tempDir = std::filesystem::temp_directory_path()
                / (std::string("gltf_primitive_modes_") + ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::create_directories(m_tempDir);
  }
  void TearDown() override { std::filesystem::remove_all(m_tempDir); }

  std::filesystem::path m_tempDir{};
};

}  // namespace

TEST_F(PrimitiveModesTest, StripAndFanBecomeTriangleLists)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(writeModesScene(m_tempDir)));
  const tinygltf::Model& model = scene.getModel();

  const tinygltf::Primitive& strip = model.meshes[3].primitives[0];
  EXPECT_EQ(strip.mode, TINYGLTF_MODE_TRIANGLES);
  // Every second triangle of a strip swaps its first two vertices to keep the winding.
  EXPECT_EQ(indicesOf(model, strip), (std::vector<uint32_t>{0, 1, 2, 2, 1, 3, 2, 3, 4}));

  const tinygltf::Primitive& fan = model.meshes[4].primitives[0];
  EXPECT_EQ(fan.mode, TINYGLTF_MODE_TRIANGLES);
  // Every triangle of a fan shares the first vertex.
  EXPECT_EQ(indicesOf(model, fan), (std::vector<uint32_t>{0, 1, 2, 0, 2, 3, 0, 3, 4}));
}

TEST_F(PrimitiveModesTest, TriangleListIsLeftAlone)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(writeModesScene(m_tempDir)));
  const tinygltf::Primitive& triangles = scene.getModel().meshes[2].primitives[0];
  EXPECT_EQ(triangles.mode, TINYGLTF_MODE_TRIANGLES);
  EXPECT_EQ(triangles.indices, 1) << "the source accessor is not replaced";
}

TEST_F(PrimitiveModesTest, PointsAndLinesAreNotRendered)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(writeModesScene(m_tempDir)));
  // Triangles, strip and fan render; points and lines do not.
  EXPECT_EQ(scene.getRenderNodes().size(), 3u);
}

TEST_F(PrimitiveModesTest, SavedSceneHoldsTheTriangleLists)
{
  nvvkgltf::Scene scene;
  ASSERT_TRUE(scene.load(writeModesScene(m_tempDir)));
  const std::filesystem::path saved = m_tempDir / "saved.gltf";
  ASSERT_TRUE(scene.save(saved, false));

  nvvkgltf::Scene reloaded;
  ASSERT_TRUE(reloaded.load(saved));
  const tinygltf::Model& model = reloaded.getModel();
  EXPECT_EQ(model.meshes[3].primitives[0].mode, TINYGLTF_MODE_TRIANGLES);
  EXPECT_EQ(indicesOf(model, model.meshes[3].primitives[0]), (std::vector<uint32_t>{0, 1, 2, 2, 1, 3, 2, 3, 4}));
  EXPECT_EQ(model.meshes[4].primitives[0].mode, TINYGLTF_MODE_TRIANGLES);
  EXPECT_EQ(indicesOf(model, model.meshes[4].primitives[0]), (std::vector<uint32_t>{0, 1, 2, 0, 2, 3, 0, 3, 4}));
}

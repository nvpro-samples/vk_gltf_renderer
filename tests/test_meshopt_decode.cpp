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

// EXT_meshopt_compression: a vertex buffer encoded with each filter must come back through
// nvvkgltf::detail::decompressMeshopt() the same as the reference decoder's output.
// The v1 COLOR filter (YCoCg RGBA) used to be ignored, leaving the raw YCoCg bytes as colors.

#include <gtest/gtest.h>
#include <meshoptimizer/src/meshoptimizer.h>

#include <cstdlib>
#include <vector>

#include "gltf_scene_loading.hpp"
#include "tinygltf_utils.hpp"

namespace {

// Builds a model with one compressed buffer view (index 0) that decodes into buffer 1.
tinygltf::Model makeCompressedModel(const std::vector<unsigned char>& encoded, size_t count, size_t stride, const char* filter)
{
  tinygltf::Model model;
  model.extensionsUsed.push_back(EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);

  tinygltf::Buffer compressed;
  compressed.data = encoded;
  model.buffers.push_back(compressed);

  tinygltf::Buffer decoded;
  decoded.data.resize(count * stride);
  decoded.byteLength = decoded.data.size();
  model.buffers.push_back(decoded);

  tinygltf::BufferView view;
  view.buffer          = 1;
  view.byteLength      = count * stride;
  view.byteStride      = stride;
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(view.extensions, EXT_MESHOPT_COMPRESSION_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "buffer", 0);
  tinygltf::utils::setValue(ext, "byteOffset", 0);
  tinygltf::utils::setValue(ext, "byteLength", int(encoded.size()));
  tinygltf::utils::setValue(ext, "byteStride", int(stride));
  tinygltf::utils::setValue(ext, "count", int(count));
  tinygltf::utils::setValue(ext, "mode", std::string("ATTRIBUTES"));
  tinygltf::utils::setValue(ext, "filter", std::string(filter));
  model.bufferViews.push_back(view);
  return model;
}

std::vector<unsigned char> encodeVertices(const void* data, size_t count, size_t stride)
{
  std::vector<unsigned char> out(meshopt_encodeVertexBufferBound(count, stride));
  out.resize(meshopt_encodeVertexBuffer(out.data(), out.size(), data, count, stride));
  return out;
}

}  // namespace

TEST(MeshoptDecode, ColorFilterMatchesReferenceDecoder)
{
  const size_t       count = 24;
  std::vector<float> rgba(count * 4);
  for(size_t i = 0; i < count; i++)
  {
    rgba[i * 4 + 0] = float(i % 5) / 4.f;
    rgba[i * 4 + 1] = float((i * 3) % 7) / 6.f;
    rgba[i * 4 + 2] = float((i * 5) % 4) / 3.f;
    rgba[i * 4 + 3] = 1.f;
  }

  std::vector<unsigned char> filtered(count * 4);
  meshopt_encodeFilterColor(filtered.data(), count, 4, 8, rgba.data());

  // Expected result: the reference color decoder applied to the same bytes
  std::vector<unsigned char> expected = filtered;
  meshopt_decodeFilterColor(expected.data(), count, 4);
  ASSERT_NE(expected, filtered) << "COLOR filter should change the data";

  tinygltf::Model model = makeCompressedModel(encodeVertices(filtered.data(), count, 4), count, 4, "COLOR");
  ASSERT_TRUE(nvvkgltf::detail::decompressMeshopt(model));
  ASSERT_EQ(model.buffers.size(), 1u);  // the fully compressed buffer is dropped
  EXPECT_EQ(model.buffers[0].data, expected);

  // Decoded colors stay close to the originals (8-bit YCoCg round trip)
  for(size_t i = 0; i < count * 4; i++)
    EXPECT_NEAR(float(model.buffers[0].data[i]) / 255.f, rgba[i], 0.03f) << "component " << i;
}

TEST(MeshoptDecode, OctahedralFilterMatchesReferenceDecoder)
{
  const size_t       count = 8;
  std::vector<float> normals(count * 4);
  for(size_t i = 0; i < count; i++)
  {
    normals[i * 4 + 0] = (i & 1) ? 1.f : -1.f;
    normals[i * 4 + 1] = (i & 2) ? 1.f : -1.f;
    normals[i * 4 + 2] = (i & 4) ? 1.f : -1.f;
    normals[i * 4 + 3] = 0.f;
  }
  std::vector<unsigned char> filtered(count * 4);
  meshopt_encodeFilterOct(filtered.data(), count, 4, 8, normals.data());

  std::vector<unsigned char> expected = filtered;
  meshopt_decodeFilterOct(expected.data(), count, 4);

  tinygltf::Model model = makeCompressedModel(encodeVertices(filtered.data(), count, 4), count, 4, "OCTAHEDRAL");
  ASSERT_TRUE(nvvkgltf::detail::decompressMeshopt(model));
  EXPECT_EQ(model.buffers[0].data, expected);
}

// The filters trust the stride, so a stride they cannot process must fail the decode, and
// 8-byte COLOR / OCTAHEDRAL elements stay valid.
TEST(MeshoptDecode, RejectsInvalidFilterStride)
{
  const size_t               count = 8;
  std::vector<unsigned char> raw(count * 12, 0);

  // COLOR and OCTAHEDRAL need a stride of 4 or 8; QUATERNION needs 8; EXPONENTIAL a multiple of 4
  for(const char* filter : {"COLOR", "OCTAHEDRAL"})
  {
    tinygltf::Model bad = makeCompressedModel(encodeVertices(raw.data(), count, 12), count, 12, filter);
    EXPECT_FALSE(nvvkgltf::detail::decompressMeshopt(bad)) << filter << " with stride 12";
  }
  tinygltf::Model quat = makeCompressedModel(encodeVertices(raw.data(), count, 4), count, 4, "QUATERNION");
  EXPECT_FALSE(nvvkgltf::detail::decompressMeshopt(quat)) << "QUATERNION with stride 4";
  tinygltf::Model exp = makeCompressedModel(encodeVertices(raw.data(), count, 6), count, 6, "EXPONENTIAL");
  EXPECT_FALSE(nvvkgltf::detail::decompressMeshopt(exp)) << "EXPONENTIAL with stride 6";

  tinygltf::Model wide = makeCompressedModel(encodeVertices(raw.data(), count, 8), count, 8, "COLOR");
  EXPECT_TRUE(nvvkgltf::detail::decompressMeshopt(wide)) << "COLOR with stride 8";
}

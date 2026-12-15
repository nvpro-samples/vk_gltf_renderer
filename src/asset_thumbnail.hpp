/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// glTF 2.1 asset.thumbnail: the image that previews the asset without loading the scene. This file is the
// CPU side of making one from the viewport: scale the pixels and encode them. No Vulkan, so it is testable.
// Reading it back for display is the shared image path (SceneVk), and writing it is Scene::save, like any image.

#include <cstdint>
#include <string>
#include <vector>

namespace nvvkgltf {

enum class ThumbnailFormat : int
{
  ePng  = 0,  // lossless
  eWebp = 1,  // lossy, a smaller file at the same size
};

struct EncodedImage
{
  std::vector<uint8_t> bytes;
  std::string          mimeType;  // "image/png" or "image/webp"
};

// Largest side a thumbnail may have; the settings are clamped to it.
constexpr uint32_t kMaxThumbnailSide = 2048;

// Scales tightly packed RGBA8 pixels so the longer side is `maxSide` (never enlarged, aspect kept), forces them
// opaque (a viewport has alpha 0 where the ray missed the scene, and a preview should not be see-through), and
// encodes them. Returns false when the input is empty or the encoder fails; `out` is then empty.
[[nodiscard]] bool encodeThumbnail(const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t maxSide, ThumbnailFormat format, EncodedImage& out);

}  // namespace nvvkgltf

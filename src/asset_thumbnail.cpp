/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "asset_thumbnail.hpp"

#include <algorithm>

#include <webp/encode.h>

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include <stb/stb_image_resize2.h>
#include <stb/stb_image_write.h>  // implemented once, in tiny_stb_implementation.cpp

namespace nvvkgltf {

namespace {
constexpr float kWebpQuality = 90.0f;

bool encodePng(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h, std::vector<uint8_t>& out)
{
  auto append = [](void* user, void* chunk, int size) {
    auto* bytes = static_cast<std::vector<uint8_t>*>(user);
    bytes->insert(bytes->end(), static_cast<uint8_t*>(chunk), static_cast<uint8_t*>(chunk) + size);
  };
  return stbi_write_png_to_func(append, &out, int(w), int(h), 4, rgba.data(), int(w * 4)) != 0;
}

bool encodeWebp(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h, std::vector<uint8_t>& out)
{
  uint8_t*     data = nullptr;
  const size_t size = WebPEncodeRGBA(rgba.data(), int(w), int(h), int(w * 4), kWebpQuality, &data);
  if(size == 0)
    return false;
  out.assign(data, data + size);
  WebPFree(data);
  return true;
}
}  // namespace

bool encodeThumbnail(const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t maxSide, ThumbnailFormat format, EncodedImage& out)
{
  out     = {};
  maxSide = std::clamp(maxSide, 1u, kMaxThumbnailSide);
  if(rgba == nullptr || width == 0 || height == 0)
    return false;

  const double   scale = std::min(1.0, double(maxSide) / double(std::max(width, height)));
  const uint32_t w     = std::max(1u, uint32_t(double(width) * scale + 0.5));
  const uint32_t h     = std::max(1u, uint32_t(double(height) * scale + 0.5));

  std::vector<uint8_t> pixels(size_t(w) * h * 4);
  if(w == width && h == height)
    std::copy_n(rgba, pixels.size(), pixels.begin());
  else if(stbir_resize_uint8_srgb(rgba, int(width), int(height), 0, pixels.data(), int(w), int(h), 0, STBIR_RGBA) == nullptr)
    return false;
  for(size_t i = 3; i < pixels.size(); i += 4)
    pixels[i] = 255;

  const bool ok = format == ThumbnailFormat::eWebp ? encodeWebp(pixels, w, h, out.bytes) : encodePng(pixels, w, h, out.bytes);
  if(!ok)
  {
    out = {};
    return false;
  }
  out.mimeType = format == ThumbnailFormat::eWebp ? "image/webp" : "image/png";
  return true;
}

}  // namespace nvvkgltf

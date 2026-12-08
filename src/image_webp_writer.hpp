/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <filesystem>

#include <vulkan/vulkan_core.h>

namespace nvapp {
class Application;
}

// The WebP format stores at most this many pixels per side.
constexpr uint32_t kMaxWebpSaveDimension = 16383;

// Saves an image as a lossless WebP file. nvvk::saveImageToFile writes PNG, JPEG, BMP and HDR; WebP
// lives here because libwebp is a dependency of this sample, not of nvvk. The image is read back
// as 8-bit RGBA through nvvk::readbackImageToRgba8, so what is written matches what a PNG would hold.
VkResult saveImageAsWebp(nvapp::Application& app, VkImage srcImage, VkExtent2D size, const std::filesystem::path& filename);

/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "image_webp_writer.hpp"

#include <cstdint>
#include <fstream>
#include <vector>

#include <webp/encode.h>

#include <nvapp/application.hpp>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/helpers.hpp>

VkResult saveImageAsWebp(nvapp::Application& app, VkImage srcImage, VkExtent2D size, const std::filesystem::path& filename)
{
  const std::string name = nvutils::utf8FromPath(filename);

  std::vector<uint8_t> rgba;
  VkResult result = nvvk::readbackImageToRgba8(app.getDevice(), app.getPhysicalDevice(), app.getCommandPool(),
                                               app.getQueue(0).queue, srcImage, size, rgba);
  if(result != VK_SUCCESS)
  {
    LOGE("saveImageAsWebp(): reading back the %ux%u image for %s failed (VkResult %d)\n", size.width, size.height,
         name.c_str(), static_cast<int>(result));
    return result;
  }

  const int width  = static_cast<int>(size.width);
  const int height = static_cast<int>(size.height);

  // Lossless with exact = 1: the simple WebPEncodeLosslessRGBA() discards the RGB of fully transparent
  // pixels, but the path tracer writes the environment there (alpha 0 where a primary ray misses the scene),
  // and a consumer that drops the alpha needs it back.
  WebPConfig       config;
  WebPPicture      picture;
  WebPMemoryWriter writer;
  WebPMemoryWriterInit(&writer);
  bool encodedOk = WebPConfigInit(&config) && WebPPictureInit(&picture);
  if(encodedOk)
  {
    config.lossless    = 1;
    config.quality     = 70.0f;  // the same effort as WebPEncodeLosslessRGBA()
    config.exact       = 1;
    picture.use_argb   = 1;
    picture.width      = width;
    picture.height     = height;
    picture.writer     = WebPMemoryWrite;
    picture.custom_ptr = &writer;
    encodedOk          = WebPValidateConfig(&config);
    encodedOk          = encodedOk && WebPPictureImportRGBA(&picture, rgba.data(), width * 4);
    encodedOk          = encodedOk && WebPEncode(&config, &picture);
    WebPPictureFree(&picture);
  }
  const size_t encodedSize = encodedOk ? writer.size : 0;
  if(encodedSize == 0)
  {
    WebPMemoryWriterClear(&writer);
    LOGE("saveImageAsWebp(): encoding %dx%d for %s failed (WebP is limited to %u pixels per side)\n", width, height,
         name.c_str(), kMaxWebpSaveDimension);
    return VK_ERROR_UNKNOWN;
  }

  std::ofstream file(filename, std::ios::binary);
  file.write(reinterpret_cast<const char*>(writer.mem), static_cast<std::streamsize>(encodedSize));
  WebPMemoryWriterClear(&writer);
  file.close();  // the final flush happens here: check the stream after it, not before
  if(!file)
  {
    LOGE("saveImageAsWebp(): could not write %zu bytes to %s\n", encodedSize, name.c_str());
    return VK_ERROR_UNKNOWN;
  }
  LOGI("Image saved to %s\n", name.c_str());
  return VK_SUCCESS;
}

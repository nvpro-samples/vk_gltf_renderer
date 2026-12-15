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

#pragma once

#include <cassert>
#include <deque>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include "nvvk/resource_allocator.hpp"
#include "nvvk/graphics_pipeline.hpp"
#include "nvapp/application.hpp"

#include "gizmo_overlay_list.hpp"

//-----------------------------------------------------------------------------
// OverlayVk - draws OverlayLists of world-space segments and points over the viewport
//-----------------------------------------------------------------------------
// Whoever has something to show (bounding volumes, light and camera glyphs, a tool's feedback) owns a layer:
// an OverlayList and a visible flag. The producer edits the list when its source changes; the overlay draws
// every visible layer each frame.
//
// - The GPU does the work ImGui does on the CPU. A segment is one instance of a screen-space quad built in the
//   vertex shader from its two ends, which the shader reads by device address; the fragment shader gives the
//   width, the anti-aliased edge, the round caps and the halo. Nothing is projected on the CPU, and a command
//   can be anchored: placed around a point of the world, at a size in pixels that follows the camera (the glyph
//   of a light or camera), also without the CPU.
// - A layer is drawn in two passes, the halos of all its commands and then its lines, from one buffer that holds
//   the segments, the command table and the instances: two draws per layer however many commands it has.
// - A shape drawn many times (the bounding volumes of a scene) is stored once, as a template, and drawn once per
//   instance: the slot holds one 64-byte matrix and color per copy instead of the copy's segments, and the vertex
//   shader places each drawn segment. The GPU still draws every segment of every copy, which is what the
//   cap below on drawn segments is for.
// - Like ImGui's Vulkan backend, a layer keeps one host-visible buffer per frame in flight. The application has
//   already waited for the frame that used this slot before it renders, so the slot is rewritten, or replaced
//   by a larger one, without waiting for the device. A slot is copied only when the list changed since it was
//   last copied, so a list that rarely changes costs one copy per slot after an edit and none after that.
// - Same shape as GridHelperVk: shader objects, dynamic pipeline state, no vertex input, drawn onto the target
//   image inside VisualHelpers::render. Alpha-blended over the image and tested against the scene depth in the
//   fragment shader: a segment behind geometry is drawn faint instead of dropped.
//-----------------------------------------------------------------------------
class OverlayVk
{
public:
  // What one layer holds and draws; the list is cut where any of these runs out. A template drawn many times counts
  // its segments once in the vertices and once per instance in the drawn segments.
  static constexpr size_t kMaxVertices  = size_t(4) << 20;   // stored: 2M segments
  static constexpr size_t kMaxDraws     = kMaxVertices / 2;  // drawn: 2M segments
  static constexpr size_t kMaxCommands  = size_t(1) << 16;
  static constexpr size_t kMaxInstances = size_t(1) << 18;
  static constexpr OverlayLimits kLimits{.segments = kMaxVertices / 2, .draws = kMaxDraws, .commands = kMaxCommands, .instances = kMaxInstances};

  // Target pixels per pixel of the sizes in styles and anchored positions (OverlayList): the display's scale, which
  // whoever knows it keeps current; 1 at 100%.
  float pixelScale = 1.0F;

  // An OverlayList and whether to draw it, with its copy in each frame slot.
  class Layer
  {
  public:
    Layer()                        = default;
    Layer(const Layer&)            = delete;  // a copy would share the buffers of the slots
    Layer& operator=(const Layer&) = delete;

    OverlayList list;
    bool        visible = true;

    bool isDrawn() const { return visible && !list.empty(); }

  private:
    friend class OverlayVk;
    struct Slot
    {
      nvvk::Buffer buffer;              // the segments, then the command table, then the instances
      size_t       capacity       = 0;  // bytes the buffer holds
      uint64_t     revision       = 0;  // the revision of the list it holds
      size_t       commandOffset  = 0;  // where the command table starts, in bytes
      size_t       instanceOffset = 0;  // where the instances start, in bytes
      uint32_t     drawCount      = 0;  // the segments drawn: all of the list's, unless it was cut
      uint32_t     commandCount   = 0;
      bool         hasHalo        = false;  // a command asks for a halo
    };
    std::vector<Slot> m_slots;  // one per frame in flight
  };

  OverlayVk() = default;
  ~OverlayVk() { assert(!m_initialized && "OverlayVk::deinit() must be called before destruction"); }

  OverlayVk(const OverlayVk&)            = delete;
  OverlayVk& operator=(const OverlayVk&) = delete;

  struct Resources
  {
    nvapp::Application*      app                       = nullptr;
    nvvk::ResourceAllocator* alloc                     = nullptr;
    VkDevice                 device                    = VK_NULL_HANDLE;
    VkDescriptorSetLayout    helperDescriptorSetLayout = VK_NULL_HANDLE;  // Set 0: scene depth
  };

  void init(const Resources& res);
  void deinit();  // waits for the device: shutdown only

  // A new layer, drawn after the earlier ones. The reference stays valid until deinit.
  Layer& addLayer();

  // Whether any layer has something to draw
  bool hasContent() const;

  // What a draw needs: the command buffer, the set that holds the scene depth, the camera and the target sizes.
  struct DrawInfo
  {
    VkCommandBuffer cmd                 = VK_NULL_HANDLE;
    VkDescriptorSet helperDescriptorSet = VK_NULL_HANDLE;
    glm::mat4       viewMatrix{1.0F};
    glm::mat4       projMatrix{1.0F};
    glm::vec2       viewportSize{0.0F};
    glm::vec2       depthBufferSize{0.0F};
  };
  void renderRaster(const DrawInfo& info);

private:
  void createPipeline();
  // Makes this frame's copy of the layer current and returns it.
  const Layer::Slot& upload(Layer& layer);

  nvapp::Application*      m_app    = nullptr;
  nvvk::ResourceAllocator* m_alloc  = nullptr;
  VkDevice                 m_device = VK_NULL_HANDLE;

  VkPipelineLayout      m_pipelineLayout            = VK_NULL_HANDLE;
  VkDescriptorSetLayout m_helperDescriptorSetLayout = VK_NULL_HANDLE;
  VkShaderEXT           m_vertexShader              = VK_NULL_HANDLE;
  VkShaderEXT           m_fragmentShader            = VK_NULL_HANDLE;

  nvvk::GraphicsPipelineState m_dynamicPipeline;

  std::deque<Layer> m_layers;  // a deque, so that the references addLayer returns stay valid
  bool              m_initialized = false;
};

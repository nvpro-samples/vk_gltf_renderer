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

#include "gizmo_overlay_vk.hpp"
#include <volk.h>

#include <algorithm>
#include <cstring>

#include <nvvk/debug_util.hpp>
#include <nvvk/check_error.hpp>
#include <nvutils/logger.hpp>

#include "_autogen/gizmo_overlay.slang.h"

void OverlayVk::init(const Resources& res)
{
  if(m_initialized)
    deinit();
  m_app                       = res.app;
  m_alloc                     = res.alloc;
  m_device                    = res.device;
  m_helperDescriptorSetLayout = res.helperDescriptorSetLayout;
  createPipeline();
  m_initialized = true;
}

void OverlayVk::deinit()
{
  if(!m_initialized)
    return;
  vkDeviceWaitIdle(m_device);  // shutdown: the buffers below may still be read by a frame in flight
  for(Layer& layer : m_layers)
  {
    for(size_t i = 0; i < layer.m_slots.size(); ++i)
    {
      nvvk::Buffer& buffer = layer.m_slots[i].buffer;
      if(buffer.buffer != VK_NULL_HANDLE)
        m_alloc->destroyBuffer(buffer);
    }
  }
  m_layers.clear();
  vkDestroyShaderEXT(m_device, m_vertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_fragmentShader, nullptr);
  m_vertexShader   = VK_NULL_HANDLE;
  m_fragmentShader = VK_NULL_HANDLE;
  if(m_pipelineLayout != VK_NULL_HANDLE)
    vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
  m_pipelineLayout            = VK_NULL_HANDLE;
  m_helperDescriptorSetLayout = VK_NULL_HANDLE;
  m_initialized               = false;
}

OverlayVk::Layer& OverlayVk::addLayer()
{
  return m_layers.emplace_back();
}

bool OverlayVk::hasContent() const
{
  return std::any_of(m_layers.begin(), m_layers.end(), [](const Layer& layer) { return layer.isDrawn(); });
}

void OverlayVk::createPipeline()
{
  VkPushConstantRange pushRange = {.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   .size       = sizeof(shaderio::overlay::PushConstants)};

  VkPipelineLayoutCreateInfo layoutInfo = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layoutInfo.setLayoutCount             = 1;
  layoutInfo.pSetLayouts                = &m_helperDescriptorSetLayout;
  layoutInfo.pushConstantRangeCount     = 1;
  layoutInfo.pPushConstantRanges        = &pushRange;
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);

  VkShaderCreateInfoEXT shaderInfo{
      .sType                  = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage                  = VK_SHADER_STAGE_VERTEX_BIT,
      .nextStage              = VK_SHADER_STAGE_FRAGMENT_BIT,
      .codeType               = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize               = gizmo_overlay_slang_sizeInBytes,
      .pCode                  = gizmo_overlay_slang,
      .pName                  = "vertmain",
      .setLayoutCount         = 1,
      .pSetLayouts            = &m_helperDescriptorSetLayout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushRange,
  };
  NVVK_CHECK(vkCreateShadersEXT(m_device, 1, &shaderInfo, nullptr, &m_vertexShader));
  NVVK_DBG_NAME(m_vertexShader);
  shaderInfo.stage     = VK_SHADER_STAGE_FRAGMENT_BIT;
  shaderInfo.nextStage = 0;
  shaderInfo.pName     = "fragmain";
  NVVK_CHECK(vkCreateShadersEXT(m_device, 1, &shaderInfo, nullptr, &m_fragmentShader));
  NVVK_DBG_NAME(m_fragmentShader);

  // One instance per segment, four vertices of a strip each: the quad the vertex shader builds around it
  m_dynamicPipeline.inputAssemblyState.topology        = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  m_dynamicPipeline.rasterizationState.cullMode        = VK_CULL_MODE_NONE;
  m_dynamicPipeline.rasterizationState.frontFace       = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  m_dynamicPipeline.depthStencilState.depthTestEnable  = VK_FALSE;  // the scene depth is tested in the fragment shader
  m_dynamicPipeline.depthStencilState.depthWriteEnable = VK_FALSE;

  // Premultiplied alpha-over: the fragment shader writes color * alpha
  m_dynamicPipeline.colorBlendEnables[0]                       = VK_TRUE;
  m_dynamicPipeline.colorBlendEquations[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
  m_dynamicPipeline.colorBlendEquations[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  m_dynamicPipeline.colorBlendEquations[0].colorBlendOp        = VK_BLEND_OP_ADD;
  m_dynamicPipeline.colorBlendEquations[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  m_dynamicPipeline.colorBlendEquations[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  m_dynamicPipeline.colorBlendEquations[0].alphaBlendOp        = VK_BLEND_OP_ADD;
}

const OverlayVk::Layer::Slot& OverlayVk::upload(Layer& layer)
{
  // The slot of the frame being recorded. The application waited for the frame that last used it before
  // calling onRender, so the GPU is done with the buffer: it can be rewritten or replaced right here.
  const uint32_t slotIndex = m_app->getFrameCycleIndex();
  if(layer.m_slots.size() <= slotIndex)
    layer.m_slots.resize(slotIndex + 1);
  Layer::Slot& slot = layer.m_slots[slotIndex];

  if(slot.revision == layer.list.revision())
    return slot;

  const OverlayFit fit         = fitOverlayList(layer.list, kLimits);
  const size_t     vertexBytes = size_t(fit.storedSegments) * 2 * sizeof(OverlayList::Vertex);
  const size_t     bytes       = vertexBytes + size_t(fit.commandCount) * sizeof(shaderio::overlay::Command)
                       + size_t(fit.instanceCount) * sizeof(shaderio::overlay::Instance);
  if(bytes > slot.capacity)
  {
    if(slot.buffer.buffer != VK_NULL_HANDLE)
      m_alloc->destroyBuffer(slot.buffer);
    slot.capacity = std::max(bytes, slot.capacity * 2);
    NVVK_CHECK(m_alloc->createBuffer(slot.buffer, slot.capacity, VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
                                     VMA_MEMORY_USAGE_CPU_TO_GPU, VMA_ALLOCATION_CREATE_MAPPED_BIT));
    NVVK_DBG_NAME(slot.buffer.buffer);
  }

  // The three tables, each a multiple of 32 bytes from the start: every element is aligned for the shader's reads
  auto* const  base         = static_cast<uint8_t*>(slot.buffer.mapping);
  const size_t commandBytes = size_t(fit.commandCount) * sizeof(shaderio::overlay::Command);
  assert(base != nullptr && fit.storedSegments <= layer.list.segmentCount()
         && fit.commandCount <= layer.list.commands().size() && fit.instanceCount <= layer.list.instances().size());
  if(vertexBytes != 0)  // memcpy from a null pointer is undefined, even for no bytes
    std::memcpy(base, layer.list.vertices().data(), vertexBytes);
  if(fit.instanceCount != 0)
    std::memcpy(base + vertexBytes + commandBytes, layer.list.instances().data(),
                size_t(fit.instanceCount) * sizeof(shaderio::overlay::Instance));
  auto* table                                    = reinterpret_cast<shaderio::overlay::Command*>(base + vertexBytes);
  slot.hasHalo                                   = false;
  const std::span<const OverlayCommand> commands = layer.list.commands();
  for(uint32_t i = 0; i < fit.commandCount; ++i)
  {
    const OverlayCommand&       in  = commands[i];
    shaderio::overlay::Command& out = table[i];
    out.anchor                      = in.anchor.position;
    out.placement                   = static_cast<uint32_t>(in.anchor.placement);
    out.axisX                       = in.anchor.axes[0];
    out.axisY                       = in.anchor.axes[1];
    out.axisZ                       = in.anchor.axes[2];
    out.width                       = in.style.width;
    out.haloWidth                   = in.style.haloWidth;
    out.hiddenAlpha                 = in.style.hiddenAlpha;
    out.haloColor                   = in.style.haloColor;
    out.flags                       = in.style.roundCaps ? shaderio::overlay::kFlagRoundCaps : 0u;
    out.firstDraw                   = in.firstDraw;
    out.firstSegment                = in.firstSegment;
    out.segmentCount                = in.segmentCount;
    out.firstInstance               = in.firstInstance;
    out.instanceCount               = in.instanceCount;
    out.pad0                        = 0;
    // The test the vertex shader makes to drop a command's halo
    slot.hasHalo = slot.hasHalo || (in.style.haloWidth > 0.0F && (in.style.haloColor >> 24) != 0);
  }
  // The last command may be cut: a plain one to the segments that fit, an instanced one to the copies that fit
  if(fit.commandCount > 0)
  {
    shaderio::overlay::Command& last = table[fit.commandCount - 1];
    if(last.instanceCount != 0)
      last.instanceCount = fit.lastKept;
    else
      last.segmentCount = fit.lastKept;
  }
  m_alloc->autoFlushBuffer(slot.buffer, 0, bytes);  // a no-op on coherent memory, which is what is usually picked
  slot.commandOffset  = vertexBytes;
  slot.instanceOffset = vertexBytes + commandBytes;
  slot.drawCount      = fit.drawCount;
  slot.commandCount   = fit.commandCount;
  slot.revision       = layer.list.revision();
  return slot;
}

void OverlayVk::renderRaster(const DrawInfo& info)
{
  const VkCommandBuffer cmd = info.cmd;
  if(!m_initialized || m_vertexShader == VK_NULL_HANDLE || !hasContent())
    return;

  m_dynamicPipeline.cmdApplyAllStates(cmd);
  m_dynamicPipeline.cmdApplyDynamicState(cmd, VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE);
  nvvk::GraphicsPipelineState::cmdBindShaders(cmd, {.vertex = m_vertexShader, .fragment = m_fragmentShader});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &info.helperDescriptorSet, 0, nullptr);

  const OverlayView view = OverlayView::make(info.viewMatrix, info.projMatrix, info.viewportSize, pixelScale);
  shaderio::overlay::PushConstants pc = {};
  pc.viewProj                         = view.viewProj;
  pc.viewportSize                     = view.viewportSize;
  pc.depthBufferSize                  = info.depthBufferSize;
  pc.pixelScale                       = view.pixelScale;
  pc.worldPerPixel                    = view.worldPerPixel;

  const VkShaderStageFlags pushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  for(Layer& layer : m_layers)
  {
    if(!layer.isDrawn())
      continue;
    const Layer::Slot& slot = upload(layer);
    pc.vertices             = reinterpret_cast<shaderio::overlay::Vertex*>(slot.buffer.address);
    pc.commands             = reinterpret_cast<shaderio::overlay::Command*>(slot.buffer.address + slot.commandOffset);
    pc.instances            = reinterpret_cast<shaderio::overlay::Instance*>(slot.buffer.address + slot.instanceOffset);
    pc.commandCount         = slot.commandCount;

    // The halos go down first, then the lines, so that a halo never covers a line: two draws for the whole layer.
    if(slot.hasHalo)
    {
      pc.flags = shaderio::overlay::kPassHalo;
      vkCmdPushConstants(cmd, m_pipelineLayout, pushStages, 0, sizeof(pc), &pc);
      vkCmdDraw(cmd, 4, slot.drawCount, 0, 0);
    }
    pc.flags = 0;
    vkCmdPushConstants(cmd, m_pipelineLayout, pushStages, 0, sizeof(pc), &pc);
    vkCmdDraw(cmd, 4, slot.drawCount, 0, 0);
  }
}
